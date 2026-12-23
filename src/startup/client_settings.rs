//! The Settings page of the owner's apps, on the daemon: every setting the
//! config file holds or the example config documents, runtime bots and MCP
//! servers, and each change an app makes. Config changes run through
//! `manage_config`'s own path ([`ConfigManagerTool::run_owner_call`]): the
//! same validation, backups and refusals as a change asked for in chat, and
//! the same approvals, asked by the gateway.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex};

use aidaemon_client_gateway::{SettingsDone, SettingsGate};
use aidaemon_client_protocol::{
    Applies, ApplyHow, BotInfo, ConnectorScopeBundle, ConnectorSetupInfo, CredentialState,
    DatabaseAction, GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL,
    GOOGLE_WORKSPACE_PERSONAL_MODE_WEB_URL, GoogleWorkspaceSignIn, McpAction, McpServerInfo,
    ProviderChoice, Risk, Setting, SettingGroup, SettingKind, Settings, SettingsChange,
    is_loopback_url,
};
use serde_json::{Value, json};

use crate::startup::client_providers::{self, ProviderFlow};
use crate::startup::settings_upkeep::{self, DbUpkeep, Trial};
use crate::tools::ConfigManagerTool;
use crate::traits::StateStore;
use aidaemon_runtime::permissions::{AgentChoice, OwnerLevel, Permissions};

/// What the example config documents about one setting.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Documented {
    /// TOML text of the example's value.
    example: String,
    description: String,
    /// In a list of tables (`[[telegram_bots]]`): only an entry's own
    /// settings, never offered unset.
    in_list: bool,
}

/// The example config, by dotted key (list indexes removed), and the order
/// its tables come in.
struct Catalogue {
    keys: HashMap<String, Documented>,
    order: Vec<String>,
}

static CATALOGUE: LazyLock<Catalogue> =
    LazyLock::new(|| catalogue(include_str!("../../config.toml.example")));

/// Tables whose entries are named by the owner (`[mcp.<name>]`): their
/// example entries are illustrations, not settings to offer.
const NAMED_TABLES: &[&str] = &["mcp", "http_auth", "oauth", "cli_agents.tools", "exposure"];

fn section_of(line: &str) -> Option<(String, bool)> {
    let line = line.trim_start_matches('#').trim();
    let list = line.starts_with("[[");
    let inner = line.strip_prefix('[')?;
    let inner = inner.strip_prefix('[').unwrap_or(inner);
    let end = inner.find(']')?;
    let name = inner[..end].trim().replace('"', "");
    let ok = !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
    ok.then_some((name, list))
}

/// `key = value  # note` (commented out or not) as key, value, note.
fn entry_of(line: &str) -> Option<(String, String, String)> {
    let line = line.trim_start_matches('#').trim();
    let (key, rest) = line.split_once('=')?;
    let key = key.trim();
    if key.is_empty()
        || !key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
    {
        return None;
    }
    let rest = rest.trim();
    // The value ends where a ` #` outside a string starts the note.
    let mut in_string = None;
    let mut end = rest.len();
    for (i, c) in rest.char_indices() {
        match (in_string, c) {
            (None, '"' | '\'') => in_string = Some(c),
            (Some(q), c) if c == q => in_string = None,
            (None, '#') => {
                end = i;
                break;
            }
            _ => {}
        }
    }
    let value = rest[..end].trim().to_string();
    let note = rest[end..].trim_start_matches('#').trim().to_string();
    toml::from_str::<toml::Table>(&format!("v = {value}")).ok()?;
    Some((key.to_string(), value, note))
}

fn catalogue(text: &str) -> Catalogue {
    let mut keys = HashMap::new();
    let mut order = Vec::new();
    let mut section: Option<(String, bool)> = None;
    let mut notes: Vec<String> = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            notes.clear();
            continue;
        }
        if let Some(found) = section_of(line) {
            let top = found.0.split('.').next().unwrap_or_default().to_string();
            if !order.contains(&top) {
                order.push(top);
            }
            section = Some(found);
            notes.clear();
            continue;
        }
        if let Some((key, value, note)) = entry_of(line) {
            let Some((name, list)) = section.as_ref() else {
                continue;
            };
            let path = format!("{name}.{key}");
            let mut description = notes.join(" ");
            if !note.is_empty() {
                if !description.is_empty() {
                    description.push(' ');
                }
                description.push_str(&note);
            }
            keys.entry(path).or_insert(Documented {
                example: value,
                description,
                in_list: *list,
            });
            notes.clear();
            continue;
        }
        if let Some(note) = line.strip_prefix('#') {
            notes.push(note.trim().to_string());
        }
    }
    Catalogue { keys, order }
}

/// `a[2].b` as `a.b`: the example config's key for a list entry's setting.
fn plain_key(key: &str) -> String {
    let mut out = String::with_capacity(key.len());
    let mut skipping = false;
    for c in key.chars() {
        match c {
            '[' => skipping = true,
            ']' => skipping = false,
            c if !skipping => out.push(c),
            _ => {}
        }
    }
    out
}

/// Every leaf of `value` under `path`: tables open up, a list of tables
/// opens by index, any other value is one leaf.
fn leaves(path: &str, value: &toml::Value, out: &mut Vec<(String, toml::Value)>) {
    match value {
        toml::Value::Table(table) if !table.is_empty() => {
            for (key, value) in table {
                let child = if path.is_empty() {
                    key.clone()
                } else {
                    format!("{path}.{key}")
                };
                leaves(&child, value, out);
            }
        }
        toml::Value::Array(items)
            if !items.is_empty() && items.iter().all(toml::Value::is_table) =>
        {
            for (index, item) in items.iter().enumerate() {
                leaves(&format!("{path}[{index}]"), item, out);
            }
        }
        _ => out.push((path.to_string(), value.clone())),
    }
}

fn kind_of(value: &toml::Value) -> SettingKind {
    match value {
        toml::Value::String(_) | toml::Value::Datetime(_) => SettingKind::Text,
        toml::Value::Integer(_) | toml::Value::Float(_) => SettingKind::Number,
        toml::Value::Boolean(_) => SettingKind::Bool,
        toml::Value::Array(_) => SettingKind::List,
        toml::Value::Table(_) => SettingKind::Table,
    }
}

fn kind_of_text(text: &str) -> SettingKind {
    toml::from_str::<toml::Table>(&format!("v = {text}"))
        .ok()
        .and_then(|t| t.get("v").map(kind_of))
        .unwrap_or(SettingKind::Text)
}

/// A key of the `[updates]` table, which the running updater follows.
fn updates_key(key: &str) -> bool {
    key == "updates" || key.starts_with("updates.")
}

/// When a change to `key` takes effect: providers and models reload in
/// place; the rest is read at start.
fn applies_of(key: &str) -> Applies {
    // E-ink access starts and stops at once (`startup::eink::apply`), and
    // so does SSH over remote access (`startup::client_gateway::apply_ssh`).
    if key.starts_with("client_gateway.eink") || key.starts_with(SSH_KEY) {
        return Applies::Now;
    }
    // AIDaemon's level and the coding agents' choices are live
    // (`aidaemon_runtime::permissions`): every write takes them again.
    if key == "authority.owner_default"
        || key.starts_with("cli_agents.permissions")
        || key.starts_with("cli_agents.models")
        || key.starts_with("cli_agents.efforts")
    {
        return Applies::Now;
    }
    // The updater follows a saved change at once (`updater::apply`).
    if updates_key(key) {
        return Applies::Now;
    }
    match key.split(['.', '[']).next().unwrap_or_default() {
        "provider" | "decisions" | "surfaces" => Applies::Reload,
        _ => Applies::Restart,
    }
}

/// A change that can cut every app off (the gateway's address, or the
/// tunnel that publishes it): tried, and rolled back unless an app
/// reconnects.
fn on_trial(key: &str) -> bool {
    let top = key.split(['.', '[']).next().unwrap_or_default();
    match top {
        "exposure" => true,
        "client_gateway" => {
            key == "client_gateway"
                || matches!(
                    key.rsplit('.').next(),
                    Some("bind" | "port" | "enabled" | "token_file")
                )
        }
        _ => false,
    }
}

/// Settings that let the daemon start programs or act with more reach;
/// changing them from an app asks, beyond what `manage_config` guards.
fn host_guarded(key: &str) -> bool {
    let top = key.split(['.', '[']).next().unwrap_or_default();
    matches!(
        top,
        "mcp" | "cli_agents" | "execution" | "users" | "authority" | "nodes"
    ) || key == "terminal.permission_mode"
        || key.starts_with("terminal.allowed")
}

fn guarded(key: &str) -> bool {
    ConfigManagerTool::is_guarded_key(key) || host_guarded(key) || on_trial(key)
}

fn risk_of(risk: aidaemon_core::ApprovalRisk) -> Risk {
    match risk {
        aidaemon_core::ApprovalRisk::Low => Risk::Low,
        aidaemon_core::ApprovalRisk::Medium => Risk::Medium,
        aidaemon_core::ApprovalRisk::High => Risk::High,
        aidaemon_core::ApprovalRisk::Critical => Risk::Critical,
        _ => Risk::High,
    }
}

/// The first paragraph of a `manage_config` reply: what changed, without
/// the chat instructions ("Run /reload") the app shows its own way.
fn first_paragraph(text: &str) -> String {
    text.split("\n\n").next().unwrap_or(text).trim().to_string()
}

/// The bridge `[client_gateway.eink]` names in `table`, if any.
fn eink_bridge_of(table: &toml::Table) -> Option<String> {
    table
        .get("client_gateway")?
        .get("eink")?
        .get("bridge_url")?
        .as_str()
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .map(str::to_string)
}

/// The table of SSH over remote access.
const SSH_KEY: &str = "client_gateway.remote.ssh";

/// `[client_gateway.remote.ssh]` in `table`, as the daemon reads it.
fn ssh_of(table: &toml::Table) -> aidaemon_client_gateway::SshAccessConfig {
    table
        .get("client_gateway")
        .and_then(|gateway| gateway.get("remote"))
        .and_then(|remote| remote.get("ssh"))
        .cloned()
        .and_then(|ssh| ssh.try_into().ok())
        .unwrap_or_default()
}

/// Whether a change to SSH over remote access widens who may reach this
/// computer: turning a half on, or pointing it at another `sshd` while it
/// is on; turning off is free. `None`: not an SSH setting.
fn ssh_widens(key: &str, value: Option<&str>, current: &toml::Table) -> Option<bool> {
    let key = key.trim();
    let rest = key.strip_prefix(SSH_KEY)?;
    let now = ssh_of(current);
    let parsed = |v: Option<&str>| -> Option<toml::Value> {
        let text = v?;
        format!("v = {text}")
            .parse::<toml::Table>()
            .ok()?
            .remove("v")
    };
    Some(match rest {
        // A whole table: asked unless it only removes it.
        "" => value.is_some(),
        ".system" | ".terminals" => {
            let on = parsed(value).and_then(|v| v.as_bool()).unwrap_or(false);
            let was = if rest == ".system" {
                now.system
            } else {
                now.terminals
            };
            on && !was
        }
        ".sshd" => {
            let to = parsed(value)
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_else(|| aidaemon_client_gateway::SshAccessConfig::default().sshd);
            to.trim() != now.sshd.trim()
        }
        // Not a key of the table: the config's own check refuses it.
        _ => return None,
    })
}

/// Whether a change to e-ink access widens who may reach the daemon:
/// turning it on, or moving it to another bridge (asked on another
/// device); turning it off is free. `Ok(None)`: not an e-ink setting.
/// A bridge that is not `wss://` is refused.
fn eink_widens(
    key: &str,
    value: Option<&str>,
    current: &toml::Table,
) -> Result<Option<bool>, String> {
    let key = key.trim();
    if key == "client_gateway.eink" {
        // A whole table: asked unless it only removes it.
        return Ok(Some(value.is_some()));
    }
    if key != crate::startup::eink::BRIDGE_URL_KEY {
        return Ok(None);
    }
    let Some(text) = value else {
        return Ok(Some(false));
    };
    let url = toml::from_str::<toml::Table>(&format!("v = {text}"))
        .ok()
        .and_then(|t| t.get("v").and_then(|v| v.as_str().map(str::to_string)))
        .ok_or(
            "The e-ink bridge is a quoted address, like \"wss://bridge.aidaemon.ai/v1/daemon\"",
        )?;
    let url = url.trim();
    if url.is_empty() {
        return Ok(Some(false));
    }
    crate::startup::eink::check_bridge_url(url)?;
    Ok(Some(eink_bridge_of(current).as_deref() != Some(url)))
}

/// Whether a change under `[authority]` widens what the daemon may do.
/// `None`: not an authority setting.
fn widens_authority(key: &str, value: Option<&str>, current: &toml::Table) -> Option<bool> {
    if key != "authority" && !key.starts_with("authority.") && !key.starts_with("authority[") {
        return None;
    }
    let parsed = value.and_then(|text| {
        toml::from_str::<toml::Table>(&format!("v = {text}"))
            .ok()
            .and_then(|t| t.get("v").cloned())
    });
    Some(match key {
        // Wider when the new level allows more than the current one (unset
        // is Standard); a value this daemon cannot read is asked.
        "authority.owner_default" => {
            let level_of = |value: Option<&toml::Value>| -> Option<OwnerLevel> {
                match value {
                    None => Some(OwnerLevel::default()),
                    Some(value) => value.clone().try_into().ok(),
                }
            };
            let now = level_of(
                current
                    .get("authority")
                    .and_then(|authority| authority.get("owner_default")),
            )
            .unwrap_or_default();
            if value.is_some() && parsed.is_none() {
                return Some(true);
            }
            level_of(parsed.as_ref()).is_none_or(|next| next > now)
        }
        "authority.trusted_roots" => {
            let now: HashSet<String> = current
                .get("authority")
                .and_then(|a| a.get("trusted_roots"))
                .and_then(toml::Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            match parsed.as_ref().and_then(toml::Value::as_array) {
                Some(items) => items
                    .iter()
                    .any(|v| v.as_str().is_none_or(|root| !now.contains(root))),
                None => value.is_some(),
            }
        }
        // On (or unset: on by default) answers a server's confirmations
        // after the owner allows a tool for a conversation; off only asks.
        "authority.remember_server_confirmations" => {
            let on = |v: Option<&toml::Value>| v.and_then(toml::Value::as_bool).unwrap_or(true);
            let now = on(current
                .get("authority")
                .and_then(|a| a.get("remember_server_confirmations")));
            if value.is_some() && parsed.as_ref().and_then(toml::Value::as_bool).is_none() {
                return Some(true);
            }
            on(parsed.as_ref()) && !now
        }
        // Removing a setting or the table goes back to the defaults.
        _ => value.is_some(),
    })
}

fn provider_args(action: &str, provider: &ProviderChoice) -> Value {
    json!({
        "action": action,
        "provider": provider.preset,
        "base_url": provider.base_url,
        "primary_model": provider.primary_model,
        "fast_model": provider.fast_model,
        "smart_model": provider.smart_model,
    })
}

/// Read-only OAuth / remote MCP connector setup metadata derived from
/// `config.toml`, connected OAuth rows, the live OAuth gateway, and any
/// Google Workspace sign-in under way.
async fn connector_setup_info(
    current: &toml::Table,
    state: &Arc<dyn StateStore>,
    oauth: Option<&crate::oauth::OAuthGateway>,
    google_sign_in: Option<GoogleWorkspaceSignIn>,
) -> ConnectorSetupInfo {
    let health_port = current
        .get("daemon")
        .and_then(|d| d.get("health_port"))
        .and_then(toml::Value::as_integer)
        .and_then(|p| u16::try_from(p).ok())
        .unwrap_or(8080);
    let raw_callback = current
        .get("oauth")
        .and_then(|o| o.get("callback_url"))
        .and_then(toml::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("http://localhost:{health_port}"));
    let trimmed = raw_callback.trim_end_matches('/');
    let oauth_callback_url = if trimmed.ends_with("/oauth/callback") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/oauth/callback")
    };
    let oauth_callback_is_loopback = is_loopback_url(&oauth_callback_url);
    let google_personal_mode_url = if oauth_callback_is_loopback {
        GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL.to_string()
    } else {
        GOOGLE_WORKSPACE_PERSONAL_MODE_WEB_URL.to_string()
    };
    let google_scope_bundles = crate::oauth::providers::google_workspace_scope_bundles()
        .iter()
        .map(|bundle| ConnectorScopeBundle {
            name: bundle.name.to_string(),
            description: bundle.description.to_string(),
            default_selected: bundle.name == crate::oauth::providers::GOOGLE_DEFAULT_SCOPE_BUNDLE,
        })
        .collect();

    let mut profiles: Vec<String> = Vec::new();
    if let Ok(connections) = state.list_oauth_connections().await {
        for conn in connections {
            if conn.service == "google" || conn.service.starts_with("google:") {
                profiles.push(conn.service);
            }
        }
    }
    if let Some(providers) = current
        .get("oauth")
        .and_then(|o| o.get("providers"))
        .and_then(toml::Value::as_table)
    {
        for key in providers.keys() {
            if key == "google" || key.starts_with("google:") {
                profiles.push(key.clone());
            }
        }
    }
    profiles.sort();
    profiles.dedup();

    let mut google_credentials_saved: Vec<String> = Vec::new();
    if let Some(gateway) = oauth {
        let mut candidates = vec![
            "google".to_string(),
            "google:personal".to_string(),
            "google:work".to_string(),
        ];
        candidates.extend(profiles.iter().cloned());
        if let Some(sign_in) = &google_sign_in {
            candidates.push(sign_in.profile.clone());
        }
        candidates.sort();
        candidates.dedup();
        for candidate in candidates {
            if gateway.has_client_credentials(&candidate) {
                google_credentials_saved.push(candidate);
            }
        }
    }

    ConnectorSetupInfo {
        oauth_callback_url,
        oauth_callback_is_loopback,
        google_personal_mode_url,
        google_scope_bundles,
        google_profiles: profiles,
        google_credentials_saved,
        google_sign_in,
    }
}

/// Active Google Workspace OAuth sign-in tracked by [`SettingsHost`].
#[derive(Default)]
struct GoogleFlowState {
    sign_in: Option<GoogleWorkspaceSignIn>,
    pending_state: Option<String>,
    expires: Option<std::time::Instant>,
    waiting: Option<tokio::task::AbortHandle>,
    generation: u64,
}

impl GoogleFlowState {
    fn expire(&mut self) {
        if self
            .expires
            .is_some_and(|expires| std::time::Instant::now() >= expires)
        {
            let _ = self.end();
        }
    }

    fn end(&mut self) -> Option<String> {
        self.generation += 1;
        self.expires = None;
        if let Some(waiting) = self.waiting.take() {
            waiting.abort();
        }
        self.sign_in = None;
        self.pending_state.take()
    }
}

#[derive(Clone, Default)]
struct GoogleWorkspaceFlow(Arc<tokio::sync::Mutex<GoogleFlowState>>);

impl GoogleWorkspaceFlow {
    async fn shown(&self) -> Option<GoogleWorkspaceSignIn> {
        let mut state = self.0.lock().await;
        state.expire();
        state.sign_in.clone()
    }

    async fn cancel(&self, oauth: Option<&crate::oauth::OAuthGateway>) -> bool {
        let (was_active, pending_state) = {
            let mut state = self.0.lock().await;
            state.expire();
            let was_active = state.sign_in.is_some();
            let pending_state = state.end();
            (was_active, pending_state)
        };
        if let (Some(gateway), Some(pending)) = (oauth, pending_state) {
            let _ = gateway
                .expire_pending_flow(
                    &pending,
                    Some("Google Workspace sign-in was cancelled.".to_string()),
                )
                .await;
        }
        was_active
    }

    async fn cancel_if_profile(&self, profile: &str, oauth: Option<&crate::oauth::OAuthGateway>) {
        let matches = {
            let mut state = self.0.lock().await;
            state.expire();
            state
                .sign_in
                .as_ref()
                .is_some_and(|active| active.profile == profile)
        };
        if matches {
            self.cancel(oauth).await;
        }
    }
}

fn validate_google_profile(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed == "google" {
        return Ok(trimmed);
    }
    let Some(suffix) = trimmed.strip_prefix("google:") else {
        return Err(
            "Google profile must be `google` or `google:<name>` (for example `google:personal`)."
                .to_string(),
        );
    };
    if suffix.is_empty()
        || suffix.len() > 64
        || !suffix
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
    {
        return Err(
            "Google profile name after `google:` may contain only letters, digits, `-`, and `_`."
                .to_string(),
        );
    }
    Ok(trimmed)
}

fn validate_google_scopes(raw: &[String]) -> Result<Vec<String>, String> {
    let mut bundles = Vec::new();
    for item in raw {
        let name = item.trim().to_ascii_lowercase();
        if name.is_empty() {
            continue;
        }
        if crate::oauth::providers::google_scope_bundle(&name).is_none() {
            return Err(format!("Unknown Google Workspace scope bundle `{name}`."));
        }
        if !bundles.contains(&name) {
            bundles.push(name);
        }
    }
    if bundles.is_empty() {
        bundles.push(crate::oauth::providers::GOOGLE_DEFAULT_SCOPE_BUNDLE.to_string());
    }
    Ok(bundles)
}

/// The chosen scope bundles' descriptions, for the approval card ("Read
/// Gmail, Drive, …; Label, archive, draft and send Gmail messages").
fn google_access_words(bundles: &[String]) -> String {
    bundles
        .iter()
        .filter_map(|name| crate::oauth::providers::google_scope_bundle(name))
        .map(|bundle| bundle.description)
        .collect::<Vec<_>>()
        .join("; ")
}

fn extract_oauth_state(authorize_url: &str) -> Option<String> {
    reqwest::Url::parse(authorize_url)
        .ok()?
        .query_pairs()
        .find_map(|(key, value)| (key == "state").then(|| value.into_owned()))
}

async fn enable_google_workspace_preset(mcp: &crate::mcp::McpRegistry, profile: &str) -> String {
    let configs = match aidaemon_mcp::registry::manage::preset_server_configs(
        "google-workspace",
        profile,
        &[],
        true,
        None,
    ) {
        Ok(configs) => configs,
        Err(error) => {
            return format!(
                "Connected {profile}, but could not build Google Workspace MCP servers: {error}"
            );
        }
    };
    let total = configs.len();
    let results = futures::future::join_all(configs.into_iter().map(|(server_name, config)| {
        let mcp = mcp.clone();
        async move {
            let outcome = mcp
                .add_remote_server(&server_name, config.clone(), true)
                .await;
            if outcome.is_err() {
                // Kept so a daemon start connects it again: a server that
                // failed here (a protocol fix not yet deployed, an outage) was
                // otherwise forgotten until the owner signed in again.
                if let Err(error) = mcp.remember_remote_server(&server_name, &config).await {
                    tracing::warn!(
                        profile = %profile,
                        server = %server_name,
                        %error,
                        "Could not keep a Google Workspace MCP server to retry"
                    );
                }
            }
            (server_name, outcome)
        }
    }))
    .await;

    let mut enabled = 0usize;
    let mut failed_names = Vec::new();
    let mut first_error = None;
    for (name, outcome) in results {
        match outcome {
            Ok(_) => enabled += 1,
            Err(error) => {
                tracing::warn!(
                    profile = %profile,
                    server = %name,
                    %error,
                    "Google Workspace MCP server failed to connect after sign-in"
                );
                if first_error.is_none() {
                    first_error = Some(error.to_string());
                }
                failed_names.push(name);
            }
        }
    }

    if enabled == total {
        format!("Connected {profile} and enabled all {total} Google Workspace services.")
    } else if enabled > 0 {
        format!(
            "Connected {profile} and enabled {enabled} of {total} Google Workspace services \
             (unavailable: {}; they connect again when the daemon restarts).",
            failed_names.join(", ")
        )
    } else {
        let detail = first_error.unwrap_or_else(|| "unknown error".to_string());
        format!(
            "Connected {profile}, but Google Workspace MCP services could not connect yet \
             ({detail})."
        )
    }
}

async fn remove_google_workspace_preset_servers(
    mcp: &crate::mcp::McpRegistry,
    profile: &str,
) -> usize {
    let Ok(configs) = aidaemon_mcp::registry::manage::preset_server_configs(
        "google-workspace",
        profile,
        &[],
        true,
        None,
    ) else {
        return 0;
    };
    let preset_names: HashSet<String> = configs.into_iter().map(|(name, _)| name).collect();
    let existing = mcp.list_servers_with_status().await.unwrap_or_default();
    let mut removed = 0usize;
    for server in existing {
        if preset_names.contains(&server.name) {
            if let Err(error) = mcp.remove_server(&server.name).await {
                tracing::warn!(
                    profile = %profile,
                    server = %server.name,
                    %error,
                    "Failed to remove Google Workspace MCP server on disconnect"
                );
            } else {
                removed += 1;
            }
        }
    }
    removed
}

/// The settings side of the daemon's client host.
/// The refusal for a failover change made from an out-of-date page.
pub(crate) const STALE_FAILOVERS: &str =
    "The providers changed since this page was read; it shows them as they are now. Try again.";

pub(crate) struct SettingsHost {
    pub config_path: PathBuf,
    pub tool: ConfigManagerTool,
    pub state: Arc<dyn StateStore>,
    pub mcp: Option<crate::mcp::McpRegistry>,
    /// The live OAuth gateway, for in-app connector sign-in; `None` in isolated tests.
    pub oauth: Option<crate::oauth::OAuthGateway>,
    /// For `/reload`; `None` in tests.
    pub commands: Option<crate::channels::commands::CommandContext>,
    /// Saved changes waiting for a reload, and for a restart.
    pub pending: Mutex<(bool, bool)>,
    pub trial: Option<Arc<Trial>>,
    /// A ChatGPT sign-in or key check under way from the Providers tab.
    pub flow: ProviderFlow,
    /// A Google Workspace sign-in under way from the Connections tab.
    google_flow: GoogleWorkspaceFlow,
    locked_use: super::unlock::LockedUseSetup,
    /// AIDaemon's permission level and the coding agents' choices, live.
    pub permissions: Permissions,
}

impl SettingsHost {
    pub(crate) fn new(
        config_path: PathBuf,
        state: Arc<dyn StateStore>,
        mcp: Option<crate::mcp::McpRegistry>,
        commands: Option<crate::channels::commands::CommandContext>,
    ) -> Self {
        let trial = settings_upkeep::arm_trial(&config_path);
        // The daemon's live value; one of its own read from the file when
        // there is no daemon (tests).
        let permissions = match crate::startup::permissions::daemon() {
            Some((permissions, _)) => permissions.clone(),
            None => std::fs::read_to_string(&config_path)
                .ok()
                .and_then(|text| text.parse::<toml::Table>().ok())
                .map(|table| Permissions::from_config(&table))
                .unwrap_or_default(),
        };
        Self {
            tool: ConfigManagerTool::new(
                crate::config::config_file(&config_path),
                crate::config::secret_store().clone(),
            )
            .with_permissions(permissions.clone()),
            permissions,
            config_path,
            state,
            mcp,
            oauth: None,
            commands,
            pending: Mutex::new((false, false)),
            trial,
            flow: ProviderFlow::default(),
            google_flow: GoogleWorkspaceFlow::default(),
            locked_use: Default::default(),
        }
    }

    pub(crate) fn with_oauth(mut self, oauth: Option<crate::oauth::OAuthGateway>) -> Self {
        self.oauth = oauth;
        self
    }

    fn pending(&self) -> std::sync::MutexGuard<'_, (bool, bool)> {
        self.pending.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn note_saved(&self, applies: Applies) {
        let mut pending = self.pending();
        match applies {
            Applies::Reload => pending.0 = true,
            Applies::Restart => pending.1 = true,
            _ => {}
        }
    }

    fn current(&self) -> anyhow::Result<toml::Table> {
        Ok(std::fs::read_to_string(&self.config_path)?.parse()?)
    }

    pub(crate) fn client_seen(&self) {
        if let Some(trial) = &self.trial {
            trial.confirm();
        }
    }

    pub(crate) async fn settings(&self) -> anyhow::Result<Settings> {
        let current = self.current()?;
        let mut found = Vec::new();
        leaves("", &toml::Value::Table(current.clone()), &mut found);
        let catalogue = &*CATALOGUE;
        let mut groups: BTreeMap<String, Vec<Setting>> = BTreeMap::new();
        let mut present: HashSet<String> = HashSet::new();
        for (key, value) in found {
            let plain = plain_key(&key);
            let documented = catalogue.keys.get(&plain);
            let secret = ConfigManagerTool::is_secret_key(&key);
            present.insert(plain.clone());
            let setting = Setting {
                value: (!secret).then(|| value.to_string()),
                kind: if secret {
                    SettingKind::Secret
                } else {
                    kind_of(&value)
                },
                secret_set: secret && value.as_str().is_none_or(|v| !v.trim().is_empty()),
                description: documented
                    .map(|d| d.description.clone())
                    .unwrap_or_default(),
                example: documented.filter(|_| !secret).map(|d| d.example.clone()),
                applies: applies_of(&key),
                guarded: guarded(&key),
                key,
            };
            groups
                .entry(group_of(&setting.key))
                .or_default()
                .push(setting);
        }
        // What the example documents and the file leaves to its default.
        for (key, documented) in &catalogue.keys {
            if documented.in_list
                || present.contains(key)
                || NAMED_TABLES
                    .iter()
                    .any(|t| key.starts_with(&format!("{t}.")))
                || present
                    .iter()
                    .any(|have| key.starts_with(&format!("{have}.")))
            {
                continue;
            }
            let secret = ConfigManagerTool::is_secret_key(key);
            groups.entry(group_of(key)).or_default().push(Setting {
                key: key.clone(),
                value: None,
                kind: if secret {
                    SettingKind::Secret
                } else {
                    kind_of_text(&documented.example)
                },
                secret_set: false,
                description: documented.description.clone(),
                example: (!secret).then(|| documented.example.clone()),
                applies: applies_of(key),
                guarded: guarded(key),
            });
        }
        let rank = |name: &str| {
            catalogue
                .order
                .iter()
                .position(|n| n == name)
                .unwrap_or(usize::MAX)
        };
        let mut groups: Vec<SettingGroup> = groups
            .into_iter()
            .map(|(name, mut settings)| {
                settings.sort_by(|a, b| a.key.cmp(&b.key));
                SettingGroup { name, settings }
            })
            .collect();
        groups.sort_by(|a, b| rank(&a.name).cmp(&rank(&b.name)).then(a.name.cmp(&b.name)));

        let bots = self
            .state
            .get_dynamic_bots()
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|bot| BotInfo {
                id: bot.id,
                platform: bot.channel_type,
                allowed_user_ids: bot.allowed_user_ids,
                created_at: bot.created_at,
            })
            .collect();
        let in_file: HashSet<String> = current
            .get("mcp")
            .and_then(toml::Value::as_table)
            .map(|t| t.keys().cloned().collect())
            .unwrap_or_default();
        let mcp_servers = match &self.mcp {
            Some(registry) => registry
                .list_servers_with_status()
                .await
                .unwrap_or_default()
                .into_iter()
                .map(|server| McpServerInfo {
                    from_config: in_file.contains(&server.name),
                    command: std::iter::once(server.command)
                        .chain(server.args)
                        .collect::<Vec<_>>()
                        .join(" "),
                    name: server.name,
                    enabled: server.enabled,
                    tools: server.tool_names,
                    oauth_service: server.oauth_service,
                })
                .collect(),
            None => Vec::new(),
        };
        let db_path = current
            .get("state")
            .and_then(|s| s.get("db_path"))
            .and_then(toml::Value::as_str)
            .unwrap_or("aidaemon.db")
            .to_string();
        let (reload_pending, restart_pending) = *self.pending();
        let (sign_in, checked) = self.flow.shown().await;
        let google_sign_in = self.google_flow.shown().await;
        let mut connected = client_providers::connected(&current);
        super::provider_usage::fill(&current, &mut connected).await;
        let connector_setup = Some(Box::new(
            connector_setup_info(&current, &self.state, self.oauth.as_ref(), google_sign_in).await,
        ));
        Ok(Settings {
            updates: Some(crate::updater::status()),
            locked_use: self.locked_use.shown().await,
            connected,
            chatgpt_signed_in: client_providers::chatgpt_signed_in(),
            sign_in,
            checked,
            config_path: self.config_path.display().to_string(),
            groups,
            bots,
            mcp_servers,
            reload_pending,
            restart_pending,
            notices: settings_upkeep::notices(&self.config_path)
                .into_iter()
                .chain(crate::model_upgrade::notices(&self.config_path))
                .collect(),
            providers: crate::setup::model::options(),
            database_path: crate::startup::db_security::resolve_db_path(
                &self.config_path,
                &db_path,
            )
            .display()
            .to_string(),
            coding_agents: coding_agents(&self.permissions).await,
            permission_level: Some(wire_level(self.permissions.level())),
            connector_setup,
            database_encrypted: cfg!(feature = "encryption")
                && std::env::var("AIDAEMON_ALLOW_PLAINTEXT_DB").is_err(),
        })
    }

    /// The `manage_config` call a config change is.
    fn config_call(&self, change: &SettingsChange) -> Result<Option<Value>, String> {
        Ok(Some(match change {
            SettingsChange::Set { key, value } => {
                let key = key.trim();
                if key.is_empty() {
                    return Err("Name the setting to change".to_string());
                }
                match key {
                    "state.db_path" => {
                        return Err("Move the database with the Database actions, so its \
                                    data goes with it"
                            .to_string());
                    }
                    "state.encryption_key" => {
                        return Err("Rotate the database key with the Database actions; a \
                                    new key set here would lock the data out"
                            .to_string());
                    }
                    _ => {}
                }
                match value {
                    Some(value) => json!({"action": "set", "key": key, "value": value}),
                    None => json!({"action": "unset", "key": key}),
                }
            }
            SettingsChange::SwitchProvider { provider, .. } => {
                provider_args("switch_provider", provider)
            }
            SettingsChange::AddFailover { provider, .. } => {
                provider_args("add_failover_provider", provider)
            }
            SettingsChange::RemoveFailover { index, .. } => {
                json!({"action": "remove_failover_provider", "failover_index": index})
            }
            SettingsChange::MoveFailover { index, to, .. } => json!({
                "action": "move_failover_provider",
                "failover_index": index,
                "failover_to_index": to,
            }),
            SettingsChange::TurnFailover { index, on, .. } => json!({
                "action": if *on { "enable_failover_provider" } else { "disable_failover_provider" },
                "failover_index": index,
            }),
            SettingsChange::RestoreBackup => json!({"action": "restore"}),
            _ => return Ok(None),
        }))
    }

    pub(crate) async fn gate(&self, change: &SettingsChange) -> Result<SettingsGate, String> {
        // Every guarded change is confirmed on a card on the device that asked
        // (the owner's decision 2026-12-14: a second device left stale paired
        // devices as the only ones able to approve).
        let ask = |summary: String| SettingsGate::Ask {
            summary,
            warnings: Vec::new(),
            risk: Risk::High,
            other_device: false,
        };
        // A change to failover `index` made from a page that showed another
        // provider there (the order changed since it was read) is refused:
        // it would move or remove the wrong one.
        if let SettingsChange::MoveFailover { index, expect, .. }
        | SettingsChange::RemoveFailover { index, expect }
        | SettingsChange::TurnFailover { index, expect, .. } = change
            && !expect.is_empty()
        {
            let current = self.current().map_err(|e| e.to_string())?;
            let there = client_providers::connected(&current)
                .into_iter()
                .find(|p| p.failover == Some(*index))
                .map(|p| p.name);
            if there.as_deref() != Some(expect.as_str()) {
                return Err(STALE_FAILOVERS.to_string());
            }
        }
        if let SettingsChange::Set { key, value } = change {
            let current = self.current().map_err(|e| e.to_string())?;
            // Turning e-ink access off goes the usual way below (an unset
            // asks as `manage_config` says).
            if eink_widens(key, value.as_deref(), &current)? == Some(true) {
                return Ok(ask(
                    "Turn on e-ink access: an e-ink reader you pair can then reach this \
                     daemon through the bridge"
                        .to_string(),
                ));
            }
            if let Some(widens) = ssh_widens(key, value.as_deref(), &current) {
                return Ok(if widens {
                    ask(
                        "Turn on SSH over remote access: a paired device that may use a \
                         terminal can then reach this computer with ssh"
                            .to_string(),
                    )
                } else {
                    SettingsGate::Free
                });
            }
            if let Some(widens) = widens_authority(key, value.as_deref(), &current) {
                return Ok(if widens {
                    ask(format!(
                        "Widen the assistant's authority: set `{key}` to {}",
                        value.as_deref().unwrap_or("its default")
                    ))
                } else {
                    SettingsGate::Free
                });
            }
        }
        if let Some(call) = self.config_call(change)? {
            // A provider change that stores a key asks even when the
            // config tool cannot word it yet (the key is not stored).
            if let Some(key) = self.key_change(change)? {
                return Ok(ask(key.summary));
            }
            if let crate::traits::OwnerApprovalNeed::Ask(request) =
                self.tool.owner_approval(&call).await
            {
                return Ok(SettingsGate::Ask {
                    summary: request.summary,
                    warnings: request.warnings,
                    risk: risk_of(request.risk),
                    other_device: false,
                });
            }
            return Ok(match change {
                SettingsChange::Set { key, value } if host_guarded(key) || on_trial(key) => {
                    ask(format!(
                        "Change `{key}` to {}",
                        value.as_deref().unwrap_or("its default")
                    ))
                }
                SettingsChange::RestoreBackup => {
                    ask("Put config.toml back as it was before the last change".to_string())
                }
                _ => SettingsGate::Free,
            });
        }
        Ok(match change {
            SettingsChange::Secret { key, .. } => {
                if crate::config::keychain_name_for(key).is_none() {
                    return Err(format!(
                        "`{key}` is not read from the keychain, so a secret cannot be stored for it"
                    ));
                }
                ask(format!("Store a new secret for `{key}`"))
            }
            SettingsChange::Mcp { name, action } => match action {
                McpAction::Enable | McpAction::Restart => {
                    let registry = self.mcp.as_ref().ok_or("MCP servers are not running")?;
                    let verb = if *action == McpAction::Enable {
                        "enable"
                    } else {
                        "restart"
                    };
                    match registry.pending_launch(verb, name).await {
                        Some((command, args)) => ask(format!(
                            "Start MCP server `{name}`: runs `{}`",
                            std::iter::once(command)
                                .chain(args)
                                .collect::<Vec<_>>()
                                .join(" ")
                        )),
                        None => SettingsGate::Free,
                    }
                }
                McpAction::Disable | McpAction::Remove => SettingsGate::Free,
                McpAction::Unknown => return Err("Unknown MCP action".to_string()),
            },
            SettingsChange::Database { action } => match action {
                DatabaseAction::MoveTo { path } => {
                    if path.trim().is_empty() {
                        return Err("Name where the database goes".to_string());
                    }
                    ask(format!(
                        "Move the database to {} at the next restart",
                        path.trim()
                    ))
                }
                DatabaseAction::RotateKey => {
                    if !cfg!(feature = "encryption") {
                        return Err("This build has no database encryption".to_string());
                    }
                    ask("Re-encrypt the database under a new key at the next restart".to_string())
                }
                DatabaseAction::Cancel => SettingsGate::Free,
                DatabaseAction::Unknown => return Err("Unknown database action".to_string()),
            },
            SettingsChange::CheckAgents => SettingsGate::Free,
            SettingsChange::CheckForUpdate => SettingsGate::Free,
            // A new binary replaces this one: the owner's call, as the
            // updater's own card is.
            SettingsChange::InstallUpdate => {
                let status = crate::updater::status();
                let latest = status
                    .latest
                    .filter(|_| status.available)
                    .ok_or("No newer version is known: check for one first.")?;
                ask(format!(
                    "Update AIDaemon from v{} to v{latest}. It restarts, and work under way \
                         stops briefly.",
                    status.current
                ))
            }
            // Which model an agent works with widens nothing it may do.
            SettingsChange::SetAgentModel { agent, model } => {
                agent_model_choice(agent, model.as_deref())?;
                SettingsGate::Free
            }
            // Nor does how hard it thinks.
            SettingsChange::SetAgentEffort { agent, effort } => {
                agent_effort_choice(&self.permissions, agent, effort.as_deref())?;
                SettingsGate::Free
            }
            // How an agent signs in widens nothing it may do; storing a key
            // asks, as any stored secret does.
            SettingsChange::SetAgentSignIn {
                agent,
                sign_in,
                key,
            } => {
                let (coding_agent, _) = agent_sign_in_choice(agent, *sign_in)?;
                match key {
                    Some(_) => ask(format!(
                        "Store a Gemini API key for {}",
                        coding_agent.name()
                    )),
                    None => SettingsGate::Free,
                }
            }
            SettingsChange::SetAgentMode { agent, mode } => {
                let coding_agent = aidaemon_runtime::tools::agent_mode::agent_named(agent)
                    .ok_or_else(|| format!("There is no coding agent named `{agent}`"))?;
                // Never looser than AIDaemon itself.
                self.permissions
                    .may_pick(&*coding_agent, agent_mode(*mode)?)?;
                match agent_mode(*mode)? {
                    // Nothing it does is checked from then on.
                    aidaemon_runtime::tools::agent_mode::PermissionMode::FullAccess => {
                        ask(format!(
                            "Give {} full access: it runs on this machine with nothing asked, \
                             and your rules don't see what it does.",
                            coding_agent.name()
                        ))
                    }
                    _ => SettingsGate::Free,
                }
            }
            SettingsChange::SetPermissionLevel { level } => {
                let next = owner_level(*level)?;
                let now = self.permissions.level();
                if next <= now {
                    SettingsGate::Free
                } else if next >= OwnerLevel::FullAccess {
                    // As raising `[authority]` from the Advanced tab.
                    ask(
                        "Give AIDaemon full access: every terminal command, including \
                         dangerous ones (rm, sudo), runs without asking, and coding agents may \
                         be given full access too."
                            .to_string(),
                    )
                } else {
                    ask(format!(
                        "Raise AIDaemon's permission level from {} to {}",
                        now.title(),
                        next.title()
                    ))
                }
            }
            SettingsChange::AgentSameAsAidaemon { agent } => {
                let coding_agent = aidaemon_runtime::tools::agent_mode::agent_named(agent)
                    .ok_or_else(|| format!("There is no coding agent named `{agent}`"))?;
                let cap = aidaemon_runtime::permissions::agent_cap(self.permissions.level());
                let runs = aidaemon_runtime::tools::agent_mode::modes_within(&*coding_agent, cap)
                    .last()
                    .copied();
                if runs == Some(aidaemon_runtime::tools::agent_mode::PermissionMode::FullAccess) {
                    ask(format!(
                        "Give {} full access, as AIDaemon has: it runs on this machine with \
                             nothing asked, and your rules don't see what it does.",
                        coding_agent.name()
                    ))
                } else {
                    SettingsGate::Free
                }
            }
            SettingsChange::ForgetSignIns => ask(
                "Forget every sign-in the agent's browser kept. Its open tabs close, and you \
                 sign in again next time."
                    .to_string(),
            ),
            SettingsChange::ConnectGoogleWorkspace {
                profile,
                scopes,
                client_id,
                client_secret,
            } => {
                let profile = validate_google_profile(profile)?;
                let bundles = validate_google_scopes(scopes)?;
                let gateway = self
                    .oauth
                    .as_ref()
                    .ok_or("OAuth is not available on this daemon".to_string())?;
                let id_given = client_id
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|s| !s.is_empty());
                let secret_given = client_secret
                    .as_ref()
                    .map(|s| s.0.trim())
                    .is_some_and(|s| !s.is_empty());
                let has_id = id_given
                    || gateway
                        .secrets()
                        .contains(&aidaemon_secrets::names::oauth(&profile, "client_id"));
                let has_secret = secret_given
                    || gateway
                        .secrets()
                        .contains(&aidaemon_secrets::names::oauth(&profile, "client_secret"));
                if !has_id || !has_secret {
                    return Err(
                        "Paste both your Client ID and Client Secret from Google Cloud Console first."
                            .to_string(),
                    );
                }
                let keys = if id_given || secret_given {
                    "Save your Google keys and connect"
                } else {
                    "Connect"
                };
                SettingsGate::Ask {
                    summary: format!(
                        "{keys} {profile}. AIDaemon may: {}",
                        google_access_words(&bundles)
                    ),
                    warnings: vec![
                        "AIDaemon reaches your account only through Google's own servers \
                         (*.googleapis.com). What it learns is forgotten after 30 days, and at \
                         once when you disconnect."
                            .to_string(),
                    ],
                    risk: Risk::Medium,
                    other_device: false,
                }
            }
            SettingsChange::DisconnectGoogleWorkspace { profile } => {
                validate_google_profile(profile)?;
                if self.oauth.is_none() {
                    return Err("OAuth is not available on this daemon".to_string());
                }
                SettingsGate::Free
            }
            // macOS itself asks for the password, on the Mac.
            SettingsChange::TurnOnLockedUse { .. }
            | SettingsChange::UpdateLockedUse
            | SettingsChange::TurnOffLockedUse
            | SettingsChange::CancelGoogleWorkspaceSignIn
            | SettingsChange::FinishGoogleWorkspaceSignIn { .. }
            | SettingsChange::RemoveBot { .. }
            | SettingsChange::Apply { .. }
            | SettingsChange::CheckKey { .. }
            | SettingsChange::SignIn { .. }
            | SettingsChange::FinishSignIn { .. }
            | SettingsChange::CancelSignIn => SettingsGate::Free,
            // By name, so that a change without a place above does not build.
            // All but the last were gated as config changes before this.
            SettingsChange::Set { .. }
            | SettingsChange::SwitchProvider { .. }
            | SettingsChange::AddFailover { .. }
            | SettingsChange::RemoveFailover { .. }
            | SettingsChange::MoveFailover { .. }
            | SettingsChange::TurnFailover { .. }
            | SettingsChange::RestoreBackup
            | SettingsChange::Unknown => {
                return Err("This change is not known to this daemon".to_string());
            }
        })
    }

    pub(crate) async fn change(
        &self,
        change: SettingsChange,
        approved: bool,
    ) -> Result<SettingsDone, String> {
        if let Some(call) = self.config_call(&change)? {
            // Its key goes into the slot the provider reads first; the
            // earlier one comes back if the change does not go through.
            let key = self.key_change(&change)?;
            // A switch that stores a new main key keeps the one it replaces
            // where `manage_config` finds it: the old main provider becomes
            // a failover with its key.
            let outgoing = matches!(change, SettingsChange::SwitchProvider { .. }) && key.is_some();
            if outgoing {
                stash_outgoing_main_key();
            }
            let stored_key = match key {
                Some(key) => match self.store_provider_key(key).await {
                    Ok(earlier) => Some(earlier),
                    Err(reason) => {
                        drop_outgoing_main_key();
                        return Err(reason);
                    }
                },
                None => None,
            };
            let before = std::fs::read_to_string(&self.config_path).ok();
            let said = self.failover_words(&change);
            let mut done = self.config_change(&change, call, approved).await;
            // A failover change is said with the names Settings shows.
            if let (Ok(done), Some(said)) = (&mut done, said) {
                done.message = said;
            }
            // `manage_config` explains some refusals in an answer that
            // changed nothing: the key must not stay behind then either.
            if stored_key.is_some()
                && let Ok(answer) = &done
                && std::fs::read_to_string(&self.config_path).ok() == before
            {
                done = Err(answer.message.clone());
            }
            match (&done, stored_key) {
                (Err(_), Some(earlier)) => earlier.put_back(),
                (Ok(_), Some(_)) => self.flow.clear_checked().await,
                _ => {}
            }
            if outgoing {
                drop_outgoing_main_key();
            }
            return done;
        }
        self.other_change(change, approved).await
    }

    /// What a failover move or removal did, in the names Settings shows
    /// ("OpenRouter is now Failover 2 after a reload."); `None` for other changes, or
    /// when the provider is not found.
    fn failover_words(&self, change: &SettingsChange) -> Option<String> {
        enum Did {
            Move(u32),
            Remove,
            Turn(bool),
        }
        let (index, did) = match change {
            SettingsChange::MoveFailover { index, to, .. } => (*index, Did::Move(*to)),
            SettingsChange::RemoveFailover { index, .. } => (*index, Did::Remove),
            SettingsChange::TurnFailover { index, on, .. } => (*index, Did::Turn(*on)),
            _ => return None,
        };
        let current = self.current().ok()?;
        let name = client_providers::connected(&current)
            .into_iter()
            .find(|p| p.failover == Some(index))?
            .name;
        Some(match did {
            Did::Move(to) => format!("{name} is now Failover {} after a reload.", to + 1),
            Did::Remove => format!("Removed {name}; it stops being tried after a reload."),
            Did::Turn(true) => format!("{name} is tried again after a reload."),
            Did::Turn(false) => format!("{name} is off; it stops being tried after a reload."),
        })
    }

    /// The key a provider change stores: its approval card's words, the
    /// keychain name it goes under and the key. `None`: the change stores
    /// none (its provider takes no key, or the main provider keeps its own).
    /// A switch with no key borrows the one a failover of the same provider
    /// has; else the key is asked for, so the main slot's earlier key (made
    /// for another provider) is never sent to this one.
    fn key_change(&self, change: &SettingsChange) -> Result<Option<ProviderKey>, String> {
        let (provider, key, failover) = match change {
            SettingsChange::SwitchProvider { provider, key } => (provider, key, false),
            SettingsChange::AddFailover { provider, key } => (provider, key, true),
            _ => return Ok(None),
        };
        let entry = crate::setup::model::preset(&provider.preset).ok_or("Unknown provider")?;
        let key = key
            .as_ref()
            .map(|k| k.0.trim().to_string())
            .filter(|k| !k.is_empty());
        if !entry.needs_api_key() {
            if key.is_some() {
                return Err(format!("{} takes no API key", entry.display_name));
            }
            if provider.preset == "openai_chatgpt" && !client_providers::chatgpt_signed_in() {
                return Err("Sign in to ChatGPT first".to_string());
            }
            return Ok(None);
        }
        let current = self.current().map_err(|e| e.to_string())?;
        let model = if provider.primary_model.trim().is_empty() {
            entry.models.primary
        } else {
            provider.primary_model.trim()
        };
        let (value, words) = match key {
            Some(key) => (key, "with a new API key".to_string()),
            None if failover => {
                return Err(format!("{} needs its API key", entry.display_name));
            }
            None => {
                let connected = client_providers::connected(&current);
                let keeps_own = connected.first().is_some_and(|main| {
                    main.preset == provider.preset
                        && matches!(
                            main.credential,
                            CredentialState::KeyStored | CredentialState::KeyInFile
                        )
                });
                if keeps_own {
                    return Ok(None);
                }
                let borrowed = connected.iter().skip(1).find_map(|p| {
                    (p.preset == provider.preset && p.credential == CredentialState::KeyStored)
                        .then(|| {
                            let name = crate::config::keychain_name_for(&p.key_setting)?;
                            let key = crate::config::resolve_from_keychain(&name).ok()?;
                            Some((key, p.failover.unwrap_or_default()))
                        })
                        .flatten()
                });
                match borrowed {
                    Some((key, index)) => {
                        (key, format!("with the API key failover {} uses", index + 1))
                    }
                    None => {
                        return Err(format!(
                            "{} needs its API key: paste it to make it the main provider",
                            entry.display_name
                        ));
                    }
                }
            }
        };
        let setting = if failover {
            format!(
                "provider.fallbacks[{}].api_key",
                client_providers::failover_count(&current)
            )
        } else {
            "provider.api_key".to_string()
        };
        let slot = crate::config::keychain_name_for(&setting)
            .ok_or_else(|| format!("`{setting}` is not read from the keychain"))?;
        let summary = if failover {
            format!(
                "Add {} ({model}) as a failover provider, {words}",
                entry.display_name
            )
        } else {
            format!(
                "Make {} ({model}) the main provider, {words}",
                entry.display_name
            )
        };
        Ok(Some(ProviderKey {
            summary,
            slot,
            value,
            entry,
            base_url: provider.base_url.trim().to_string(),
        }))
    }

    /// Check `key` with its provider, then store it in its slot, keeping
    /// what was there to put back.
    async fn store_provider_key(&self, key: ProviderKey) -> Result<EarlierSecret, String> {
        let entry = key.entry;
        let base = if key.base_url.is_empty() {
            entry.base_url
        } else {
            key.base_url.as_str()
        };
        if let Some(endpoint) = aidaemon_providers::key_check::KeyEndpoint::new(entry.kind, base) {
            use aidaemon_providers::key_check::KeyCheck;
            if let KeyCheck::Rejected(detail) =
                aidaemon_providers::key_check::check_key(&endpoint, &key.value).await
            {
                return Err(format!(
                    "{} did not accept that key ({detail}); nothing was changed",
                    entry.display_name
                ));
            }
        }
        use aidaemon_secrets::SecretStore as _;
        let store = crate::config::secret_store();
        let earlier = store.get(&key.slot).ok().map(|s| s.into_exposed());
        crate::config::store_in_keychain(&key.slot, &key.value)
            .map_err(|e| format!("Could not store the key: {e}"))?;
        Ok(EarlierSecret {
            slot: key.slot,
            earlier,
        })
    }

    /// A change `manage_config` makes.
    async fn config_change(
        &self,
        change: &SettingsChange,
        call: Value,
        approved: bool,
    ) -> Result<SettingsDone, String> {
        let key = match change {
            SettingsChange::Set { key, .. } => key.trim().to_string(),
            _ => "provider".to_string(),
        };
        let trial = on_trial(&key);
        let trial_before = settings_upkeep::trial_active(&self.config_path);
        if trial {
            settings_upkeep::begin_trial(&self.config_path)
                .map_err(|e| format!("Could not keep the current config to roll back to: {e}"))?;
        }
        let applies = applies_of(&key);
        let result = self.tool.run_owner_call(&call, approved).await;
        let text = match result {
            Ok(text) => text,
            Err(reason) => {
                if trial && !trial_before {
                    // Nothing changed: there is nothing to roll back.
                    settings_upkeep::cancel_trial(&self.config_path);
                }
                return Err(first_paragraph(&reason));
            }
        };
        self.note_saved(applies);
        if matches!(change, SettingsChange::RestoreBackup) {
            self.note_saved(Applies::Restart);
        }
        // Watching and control switch at once: turning control off gives
        // every screen back to the agent now.
        if key.starts_with("surfaces")
            && let Some(registry) = crate::startup::surfaces::running()
            && let Ok(text) = std::fs::read_to_string(&self.config_path)
            && let Ok(config) = toml::from_str::<SurfacesOnly>(&text)
        {
            registry.set_config(config.surfaces.registry_config());
        }
        // Update checks follow the saved file at once: mode, counting and
        // when to check.
        if updates_key(&key)
            && let Ok(text) = std::fs::read_to_string(&self.config_path)
            && let Ok(config) = toml::from_str::<UpdatesOnly>(&text)
        {
            crate::updater::apply(config.updates);
        }
        // E-ink access follows the saved file at once: on dials the bridge,
        // off closes it.
        if key.starts_with("client_gateway.eink") {
            let bridge = self.current().ok().and_then(|table| eink_bridge_of(&table));
            if let Err(why) = crate::startup::eink::apply(bridge.as_deref()) {
                return Ok(SettingsDone {
                    message: format!(
                        "{} E-ink access did not start: {why}",
                        first_paragraph(&text)
                    ),
                    applies: Some(Applies::Restart),
                });
            }
        }
        // SSH over remote access follows the saved file at once: on lets
        // new connections in, off ends the sessions open on it.
        #[cfg(feature = "remote")]
        if key.starts_with(SSH_KEY) {
            let ssh = self
                .current()
                .map(|table| ssh_of(&table))
                .unwrap_or_default();
            if let Err(why) = crate::startup::client_gateway::apply_ssh(ssh) {
                return Ok(SettingsDone {
                    message: format!("{} SSH did not change: {why}", first_paragraph(&text)),
                    applies: Some(Applies::Restart),
                });
            }
        }
        Ok(SettingsDone {
            message: first_paragraph(&text),
            applies: Some(applies),
        })
    }

    /// A change that is not a config file edit.
    async fn other_change(
        &self,
        change: SettingsChange,
        approved: bool,
    ) -> Result<SettingsDone, String> {
        let now = |message: String| {
            Ok(SettingsDone {
                message,
                applies: Some(Applies::Now),
            })
        };
        match change {
            SettingsChange::CheckKey { provider, key } => {
                now(self.flow.check_key(&provider, &key.0).await?)
            }
            SettingsChange::SignIn { paste } => {
                let message = self
                    .flow
                    .sign_in(paste, |ok, message| {
                        if let Some(gateway) = crate::startup::client_gateway::running() {
                            gateway.settings_updated(ok, message);
                        }
                    })
                    .await?;
                now(message)
            }
            SettingsChange::FinishSignIn { redirect } => {
                now(self.flow.finish_sign_in(&redirect).await?)
            }
            SettingsChange::CancelSignIn => now(self.flow.cancel_sign_in().await),
            SettingsChange::Secret { key, value } => {
                let name = crate::config::keychain_name_for(&key)
                    .ok_or_else(|| format!("`{key}` is not read from the keychain"))?;
                if value.0.trim().is_empty() {
                    return Err("The secret is empty".to_string());
                }
                crate::config::store_in_keychain(&name, value.0.trim())
                    .map_err(|e| format!("Could not store the secret: {e}"))?;
                let call = json!({"action": "set", "key": key, "value": "keychain"});
                self.tool
                    .run_owner_call(&call, approved)
                    .await
                    .map_err(|reason| first_paragraph(&reason))?;
                let applies = applies_of(&key);
                self.note_saved(applies);
                Ok(SettingsDone {
                    message: format!("Stored the secret for `{key}`."),
                    applies: Some(applies),
                })
            }
            SettingsChange::RemoveBot { bot_id } => {
                let known = self
                    .state
                    .get_dynamic_bots()
                    .await
                    .map_err(|e| e.to_string())?
                    .iter()
                    .any(|bot| bot.id == bot_id);
                if !known {
                    return Err(format!("There is no bot {bot_id}"));
                }
                self.state
                    .delete_dynamic_bot(bot_id)
                    .await
                    .map_err(|e| format!("Could not remove the bot: {e}"))?;
                self.note_saved(Applies::Restart);
                Ok(SettingsDone {
                    message: format!("Removed bot {bot_id}. It stops at the next restart."),
                    applies: Some(Applies::Restart),
                })
            }
            SettingsChange::Mcp { name, action } => {
                let registry = self.mcp.as_ref().ok_or("MCP servers are not running")?;
                let done = match action {
                    McpAction::Enable => registry
                        .enable_server(&name)
                        .await
                        .map(|tools| format!("Enabled `{name}` ({} tools).", tools.len())),
                    McpAction::Disable => registry
                        .disable_server(&name)
                        .await
                        .map(|_| format!("Disabled `{name}`.")),
                    McpAction::Restart => registry
                        .restart_server(&name)
                        .await
                        .map(|tools| format!("Restarted `{name}` ({} tools).", tools.len())),
                    McpAction::Remove => registry
                        .remove_server(&name)
                        .await
                        .map(|_| format!("Removed `{name}`.")),
                    McpAction::Unknown => return Err("Unknown MCP action".to_string()),
                };
                done.map(|message| SettingsDone {
                    message,
                    applies: Some(Applies::Now),
                })
                .map_err(|e| e.to_string())
            }
            SettingsChange::Apply { how } => match how {
                ApplyHow::Reload => {
                    let commands = self
                        .commands
                        .as_ref()
                        .ok_or("This daemon cannot reload its config in place")?;
                    let report = commands.reload_config().await?;
                    self.pending().0 = false;
                    Ok(SettingsDone {
                        message: first_paragraph(&report),
                        applies: Some(Applies::Now),
                    })
                }
                ApplyHow::Restart => {
                    tokio::spawn(async {
                        // Let the reply reach the app first.
                        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                        settings_upkeep::restart_in_place();
                    });
                    Ok(SettingsDone {
                        message: "Restarting. The app reconnects on its own.".to_string(),
                        applies: Some(Applies::Now),
                    })
                }
                ApplyHow::Unknown => Err("Unknown way to apply".to_string()),
            },
            SettingsChange::Database { action } => {
                let cancel = matches!(action, DatabaseAction::Cancel);
                let message = match action {
                    DatabaseAction::MoveTo { path } => {
                        let path = path.trim().to_string();
                        settings_upkeep::schedule(
                            &self.config_path,
                            &DbUpkeep::MoveTo { path: path.clone() },
                        )
                        .map_err(|e| e.to_string())?;
                        format!("The database moves to {path} at the next restart.")
                    }
                    DatabaseAction::RotateKey => {
                        settings_upkeep::schedule(&self.config_path, &DbUpkeep::RotateKey)
                            .map_err(|e| e.to_string())?;
                        "The database key is rotated at the next restart.".to_string()
                    }
                    DatabaseAction::Cancel => {
                        if settings_upkeep::cancel(&self.config_path) {
                            "Cancelled the scheduled database upkeep.".to_string()
                        } else {
                            "Nothing was scheduled.".to_string()
                        }
                    }
                    DatabaseAction::Unknown => return Err("Unknown database action".to_string()),
                };
                if !cancel {
                    self.note_saved(Applies::Restart);
                }
                Ok(SettingsDone {
                    message,
                    applies: Some(Applies::Restart),
                })
            }
            SettingsChange::SetPermissionLevel { level } => {
                let level = owner_level(level)?;
                aidaemon_runtime::permissions::save_level(
                    &crate::config::config_file(&self.config_path),
                    &self.permissions,
                    level,
                )
                .await
                .map_err(|error| format!("The level could not be saved: {error}"))?;
                Ok(SettingsDone {
                    message: format!("AIDaemon's permission level is now {}.", level.title()),
                    applies: Some(Applies::Now),
                })
            }
            SettingsChange::AgentSameAsAidaemon { agent } => {
                let coding_agent = aidaemon_runtime::tools::agent_mode::agent_named(&agent)
                    .ok_or_else(|| format!("There is no coding agent named `{agent}`"))?;
                aidaemon_runtime::permissions::save_agent(
                    &crate::config::config_file(&self.config_path),
                    &self.permissions,
                    &agent,
                    Some(AgentChoice::Same),
                )
                .await
                .map_err(|error| format!("The mode could not be saved: {error}"))?;
                Ok(SettingsDone {
                    message: format!("{} now follows AIDaemon's level.", coding_agent.name()),
                    applies: Some(Applies::Now),
                })
            }
            SettingsChange::SetAgentModel { agent, model } => {
                let (coding_agent, model) = agent_model_choice(&agent, model.as_deref())?;
                aidaemon_runtime::permissions::save_agent_model(
                    &crate::config::config_file(&self.config_path),
                    &self.permissions,
                    &agent,
                    model.as_deref(),
                )
                .await
                .map_err(|error| format!("The model could not be saved: {error}"))?;
                // A thinking level the new model does not take is dropped:
                // the agent thinks at that model's default.
                if let Some(effort) = self.permissions.effort_of(&agent)
                    && let Some(listed) = aidaemon_runtime::tools::agent_mode::models_of(&agent)
                    && !aidaemon_runtime::tools::agent_mode::effort_listed(
                        &listed,
                        model.as_deref(),
                        &effort,
                    )
                {
                    aidaemon_runtime::permissions::save_agent_effort(
                        &crate::config::config_file(&self.config_path),
                        &self.permissions,
                        &agent,
                        None,
                    )
                    .await
                    .map_err(|error| format!("The thinking level could not be reset: {error}"))?;
                }
                Ok(SettingsDone {
                    message: match model {
                        Some(model) => format!("{} now works with {model}.", coding_agent.name()),
                        None => format!(
                            "{} now works with its own default model.",
                            coding_agent.name()
                        ),
                    },
                    applies: Some(Applies::Now),
                })
            }
            SettingsChange::SetAgentEffort { agent, effort } => {
                let (coding_agent, effort) =
                    agent_effort_choice(&self.permissions, &agent, effort.as_deref())?;
                aidaemon_runtime::permissions::save_agent_effort(
                    &crate::config::config_file(&self.config_path),
                    &self.permissions,
                    &agent,
                    effort.as_deref(),
                )
                .await
                .map_err(|error| format!("The thinking level could not be saved: {error}"))?;
                Ok(SettingsDone {
                    message: match effort {
                        Some(effort) => {
                            format!("{} now thinks at {effort}.", coding_agent.name())
                        }
                        None => format!(
                            "{} now thinks at its model's own default.",
                            coding_agent.name()
                        ),
                    },
                    applies: Some(Applies::Now),
                })
            }
            SettingsChange::SetAgentSignIn {
                agent,
                sign_in,
                key,
            } => {
                use aidaemon_secrets::SecretStore as _;
                let (coding_agent, method) = agent_sign_in_choice(&agent, sign_in)?;
                if let Some(key) = key {
                    let key = key.0.trim();
                    if key.is_empty() {
                        return Err("Paste the key first".to_string());
                    }
                    crate::config::secret_store()
                        .set(&aidaemon_secrets::names::cli_agent_sign_in_key(&agent), key)
                        .map_err(|error| format!("The key could not be stored: {error}"))?;
                } else if method != aidaemon_runtime::tools::agent_mode::SignInMethod::Own
                    && !self.permissions.has_sign_in_key(&agent)
                {
                    return Err(format!(
                        "Paste a Gemini API key for {} first",
                        coding_agent.name()
                    ));
                }
                aidaemon_runtime::permissions::save_agent_sign_in(
                    &crate::config::config_file(&self.config_path),
                    &self.permissions,
                    &agent,
                    &*coding_agent,
                    method,
                )
                .await
                .map_err(|error| format!("The sign-in could not be saved: {error}"))?;
                // Asked again, as it now signs in.
                aidaemon_runtime::tools::agent_mode::recheck(&agent).await;
                Ok(SettingsDone {
                    message: match method {
                        aidaemon_runtime::tools::agent_mode::SignInMethod::Own => {
                            format!("{} now uses its own sign-in.", coding_agent.name())
                        }
                        aidaemon_runtime::tools::agent_mode::SignInMethod::GeminiApiKey => format!(
                            "{} now signs in with your Gemini API key.",
                            coding_agent.name()
                        ),
                    },
                    applies: Some(Applies::Now),
                })
            }
            SettingsChange::CheckAgents => {
                aidaemon_runtime::tools::agent_mode::check_all().await;
                Ok(SettingsDone {
                    message: "Checked whether each coding agent is available.".to_string(),
                    applies: Some(Applies::Now),
                })
            }
            SettingsChange::SetAgentMode { agent, mode } => {
                use aidaemon_runtime::tools::agent_mode;
                let coding_agent = agent_mode::agent_named(&agent)
                    .ok_or_else(|| format!("There is no coding agent named `{agent}`"))?;
                let mode = agent_mode(mode)?;
                self.permissions.may_pick(&*coding_agent, mode)?;
                aidaemon_runtime::permissions::save_agent(
                    &crate::config::config_file(&self.config_path),
                    &self.permissions,
                    &agent,
                    Some(AgentChoice::Mode(mode)),
                )
                .await
                .map_err(|error| format!("The mode could not be saved: {error}"))?;
                Ok(SettingsDone {
                    message: format!("{} now runs as you chose.", coding_agent.name()),
                    applies: Some(Applies::Now),
                })
            }
            SettingsChange::CheckForUpdate => {
                let config = std::fs::read_to_string(&self.config_path)
                    .ok()
                    .and_then(|text| toml::from_str::<UpdatesOnly>(&text).ok())
                    .map(|only| only.updates)
                    .unwrap_or_default();
                let home = self
                    .config_path
                    .parent()
                    .unwrap_or(std::path::Path::new("."));
                let message = crate::updater::check_now(&config, home).await?;
                Ok(SettingsDone {
                    message,
                    applies: Some(Applies::Now),
                })
            }
            SettingsChange::InstallUpdate => {
                let message = crate::updater::install_now().await?;
                Ok(SettingsDone {
                    message,
                    applies: Some(Applies::Now),
                })
            }
            SettingsChange::ForgetSignIns => {
                let message = crate::startup::surfaces::forget_sign_ins().await?;
                Ok(SettingsDone {
                    message,
                    applies: Some(Applies::Now),
                })
            }
            SettingsChange::ConnectGoogleWorkspace {
                profile,
                scopes,
                client_id,
                client_secret,
            } => {
                let profile = validate_google_profile(&profile)?;
                let bundles = validate_google_scopes(&scopes)?;
                let gateway = self
                    .oauth
                    .as_ref()
                    .ok_or("OAuth is not available on this daemon".to_string())?
                    .clone();

                let id_key = aidaemon_secrets::names::oauth(&profile, "client_id");
                let secret_key = aidaemon_secrets::names::oauth(&profile, "client_secret");
                let new_id = client_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let new_secret = client_secret
                    .as_ref()
                    .map(|s| s.0.trim())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);

                let prev_id = new_id.as_ref().map(|_| {
                    gateway
                        .secrets()
                        .get(&id_key)
                        .ok()
                        .map(|s| s.into_exposed())
                });
                let prev_secret = new_secret.as_ref().map(|_| {
                    gateway
                        .secrets()
                        .get(&secret_key)
                        .ok()
                        .map(|s| s.into_exposed())
                });

                let restore = |gateway: &crate::oauth::OAuthGateway,
                               prev_id: &Option<Option<String>>,
                               prev_secret: &Option<Option<String>>| {
                    if let Some(prev) = prev_id {
                        match prev {
                            Some(old) => {
                                let _ = gateway.secrets().set(&id_key, old);
                            }
                            None => {
                                let _ = gateway.secrets().delete(&id_key);
                            }
                        }
                    }
                    if let Some(prev) = prev_secret {
                        match prev {
                            Some(old) => {
                                let _ = gateway.secrets().set(&secret_key, old);
                            }
                            None => {
                                let _ = gateway.secrets().delete(&secret_key);
                            }
                        }
                    }
                };

                if let Some(ref id) = new_id
                    && let Err(error) = gateway.secrets().set(&id_key, id)
                {
                    return Err(format!("Could not store Client ID in keychain: {error}"));
                }
                if let Some(ref secret) = new_secret
                    && let Err(error) = gateway.secrets().set(&secret_key, secret)
                {
                    restore(&gateway, &prev_id, &None);
                    return Err(format!(
                        "Could not store Client Secret in keychain: {error}"
                    ));
                }

                let expanded = crate::oauth::providers::expand_google_scopes(&bundles);
                gateway.set_profile_scopes(&profile, expanded);

                // Replace any earlier pending Google Workspace sign-in cleanly.
                self.google_flow.cancel(Some(&gateway)).await;

                let (authorize_url, result_rx) = match gateway
                    .start_oauth2_flow(&profile, "settings:google_workspace")
                    .await
                {
                    Ok(started) => started,
                    Err(error) => {
                        restore(&gateway, &prev_id, &prev_secret);
                        return Err(format!("Could not start Google sign-in: {error}"));
                    }
                };
                let pending_state = extract_oauth_state(&authorize_url);
                let generation = {
                    let mut state = self.google_flow.0.lock().await;
                    let _ = state.end();
                    state.sign_in = Some(GoogleWorkspaceSignIn {
                        profile: profile.clone(),
                        url: authorize_url,
                        scopes: bundles,
                    });
                    state.pending_state = pending_state.clone();
                    state.expires = Some(
                        std::time::Instant::now() + crate::oauth::OAuthGateway::flow_timeout(),
                    );
                    state.generation
                };

                let flow = self.google_flow.clone();
                let mcp = self.mcp.clone();
                let profile_for_task = profile.clone();
                let gateway_for_task = gateway.clone();
                let task = tokio::spawn(async move {
                    let outcome =
                        tokio::time::timeout(crate::oauth::OAuthGateway::flow_timeout(), result_rx)
                            .await;
                    let still_current = {
                        let mut state = flow.0.lock().await;
                        if state.generation != generation {
                            false
                        } else {
                            state.waiting = None;
                            let _ = state.end();
                            true
                        }
                    };
                    if !still_current {
                        return;
                    }
                    let (ok, message) = match outcome {
                        Ok(Ok(result)) if result.connected => {
                            let message = match mcp.as_ref() {
                                Some(registry) => {
                                    enable_google_workspace_preset(registry, &profile_for_task)
                                        .await
                                }
                                None => format!("Connected {profile_for_task}."),
                            };
                            (true, message)
                        }
                        Ok(Ok(result)) => (
                            false,
                            format!("Google sign-in did not finish: {}", result.message),
                        ),
                        Ok(Err(_)) => (false, "Google sign-in was cancelled.".to_string()),
                        Err(_) => {
                            if let Some(pending) = pending_state {
                                let _ = gateway_for_task.expire_pending_flow(&pending, None).await;
                            }
                            (
                                false,
                                "Google sign-in timed out. Press Sign in with Google to try again."
                                    .to_string(),
                            )
                        }
                    };
                    if let Some(client_gw) = crate::startup::client_gateway::running() {
                        client_gw.settings_updated(ok, message);
                    }
                });
                {
                    let mut state = self.google_flow.0.lock().await;
                    if state.generation == generation {
                        state.waiting = Some(task.abort_handle());
                    }
                }
                now(format!("Finish signing in to {profile} in your browser."))
            }
            SettingsChange::TurnOnLockedUse { public_key } => {
                now(self.locked_use.turn_on(&public_key)?)
            }
            SettingsChange::UpdateLockedUse => now(self.locked_use.update()?),
            SettingsChange::TurnOffLockedUse => now(self.locked_use.turn_off()?),
            SettingsChange::CancelGoogleWorkspaceSignIn => {
                let cancelled = self.google_flow.cancel(self.oauth.as_ref()).await;
                now(if cancelled {
                    "Cancelled Google Workspace sign-in.".to_string()
                } else {
                    "No Google Workspace sign-in was under way.".to_string()
                })
            }
            SettingsChange::FinishGoogleWorkspaceSignIn { address } => {
                let gateway = self
                    .oauth
                    .as_ref()
                    .ok_or("OAuth is not available on this daemon".to_string())?;
                // The same finish as the address sent in a chat: the waiting
                // sign-in above then turns the Workspace services on.
                match gateway.complete_pasted_callback(&address.0).await {
                    None => Err(format!(
                        "That is not this sign-in's address. Copy the whole address of the page \
                         Google opened after you allowed access; it starts with {}",
                        gateway.callback_url()
                    )),
                    Some(outcome) if outcome.is_connected() => now(format!(
                        "{} Turning on your Google services.",
                        outcome.message()
                    )),
                    Some(outcome) => Err(format!("Sign-in not finished: {}", outcome.message())),
                }
            }
            SettingsChange::DisconnectGoogleWorkspace { profile } => {
                let profile = validate_google_profile(&profile)?;
                let gateway = self
                    .oauth
                    .as_ref()
                    .ok_or("OAuth is not available on this daemon".to_string())?;
                self.google_flow
                    .cancel_if_profile(&profile, Some(gateway))
                    .await;
                gateway
                    .remove_connection(&profile)
                    .await
                    .map_err(|error| format!("Could not disconnect {profile}: {error}"))?;
                let removed = match self.mcp.as_ref() {
                    Some(registry) => {
                        remove_google_workspace_preset_servers(registry, &profile).await
                    }
                    None => 0,
                };
                let message = if removed > 0 {
                    format!(
                        "Disconnected {profile}, purged its derived memory, and removed \
                         {removed} Workspace MCP server{}.",
                        if removed == 1 { "" } else { "s" }
                    )
                } else {
                    format!("Disconnected {profile} and purged its derived memory.")
                };
                now(message)
            }
            _ => Err("This change is not known to this daemon".to_string()),
        }
    }
}

/// The `[surfaces]` table of a config file, alone.
#[derive(serde::Deserialize)]
struct UpdatesOnly {
    #[serde(default)]
    updates: crate::config::UpdateConfig,
}

#[derive(serde::Deserialize)]
struct SurfacesOnly {
    #[serde(default)]
    surfaces: crate::config::SurfacesSettings,
}

/// A key a provider change stores.
struct ProviderKey {
    /// The approval card's words.
    summary: String,
    /// The keychain name it goes under.
    slot: String,
    value: String,
    entry: &'static aidaemon_providers::catalog::CatalogEntry,
    base_url: String,
}

/// Copy the main provider's stored API key to where a switch reads the
/// key of the provider it demotes to a failover.
fn stash_outgoing_main_key() {
    use aidaemon_secrets::SecretStore as _;
    use aidaemon_secrets::names::PROVIDER_OUTGOING_API_KEY;
    let store = crate::config::secret_store();
    if let Ok(key) = store.get("api_key")
        && let Err(error) = store.set(PROVIDER_OUTGOING_API_KEY, key.expose())
    {
        tracing::warn!(%error, "Could not keep the outgoing main provider's key");
    }
}

/// Forget the copy [`stash_outgoing_main_key`] made (the switch moved it,
/// or did not go through).
fn drop_outgoing_main_key() {
    use aidaemon_secrets::SecretStore as _;
    let store = crate::config::secret_store();
    if store.contains(aidaemon_secrets::names::PROVIDER_OUTGOING_API_KEY) {
        let _ = store.delete(aidaemon_secrets::names::PROVIDER_OUTGOING_API_KEY);
    }
}

/// What a keychain slot held before a provider key replaced it.
struct EarlierSecret {
    slot: String,
    earlier: Option<String>,
}

impl EarlierSecret {
    /// Put it back: the change it was made for did not go through.
    fn put_back(self) {
        use aidaemon_secrets::SecretStore as _;
        let store = crate::config::secret_store();
        let restored = match &self.earlier {
            Some(value) => store.set(&self.slot, value),
            None => store.delete(&self.slot),
        };
        if let Err(error) = restored {
            tracing::warn!(slot = %self.slot, %error, "Could not put back a provider key");
        }
    }
}

/// The group a setting is shown in: its config table.
fn group_of(key: &str) -> String {
    key.split(['.', '[']).next().unwrap_or_default().to_string()
}

/// The protocol's level as the runtime's; `Err` for one this daemon does
/// not know.
fn owner_level(level: aidaemon_client_protocol::PermissionLevel) -> Result<OwnerLevel, String> {
    use aidaemon_client_protocol::PermissionLevel as Wire;
    match level {
        Wire::ReadOnly => Ok(OwnerLevel::ReadOnly),
        Wire::Standard => Ok(OwnerLevel::Full),
        Wire::FullAccess => Ok(OwnerLevel::FullAccess),
        _ => Err("This permission level is not known to this daemon".to_string()),
    }
}

/// The runtime's level as the protocol's. `unrestricted` (written by hand)
/// runs every command unasked, so it shows as Full access.
fn wire_level(level: OwnerLevel) -> aidaemon_client_protocol::PermissionLevel {
    use aidaemon_client_protocol::PermissionLevel as Wire;
    match level {
        OwnerLevel::ReadOnly => Wire::ReadOnly,
        OwnerLevel::Full => Wire::Standard,
        OwnerLevel::FullAccess | OwnerLevel::Unrestricted => Wire::FullAccess,
    }
}

/// The protocol's mode as the runtime's; `Err` for one this daemon does
/// not know.
fn agent_mode(
    mode: aidaemon_client_protocol::AgentMode,
) -> Result<aidaemon_runtime::tools::agent_mode::PermissionMode, String> {
    use aidaemon_client_protocol::AgentMode as Wire;
    use aidaemon_runtime::tools::agent_mode::PermissionMode;
    match mode {
        Wire::Checked => Ok(PermissionMode::Checked),
        Wire::EveryCommand => Ok(PermissionMode::EveryCommand),
        Wire::FullAccess => Ok(PermissionMode::FullAccess),
        _ => Err("This mode is not known to this daemon".to_string()),
    }
}

/// The coding agents a code conversation can be set to: ready now, with a
/// mode the owner allows. Preferred first, as delegation prefers them.
pub(crate) async fn direct_agents(
    permissions: &Permissions,
) -> Vec<aidaemon_client_protocol::AgentOption> {
    use aidaemon_runtime::tools::agent_mode::{self, Readiness};
    agent_mode::ensure_checked().await;
    agent_mode::agents()
        .into_iter()
        .filter(|info| {
            let readiness = agent_mode::readiness_of(&info.name);
            if info.local && info.agent.readiness_probe().is_some() {
                matches!(readiness, Readiness::Ready)
            } else {
                readiness.is_usable()
            }
        })
        .filter(|info| permissions.agent_mode(&info.name, &*info.agent).is_some())
        .map(|info| aidaemon_client_protocol::AgentOption {
            name: info.agent.name().to_string(),
            mark: info.agent.mark().map(str::to_string),
            // Typed: the agent's own answer that its plan ran out, kept
            // until it resets.
            out_of_usage: agent_mode::out_of_usage(&info.name).map(|until| {
                aidaemon_client_protocol::RunOutOfUsage {
                    resets_at_ms: u64::try_from(until.timestamp_millis()).ok(),
                }
            }),
            id: info.name,
        })
        .collect()
}

/// Why a conversation set to `current` (`None`: to no coding agent) cannot
/// be switched to the agent `option` now: its plan is out of usage (typed:
/// [`aidaemon_client_protocol::AgentOption::out_of_usage`], the agent's own
/// answer). `None`: it can, or the conversation is already that agent's.
pub(crate) fn switch_refusal(
    option: &aidaemon_client_protocol::AgentOption,
    current: Option<&str>,
) -> Option<String> {
    let out = option.out_of_usage?;
    if current == Some(option.id.as_str()) {
        return None;
    }
    let until = out
        .resets_at_ms
        .and_then(|ms| chrono::DateTime::from_timestamp_millis(i64::try_from(ms).ok()?));
    Some(match until {
        Some(until) => format!(
            "{} is out of usage on its plan until {}; pick another agent, or wait until then",
            option.name,
            aidaemon_work::schedule::owner_time(&until)
        ),
        None => format!(
            "{} is out of usage on its plan; pick another agent",
            option.name
        ),
    })
}

/// The coding agents the daemon can hand work to, each with its mode.
/// The agent named `agent` and the model chosen for it (trimmed; `None`:
/// its own default), when it can take one and, if it listed its models
/// when asked, the model is one of them. `Err`: why not, in plain words.
fn agent_model_choice(
    agent: &str,
    model: Option<&str>,
) -> Result<
    (
        std::sync::Arc<dyn aidaemon_runtime::tools::agent_mode::CodingAgent>,
        Option<String>,
    ),
    String,
> {
    use aidaemon_runtime::tools::agent_mode;
    let coding_agent = agent_mode::agent_named(agent)
        .ok_or_else(|| format!("There is no coding agent named `{agent}`"))?;
    if !coding_agent.takes_model() {
        return Err(format!(
            "{} can't be given a model: it works with its own.",
            coding_agent.name()
        ));
    }
    let model = model
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .map(str::to_string);
    if let Some(model) = model.as_deref()
        && let Some(listed) = agent_mode::models_of(agent)
        && !listed.available.is_empty()
        && !listed.available.iter().any(|offered| offered.id == model)
    {
        return Err(format!(
            "{} doesn't list a model `{model}`. Pick one of the models it offers.",
            coding_agent.name()
        ));
    }
    Ok((coding_agent, model))
}

/// The agent named `agent` and the thinking level chosen for it (trimmed;
/// `None`: its model's own default), when the model it runs (the owner's
/// choice, else its own default) listed that level when the agent was last
/// asked. `Err`: why not, in plain words.
fn agent_effort_choice(
    permissions: &aidaemon_runtime::permissions::Permissions,
    agent: &str,
    effort: Option<&str>,
) -> Result<
    (
        std::sync::Arc<dyn aidaemon_runtime::tools::agent_mode::CodingAgent>,
        Option<String>,
    ),
    String,
> {
    use aidaemon_runtime::tools::agent_mode;
    let coding_agent = agent_mode::agent_named(agent)
        .ok_or_else(|| format!("There is no coding agent named `{agent}`"))?;
    let effort = effort
        .map(str::trim)
        .filter(|effort| !effort.is_empty())
        .map(str::to_string);
    let Some(level) = effort.as_deref() else {
        return Ok((coding_agent, None));
    };
    let model = permissions.model_of(agent);
    let listed = agent_mode::models_of(agent);
    let entry = listed
        .as_ref()
        .and_then(|listed| agent_mode::model_entry(listed, model.as_deref()));
    match entry {
        Some(entry) if entry.efforts.iter().any(|offered| offered.id == level) => {
            Ok((coding_agent, effort))
        }
        Some(entry) if !entry.efforts.is_empty() => Err(format!(
            "{} doesn't take thinking level `{level}`. Pick one of the levels it offers.",
            entry.name
        )),
        _ => Err(format!(
            "{}'s model doesn't list thinking levels to choose from: it thinks at its own default.",
            coding_agent.name()
        )),
    }
}

/// The agent named `agent` and the sign-in method `sign_in` names, when
/// it offers that method (its own sign-in it always does).
fn agent_sign_in_choice(
    agent: &str,
    sign_in: aidaemon_client_protocol::AgentSignIn,
) -> Result<
    (
        std::sync::Arc<dyn aidaemon_runtime::tools::agent_mode::CodingAgent>,
        aidaemon_runtime::tools::agent_mode::SignInMethod,
    ),
    String,
> {
    use aidaemon_client_protocol::AgentSignIn as Wire;
    use aidaemon_runtime::tools::agent_mode::SignInMethod;
    let coding_agent = aidaemon_runtime::tools::agent_mode::agent_named(agent)
        .ok_or_else(|| format!("There is no coding agent named `{agent}`"))?;
    let method = match sign_in {
        Wire::Own => SignInMethod::Own,
        Wire::GeminiApiKey => SignInMethod::GeminiApiKey,
        Wire::Unknown => return Err("Unknown way to sign in".to_string()),
    };
    if method != SignInMethod::Own && !coding_agent.sign_ins().contains(&method) {
        return Err(format!("{} can't sign in that way", coding_agent.name()));
    }
    Ok((coding_agent, method))
}

fn wire_sign_in(
    method: aidaemon_runtime::tools::agent_mode::SignInMethod,
) -> aidaemon_client_protocol::AgentSignIn {
    use aidaemon_client_protocol::AgentSignIn as Wire;
    use aidaemon_runtime::tools::agent_mode::SignInMethod;
    match method {
        SignInMethod::Own => Wire::Own,
        SignInMethod::GeminiApiKey => Wire::GeminiApiKey,
    }
}

async fn coding_agents(permissions: &Permissions) -> Vec<aidaemon_client_protocol::CodingAgent> {
    use aidaemon_client_protocol::AgentMode as Wire;
    use aidaemon_runtime::tools::agent_mode::{self, PermissionMode};
    let wire = |mode: PermissionMode| match mode {
        PermissionMode::Checked => Wire::Checked,
        PermissionMode::EveryCommand => Wire::EveryCommand,
        PermissionMode::FullAccess => Wire::FullAccess,
    };
    use aidaemon_client_protocol::AgentReadiness;
    // An agent not asked yet is asked now (the page shows its answer).
    agent_mode::ensure_checked().await;
    let cap = aidaemon_runtime::permissions::agent_cap(permissions.level());
    let infos = agent_mode::agents();
    // Each agent's usage, read side by side (cached for a minute).
    let mut usages =
        futures::future::join_all(infos.iter().map(|info| agent_mode::usage_of(&info.name)))
            .await
            .into_iter();
    let mut out = Vec::new();
    for info in infos {
        let usage = usages.next().unwrap_or_default();
        let agent = &info.agent;
        // The models it listed when asked (only one that takes a model).
        let listed = agent
            .takes_model()
            .then(|| agent_mode::models_of(&info.name))
            .flatten();
        let (readiness, readiness_reason, readiness_fix) =
            match agent_mode::readiness_of(&info.name) {
                agent_mode::Readiness::Ready => {
                    (AgentReadiness::Ready, String::new(), String::new())
                }
                agent_mode::Readiness::NotUsable { reason, fix } => {
                    (AgentReadiness::NotUsable, reason, fix.unwrap_or_default())
                }
                agent_mode::Readiness::Unchecked => {
                    (AgentReadiness::Unchecked, String::new(), String::new())
                }
            };
        out.push(aidaemon_client_protocol::CodingAgent {
            readiness,
            readiness_reason,
            readiness_fix,
            program: agent.name().to_string(),
            // What it runs at now: the owner's choice under AIDaemon's level.
            mode: permissions.agent_mode(&info.name, &**agent).map(wire),
            same_as_aidaemon: permissions.choice(&info.name) == Some(AgentChoice::Same),
            within_level: agent_mode::modes_within(&**agent, cap)
                .into_iter()
                .map(wire)
                .collect(),
            capped: matches!(
                permissions.choice(&info.name),
                Some(AgentChoice::Mode(mode)) if mode > cap
            ),
            modes: agent.modes().iter().copied().map(wire).collect(),
            note: agent.note().to_string(),
            account: agent.account().to_string(),
            takes_model: agent.takes_model(),
            model: agent
                .takes_model()
                .then(|| permissions.model_of(&info.name))
                .flatten(),
            default_model: listed.as_ref().and_then(|models| models.current.clone()),
            models: listed
                .map(|models| {
                    models
                        .available
                        .into_iter()
                        .map(|model| aidaemon_client_protocol::AgentModelOption {
                            id: model.id,
                            name: model.name,
                            efforts: model
                                .efforts
                                .into_iter()
                                .map(|effort| aidaemon_client_protocol::AgentEffortOption {
                                    id: effort.id,
                                    name: effort.name,
                                })
                                .collect(),
                            default_effort: model.default_effort,
                        })
                        .collect()
                })
                .unwrap_or_default(),
            effort: permissions.effort_of(&info.name),
            sign_ins: agent.sign_ins().iter().copied().map(wire_sign_in).collect(),
            sign_in: wire_sign_in(permissions.sign_in_method_for(&info.name, &**agent)),
            sign_in_key_saved: !agent.sign_ins().is_empty()
                && permissions.has_sign_in_key(&info.name),
            sign_in_note: agent.sign_in_note().map(|note| {
                aidaemon_client_protocol::AgentSignInNote {
                    text: note.text.to_string(),
                    link: note.link.to_string(),
                }
            }),
            usage: usage
                .into_iter()
                .map(|window| aidaemon_client_protocol::AgentUsageWindow {
                    group: window.group,
                    window: window.window,
                    remaining_percent: window.remaining_percent,
                    resets_at_ms: window.resets_at_ms,
                })
                .collect(),
            name: info.name,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A conversation is not switched to a coding agent whose plan is out
    /// of usage; one already set to it, or an agent with usage left, is
    /// not refused.
    #[test]
    fn a_conversation_is_not_switched_to_an_agent_out_of_usage() {
        let agent = |out_of_usage| aidaemon_client_protocol::AgentOption {
            id: "synthetic".into(),
            name: "Synthetic Agent".into(),
            mark: None,
            out_of_usage,
        };
        let out = Some(aidaemon_client_protocol::RunOutOfUsage { resets_at_ms: None });
        assert_eq!(switch_refusal(&agent(None), Some("other")), None);
        assert_eq!(switch_refusal(&agent(out), Some("synthetic")), None);
        assert_eq!(
            switch_refusal(&agent(out), Some("other")).as_deref(),
            Some("Synthetic Agent is out of usage on its plan; pick another agent")
        );
        let timed = Some(aidaemon_client_protocol::RunOutOfUsage {
            resets_at_ms: Some(4_102_444_800_000),
        });
        let refusal = switch_refusal(&agent(timed), None).unwrap();
        assert!(
            refusal.starts_with("Synthetic Agent is out of usage on its plan until "),
            "{refusal}"
        );
    }

    #[test]
    fn the_example_config_documents_settings_with_their_notes() {
        let catalogue = &*CATALOGUE;
        let backend = catalogue.keys.get("execution.backend").expect("documented");
        assert_eq!(backend.example, "\"local\"");
        assert!(backend.description.contains("docker"), "{backend:?}");
        // A commented-out table's settings count too.
        assert!(catalogue.keys.contains_key("execution.docker.image"));
        assert!(
            catalogue
                .keys
                .get("provider.fallbacks.kind")
                .is_none_or(|d| d.in_list)
        );
        assert_eq!(catalogue.order.first().map(String::as_str), Some("agent"));
    }

    #[test]
    fn notes_end_at_a_hash_outside_strings() {
        assert_eq!(
            entry_of(r##"# color = "#fff" # a colour"##),
            Some(("color".into(), "\"#fff\"".into(), "a colour".into()))
        );
        assert_eq!(
            entry_of("# Set allow_outside_workspace = false to scope"),
            None
        );
    }

    #[test]
    fn list_entries_flatten_by_index_and_read_as_their_documented_key() {
        let table: toml::Table = r#"
[[telegram_bots]]
name = "synthetic"
allowed_user_ids = [1]
"#
        .parse()
        .unwrap();
        let mut out = Vec::new();
        leaves("", &toml::Value::Table(table), &mut out);
        let keys: Vec<&str> = out.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(
            keys,
            ["telegram_bots[0].allowed_user_ids", "telegram_bots[0].name"]
        );
        assert_eq!(plain_key("telegram_bots[0].name"), "telegram_bots.name");
    }

    #[test]
    fn only_turning_ssh_on_or_moving_sshd_asks() {
        let off = toml::Table::new();
        let on: toml::Table = "[client_gateway.remote.ssh]\nsystem = true\nterminals = true\n"
            .parse()
            .unwrap();
        let system = "client_gateway.remote.ssh.system";
        let terminals = "client_gateway.remote.ssh.terminals";
        assert_eq!(ssh_widens(system, Some("true"), &off), Some(true));
        assert_eq!(ssh_widens(terminals, Some("true"), &off), Some(true));
        assert_eq!(ssh_widens(system, Some("true"), &on), Some(false));
        assert_eq!(ssh_widens(system, Some("false"), &on), Some(false));
        assert_eq!(ssh_widens(terminals, None, &on), Some(false));
        let sshd = "client_gateway.remote.ssh.sshd";
        assert_eq!(ssh_widens(sshd, Some("\"127.0.0.1:22\""), &on), Some(false));
        assert_eq!(
            ssh_widens(sshd, Some("\"127.0.0.1:2222\""), &on),
            Some(true)
        );
        assert_eq!(
            ssh_widens("client_gateway.remote.ssh", Some("{}"), &off),
            Some(true)
        );
        assert_eq!(
            ssh_widens("client_gateway.remote.ssh", None, &on),
            Some(false)
        );
        assert_eq!(
            ssh_widens("client_gateway.remote.enabled", Some("true"), &off),
            None
        );
        assert_eq!(applies_of(system), Applies::Now);
        assert!(ssh_of(&on).system && ssh_of(&on).terminals);
        // The Settings page offers them: the example config documents them.
        for key in [system, terminals, sshd] {
            assert!(CATALOGUE.keys.contains_key(key), "{key} is not offered");
        }
    }

    #[test]
    fn only_turning_eink_access_on_asks() {
        let off = toml::Table::new();
        let on: toml::Table =
            "[client_gateway.eink]\nbridge_url = \"wss://bridge.aidaemon.ai/v1/daemon\"\n"
                .parse()
                .unwrap();
        let key = crate::startup::eink::BRIDGE_URL_KEY;
        let project = Some("\"wss://bridge.aidaemon.ai/v1/daemon\"");
        assert_eq!(eink_widens(key, project, &off), Ok(Some(true)));
        assert_eq!(eink_widens(key, project, &on), Ok(Some(false)));
        assert_eq!(
            eink_widens(key, Some("\"wss://bridge.example.test/v1/daemon\""), &on),
            Ok(Some(true)),
            "another bridge"
        );
        assert_eq!(eink_widens(key, None, &on), Ok(Some(false)));
        assert_eq!(eink_widens(key, Some("\"\""), &on), Ok(Some(false)));
        assert!(eink_widens(key, Some("\"ws://bridge.example.test\""), &off).is_err());
        assert!(eink_widens(key, Some("3"), &off).is_err());
        assert_eq!(
            eink_widens("client_gateway.eink", Some("{}"), &off),
            Ok(Some(true))
        );
        assert_eq!(
            eink_widens("client_gateway.port", Some("1"), &off),
            Ok(None)
        );
        assert_eq!(applies_of(key), Applies::Now);
    }

    /// Turning e-ink access on asks and saves the bridge;
    /// turning it off is free and takes it out of the file.
    #[tokio::test]
    async fn eink_access_round_trips_through_settings() {
        let (_dir, host) = host(CONFIG).await;
        let key = crate::startup::eink::BRIDGE_URL_KEY.to_string();
        let on = SettingsChange::Set {
            key: key.clone(),
            value: Some(format!("\"{}\"", crate::startup::eink::PROJECT_BRIDGE)),
        };
        assert!(matches!(
            host.gate(&on).await.unwrap(),
            SettingsGate::Ask {
                other_device: false,
                ..
            }
        ));
        host.change(on, true).await.unwrap();
        let saved = host.current().unwrap();
        assert_eq!(
            eink_bridge_of(&saved).as_deref(),
            Some(crate::startup::eink::PROJECT_BRIDGE)
        );
        let shown = host.settings().await.unwrap();
        assert!(
            shown
                .groups
                .iter()
                .flat_map(|g| &g.settings)
                .any(|s| s.key == key),
            "Settings lists it"
        );
        let off = SettingsChange::Set {
            key: key.clone(),
            value: None,
        };
        // Off is asked as any unset is.
        let approved = match host.gate(&off).await.unwrap() {
            SettingsGate::Free => false,
            SettingsGate::Ask { other_device, .. } => {
                assert!(!other_device);
                true
            }
        };
        host.change(off, approved).await.unwrap();
        assert_eq!(eink_bridge_of(&host.current().unwrap()), None);
        let bad = SettingsChange::Set {
            key,
            value: Some("\"ws://bridge.example.test/v1/daemon\"".into()),
        };
        assert!(host.gate(&bad).await.is_err());
    }

    #[test]
    fn only_widening_authority_needs_another_device() {
        let current: toml::Table = "[authority]\ntrusted_roots = [\"/a\"]\n".parse().unwrap();
        let widens = |key, value: Option<&str>| widens_authority(key, value, &current);
        assert_eq!(
            widens("authority.owner_default", Some("\"unrestricted\"")),
            Some(true)
        );
        assert_eq!(
            widens("authority.owner_default", Some("\"full\"")),
            Some(false)
        );
        assert_eq!(widens("authority.owner_default", None), Some(false));
        assert_eq!(
            widens("authority.trusted_roots", Some("[\"/a\", \"/b\"]")),
            Some(true)
        );
        assert_eq!(widens("authority.trusted_roots", Some("[]")), Some(false));
        assert_eq!(widens("authority", None), Some(false));
        assert_eq!(widens("memory.retention_days", Some("3")), None);

        // Answering a server's confirmations is on by default: turning it
        // off narrows, and only turning it back on widens.
        let key = "authority.remember_server_confirmations";
        assert_eq!(widens(key, Some("false")), Some(false));
        assert_eq!(widens(key, Some("true")), Some(false));
        let off: toml::Table = "[authority]\nremember_server_confirmations = false\n"
            .parse()
            .unwrap();
        assert_eq!(widens_authority(key, Some("true"), &off), Some(true));
        assert_eq!(widens_authority(key, None, &off), Some(true));
        assert_eq!(widens_authority(key, Some("false"), &off), Some(false));
    }

    #[test]
    fn the_gateways_address_is_tried_and_providers_reload() {
        assert!(on_trial("client_gateway.port"));
        assert!(on_trial("exposure.cloudflare.hostname"));
        assert!(!on_trial("client_gateway.retention_days"));
        assert_eq!(applies_of("provider.models.default"), Applies::Reload);
        assert_eq!(applies_of("memory.retention_days"), Applies::Restart);
        assert!(guarded("provider.base_url"));
        assert!(guarded("mcp.files.command"));
        assert!(!guarded("memory.retention_days"));
    }

    /// A host's folder, and secrets kept away from the real keychain while
    /// the test runs (reading it can ask for the computer's password).
    struct Home {
        dir: tempfile::TempDir,
        _secrets: crate::testing::KeychainIsolation,
    }

    impl std::ops::Deref for Home {
        type Target = tempfile::TempDir;
        fn deref(&self) -> &Self::Target {
            &self.dir
        }
    }

    async fn host(config: &str) -> (Home, SettingsHost) {
        let secrets = crate::testing::KeychainIsolation::acquire();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, config).unwrap();
        let db = dir.path().join("state.db");
        let state = Arc::new(
            crate::state::SqliteStateStore::for_tests(
                db.to_str().unwrap(),
                100,
                None,
                Arc::new(crate::memory::embeddings::EmbeddingService::deterministic()),
            )
            .await
            .unwrap(),
        );
        let host = SettingsHost::new(path, state, None, None);
        let home = Home {
            dir,
            _secrets: secrets,
        };
        (home, host)
    }

    /// An agent that can sign in with a key offers it, with its note, and
    /// runs on its own sign-in until the owner picks a key; a key sign-in
    /// needs a key, storing one asks, and an agent that offers none
    /// refuses it.
    #[tokio::test]
    async fn a_coding_agents_sign_in_is_listed_and_a_key_is_needed() {
        use aidaemon_client_protocol::AgentSignIn;
        use aidaemon_runtime::tools::agent_mode::{self, AgentInfo};
        let registry = agent_mode::CodingAgents::builtin();
        agent_mode::publish(Arc::new(move || {
            ["agy", "gemini", "codex"]
                .into_iter()
                .map(|program| AgentInfo {
                    name: format!("synthetic-sign-in-{program}"),
                    agent: registry.for_program(program),
                    command: format!("/synthetic/bin/{program}"),
                    prefix: Vec::new(),
                    local: false,
                    sign_in: Ok(Default::default()),
                })
                .collect()
        }));
        let (_dir, host) = host(CONFIG).await;
        let agents = coding_agents(&host.permissions).await;
        let agy = agents
            .iter()
            .find(|a| a.name == "synthetic-sign-in-agy")
            .unwrap();
        assert_eq!(agy.sign_ins, vec![AgentSignIn::GeminiApiKey]);
        assert_eq!(agy.sign_in, AgentSignIn::Own);
        assert!(!agy.sign_in_key_saved);
        assert!(agy.sign_in_note.is_none());
        let gemini = agents
            .iter()
            .find(|a| a.name == "synthetic-sign-in-gemini")
            .unwrap();
        assert_eq!(gemini.sign_ins, vec![AgentSignIn::GeminiApiKey]);
        assert_eq!(gemini.sign_in, AgentSignIn::Own);
        assert!(gemini.sign_in_note.is_none());
        let codex = agents
            .iter()
            .find(|a| a.name == "synthetic-sign-in-codex")
            .unwrap();
        // Only its own sign-in, with a word on its maker's terms there.
        assert!(codex.sign_ins.is_empty() && codex.sign_in_note.is_some());

        let key_sign_in = |agent: &str, key: Option<&str>| SettingsChange::SetAgentSignIn {
            agent: agent.into(),
            sign_in: AgentSignIn::GeminiApiKey,
            key: key.map(|key| aidaemon_client_protocol::SecretText(key.into())),
        };
        // No key saved and none given: refused, with what to do.
        let bare = key_sign_in("synthetic-sign-in-agy", None);
        assert!(matches!(
            host.gate(&bare).await.unwrap(),
            SettingsGate::Free
        ));
        assert!(
            host.change(bare, false)
                .await
                .unwrap_err()
                .contains("Paste")
        );
        // Storing a key asks.
        assert!(matches!(
            host.gate(&key_sign_in("synthetic-sign-in-agy", Some("synthetic-key")))
                .await
                .unwrap(),
            SettingsGate::Ask { .. }
        ));
        // One that offers no key sign-in refuses it.
        assert!(
            host.gate(&key_sign_in("synthetic-sign-in-codex", None))
                .await
                .unwrap_err()
                .contains("can't sign in")
        );
        // Explicitly opting into its own sign-in needs nothing and persists.
        host.change(
            SettingsChange::SetAgentSignIn {
                agent: "synthetic-sign-in-agy".into(),
                sign_in: AgentSignIn::Own,
                key: None,
            },
            false,
        )
        .await
        .unwrap();
        let agy_agent = agent_mode::CodingAgents::builtin().for_program("agy");
        assert_eq!(
            host.permissions
                .sign_in_method_for("synthetic-sign-in-agy", &*agy_agent),
            aidaemon_runtime::tools::agent_mode::SignInMethod::Own
        );
    }

    /// Each coding agent is listed with its mode; checked is the default
    /// for one the daemon can host, full access asks first, and the choice
    /// is kept per agent.
    #[tokio::test]
    async fn a_coding_agents_mode_is_listed_set_and_full_access_asks() {
        use aidaemon_client_protocol::{AgentMode, CodingAgent};
        use aidaemon_runtime::tools::agent_mode::{self, AgentInfo};
        let registry = agent_mode::CodingAgents::builtin();
        agent_mode::publish(Arc::new(move || {
            vec![
                AgentInfo {
                    name: "synthetic-codex".into(),
                    agent: registry.for_program("codex"),
                    command: "/synthetic/bin/codex".into(),
                    prefix: Vec::new(),
                    // Not asked: it does not run here.
                    local: false,
                    sign_in: Ok(Default::default()),
                },
                AgentInfo {
                    name: "synthetic-coder".into(),
                    agent: registry.for_program("synthetic-coder"),
                    command: "/synthetic/bin/synthetic-coder".into(),
                    prefix: Vec::new(),
                    local: false,
                    sign_in: Ok(Default::default()),
                },
            ]
        }));
        let (_dir, host) = host(CONFIG).await;
        let agents = coding_agents(&host.permissions).await;
        let codex: &CodingAgent = agents.iter().find(|a| a.name == "synthetic-codex").unwrap();
        assert_eq!(codex.program, "Codex");
        assert_eq!(codex.mode, Some(AgentMode::Checked));
        assert_eq!(
            codex.readiness,
            aidaemon_client_protocol::AgentReadiness::Unchecked
        );
        assert_eq!(codex.modes.len(), 3);
        let other = agents.iter().find(|a| a.name == "synthetic-coder").unwrap();
        assert_eq!(other.mode, None);
        assert_eq!(other.modes, vec![AgentMode::FullAccess]);
        assert!(!other.note.is_empty());

        // Standard: full access is above AIDaemon's own level, refused with
        // why, and not offered.
        assert_eq!(
            codex.within_level,
            vec![AgentMode::EveryCommand, AgentMode::Checked]
        );
        assert!(other.within_level.is_empty());
        let full = SettingsChange::SetAgentMode {
            agent: "synthetic-codex".into(),
            mode: AgentMode::FullAccess,
        };
        assert!(host.gate(&full).await.unwrap_err().contains("Standard"));
        // Raising AIDaemon to full access asks (on the device that asked), then
        // offers it, and full access for the agent asks too.
        let raise = SettingsChange::SetPermissionLevel {
            level: aidaemon_client_protocol::PermissionLevel::FullAccess,
        };
        assert!(matches!(
            host.gate(&raise).await.unwrap(),
            SettingsGate::Ask {
                other_device: false,
                ..
            }
        ));
        host.change(raise, true).await.unwrap();
        assert_eq!(
            host.settings().await.unwrap().permission_level,
            Some(aidaemon_client_protocol::PermissionLevel::FullAccess)
        );
        assert!(matches!(
            host.gate(&full).await.unwrap(),
            SettingsGate::Ask { .. }
        ));
        host.change(full, true).await.unwrap();
        let same = SettingsChange::AgentSameAsAidaemon {
            agent: "synthetic-coder".into(),
        };
        assert!(matches!(
            host.gate(&same).await.unwrap(),
            SettingsGate::Ask { .. }
        ));
        host.change(same, true).await.unwrap();
        let agents = coding_agents(&host.permissions).await;
        let other = agents.iter().find(|a| a.name == "synthetic-coder").unwrap();
        assert!(other.same_as_aidaemon);
        assert_eq!(other.mode, Some(AgentMode::FullAccess));
        // Back to Standard: free; the agent picked above it is capped and
        // says so, the one following the level runs nothing.
        let lower = SettingsChange::SetPermissionLevel {
            level: aidaemon_client_protocol::PermissionLevel::Standard,
        };
        assert_eq!(host.gate(&lower).await.unwrap(), SettingsGate::Free);
        host.change(lower, false).await.unwrap();
        let agents = coding_agents(&host.permissions).await;
        let codex = agents.iter().find(|a| a.name == "synthetic-codex").unwrap();
        assert_eq!(codex.mode, Some(AgentMode::Checked));
        assert!(codex.capped);
        let other = agents.iter().find(|a| a.name == "synthetic-coder").unwrap();
        assert_eq!(other.mode, None);
        // All of it is in the file.
        let text = std::fs::read_to_string(&host.config_path).unwrap();
        assert!(text.contains("owner_default = \"full\""), "{text}");
        assert!(text.contains("synthetic-codex = \"full_access\""), "{text}");
        assert!(text.contains("synthetic-coder = \"same\""), "{text}");
        let every = SettingsChange::SetAgentMode {
            agent: "synthetic-codex".into(),
            mode: AgentMode::EveryCommand,
        };
        assert_eq!(host.gate(&every).await.unwrap(), SettingsGate::Free);
        host.change(every, false).await.unwrap();
        let agents = coding_agents(&host.permissions).await;
        let codex = agents.iter().find(|a| a.name == "synthetic-codex").unwrap();
        assert_eq!(codex.mode, Some(AgentMode::EveryCommand));
        // One whose run could not sign in shows why, until asked again.
        agent_mode::mark_not_usable(
            "synthetic-codex",
            "It couldn't sign in on its last run.",
            Some("Sign in again."),
        );
        let agents = coding_agents(&host.permissions).await;
        let codex = agents.iter().find(|a| a.name == "synthetic-codex").unwrap();
        assert_eq!(
            codex.readiness,
            aidaemon_client_protocol::AgentReadiness::NotUsable
        );
        assert_eq!(codex.readiness_fix, "Sign in again.");
        assert_eq!(
            host.gate(&SettingsChange::CheckAgents).await.unwrap(),
            SettingsGate::Free
        );
        // A mode its kind does not offer is refused.
        let refused = SettingsChange::SetAgentMode {
            agent: "synthetic-coder".into(),
            mode: AgentMode::Checked,
        };
        assert!(host.change(refused, false).await.is_err());
    }

    const CONFIG: &str = r#"
[provider]
kind = "openai_compatible"
api_key = "keychain"
base_url = "https://h.example.invalid/v1"

[provider.models]
default = "synthetic-model-1"
"#;

    fn set(key: &str, value: Option<&str>) -> SettingsChange {
        SettingsChange::Set {
            key: key.into(),
            value: value.map(str::to_string),
        }
    }

    #[tokio::test]
    async fn settings_show_the_file_and_the_documented_defaults_with_secrets_hidden() {
        let (_dir, host) = host(CONFIG).await;
        let settings = host.settings().await.unwrap();
        let all: Vec<&Setting> = settings.groups.iter().flat_map(|g| &g.settings).collect();
        let key = all.iter().find(|s| s.key == "provider.api_key").unwrap();
        assert_eq!(key.kind, SettingKind::Secret);
        assert_eq!(key.value, None);
        assert!(key.secret_set && key.guarded);
        let model = all
            .iter()
            .find(|s| s.key == "provider.models.default")
            .unwrap();
        assert_eq!(model.value.as_deref(), Some("\"synthetic-model-1\""));
        assert_eq!(model.applies, Applies::Reload);
        // Documented in the example, left to its default here.
        let backend = all.iter().find(|s| s.key == "execution.backend").unwrap();
        assert_eq!(backend.value, None);
        assert_eq!(backend.example.as_deref(), Some("\"local\""));
        assert_eq!(settings.groups[0].name, "agent");
        assert!(!settings.restart_pending);
    }

    #[tokio::test]
    async fn a_plain_change_is_saved_through_manage_config_and_waits_for_a_restart() {
        let (_dir, host) = host(CONFIG).await;
        let change = set("checkpoints.enabled", Some("true"));
        assert_eq!(host.gate(&change).await.unwrap(), SettingsGate::Free);
        let done = host.change(change, false).await.unwrap();
        assert_eq!(done.applies, Some(Applies::Restart));
        let text = std::fs::read_to_string(&host.config_path).unwrap();
        assert!(text.contains("enabled = true"), "{text}");
        assert!(host.settings().await.unwrap().restart_pending);
        // A key the daemon does not read is refused, as in chat.
        let refused = host
            .change(set("checkpoints.no_such_setting", Some("1")), false)
            .await
            .unwrap_err();
        assert!(refused.contains("does not read"), "{refused}");
    }

    #[tokio::test]
    async fn settings_carry_the_update_status_and_installing_asks() {
        let (_dir, host) = host(CONFIG).await;
        let updates = host.settings().await.unwrap().updates.unwrap();
        assert_eq!(updates.current, env!("CARGO_PKG_VERSION"));
        assert_eq!(
            host.gate(&SettingsChange::CheckForUpdate).await.unwrap(),
            SettingsGate::Free
        );
        // Installing names the version it installs: with none known it is
        // refused; with a newer one it asks.
        match host.gate(&SettingsChange::InstallUpdate).await {
            Err(refused) => assert!(refused.contains("check for one first"), "{refused}"),
            Ok(gate) => assert!(matches!(gate, SettingsGate::Ask { .. }), "{gate:?}"),
        }
    }

    #[tokio::test]
    async fn update_settings_ask_and_apply_at_once() {
        let (_dir, host) = host(CONFIG).await;
        for (key, value) in [
            ("updates.count_install", "false"),
            ("updates.mode", "\"disable\""),
        ] {
            let change = set(key, Some(value));
            // Updates replace the daemon's binary: the owner's call.
            assert!(
                matches!(host.gate(&change).await.unwrap(), SettingsGate::Ask { .. }),
                "{key}"
            );
            let done = host.change(change, true).await.unwrap();
            assert_eq!(done.applies, Some(Applies::Now), "{key}");
        }
        let text = std::fs::read_to_string(&host.config_path).unwrap();
        let saved: UpdatesOnly = toml::from_str(&text).unwrap();
        assert!(!saved.updates.count_install);
        assert_eq!(saved.updates.mode, crate::config::UpdateMode::Disable);
        assert!(!host.settings().await.unwrap().restart_pending);
    }

    #[tokio::test]
    async fn guarded_changes_and_widening_authority_ask_on_the_same_device() {
        let (_dir, host) = host(CONFIG).await;
        let gate = host
            .gate(&set(
                "provider.base_url",
                Some("\"https://other.example.invalid\""),
            ))
            .await
            .unwrap();
        assert!(matches!(
            gate,
            SettingsGate::Ask {
                other_device: false,
                ..
            }
        ));
        // Unapproved, the tool itself refuses it.
        assert!(
            host.change(
                set(
                    "provider.base_url",
                    Some("\"https://other.example.invalid\"")
                ),
                false
            )
            .await
            .is_err()
        );
        let raise = host
            .gate(&set("authority.owner_default", Some("\"unrestricted\"")))
            .await
            .unwrap();
        assert!(matches!(
            raise,
            SettingsGate::Ask {
                other_device: false,
                ..
            }
        ));
        let lower = host
            .gate(&set("authority.owner_default", Some("\"full\"")))
            .await
            .unwrap();
        assert_eq!(lower, SettingsGate::Free);
        let mcp = host
            .gate(&set("mcp.files.command", Some("\"x\"")))
            .await
            .unwrap();
        assert!(matches!(mcp, SettingsGate::Ask { .. }));
    }

    #[tokio::test]
    async fn the_database_moves_only_by_its_own_action() {
        let (_dir, host) = host(CONFIG).await;
        assert!(
            host.gate(&set("state.db_path", Some("\"/x.db\"")))
                .await
                .is_err()
        );
        assert!(host.gate(&set("state.encryption_key", None)).await.is_err());
        let change = SettingsChange::Database {
            action: DatabaseAction::MoveTo {
                path: "/data/synthetic.db".into(),
            },
        };
        assert!(matches!(
            host.gate(&change).await.unwrap(),
            SettingsGate::Ask { .. }
        ));
        host.change(change, true).await.unwrap();
        let settings = host.settings().await.unwrap();
        assert!(settings.notices[0].contains("/data/synthetic.db"));
        let cancel = SettingsChange::Database {
            action: DatabaseAction::Cancel,
        };
        assert_eq!(host.gate(&cancel).await.unwrap(), SettingsGate::Free);
        host.change(cancel, false).await.unwrap();
        assert!(host.settings().await.unwrap().notices.is_empty());
    }

    #[tokio::test]
    async fn an_address_change_goes_on_trial_and_a_refused_one_does_not() {
        let (_dir, host) = host(CONFIG).await;
        // Refused by the config check (not a port): no trial is left behind.
        assert!(
            host.change(set("client_gateway.port", Some("\"high\"")), true)
                .await
                .is_err()
        );
        assert!(!settings_upkeep::trial_active(&host.config_path));
        host.change(set("client_gateway.port", Some("8799")), true)
            .await
            .unwrap();
        assert!(settings_upkeep::trial_active(&host.config_path));
    }

    #[tokio::test]
    async fn a_failover_change_from_an_out_of_date_page_is_refused() {
        let (_dir, host) = host(
            r#"
[provider]
kind = "anthropic"
api_key = "keychain"

[[provider.fallbacks]]
kind = "openai_compatible"
base_url = "https://openrouter.ai/api/v1"
api_key = "keychain"

[[provider.fallbacks]]
kind = "anthropic"
api_key = "keychain"
"#,
        )
        .await;
        let shown = host.settings().await.unwrap().connected;
        let (first, second) = (shown[1].name.clone(), shown[2].name.clone());
        assert_ne!(first, second);
        // What the page shows at failover 1 is there: the move goes ahead.
        let up = SettingsChange::MoveFailover {
            index: 1,
            to: 0,
            expect: second.clone(),
        };
        assert_eq!(host.gate(&up).await.unwrap(), SettingsGate::Free);
        // The page shows another provider there: refused, for either change.
        let stale = SettingsChange::MoveFailover {
            index: 1,
            to: 0,
            expect: first.clone(),
        };
        assert_eq!(host.gate(&stale).await.unwrap_err(), STALE_FAILOVERS);
        let remove = SettingsChange::RemoveFailover {
            index: 0,
            expect: second.clone(),
        };
        assert_eq!(host.gate(&remove).await.unwrap_err(), STALE_FAILOVERS);
        // Said with the names the page shows.
        assert_eq!(
            host.failover_words(&up).unwrap(),
            format!("{second} is now Failover 1 after a reload.")
        );
        assert_eq!(
            host.failover_words(&SettingsChange::RemoveFailover {
                index: 0,
                expect: String::new(),
            })
            .unwrap(),
            format!("Removed {first}; it stops being tried after a reload.")
        );
    }

    #[tokio::test]
    async fn a_failover_turned_off_from_settings_shows_off_and_comes_back() {
        let (_dir, host) = host(
            r#"
[provider]
kind = "anthropic"
api_key = "keychain"

[[provider.fallbacks]]
kind = "openai_compatible"
base_url = "https://openrouter.ai/api/v1"
api_key = "keychain"
"#,
        )
        .await;
        let name = host.settings().await.unwrap().connected[1].name.clone();
        let off = SettingsChange::TurnFailover {
            index: 0,
            on: false,
            expect: name.clone(),
        };
        // No card: it only chooses among providers already connected.
        assert_eq!(host.gate(&off).await.unwrap(), SettingsGate::Free);
        let done = host.change(off, false).await.unwrap();
        assert_eq!(
            done.message,
            format!("{name} is off; it stops being tried after a reload.")
        );
        let shown = host.settings().await.unwrap().connected;
        assert!(!shown[0].off);
        assert!(shown[1].off);
        let on = SettingsChange::TurnFailover {
            index: 0,
            on: true,
            expect: name.clone(),
        };
        host.change(on, false).await.unwrap();
        assert!(!host.settings().await.unwrap().connected[1].off);
        // A stale page is refused, as for a move.
        let stale = SettingsChange::TurnFailover {
            index: 0,
            on: false,
            expect: "Somewhere else".into(),
        };
        assert_eq!(host.gate(&stale).await.unwrap_err(), STALE_FAILOVERS);
    }

    #[tokio::test]
    async fn a_new_main_provider_never_inherits_another_provider_s_key() {
        let (_dir, host) = host(
            r#"
[provider]
kind = "anthropic"
api_key = "keychain"

[[provider.fallbacks]]
kind = "openai_compatible"
base_url = "https://openrouter.ai/api/v1"
api_key = "keychain"
"#,
        )
        .await;
        crate::config::store_in_keychain("api_key", "synthetic-main-key").unwrap();
        crate::config::store_in_keychain("provider_fallback_0_api_key", "synthetic-or-key")
            .unwrap();
        let switch = |preset: &str| SettingsChange::SwitchProvider {
            provider: ProviderChoice {
                preset: preset.into(),
                ..ProviderChoice::default()
            },
            key: None,
        };
        // Another provider with no key of its own: asked for, not the
        // main slot's key.
        let refused = host.gate(&switch("openai")).await.unwrap_err();
        assert!(refused.contains("needs its API key"), "{refused}");
        // A failover's provider brings the failover's key.
        let borrowed = host.key_change(&switch("openrouter")).unwrap().unwrap();
        assert_eq!(borrowed.slot, "api_key");
        assert_eq!(borrowed.value, "synthetic-or-key");
        assert!(
            borrowed.summary.contains("failover 1"),
            "{}",
            borrowed.summary
        );
        // The same provider keeps its own.
        assert!(
            host.key_change(&switch("anthropic_native"))
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn a_secret_for_a_setting_the_keychain_does_not_hold_is_refused() {
        let (_dir, host) = host(CONFIG).await;
        let change = SettingsChange::Secret {
            key: "provider.models.default".into(),
            value: aidaemon_client_protocol::SecretText("synthetic-secret".into()),
        };
        let refused = host.gate(&change).await.unwrap_err();
        assert!(!refused.contains("synthetic-secret"));
        assert!(
            host.change(SettingsChange::RemoveBot { bot_id: 99 }, false)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn connector_setup_uses_desktop_deep_link_on_loopback_and_web_on_remote() {
        let (home, local_host) = host(CONFIG).await;
        let local_settings = local_host.settings().await.unwrap();
        let local_setup = local_settings.connector_setup.expect("connector_setup");
        assert!(local_setup.oauth_callback_is_loopback);
        assert_eq!(
            local_setup.oauth_callback_url,
            "http://localhost:8080/oauth/callback"
        );
        assert_eq!(
            local_setup.google_personal_mode_url,
            GOOGLE_WORKSPACE_PERSONAL_MODE_DESKTOP_URL
        );
        assert!(
            local_setup
                .google_scope_bundles
                .iter()
                .any(|b| b.name == "readonly" && b.default_selected)
        );
        assert!(
            local_setup
                .google_scope_bundles
                .iter()
                .any(|b| b.name == "gmail_write" && !b.default_selected)
        );

        let remote_cfg =
            format!("{CONFIG}\n[oauth]\ncallback_url = \"https://agent.example.invalid\"\n");
        // One host at a time: each holds the crate-wide secrets lock.
        drop((home, local_host));
        let (_dir, remote_host) = host(&remote_cfg).await;
        let remote_settings = remote_host.settings().await.unwrap();
        let remote_setup = remote_settings.connector_setup.expect("connector_setup");
        assert!(!remote_setup.oauth_callback_is_loopback);
        assert_eq!(
            remote_setup.oauth_callback_url,
            "https://agent.example.invalid/oauth/callback"
        );
        assert_eq!(
            remote_setup.google_personal_mode_url,
            GOOGLE_WORKSPACE_PERSONAL_MODE_WEB_URL
        );
    }

    #[tokio::test]
    async fn connect_google_workspace_stores_credentials_starts_sign_in_and_cancels_cleanly() {
        let (_dir, base_host) = host(CONFIG).await;
        let http_profiles: crate::oauth::SharedHttpProfiles =
            Arc::new(tokio::sync::RwLock::new(std::collections::HashMap::new()));
        let secrets = Arc::new(aidaemon_secrets::MemorySecretStore::new());
        let gateway = crate::oauth::OAuthGateway::new(
            base_host.state.clone() as Arc<dyn crate::traits::OAuthGatewayStore>,
            secrets.clone(),
            http_profiles,
            "http://localhost:8080".to_string(),
        );
        if let Some(google) = crate::oauth::providers::get_builtin_provider("google") {
            gateway.register_provider(google).await;
        }
        let host = base_host.with_oauth(Some(gateway.clone()));

        // Missing credentials are refused before any approval card is shown.
        let missing = SettingsChange::ConnectGoogleWorkspace {
            profile: "google:personal".into(),
            scopes: vec!["readonly".into()],
            client_id: None,
            client_secret: None,
        };
        let err = host.gate(&missing).await.unwrap_err();
        assert!(
            err.contains("Client ID") && err.contains("Client Secret"),
            "{err}"
        );

        // Invalid profile or scope bundle is refused.
        let bad_profile = SettingsChange::ConnectGoogleWorkspace {
            profile: "not-google".into(),
            scopes: vec!["readonly".into()],
            client_id: Some("synthetic-id".into()),
            client_secret: Some(aidaemon_client_protocol::SecretText("synthetic-sec".into())),
        };
        assert!(host.gate(&bad_profile).await.is_err());
        let bad_scope = SettingsChange::ConnectGoogleWorkspace {
            profile: "google:personal".into(),
            scopes: vec!["not_a_bundle".into()],
            client_id: Some("synthetic-id".into()),
            client_secret: Some(aidaemon_client_protocol::SecretText("synthetic-sec".into())),
        };
        assert!(host.gate(&bad_scope).await.is_err());

        // Valid connect request asks for medium-risk in-place approval without leaking secret.
        let connect = SettingsChange::ConnectGoogleWorkspace {
            profile: "google:personal".into(),
            scopes: vec!["readonly".into(), "gmail_write".into()],
            client_id: Some("synthetic-id.apps.googleusercontent.com".into()),
            client_secret: Some(aidaemon_client_protocol::SecretText(
                "synthetic-client-secret".into(),
            )),
        };
        let gate = host.gate(&connect).await.unwrap();
        match gate {
            SettingsGate::Ask {
                summary,
                risk,
                other_device,
                ..
            } => {
                assert_eq!(risk, Risk::Medium);
                assert!(!other_device);
                assert!(summary.contains("google:personal"), "{summary}");
                assert!(!summary.contains("synthetic-client-secret"));
            }
            other => panic!("expected Ask gate, got {other:?}"),
        }

        // Running the approved change stores credentials and exposes the pending sign-in URL.
        let done = host.change(connect, true).await.unwrap();
        assert!(done.message.contains("google:personal"), "{}", done.message);
        assert!(gateway.has_client_credentials("google:personal"));

        let settings = host.settings().await.unwrap();
        let setup = settings.connector_setup.expect("connector_setup");
        assert!(
            setup
                .google_credentials_saved
                .contains(&"google:personal".to_string())
        );
        let sign_in = setup.google_sign_in.expect("pending google_sign_in");
        assert_eq!(sign_in.profile, "google:personal");
        assert_eq!(sign_in.scopes, vec!["readonly", "gmail_write"]);
        assert!(sign_in.url.starts_with("https://accounts.google.com/"));
        assert!(sign_in.url.contains("access_type=offline"));
        assert!(sign_in.url.contains("prompt=consent"));
        assert!(
            sign_in
                .url
                .contains("synthetic-id.apps.googleusercontent.com")
        );

        // Reconnecting without re-pasting credentials now passes the gate.
        let reconnect = SettingsChange::ConnectGoogleWorkspace {
            profile: "google:personal".into(),
            scopes: vec!["readonly".into()],
            client_id: None,
            client_secret: None,
        };
        assert!(matches!(
            host.gate(&reconnect).await.unwrap(),
            SettingsGate::Ask { .. }
        ));

        // A pasted address finishes only as this sign-in's callback: another
        // address is refused, and an unknown state is not finished.
        let paste = |address: &str| SettingsChange::FinishGoogleWorkspaceSignIn {
            address: aidaemon_client_protocol::SecretText(address.into()),
        };
        assert!(matches!(
            host.gate(&paste("https://example.invalid/?code=c1"))
                .await
                .unwrap(),
            SettingsGate::Free
        ));
        let foreign = host
            .change(paste("https://example.invalid/?code=c1"), false)
            .await
            .unwrap_err();
        assert!(foreign.contains("http://localhost:8080"), "{foreign}");
        let unknown = host
            .change(
                paste("http://localhost:8080/oauth/callback?state=unknown&code=c1"),
                false,
            )
            .await
            .unwrap_err();
        assert!(unknown.starts_with("Sign-in not finished"), "{unknown}");

        // Cancelling clears the pending sign-in.
        let cancelled = host
            .change(SettingsChange::CancelGoogleWorkspaceSignIn, false)
            .await
            .unwrap();
        assert!(
            cancelled.message.contains("Cancelled"),
            "{}",
            cancelled.message
        );
        let after_cancel = host
            .settings()
            .await
            .unwrap()
            .connector_setup
            .expect("connector_setup");
        assert!(after_cancel.google_sign_in.is_none());

        // Disconnect removes a stored connection cleanly.
        host.state
            .save_oauth_connection(&aidaemon_tools::services::OAuthConnection {
                id: 0,
                service: "google:personal".into(),
                auth_type: "oauth2_pkce".into(),
                username: None,
                account_id: None,
                scopes: "[]".into(),
                token_expires_at: None,
                created_at: chrono::Utc::now().to_rfc3339(),
                updated_at: chrono::Utc::now().to_rfc3339(),
            })
            .await
            .unwrap();
        let disconnected = host
            .change(
                SettingsChange::DisconnectGoogleWorkspace {
                    profile: "google:personal".into(),
                },
                false,
            )
            .await
            .unwrap();
        assert!(
            disconnected
                .message
                .contains("Disconnected google:personal"),
            "{}",
            disconnected.message
        );
        assert!(
            host.state
                .get_oauth_connection("google:personal")
                .await
                .unwrap()
                .is_none()
        );
    }
}

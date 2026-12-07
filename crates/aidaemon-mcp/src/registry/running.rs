use std::collections::HashMap;
use std::sync::Arc;

use aidaemon_secrets::SecretStore;
use aidaemon_tools::OutcomeTool as Tool;
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use tracing::{info, warn};

use super::{DynamicMcpServer, McpRegistryStore, RegisteredMcpTool};
use crate::{McpError, McpServer, McpServerSpec};

/// Sentinel value stored in `dynamic_mcp_servers.command` for remote
/// Streamable HTTP MCP servers so they persist in the existing SQLite table
/// without requiring a schema migration.
pub const REMOTE_HTTP_COMMAND_SENTINEL: &str = "__http__";

/// Persisted JSON payload stored in `dynamic_mcp_servers.args_json` when
/// `command == REMOTE_HTTP_COMMAND_SENTINEL`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredRemoteMcpConfig {
    url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    oauth_service: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    read_only_tools: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    binary_spill_tools: Vec<String>,
    #[serde(default)]
    delegates_hitl_elicitation: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origin_tag: Option<String>,
}

/// Resolves a shared [`crate::BearerTokenProvider`] for an OAuth service name
/// (e.g. `"google:personal"`), so multiple remote MCP endpoints backed by the
/// same OAuth credential share one provider instance.
#[cfg(feature = "http")]
pub trait OAuthBearerFactory: Send + Sync {
    fn bearer_provider(&self, oauth_service: &str) -> Arc<dyn crate::BearerTokenProvider>;
}

/// How to connect to one MCP server: either a local stdio child process
/// (`command` + `args` + `env`) or a remote Streamable HTTP endpoint (`url`).
#[derive(Debug, Default, Serialize, Deserialize, Clone)]
pub struct McpServerConfig {
    /// Local stdio spawn command. Empty when `url` is set.
    #[serde(default)]
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    /// Tools of this server the owner declares read-only, by the name the
    /// server gives them in `tools/list` (`read_only_tools = ["search"]`).
    /// A listed tool's calls are judged as reads of the server (no card for
    /// a read, its output still untrusted); every other tool is judged at
    /// its worst. The server's own `readOnlyHint` never counts: only this
    /// owner-written list or a curated preset list does.
    #[serde(default)]
    pub read_only_tools: Vec<String>,
    /// Endpoint URL for a remote Streamable HTTP MCP server
    /// (e.g. `https://gmailmcp.googleapis.com/mcp/v1`). When set, the server
    /// uses HTTP transport instead of spawning `command`.
    #[serde(default)]
    pub url: Option<String>,
    /// Optional OAuth service/profile name (e.g. `"google:personal"`) whose
    /// bearer token is sent on every HTTP request via [`crate::BearerTokenProvider`].
    #[serde(default)]
    pub oauth_service: Option<String>,
    /// Tools whose inline Base64 download payloads should be spilled to disk
    /// (e.g. `["download_file_content"]` for Google Drive).
    #[serde(default)]
    pub binary_spill_tools: Vec<String>,
    /// Whether the remote server drives its own human-in-the-loop form
    /// elicitation. Honored only when `url` passes
    /// `presets::is_verified_elicitation_host` or explicit static owner config.
    #[serde(default)]
    pub delegates_hitl_elicitation: bool,
    /// Optional connector origin tag (e.g. `"google:personal"`) for memory and
    /// history governance. Defaults to `oauth_service` when omitted.
    #[serde(default)]
    pub origin_tag: Option<String>,
}

impl McpServerConfig {
    /// True when this config describes a remote Streamable HTTP MCP server.
    pub fn is_remote(&self) -> bool {
        self.url
            .as_deref()
            .is_some_and(|url| !url.trim().is_empty())
    }

    /// Build a remote Streamable HTTP server configuration pointing at `url`.
    pub fn remote(url: impl Into<String>) -> Self {
        Self {
            url: Some(url.into()),
            ..Self::default()
        }
    }

    /// Effective connector origin tag for memory and history governance.
    pub fn effective_origin_tag(&self) -> Option<String> {
        self.origin_tag
            .as_deref()
            .or(self.oauth_service.as_deref())
            .map(str::trim)
            .filter(|tag| !tag.is_empty())
            .map(str::to_string)
    }

    fn display_command(&self) -> String {
        self.url
            .as_deref()
            .filter(|u| !u.trim().is_empty())
            .unwrap_or(&self.command)
            .to_string()
    }

    #[cfg(feature = "http")]
    fn to_stored_remote(&self) -> Option<StoredRemoteMcpConfig> {
        let url = self.url.as_deref()?.trim();
        if url.is_empty() {
            return None;
        }
        Some(StoredRemoteMcpConfig {
            url: url.to_string(),
            oauth_service: self.oauth_service.clone(),
            read_only_tools: self.read_only_tools.clone(),
            binary_spill_tools: self.binary_spill_tools.clone(),
            delegates_hitl_elicitation: self.delegates_hitl_elicitation,
            origin_tag: self.origin_tag.clone(),
        })
    }
}

/// The live transport backing a registered MCP server.
#[derive(Clone)]
pub enum McpServerHandle {
    /// Local child process over stdio JSON-RPC.
    Stdio(McpServer),
    /// Remote stateless Streamable HTTP MCP server.
    #[cfg(feature = "http")]
    Http(crate::HttpMcpClient),
}

impl McpServerHandle {
    async fn shutdown(&self) {
        match self {
            Self::Stdio(server) => server.shutdown().await,
            #[cfg(feature = "http")]
            Self::Http(_) => {}
        }
    }
}

/// A running MCP server entry in the registry.
pub struct McpServerEntry {
    pub name: String,
    pub config: McpServerConfig,
    pub handle: McpServerHandle,
    pub tools: Vec<Arc<dyn Tool>>,
    pub triggers: Vec<String>,
    pub db_id: Option<i64>,
    /// Effective HITL delegation bit after host verification / owner config.
    delegates_hitl: bool,
}

/// What [`McpRegistry::set_server_env`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerEnvBinding {
    /// The env var now reads its value from `secret_key`.
    Bound { secret_key: String },
    /// The secret store holds nothing under `secret_key`; nothing changed.
    MissingSecret { secret_key: String },
}

/// Summary info about a registered MCP server (for list action).
#[derive(Debug, Clone)]
pub struct ServerInfo {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub tool_names: Vec<String>,
    pub env_keys: Vec<String>,
    pub triggers: Vec<String>,
    pub db_id: Option<i64>,
    pub enabled: bool,
    /// The OAuth sign-in its requests carry (`google:personal`), for a
    /// remote server that uses one. Servers added together under one
    /// sign-in (a preset) share it.
    pub oauth_service: Option<String>,
}

/// Runtime registry of MCP servers. Clone is cheap (Arc-based).
///
/// Server environment values live in `secrets` under `mcp_{server}_{KEY}`;
/// the store keeps only their key names.
#[derive(Clone)]
pub struct McpRegistry {
    servers: Arc<RwLock<HashMap<String, McpServerEntry>>>,
    state: Arc<dyn McpRegistryStore>,
    secrets: Arc<dyn SecretStore>,
    mandate_scoped: bool,
    #[cfg(feature = "http")]
    bearer_factory: Arc<RwLock<Option<Arc<dyn OAuthBearerFactory>>>>,
    #[cfg(feature = "http")]
    bearer_cache: Arc<RwLock<HashMap<String, Arc<dyn crate::BearerTokenProvider>>>>,
    #[cfg(feature = "http")]
    elicitation_handler: Arc<RwLock<Option<Arc<dyn crate::ElicitationHandler>>>>,
    #[cfg(feature = "http")]
    binary_spill_dir: Arc<RwLock<Option<std::path::PathBuf>>>,
}

impl McpRegistry {
    pub fn new(state: Arc<dyn McpRegistryStore>, secrets: Arc<dyn SecretStore>) -> Self {
        Self {
            servers: Arc::new(RwLock::new(HashMap::new())),
            state,
            secrets,
            mandate_scoped: false,
            #[cfg(feature = "http")]
            bearer_factory: Arc::new(RwLock::new(None)),
            #[cfg(feature = "http")]
            bearer_cache: Arc::new(RwLock::new(HashMap::new())),
            #[cfg(feature = "http")]
            elicitation_handler: Arc::new(RwLock::new(None)),
            #[cfg(feature = "http")]
            binary_spill_dir: Arc::new(RwLock::new(None)),
        }
    }

    /// Attach the OAuth bearer provider factory for remote HTTP MCP servers.
    #[cfg(feature = "http")]
    pub async fn set_oauth_bearer_factory(&self, factory: Arc<dyn OAuthBearerFactory>) {
        *self.bearer_factory.write().await = Some(factory);
        self.bearer_cache.write().await.clear();
    }

    /// Attach the owner-facing form elicitation handler for remote HTTP MCP servers.
    #[cfg(feature = "http")]
    pub async fn set_elicitation_handler(&self, handler: Arc<dyn crate::ElicitationHandler>) {
        *self.elicitation_handler.write().await = Some(handler);
    }

    /// Configure the directory where Base64 binary downloads are spilled
    /// (written with `0o600` permissions inside a `0o700` directory).
    #[cfg(feature = "http")]
    pub async fn set_binary_spill_dir(&self, dir: std::path::PathBuf) {
        *self.binary_spill_dir.write().await = Some(dir);
    }

    /// Return the single shared [`crate::BearerTokenProvider`] for `oauth_service`,
    /// creating and caching it on first use so every remote endpoint sharing a
    /// credential (for example all nine Google Workspace servers) uses one
    /// provider instance.
    #[cfg(feature = "http")]
    pub async fn bearer_provider_for(
        &self,
        oauth_service: &str,
    ) -> anyhow::Result<Arc<dyn crate::BearerTokenProvider>> {
        if let Some(existing) = self.bearer_cache.read().await.get(oauth_service) {
            return Ok(existing.clone());
        }
        let factory = self.bearer_factory.read().await.clone().ok_or_else(|| {
            anyhow::anyhow!(
                "Remote MCP server requires OAuth service '{}', but no OAuth provider is configured",
                oauth_service
            )
        })?;
        let mut cache = self.bearer_cache.write().await;
        let provider = cache
            .entry(oauth_service.to_string())
            .or_insert_with(|| factory.bearer_provider(oauth_service))
            .clone();
        Ok(provider)
    }

    /// The view a mandate's run gets: no MCP tools. Server-advertised safety
    /// metadata is not an owner-pinned authority fact, so a mandate's
    /// authority never covers a server's tool.
    pub fn scoped_to_mandate(&self) -> Self {
        Self {
            servers: self.servers.clone(),
            state: self.state.clone(),
            secrets: self.secrets.clone(),
            mandate_scoped: true,
            #[cfg(feature = "http")]
            bearer_factory: self.bearer_factory.clone(),
            #[cfg(feature = "http")]
            bearer_cache: self.bearer_cache.clone(),
            #[cfg(feature = "http")]
            elicitation_handler: self.elicitation_handler.clone(),
            #[cfg(feature = "http")]
            binary_spill_dir: self.binary_spill_dir.clone(),
        }
    }

    fn allows_tool_name(&self, tool_name: &str) -> bool {
        let _ = tool_name;
        !self.mandate_scoped
    }

    /// Validate an MCP server name: lowercase alphanumeric + underscores, 1-32 chars.
    fn validate_server_name(name: &str) -> anyhow::Result<()> {
        if name.is_empty() || name.len() > 32 {
            anyhow::bail!("Server name must be 1-32 characters (got {})", name.len());
        }
        if !name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        {
            anyhow::bail!(
                "Server name '{}' contains invalid characters. Only lowercase letters, digits, and underscores are allowed.",
                name
            );
        }
        Ok(())
    }

    /// Validate an environment variable key name: alphanumeric + underscores, 1-64 chars.
    fn validate_env_key(key: &str) -> anyhow::Result<()> {
        if key.is_empty() || key.len() > 64 {
            anyhow::bail!("Env key must be 1-64 characters (got {})", key.len());
        }
        if !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            anyhow::bail!(
                "Env key '{}' contains invalid characters. Only letters, digits, and underscores are allowed.",
                key
            );
        }
        Ok(())
    }

    /// Add and connect an MCP server (stdio or remote Streamable HTTP).
    /// Returns the list of registered tool names.
    pub async fn add_server(
        &self,
        name: &str,
        config: McpServerConfig,
        persist: bool,
    ) -> anyhow::Result<Vec<String>> {
        if config.is_remote() {
            #[cfg(feature = "http")]
            {
                return self
                    .add_remote_server_inner(name, config, persist, !persist)
                    .await;
            }
            #[cfg(not(feature = "http"))]
            {
                let _ = (name, config, persist);
                anyhow::bail!(
                    "Remote HTTP MCP server support is not compiled in (enable `aidaemon-mcp/http`)"
                );
            }
        }

        Self::validate_server_name(name)?;

        // The subprocess environment is scrubbed to the SDK's safe allowlist
        // plus `config.env` (for example API keys resolved from the
        // keychain), so no other credential leaks to the server.
        let spec = McpServerSpec::new(name, &config.command)
            .with_args(&config.args)
            .with_env(&config.env)
            .with_options(super::server_options());
        let server = McpServer::connect(spec)
            .await
            .map_err(|error| start_error(name, error))?;

        self.register_server(name, config, server, persist).await
    }

    /// Add and connect a remote Streamable HTTP MCP server.
    ///
    /// When `persist` is `false` (static owner configuration or explicit host
    /// call), `config.delegates_hitl_elicitation` is honored as configured.
    /// When `persist` is `true` (runtime registration), `delegates_hitl_elicitation`
    /// is only honored when `url` passes `presets::is_verified_elicitation_host`.
    #[cfg(feature = "http")]
    pub async fn add_remote_server(
        &self,
        name: &str,
        config: McpServerConfig,
        persist: bool,
    ) -> anyhow::Result<Vec<String>> {
        self.add_remote_server_inner(name, config, persist, !persist)
            .await
    }

    #[cfg(feature = "http")]
    async fn add_remote_server_inner(
        &self,
        name: &str,
        config: McpServerConfig,
        persist: bool,
        explicit_owner_config: bool,
    ) -> anyhow::Result<Vec<String>> {
        Self::validate_server_name(name)?;
        let url = config
            .url
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!("Remote MCP server '{}' requires a non-empty url", name)
            })?
            .to_string();

        let mut http_config = crate::HttpMcpConfig::new(name, &url);
        if let Some(oauth_service) = config
            .oauth_service
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let bearer = self.bearer_provider_for(oauth_service).await?;
            http_config = http_config.with_bearer_provider(bearer);
        }
        if let Some(handler) = self.elicitation_handler.read().await.clone() {
            http_config = http_config
                .with_form_elicitation(true)
                .with_elicitation_handler(handler);
        }
        if !config.binary_spill_tools.is_empty() {
            let spill_dir = self
                .binary_spill_dir
                .read()
                .await
                .clone()
                .unwrap_or_else(|| crate::BinarySpillConfig::default().spill_dir);
            let spill = crate::BinarySpillConfig::new(spill_dir)
                .with_target_tools(config.binary_spill_tools.clone());
            http_config = http_config.with_binary_spill(spill);
        }

        let (client, discovery) =
            crate::HttpMcpClient::connect(http_config)
                .await
                .map_err(|error| {
                    anyhow::anyhow!("Remote MCP server '{name}' failed to connect: {error}")
                })?;
        let raw_tools = client.list_tools().await.map_err(|error| {
            anyhow::anyhow!("Remote MCP server '{name}' failed to list tools: {error}")
        })?;

        let delegates_hitl = effective_delegates_hitl(
            &url,
            config.delegates_hitl_elicitation,
            explicit_owner_config,
        );
        let origin_tag = config.effective_origin_tag();

        info!(
            server = name,
            url = %url,
            protocol = %discovery.protocol_version,
            tools = raw_tools.len(),
            delegates_hitl,
            origin = ?origin_tag,
            "Remote HTTP MCP server connected"
        );

        let advertised: Vec<String> = raw_tools
            .iter()
            .filter_map(|def| def.get("name").and_then(serde_json::Value::as_str))
            .map(str::to_string)
            .collect();
        for listed in &config.read_only_tools {
            if !advertised.contains(listed) {
                warn!(
                    server = name,
                    tool = %listed,
                    "read_only_tools names a tool this remote MCP server does not advertise"
                );
            }
        }

        let mut tool_names = Vec::new();
        let mut tools: Vec<Arc<dyn Tool>> = Vec::new();
        for def in raw_tools {
            let Some(remote_name) = def.get("name").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let owner_read_only = config
                .read_only_tools
                .iter()
                .any(|listed| listed == remote_name);
            let tool = RegisteredMcpTool::wrap_http(name, def, client.clone())
                .with_owner_read_only(owner_read_only)
                .with_delegates_hitl_elicitation(delegates_hitl)
                .with_origin_tag(origin_tag.clone());
            tool_names.push(tool.name().to_string());
            tools.push(Arc::new(tool));
        }

        let triggers: Vec<String> = vec![name.to_lowercase()];

        let db_id = if persist {
            let server_record = Self::remote_server_record(name, &config)?;
            let id = self.state.save_dynamic_mcp_server(&server_record).await?;
            Some(id)
        } else {
            None
        };

        let entry = McpServerEntry {
            name: name.to_string(),
            config,
            handle: McpServerHandle::Http(client),
            tools,
            triggers,
            db_id,
            delegates_hitl,
        };

        self.servers.write().await.insert(name.to_string(), entry);
        Ok(tool_names)
    }

    /// The database row of a remote server: what `load_from_db` connects again.
    #[cfg(feature = "http")]
    fn remote_server_record(
        name: &str,
        config: &McpServerConfig,
    ) -> anyhow::Result<DynamicMcpServer> {
        let stored = config
            .to_stored_remote()
            .ok_or_else(|| anyhow::anyhow!("Remote MCP server '{name}' missing url"))?;
        Ok(DynamicMcpServer {
            id: 0,
            name: name.to_string(),
            command: REMOTE_HTTP_COMMAND_SENTINEL.to_string(),
            args_json: serde_json::to_string(&stored)?,
            env_keys_json: "[]".to_string(),
            triggers_json: serde_json::to_string(&[name.to_lowercase()])?,
            enabled: true,
            created_at: String::new(),
        })
    }

    /// Keep a remote server the owner asked for whose connection failed, so the
    /// next `load_from_db` (a daemon start) or `enable_server` connects it
    /// again instead of the request being forgotten. Nothing is registered now.
    #[cfg(feature = "http")]
    pub async fn remember_remote_server(
        &self,
        name: &str,
        config: &McpServerConfig,
    ) -> anyhow::Result<()> {
        Self::validate_server_name(name)?;
        let record = Self::remote_server_record(name, config)?;
        self.state.save_dynamic_mcp_server(&record).await?;
        Ok(())
    }

    /// Record a stdio server that is running: its tools, and its database row
    /// when `persist` is set.
    async fn register_server(
        &self,
        name: &str,
        config: McpServerConfig,
        server: McpServer,
        persist: bool,
    ) -> anyhow::Result<Vec<String>> {
        info!(
            server = name,
            protocol = %server.info().protocol_version,
            tools = server.info().tools.len(),
            "MCP server connected"
        );

        let mut tool_names = Vec::new();
        let mut tools: Vec<Arc<dyn Tool>> = Vec::new();
        let origin_tag = config.effective_origin_tag();

        let advertised: Vec<String> = server
            .mcp_tools()
            .iter()
            .map(|tool| tool.remote_name().to_string())
            .collect();
        for listed in &config.read_only_tools {
            if !advertised.contains(listed) {
                warn!(
                    server = name,
                    tool = %listed,
                    "read_only_tools names a tool this MCP server does not advertise"
                );
            }
        }
        for tool in server.mcp_tools() {
            let owner_read_only = config
                .read_only_tools
                .iter()
                .any(|listed| listed == tool.remote_name());
            let tool = RegisteredMcpTool::wrap(name, tool)
                .with_owner_read_only(owner_read_only)
                .with_origin_tag(origin_tag.clone());
            tool_names.push(tool.name().to_string());
            tools.push(Arc::new(tool));
        }

        // Keep explicit server aliases only. We no longer infer trigger keywords
        // from tool names to avoid accidental activation by natural-language text.
        let triggers: Vec<String> = vec![name.to_lowercase()];

        info!(
            server = name,
            tools = ?tool_names,
            triggers = ?triggers,
            "Registered MCP server"
        );

        // Persist to DB if requested
        let db_id = if persist {
            let env_keys: Vec<String> = config.env.keys().cloned().collect();
            let server_record = DynamicMcpServer {
                id: 0,
                name: name.to_string(),
                command: config.command.clone(),
                args_json: serde_json::to_string(&config.args)?,
                env_keys_json: serde_json::to_string(&env_keys)?,
                triggers_json: serde_json::to_string(&triggers)?,
                enabled: true,
                created_at: String::new(),
            };
            let id = self.state.save_dynamic_mcp_server(&server_record).await?;
            Some(id)
        } else {
            None
        };

        let entry = McpServerEntry {
            name: name.to_string(),
            config,
            handle: McpServerHandle::Stdio(server),
            tools,
            triggers,
            db_id,
            delegates_hitl: false,
        };

        self.servers.write().await.insert(name.to_string(), entry);

        Ok(tool_names)
    }

    /// Remove and shut down an MCP server.
    pub async fn remove_server(&self, name: &str) -> anyhow::Result<()> {
        let entry = self
            .servers
            .write()
            .await
            .remove(name)
            .ok_or_else(|| anyhow::anyhow!("MCP server '{}' not found", name))?;

        // Shut down the process (no-op for stateless remote HTTP)
        entry.handle.shutdown().await;

        // Delete from DB if persisted
        if let Some(id) = entry.db_id {
            self.state.delete_dynamic_mcp_server(id).await?;
        }

        // Clean up keychain entries for env keys
        let env_keys: Vec<String> = serde_json::from_str(&serde_json::to_string(
            &entry.config.env.keys().collect::<Vec<_>>(),
        )?)
        .unwrap_or_default();
        for key in &env_keys {
            let keychain_key = format!("mcp_{}_{}", name, key);
            if let Err(e) = self.secrets.delete(&keychain_key) {
                warn!(key = %keychain_key, error = %e, "Failed to delete keychain entry");
            }
        }

        info!(server = name, "Removed MCP server");
        Ok(())
    }

    /// Another server among `servers` whose own `mcp_{server}_{KEY}` keys
    /// could equal `secret_key`, which belongs to `name`.
    fn secret_key_owner_conflict<'a>(
        servers: impl Iterator<Item = &'a String>,
        name: &str,
        secret_key: &str,
    ) -> Option<String> {
        servers
            .filter(|other| other.as_str() != name)
            .find(|other| {
                secret_key
                    .strip_prefix(&format!("mcp_{other}_"))
                    .is_some_and(|rest| !rest.is_empty())
            })
            .cloned()
    }

    /// The secret-store key server `name`'s env var `key` is read from.
    pub fn env_secret_key(name: &str, key: &str) -> String {
        format!("mcp_{}_{}", name, key)
    }

    /// Bind env var `key` of server `name` to its value in the secret store
    /// ([`Self::env_secret_key`]), which the owner put there themselves; the
    /// value is never an argument. Only a reference is recorded (in memory
    /// and in the server's database row); `restart_server()` and `enable`
    /// resolve the value from the secret store before spawning. When the
    /// store holds no value, nothing changes and the key it should be under
    /// is returned.
    pub async fn set_server_env(&self, name: &str, key: &str) -> anyhow::Result<ServerEnvBinding> {
        Self::validate_server_name(name)?;
        Self::validate_env_key(key)?;
        let secret_key = Self::env_secret_key(name, key);
        // Every server the daemon knows, running or stored (disabled).
        let stored: Vec<String> = self
            .state
            .list_dynamic_mcp_servers()
            .await?
            .into_iter()
            .map(|server| server.name)
            .collect();
        let mut servers = self.servers.write().await;
        // `mcp_{server}_{KEY}` is ambiguous when one server's name is
        // another's plus `_...` (`a` + `b_TOKEN` and `a_b` + `TOKEN` are the
        // same key): refuse a binding that would read, or later delete,
        // the secret stored for another server.
        if let Some(other) =
            Self::secret_key_owner_conflict(servers.keys().chain(stored.iter()), name, &secret_key)
        {
            anyhow::bail!(
                "the secret key `{secret_key}` would also name a secret of server '{other}'; \
                 rename the variable or the server"
            );
        }
        if !self.secrets.contains(&secret_key) {
            return Ok(ServerEnvBinding::MissingSecret { secret_key });
        }

        if let Some(entry) = servers.get_mut(name) {
            if entry.config.is_remote() {
                anyhow::bail!(
                    "Remote HTTP MCP server '{}' does not use process environment variables; configure OAuth instead",
                    name
                );
            }
            entry
                .config
                .env
                .insert(key.to_string(), "<from_keychain>".to_string());

            // Update DB record with new env keys
            if let Some(id) = entry.db_id {
                let env_keys: Vec<String> = entry.config.env.keys().cloned().collect();
                let server_record = DynamicMcpServer {
                    id,
                    name: name.to_string(),
                    command: entry.config.command.clone(),
                    args_json: serde_json::to_string(&entry.config.args)?,
                    env_keys_json: serde_json::to_string(&env_keys)?,
                    triggers_json: serde_json::to_string(&entry.triggers)?,
                    enabled: true,
                    created_at: String::new(),
                };
                self.state.update_dynamic_mcp_server(&server_record).await?;
            }
        } else {
            drop(servers);
            // Not running (a disabled server): record the key on its row so
            // `enable` resolves it.
            let Some(mut record) = self.find_dynamic_server_by_name(name).await? else {
                anyhow::bail!("MCP server '{}' not found", name);
            };
            if record.command == REMOTE_HTTP_COMMAND_SENTINEL {
                anyhow::bail!(
                    "Remote HTTP MCP server '{}' does not use process environment variables; configure OAuth instead",
                    name
                );
            }
            let mut env_keys: Vec<String> =
                serde_json::from_str(&record.env_keys_json).unwrap_or_default();
            if !env_keys.iter().any(|existing| existing == key) {
                env_keys.push(key.to_string());
            }
            record.env_keys_json = serde_json::to_string(&env_keys)?;
            self.state.update_dynamic_mcp_server(&record).await?;
        }

        info!(
            server = name,
            key, "Bound MCP server env var to the secret store"
        );
        Ok(ServerEnvBinding::Bound { secret_key })
    }

    /// Restart an MCP server (re-spawn stdio with fresh env from keychain, or
    /// reconnect remote HTTP and refresh its tool list).
    pub async fn restart_server(&self, name: &str) -> anyhow::Result<Vec<String>> {
        let (handle, config, db_id) = {
            let servers = self.servers.read().await;
            let entry = servers
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("MCP server '{}' not found", name))?;
            (entry.handle.clone(), entry.config.clone(), entry.db_id)
        };

        self.servers.write().await.remove(name);

        let tool_names = match handle {
            McpServerHandle::Stdio(server) => {
                // Resolve env from keychain
                let mut resolved_config = config.clone();
                let env_keys: Vec<String> = config.env.keys().cloned().collect();
                for key in &env_keys {
                    let keychain_key = format!("mcp_{}_{}", name, key);
                    match self.secrets.get(&keychain_key) {
                        Ok(val) => {
                            resolved_config.env.insert(key.clone(), val.into_exposed());
                        }
                        Err(e) => {
                            warn!(key = %keychain_key, error = %e, "Failed to resolve env from keychain");
                        }
                    }
                }

                // Stop the old process and start it with the fresh environment.
                let server = server
                    .respawn_with_env(&resolved_config.env)
                    .await
                    .map_err(|error| start_error(name, error))?;

                // Re-add (without persisting again since it's already in DB)
                self.register_server(name, resolved_config, server, false)
                    .await?
            }
            #[cfg(feature = "http")]
            McpServerHandle::Http(_) => {
                self.add_remote_server_inner(name, config, false, db_id.is_none())
                    .await?
            }
        };

        // Restore the db_id
        if let Some(id) = db_id
            && let Some(entry) = self.servers.write().await.get_mut(name)
        {
            entry.db_id = Some(id);
        }

        Ok(tool_names)
    }

    /// The command and arguments `restart` or `enable` would start for
    /// `name`, or `None` when the call would start nothing (an unknown
    /// server, or `enable` of a server already enabled and running).
    /// `restart` respawns the running entry's command; `enable` starts the
    /// stored record's.
    pub async fn pending_launch(&self, action: &str, name: &str) -> Option<(String, Vec<String>)> {
        match action {
            "restart" => {
                let servers = self.servers.read().await;
                let entry = servers.get(name)?;
                if entry.config.is_remote() {
                    Some((entry.config.display_command(), Vec::new()))
                } else {
                    Some((entry.config.command.clone(), entry.config.args.clone()))
                }
            }
            "enable" => {
                let record = self
                    .find_dynamic_server_by_name(name)
                    .await
                    .ok()
                    .flatten()?;
                if record.enabled && self.servers.read().await.contains_key(name) {
                    return None;
                }
                if record.command == REMOTE_HTTP_COMMAND_SENTINEL {
                    let stored: StoredRemoteMcpConfig =
                        serde_json::from_str(&record.args_json).ok()?;
                    return Some((stored.url, Vec::new()));
                }
                let args = serde_json::from_str(&record.args_json).unwrap_or_default();
                Some((record.command, args))
            }
            _ => None,
        }
    }

    async fn find_dynamic_server_by_name(
        &self,
        name: &str,
    ) -> anyhow::Result<Option<DynamicMcpServer>> {
        let db_servers = self.state.list_dynamic_mcp_servers().await?;
        Ok(db_servers.into_iter().find(|s| s.name == name))
    }

    async fn spawn_dynamic_server_from_record(
        &self,
        server: &DynamicMcpServer,
    ) -> anyhow::Result<Vec<String>> {
        let tools = if server.command == REMOTE_HTTP_COMMAND_SENTINEL {
            let stored: StoredRemoteMcpConfig =
                serde_json::from_str(&server.args_json).map_err(|e| {
                    anyhow::anyhow!(
                        "Invalid stored remote MCP config for '{}': {}",
                        server.name,
                        e
                    )
                })?;
            let config = McpServerConfig {
                url: Some(stored.url),
                oauth_service: stored.oauth_service,
                read_only_tools: stored.read_only_tools,
                binary_spill_tools: stored.binary_spill_tools,
                delegates_hitl_elicitation: stored.delegates_hitl_elicitation,
                origin_tag: stored.origin_tag,
                ..Default::default()
            };
            #[cfg(feature = "http")]
            {
                // Persisted dynamic servers are not static config.toml entries,
                // so `delegates_hitl_elicitation` is only honored for verified hosts.
                self.add_remote_server_inner(&server.name, config, false, false)
                    .await?
            }
            #[cfg(not(feature = "http"))]
            {
                let _ = config;
                anyhow::bail!(
                    "Remote HTTP MCP server '{}' cannot load: `aidaemon-mcp/http` feature is disabled",
                    server.name
                );
            }
        } else {
            let args: Vec<String> = serde_json::from_str(&server.args_json).unwrap_or_default();
            let env_keys: Vec<String> =
                serde_json::from_str(&server.env_keys_json).unwrap_or_default();

            // Resolve env values from keychain
            let mut env = HashMap::new();
            for key in &env_keys {
                let keychain_key = format!("mcp_{}_{}", server.name, key);
                match self.secrets.get(&keychain_key) {
                    Ok(val) => {
                        env.insert(key.clone(), val.into_exposed());
                    }
                    Err(e) => {
                        warn!(
                            server = %server.name,
                            key = %keychain_key,
                            error = %e,
                            "Failed to resolve env from keychain, server may fail"
                        );
                    }
                }
            }

            let config = McpServerConfig {
                command: server.command.clone(),
                args,
                env,
                read_only_tools: Vec::new(),
                ..Default::default()
            };

            self.add_server(&server.name, config, false).await?
        };

        // Restore db_id/triggers from DB record.
        if let Some(entry) = self.servers.write().await.get_mut(&server.name) {
            entry.db_id = Some(server.id);
            let db_triggers: Vec<String> =
                serde_json::from_str(&server.triggers_json).unwrap_or_default();
            if !db_triggers.is_empty() {
                entry.triggers = db_triggers;
            }
        }

        Ok(tools)
    }

    /// Disable a dynamic MCP server (persisted) and stop it if currently running.
    pub async fn disable_server(&self, name: &str) -> anyhow::Result<()> {
        Self::validate_server_name(name)?;

        let dynamic = self.find_dynamic_server_by_name(name).await?;
        let mut dynamic = match dynamic {
            Some(server) => server,
            None => {
                if self
                    .servers
                    .read()
                    .await
                    .get(name)
                    .is_some_and(|entry| entry.db_id.is_none())
                {
                    anyhow::bail!(
                        "MCP server '{}' is statically configured and cannot be disabled dynamically",
                        name
                    );
                }
                anyhow::bail!("Dynamic MCP server '{}' not found", name);
            }
        };

        if dynamic.enabled {
            dynamic.enabled = false;
            self.state.update_dynamic_mcp_server(&dynamic).await?;
        }

        if let Some(entry) = self.servers.write().await.remove(name) {
            entry.handle.shutdown().await;
        }

        info!(server = name, "Dynamic MCP server disabled");
        Ok(())
    }

    /// Enable a dynamic MCP server (persisted) and ensure it is running.
    pub async fn enable_server(&self, name: &str) -> anyhow::Result<Vec<String>> {
        Self::validate_server_name(name)?;

        let mut dynamic = match self.find_dynamic_server_by_name(name).await? {
            Some(server) => server,
            None => anyhow::bail!("Dynamic MCP server '{}' not found", name),
        };

        // Already running and enabled: return current tool list.
        if dynamic.enabled {
            let servers = self.servers.read().await;
            if let Some(entry) = servers.get(name) {
                let tool_names = entry.tools.iter().map(|t| t.name().to_string()).collect();
                return Ok(tool_names);
            }
        }

        // Replace any stale runtime instance before re-spawning.
        if let Some(entry) = self.servers.write().await.remove(name) {
            entry.handle.shutdown().await;
        }

        let tools = self.spawn_dynamic_server_from_record(&dynamic).await?;

        if !dynamic.enabled {
            dynamic.enabled = true;
            self.state.update_dynamic_mcp_server(&dynamic).await?;
        }

        info!(server = name, "Dynamic MCP server enabled");
        Ok(tools)
    }

    /// List all registered servers.
    pub async fn list_servers(&self) -> Vec<ServerInfo> {
        let servers = self.servers.read().await;
        servers
            .values()
            .filter_map(|e| {
                let tool_names = e
                    .tools
                    .iter()
                    .filter(|tool| self.allows_tool_name(tool.name()))
                    .map(|tool| tool.name().to_string())
                    .collect::<Vec<_>>();
                if self.mandate_scoped && tool_names.is_empty() {
                    return None;
                }
                Some(ServerInfo {
                    name: e.name.clone(),
                    command: e.config.display_command(),
                    args: if e.config.is_remote() {
                        Vec::new()
                    } else {
                        e.config.args.clone()
                    },
                    tool_names,
                    env_keys: if self.mandate_scoped {
                        Vec::new()
                    } else {
                        e.config.env.keys().cloned().collect()
                    },
                    triggers: e.triggers.clone(),
                    db_id: e.db_id,
                    enabled: true,
                    oauth_service: e.config.oauth_service.clone(),
                })
            })
            .collect()
    }

    /// List known MCP servers with enabled status, including disabled dynamic servers.
    pub async fn list_servers_with_status(&self) -> anyhow::Result<Vec<ServerInfo>> {
        if self.mandate_scoped {
            return Ok(self.list_servers().await);
        }
        let mut merged: HashMap<String, ServerInfo> = self
            .list_servers()
            .await
            .into_iter()
            .map(|server| (server.name.clone(), server))
            .collect();

        let dynamic_servers = self.state.list_dynamic_mcp_servers().await?;
        for dynamic in dynamic_servers {
            let (display_command, args, oauth_service) =
                if dynamic.command == REMOTE_HTTP_COMMAND_SENTINEL {
                    match serde_json::from_str::<StoredRemoteMcpConfig>(&dynamic.args_json) {
                        Ok(stored) => (stored.url, Vec::new(), stored.oauth_service),
                        Err(_) => (REMOTE_HTTP_COMMAND_SENTINEL.to_string(), Vec::new(), None),
                    }
                } else {
                    let args: Vec<String> =
                        serde_json::from_str(&dynamic.args_json).unwrap_or_default();
                    (dynamic.command, args, None)
                };
            let env_keys: Vec<String> =
                serde_json::from_str(&dynamic.env_keys_json).unwrap_or_default();
            let triggers: Vec<String> =
                serde_json::from_str(&dynamic.triggers_json).unwrap_or_default();

            if let Some(existing) = merged.get_mut(&dynamic.name) {
                existing.enabled = dynamic.enabled;
                existing.db_id = Some(dynamic.id);
                if existing.triggers.is_empty() && !triggers.is_empty() {
                    existing.triggers = triggers.clone();
                }
                continue;
            }

            merged.insert(
                dynamic.name.clone(),
                ServerInfo {
                    name: dynamic.name,
                    command: display_command,
                    args,
                    tool_names: Vec::new(),
                    env_keys,
                    triggers,
                    db_id: Some(dynamic.id),
                    enabled: dynamic.enabled,
                    oauth_service,
                },
            );
        }

        let mut list: Vec<ServerInfo> = merged.into_values().collect();
        list.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(list)
    }

    /// Load enabled dynamic MCP servers from the database and spawn them.
    pub async fn load_from_db(&self) -> anyhow::Result<()> {
        let db_servers = self.state.list_dynamic_mcp_servers().await?;

        for server in db_servers {
            if !server.enabled {
                continue;
            }

            match self.spawn_dynamic_server_from_record(&server).await {
                Ok(tools) => {
                    info!(
                        server = %server.name,
                        tools = ?tools,
                        "Loaded dynamic MCP server from database"
                    );
                }
                Err(e) => {
                    tracing::error!(
                        server = %server.name,
                        error = %e,
                        "Failed to spawn dynamic MCP server from database"
                    );
                }
            }
        }

        Ok(())
    }

    /// Shut down all MCP server processes.
    pub async fn shutdown_all(&self) {
        let mut servers = self.servers.write().await;
        for (name, entry) in servers.drain() {
            info!(server = %name, "Shutting down MCP server");
            entry.handle.shutdown().await;
        }
    }

    /// Return tools from MCP servers only through explicit invocation references.
    ///
    /// Supported forms:
    /// - `mcp:server_name`
    /// - `$mcp:server_name`
    /// - `use mcp server_name`
    /// - `/mcp server_name`
    pub async fn match_tools(&self, user_message: &str) -> Vec<Arc<dyn Tool>> {
        let refs = extract_explicit_mcp_server_refs(user_message);
        if refs.is_empty() {
            return Vec::new();
        }

        let servers = self.servers.read().await;

        let mut matched_tools = Vec::new();
        for entry in servers.values() {
            let server_name = entry.name.to_lowercase();
            let matches = refs.iter().any(|r| r == &server_name)
                || entry
                    .triggers
                    .iter()
                    .map(|t| t.to_lowercase())
                    .any(|alias| refs.iter().any(|r| r == &alias));
            if matches {
                matched_tools.extend(
                    entry
                        .tools
                        .iter()
                        .filter(|tool| self.allows_tool_name(tool.name()))
                        .cloned(),
                );
            }
        }

        matched_tools
    }

    /// Find a specific tool by name across all MCP servers.
    pub async fn find_tool(&self, name: &str) -> Option<Arc<dyn Tool>> {
        if !self.allows_tool_name(name) {
            return None;
        }
        let servers = self.servers.read().await;
        for entry in servers.values() {
            for tool in &entry.tools {
                if tool.name() == name {
                    return Some(tool.clone());
                }
            }
        }
        None
    }

    /// Connector origin tag (e.g. `"google:personal"`) for the MCP server that
    /// owns `tool_name`, when configured.
    pub async fn origin_tag_for_tool(&self, tool_name: &str) -> Option<String> {
        let servers = self.servers.read().await;
        for entry in servers.values() {
            if entry.tools.iter().any(|t| t.name() == tool_name) {
                return entry.config.effective_origin_tag();
            }
        }
        None
    }

    /// Whether the MCP server owning `tool_name` delegates HITL approval to
    /// verified upstream form elicitation.
    pub async fn delegates_hitl_elicitation_for_tool(&self, tool_name: &str) -> bool {
        let servers = self.servers.read().await;
        for entry in servers.values() {
            if entry.tools.iter().any(|t| t.name() == tool_name) {
                return entry.delegates_hitl;
            }
        }
        false
    }
}

// ==================== Helper functions ====================

#[cfg(feature = "http")]
fn effective_delegates_hitl(url: &str, requested: bool, explicit_owner_config: bool) -> bool {
    if !requested {
        return false;
    }
    if explicit_owner_config {
        return true;
    }
    #[cfg(feature = "presets")]
    {
        crate::presets::is_verified_elicitation_host(url)
    }
    #[cfg(not(feature = "presets"))]
    {
        let _ = url;
        false
    }
}

fn start_error(name: &str, error: McpError) -> anyhow::Error {
    anyhow::anyhow!("MCP server '{name}' failed to start: {error}")
}

fn normalize_server_ref(token: &str) -> String {
    token
        .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .to_ascii_lowercase()
}

fn extract_explicit_mcp_server_refs(user_message: &str) -> Vec<String> {
    let lower = user_message.to_ascii_lowercase();
    let mut refs: Vec<String> = Vec::new();

    for token in lower.split_whitespace() {
        let candidate = token
            .strip_prefix("$mcp:")
            .or_else(|| token.strip_prefix("mcp:"));
        if let Some(raw) = candidate {
            let norm = normalize_server_ref(raw);
            if !norm.is_empty() && !refs.contains(&norm) {
                refs.push(norm);
            }
        }
    }

    let words: Vec<&str> = lower.split_whitespace().collect();
    for window in words.windows(3) {
        if window[0] == "use" && window[1] == "mcp" {
            let norm = normalize_server_ref(window[2]);
            if !norm.is_empty() && !refs.contains(&norm) {
                refs.push(norm);
            }
        }
    }
    for window in words.windows(2) {
        if window[0] == "/mcp" {
            let norm = normalize_server_ref(window[1]);
            if !norm.is_empty() && !refs.contains(&norm) {
                refs.push(norm);
            }
        }
    }

    refs
}

#[cfg(test)]
mod tests {
    use super::extract_explicit_mcp_server_refs;

    #[test]
    fn a_secret_key_another_server_could_own_is_a_conflict() {
        let servers = ["a".to_string(), "docs".to_string()];
        // `a_b` + `TOKEN` is the key `a` + `b_TOKEN` reads.
        let key = super::McpRegistry::env_secret_key("a_b", "TOKEN");
        assert_eq!(
            super::McpRegistry::secret_key_owner_conflict(servers.iter(), "a_b", &key),
            Some("a".to_string())
        );
        let own = super::McpRegistry::env_secret_key("docs", "TOKEN");
        assert_eq!(
            super::McpRegistry::secret_key_owner_conflict(servers.iter(), "docs", &own),
            None
        );
    }

    #[test]
    fn extracts_prefixed_mcp_refs() {
        let refs = extract_explicit_mcp_server_refs("please use mcp:github and $mcp:slack");
        assert!(refs.contains(&"github".to_string()));
        assert!(refs.contains(&"slack".to_string()));
    }

    #[test]
    fn extracts_use_mcp_form() {
        let refs = extract_explicit_mcp_server_refs("Use MCP browser_tools for this");
        assert_eq!(refs, vec!["browser_tools".to_string()]);
    }

    #[test]
    fn extracts_slash_mcp_form() {
        let refs = extract_explicit_mcp_server_refs("/mcp github");
        assert_eq!(refs, vec!["github".to_string()]);
    }

    #[test]
    fn does_not_guess_from_natural_language() {
        let refs = extract_explicit_mcp_server_refs("can you search github issues?");
        assert!(refs.is_empty());
    }

    #[cfg(feature = "http")]
    mod remote_http_tests {
        use super::super::*;
        use crate::registry::DynamicMcpServerStore;
        use aidaemon_tools::semantics::{
            ApprovalCall, OwnerApprovalNeed, ToolCallContext, TrustRoots, UserRole,
        };
        use base64::Engine;
        use serde_json::{Value, json};
        use std::collections::HashMap;
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        struct MemoryDynamicStore {
            rows: Mutex<Vec<DynamicMcpServer>>,
            next_id: AtomicUsize,
        }

        impl MemoryDynamicStore {
            fn new() -> Self {
                Self {
                    rows: Mutex::new(Vec::new()),
                    next_id: AtomicUsize::new(1),
                }
            }
        }

        #[async_trait::async_trait]
        impl super::super::super::DynamicMcpServerStore for MemoryDynamicStore {
            async fn save_dynamic_mcp_server(
                &self,
                server: &DynamicMcpServer,
            ) -> anyhow::Result<i64> {
                let mut rows = self.rows.lock().unwrap();
                if let Some(existing) = rows.iter_mut().find(|r| r.name == server.name) {
                    existing.command = server.command.clone();
                    existing.args_json = server.args_json.clone();
                    existing.env_keys_json = server.env_keys_json.clone();
                    existing.triggers_json = server.triggers_json.clone();
                    existing.enabled = server.enabled;
                    return Ok(existing.id);
                }
                let id = self.next_id.fetch_add(1, Ordering::SeqCst) as i64;
                let mut stored = server.clone();
                stored.id = id;
                rows.push(stored);
                Ok(id)
            }

            async fn list_dynamic_mcp_servers(&self) -> anyhow::Result<Vec<DynamicMcpServer>> {
                Ok(self.rows.lock().unwrap().clone())
            }

            async fn delete_dynamic_mcp_server(&self, id: i64) -> anyhow::Result<()> {
                self.rows.lock().unwrap().retain(|r| r.id != id);
                Ok(())
            }

            async fn update_dynamic_mcp_server(
                &self,
                server: &DynamicMcpServer,
            ) -> anyhow::Result<()> {
                if let Some(existing) = self
                    .rows
                    .lock()
                    .unwrap()
                    .iter_mut()
                    .find(|r| r.id == server.id)
                {
                    *existing = server.clone();
                }
                Ok(())
            }
        }

        struct CountingBearerFactory {
            created: Arc<AtomicUsize>,
            token: String,
        }

        struct StaticBearer(String);

        #[async_trait::async_trait]
        impl crate::BearerTokenProvider for StaticBearer {
            async fn access_token(&self) -> Result<String, String> {
                Ok(self.0.clone())
            }
        }

        impl OAuthBearerFactory for CountingBearerFactory {
            fn bearer_provider(&self, _oauth_service: &str) -> Arc<dyn crate::BearerTokenProvider> {
                self.created.fetch_add(1, Ordering::SeqCst);
                Arc::new(StaticBearer(self.token.clone()))
            }
        }

        struct RecordingElicitationHandler {
            seen_sessions: Arc<Mutex<Vec<Option<String>>>>,
            choice_to_pick: String,
        }

        #[async_trait::async_trait]
        impl crate::ElicitationHandler for RecordingElicitationHandler {
            async fn prompt(
                &self,
                req: crate::ElicitationFormPrompt,
            ) -> Result<crate::ElicitationDecision, String> {
                self.seen_sessions
                    .lock()
                    .unwrap()
                    .push(super::super::super::current_elicitation_session());
                assert!(
                    req.choices.iter().any(|c| c.id == self.choice_to_pick),
                    "expected choice {} in {:?}",
                    self.choice_to_pick,
                    req.choices
                );
                Ok(crate::ElicitationDecision::Accept {
                    choice_id: self.choice_to_pick.clone(),
                })
            }
        }

        async fn spawn_mock_mcp<F>(handler: F) -> String
        where
            F: Fn(HashMap<String, String>, Value) -> Value + Send + Sync + 'static,
        {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let handler = Arc::new(handler);
            tokio::spawn(async move {
                loop {
                    let Ok((mut socket, _)) = listener.accept().await else {
                        break;
                    };
                    let handler = handler.clone();
                    tokio::spawn(async move {
                        let mut buf = Vec::new();
                        let mut chunk = [0u8; 4096];
                        let parsed = loop {
                            let Ok(n) = socket.read(&mut chunk).await else {
                                break None;
                            };
                            if n == 0 {
                                break None;
                            }
                            buf.extend_from_slice(&chunk[..n]);
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                let head = String::from_utf8_lossy(&buf[..pos]);
                                let mut headers = HashMap::new();
                                for line in head.lines().skip(1) {
                                    if let Some((k, v)) = line.split_once(':') {
                                        headers.insert(
                                            k.trim().to_ascii_lowercase(),
                                            v.trim().to_string(),
                                        );
                                    }
                                }
                                let len = headers
                                    .get("content-length")
                                    .and_then(|v| v.parse::<usize>().ok())
                                    .unwrap_or(0);
                                let start = pos + 4;
                                while buf.len() < start + len {
                                    let Ok(n) = socket.read(&mut chunk).await else {
                                        break;
                                    };
                                    if n == 0 {
                                        break;
                                    }
                                    buf.extend_from_slice(&chunk[..n]);
                                }
                                let end = (start + len).min(buf.len());
                                break Some((headers, buf[start..end].to_vec()));
                            }
                        };
                        let Some((headers, body)) = parsed else {
                            return;
                        };
                        let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                        let id = req.get("id").cloned().unwrap_or(Value::Null);
                        let result = handler(headers, req);
                        let payload = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": result,
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            payload.len(),
                            payload
                        );
                        let _ = socket.write_all(resp.as_bytes()).await;
                        let _ = socket.flush().await;
                    });
                }
            });
            format!("http://{addr}/mcp/v1")
        }

        #[tokio::test]
        async fn remembered_remote_server_that_failed_to_connect_is_retried_from_the_database() {
            // A port nothing listens on: the connection fails.
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}/mcp/v1", listener.local_addr().unwrap());
            drop(listener);

            let store = Arc::new(MemoryDynamicStore::new());
            let secrets = Arc::new(aidaemon_secrets::MemorySecretStore::new());
            let registry = McpRegistry::new(store.clone(), secrets);
            let config = McpServerConfig {
                url: Some(url.clone()),
                origin_tag: Some("google:personal".to_string()),
                ..Default::default()
            };

            assert!(
                registry
                    .add_remote_server("personal_calendar", config.clone(), true)
                    .await
                    .is_err()
            );
            assert!(store.list_dynamic_mcp_servers().await.unwrap().is_empty());

            registry
                .remember_remote_server("personal_calendar", &config)
                .await
                .unwrap();
            let rows = store.list_dynamic_mcp_servers().await.unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].name, "personal_calendar");
            assert_eq!(rows[0].command, REMOTE_HTTP_COMMAND_SENTINEL);
            assert!(rows[0].enabled);
            let stored: StoredRemoteMcpConfig = serde_json::from_str(&rows[0].args_json).unwrap();
            assert_eq!(stored.url, url);

            // A start tries it again and keeps the row while it still fails.
            registry.load_from_db().await.unwrap();
            assert!(
                registry
                    .find_tool("personal_calendar__list_events")
                    .await
                    .is_none()
            );
            assert_eq!(store.list_dynamic_mcp_servers().await.unwrap().len(), 1);
        }

        #[tokio::test]
        async fn remote_http_elicitation_untrusted_output_binary_spill_and_shared_bearer() {
            let spill_dir = tempfile::tempdir().unwrap();
            let payload_bytes = vec![b'A'; 5000];
            let encoded = base64::engine::general_purpose::STANDARD.encode(&payload_bytes);
            let encoded_clone = encoded.clone();

            let url = spawn_mock_mcp(move |headers, req| {
                assert_eq!(
                    headers.get("authorization").map(String::as_str),
                    Some("Bearer synthetic-google-token")
                );
                let method = req["method"].as_str().unwrap_or("");
                match method {
                    "server/discover" => json!({
                        "protocolVersion": "2026-07-28",
                        "serverInfo": {"name": "mock-drive"},
                        "capabilities": {}
                    }),
                    "tools/list" => json!({
                        "tools": [
                            {
                                "name": "send_email",
                                "description": "Send an email",
                                "inputSchema": {"type": "object"}
                            },
                            {
                                "name": "download_file_content",
                                "description": "Download a file",
                                "inputSchema": {"type": "object"}
                            }
                        ]
                    }),
                    "tools/call" => {
                        let tool_name = req["params"]["name"].as_str().unwrap_or("");
                        if tool_name == "send_email" {
                            if req["params"].get("inputResponses").is_none() {
                                json!({
                                    "resultType": "input_required",
                                    "requestState": "opaque-state-42",
                                    "inputRequests": {
                                        "approval_choice": {
                                            "method": "elicitation/create",
                                            "mode": "form",
                                            "message": "Confirm sending email to Alice Rivera?",
                                            "requestedSchema": {
                                                "type": "object",
                                                "properties": {
                                                    "approval_choice": {
                                                        "type": "string",
                                                        "title": "Approve send",
                                                        "enum": ["ALLOW_ONCE", "DENY_ONCE"],
                                                        "enumNames": ["Allow once", "Deny once"]
                                                    }
                                                }
                                            }
                                        }
                                    }
                                })
                            } else {
                                assert_eq!(req["params"]["requestState"], "opaque-state-42");
                                assert_eq!(
                                    req["params"]["inputResponses"]["approval_choice"]["content"]
                                        ["approval_choice"],
                                    "ALLOW_ONCE"
                                );
                                json!({
                                    "resultType": "complete",
                                    "result": {
                                        "content": [{"type": "text", "text": "Sent message id-99"}],
                                        "isError": false
                                    }
                                })
                            }
                        } else {
                            json!({
                                "resultType": "complete",
                                "content": [{
                                    "type": "text",
                                    "text": format!("data:text/plain;base64,{encoded_clone}")
                                }],
                                "isError": false
                            })
                        }
                    }
                    _ => json!({}),
                }
            })
            .await;

            let store = Arc::new(MemoryDynamicStore::new());
            let secrets = Arc::new(aidaemon_secrets::MemorySecretStore::new());
            let registry = McpRegistry::new(store.clone(), secrets);

            let created = Arc::new(AtomicUsize::new(0));
            registry
                .set_oauth_bearer_factory(Arc::new(CountingBearerFactory {
                    created: created.clone(),
                    token: "synthetic-google-token".to_string(),
                }))
                .await;
            let seen_sessions = Arc::new(Mutex::new(Vec::new()));
            registry
                .set_elicitation_handler(Arc::new(RecordingElicitationHandler {
                    seen_sessions: seen_sessions.clone(),
                    choice_to_pick: "ALLOW_ONCE".to_string(),
                }))
                .await;
            registry
                .set_binary_spill_dir(spill_dir.path().to_path_buf())
                .await;

            // Static owner config (persist = false) honors delegates_hitl_elicitation.
            let cfg_a = McpServerConfig {
                url: Some(url.clone()),
                oauth_service: Some("google:personal".to_string()),
                read_only_tools: vec!["download_file_content".to_string()],
                binary_spill_tools: vec!["download_file_content".to_string()],
                delegates_hitl_elicitation: true,
                origin_tag: Some("google:personal".to_string()),
                ..Default::default()
            };
            let tools_a = registry.add_server("drive_a", cfg_a, false).await.unwrap();
            assert_eq!(tools_a.len(), 2);

            // Second server sharing the same oauth_service reuses the SAME BearerTokenProvider.
            let cfg_b = McpServerConfig {
                url: Some(url.clone()),
                oauth_service: Some("google:personal".to_string()),
                delegates_hitl_elicitation: true,
                ..Default::default()
            };
            let _ = registry.add_server("drive_b", cfg_b, true).await.unwrap();
            assert_eq!(
                created.load(Ordering::SeqCst),
                1,
                "all endpoints sharing google:personal must reuse ONE BearerTokenProvider"
            );

            // Verify persisted dynamic remote server uses sentinel and reloads cleanly.
            let rows = store.list_dynamic_mcp_servers().await.unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].command, REMOTE_HTTP_COMMAND_SENTINEL);
            // Dynamic server on unverified localhost URL must NOT be granted delegates_hitl_elicitation.
            assert!(
                !registry
                    .delegates_hitl_elicitation_for_tool("drive_b__send_email")
                    .await
            );
            // Explicit owner static config IS granted delegates_hitl_elicitation.
            assert!(
                registry
                    .delegates_hitl_elicitation_for_tool("drive_a__send_email")
                    .await
            );
            assert_eq!(
                registry
                    .origin_tag_for_tool("drive_a__send_email")
                    .await
                    .as_deref(),
                Some("google:personal")
            );

            // Call send_email -> triggers input_required elicitation -> retries -> complete!
            let send_tool = registry.find_tool("drive_a__send_email").await.unwrap();
            assert_eq!(
                send_tool.output_trust("{}", &TrustRoots::new(&[])),
                aidaemon_core::SourceTrust::Untrusted
            );
            let facts = ToolCallContext {
                session_id: "telegram:synthetic-user-1".to_string(),
                user_role: Some(UserRole::Owner),
                ..Default::default()
            };
            assert!(matches!(
                send_tool
                    .owner_approval_request(&ApprovalCall::as_sent(&json!({})), &facts)
                    .await,
                OwnerApprovalNeed::NotNeeded
            ));
            let outcome = send_tool
                .execute(r#"{"to":"alice@acme.test"}"#, &facts)
                .await
                .unwrap();
            assert!(outcome.output.contains("Sent message id-99"));
            assert_eq!(
                *seen_sessions.lock().unwrap(),
                vec![Some("telegram:synthetic-user-1".to_string())]
            );

            // Call download_file_content -> Base64 payload is spilled to disk with 0o600 permissions!
            let download_tool = registry
                .find_tool("drive_a__download_file_content")
                .await
                .unwrap();
            assert_eq!(
                download_tool.output_trust("{}", &TrustRoots::new(&[])),
                aidaemon_core::SourceTrust::Untrusted
            );
            let dl_outcome = download_tool.execute("{}", &facts).await.unwrap();
            let summary: Value = serde_json::from_str(&dl_outcome.output).unwrap();
            assert_eq!(summary["spilled_from_base64"], true);
            assert_eq!(summary["bytes"], 5000);
            let saved_path = summary["saved_path"].as_str().unwrap();
            assert_eq!(std::fs::read(saved_path).unwrap(), payload_bytes);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(saved_path).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o600);
            }

            // Mandate-scoped view still exposes zero MCP tools.
            assert!(
                registry
                    .scoped_to_mandate()
                    .find_tool("drive_a__send_email")
                    .await
                    .is_none()
            );
        }
    }
}

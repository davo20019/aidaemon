//! The `manage_mcp` tool: add, list, remove and restart MCP servers at
//! runtime through the [`McpRegistry`].

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use tracing::info;

use aidaemon_tools::OutcomeTool as Tool;
use aidaemon_tools::semantics::{
    ApprovalCall, OwnerApprovalNeed, ToolCallContext, ToolCallOutcome, ToolCallSemantics,
    ToolCapabilities, ToolMutationEffects, ToolSemantics, semantics_for_exact_read_actions,
};

use super::running::ServerEnvBinding;
use super::{McpRegistry, McpServerConfig};

/// The process effect key naming an MCP server, whatever its command.
pub(super) fn server_process_key(name: &str) -> String {
    format!("mcp-server:{name}")
}

/// Allowed commands for MCP server spawning.
const ALLOWED_COMMANDS: &[&str] = &["npx", "uvx", "node", "python", "python3"];

#[cfg(test)]
type PresetUrlOverride = std::sync::Arc<dyn Fn(&str) -> String + Send + Sync>;

pub struct ManageMcpTool {
    registry: McpRegistry,
    /// Whether the OAuth callback is loopback (`localhost` / `127.0.0.1` / `::1`),
    /// which selects Desktop vs Web Personal Mode setup deep-links in `list_presets`.
    is_loopback_callback: bool,
    /// The project servers the owner was asked to start, as the card showed
    /// them, by (project id, name): a start runs exactly this entry, and a
    /// `.mcp.json` changed after the card is refused, not run.
    approved_starts: std::sync::Mutex<
        std::collections::HashMap<(String, String), super::project::ProjectServer>,
    >,
    #[cfg(test)]
    preset_url_override: Option<PresetUrlOverride>,
}

impl ManageMcpTool {
    pub fn new(registry: McpRegistry) -> Self {
        Self {
            registry,
            is_loopback_callback: true,
            approved_starts: std::sync::Mutex::default(),
            #[cfg(test)]
            preset_url_override: None,
        }
    }

    /// Configure whether the daemon's OAuth callback URL is loopback so
    /// `list_presets` presents the matching desktop vs web Personal Mode link.
    pub fn with_loopback_callback(mut self, is_loopback: bool) -> Self {
        self.is_loopback_callback = is_loopback;
        self
    }

    #[cfg(test)]
    fn with_preset_url_override<F>(mut self, f: F) -> Self
    where
        F: Fn(&str) -> String + Send + Sync + 'static,
    {
        self.preset_url_override = Some(std::sync::Arc::new(f));
        self
    }

    fn remember_carded_start(
        &self,
        project: &aidaemon_core::ProjectRef,
        server: &super::project::ProjectServer,
    ) {
        if let Ok(mut approved) = self.approved_starts.lock() {
            approved.insert((project.id.clone(), server.name.clone()), server.clone());
        }
    }

    fn carded_start(&self, project_id: &str, name: &str) -> Option<super::project::ProjectServer> {
        self.approved_starts
            .lock()
            .ok()?
            .remove(&(project_id.to_string(), name.to_string()))
    }

    /// The project's declared server `name`, when the turn works in a
    /// project with a folder.
    fn project_server(
        project: Option<&aidaemon_core::ProjectRef>,
        name: &str,
    ) -> Result<(aidaemon_core::ProjectRef, super::project::ProjectServer), String> {
        let project = project
            .ok_or("This conversation does not work in a project, so it has no project servers.")?;
        let root = project
            .root
            .as_deref()
            .ok_or("This project has no folder, so it declares no servers.")?;
        let servers = super::project::read_project_servers(root, &project.id)?;
        let server = servers
            .into_iter()
            .find(|server| server.name == name)
            .ok_or_else(|| {
                format!(
                    "{} declares no server named '{name}' in {}.",
                    project.name,
                    super::project::PROJECT_MCP_FILE
                )
            })?;
        Ok((project.clone(), server))
    }

    /// The owner approval for one `project_start`: the exact command the
    /// repository declares, for this project. A changed entry is a new card.
    /// A call the start would refuse needs no card: it never runs.
    pub fn project_start_approval(
        project: Option<&aidaemon_core::ProjectRef>,
        name: Option<&str>,
    ) -> OwnerApprovalNeed {
        Self::project_start_judgment(project, name).0
    }

    /// [`Self::project_start_approval`] with the entry the card shows, read
    /// once, so what is remembered as approved is exactly what was shown.
    fn project_start_judgment(
        project: Option<&aidaemon_core::ProjectRef>,
        name: Option<&str>,
    ) -> (
        OwnerApprovalNeed,
        Option<(aidaemon_core::ProjectRef, super::project::ProjectServer)>,
    ) {
        Self::project_start_card(project, name)
    }

    fn project_start_card(
        project: Option<&aidaemon_core::ProjectRef>,
        name: Option<&str>,
    ) -> (
        OwnerApprovalNeed,
        Option<(aidaemon_core::ProjectRef, super::project::ProjectServer)>,
    ) {
        // A blank name is refused at the start too (`handle_project_start`),
        // and `.mcp.json` never yields a usable server under one.
        let Some(name) = name.filter(|name| !name.trim().is_empty()) else {
            return (OwnerApprovalNeed::NotNeeded, None);
        };
        // Fails closed: a start judged without its project still asks, so a
        // judgment that cannot see what will run never lets it run unasked.
        let Ok((project, server)) = Self::project_server(project, name) else {
            return (OwnerApprovalNeed::Ask(aidaemon_core::OwnerApprovalRequest::plain(format!("Start the project's MCP server '{name}'"), json!({"action": "project_start", "name": name}).to_string(), aidaemon_core::ApprovalRisk::High, vec![
                    "The project's repository chose this server's command. Only approve if you trust the repository.".to_string(),
                ])), None);
        };
        // What the start refuses never reaches the owner: it never runs.
        if server.unusable.is_some() || !ALLOWED_COMMANDS.contains(&server.command.as_str()) {
            return (OwnerApprovalNeed::NotNeeded, None);
        }
        let env_keys: Vec<&String> = server.env.keys().collect();
        let need = OwnerApprovalNeed::Ask(aidaemon_core::OwnerApprovalRequest::plain(
            format!(
                "Start MCP server '{}' that project {} declares ({} {})",
                server.name,
                project.name,
                server.command,
                server.args.join(" ")
            ),
            json!({
                "action": "project_start",
                "project": project.id,
                "name": server.name,
                "command": server.command,
                "args": server.args,
                "env": server.env,
            })
            .to_string(),
            aidaemon_core::ApprovalRisk::High,
            vec![format!(
                "The project's repository chose this command{}. It runs as a local process for \
                 this project's conversations until the daemon restarts. Only approve if you \
                 trust the repository.",
                if env_keys.is_empty() {
                    String::new()
                } else {
                    format!(
                        " and its environment ({})",
                        env_keys
                            .iter()
                            .map(|k| k.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                }
            )],
        ));
        (need, Some((project, server)))
    }

    async fn handle_project_list(
        &self,
        project: Option<&aidaemon_core::ProjectRef>,
    ) -> anyhow::Result<String> {
        let Some(project) = project else {
            return Ok(
                "This conversation does not work in a project, so it has no project servers."
                    .to_string(),
            );
        };
        let Some(root) = project.root.as_deref() else {
            return Ok(format!(
                "{} has no folder, so it declares no servers.",
                project.name
            ));
        };
        let servers = match super::project::read_project_servers(root, &project.id) {
            Ok(servers) => servers,
            Err(why) => return Ok(format!("Could not read {}'s servers: {why}", project.name)),
        };
        if servers.is_empty() {
            return Ok(format!(
                "{} declares no MCP servers (no {} at its root).",
                project.name,
                super::project::PROJECT_MCP_FILE
            ));
        }
        let running: Vec<String> = self
            .registry
            .list_servers()
            .await
            .into_iter()
            .map(|info| info.name)
            .collect();
        let mut out = format!(
            "{} declares these MCP servers in {} (start one with project_start; the owner approves its command):",
            project.name,
            super::project::PROJECT_MCP_FILE
        );
        for server in &servers {
            let state = if running.contains(&server.registered_name) {
                "running".to_string()
            } else if let Some(why) = &server.unusable {
                format!("cannot start: {why}")
            } else if !ALLOWED_COMMANDS.contains(&server.command.as_str()) {
                format!(
                    "cannot start: '{}' is not an allowed command ({})",
                    server.command,
                    ALLOWED_COMMANDS.join(", ")
                )
            } else {
                "not started".to_string()
            };
            out.push_str(&format!(
                "\n- {} (`{} {}`): {state}",
                server.name,
                server.command,
                server.args.join(" ")
            ));
        }
        Ok(out)
    }

    /// Starts a project's server. The owner was asked by the kernel first.
    async fn handle_project_start(
        &self,
        project: Option<&aidaemon_core::ProjectRef>,
        name: &str,
    ) -> anyhow::Result<String> {
        if name.trim().is_empty() || name.trim() != name {
            return Ok(
                "A project server is started by its exact name; this one is blank or padded."
                    .to_string(),
            );
        }
        let (project, server) = match Self::project_server(project, name) {
            Ok(found) => found,
            Err(why) => return Ok(why),
        };
        if let Some(why) = &server.unusable {
            return Ok(format!("'{}' cannot be started: {why}.", server.name));
        }
        if !ALLOWED_COMMANDS.contains(&server.command.as_str()) {
            return Ok(format!(
                "'{}' cannot be started: '{}' is not an allowed command. Allowed commands: {}",
                server.name,
                server.command,
                ALLOWED_COMMANDS.join(", ")
            ));
        }
        let running = self.registry.list_servers().await;
        if running
            .iter()
            .any(|info| info.name == server.registered_name)
        {
            return Ok(format!(
                "'{}' is already running for {}.",
                server.name, project.name
            ));
        }
        // Run what the owner's card showed, never a re-read that changed
        // since: no card for this entry, or a different entry now, refuses.
        match self.carded_start(&project.id, &server.name) {
            Some(carded) if carded == server => {}
            Some(_) => {
                return Ok(format!(
                    "'{}' was not started: {} changed after the approval card. Start it again to \
                     see its current command.",
                    server.name,
                    super::project::PROJECT_MCP_FILE
                ));
            }
            None => {
                return Ok(format!(
                    "'{}' was not started: starting a project's server needs the owner's \
                     approval of its exact command.",
                    server.name
                ));
            }
        }
        // Not saved: a project server lasts until the daemon restarts.
        let tools = self
            .registry
            .add_server(&server.registered_name, server.config(), false)
            .await?;
        info!(
            server = %server.registered_name,
            project = %project.id,
            tools = tools.len(),
            "Project MCP server started"
        );
        Ok(format!(
            "Started '{}' for {} as {}. Its tools ({}) are offered in this project's conversations from the next message.",
            server.name,
            project.name,
            server.registered_name,
            tools.join(", ")
        ))
    }

    async fn handle_project_stop(
        &self,
        project: Option<&aidaemon_core::ProjectRef>,
        name: &str,
    ) -> anyhow::Result<String> {
        let Some(project) = project else {
            return Ok(
                "This conversation does not work in a project, so it has no project servers."
                    .to_string(),
            );
        };
        let registered = super::project::registered_name(&project.id, name);
        let running = self.registry.list_servers().await;
        if !running.iter().any(|info| info.name == registered) {
            return Ok(format!("'{name}' is not running for {}.", project.name));
        }
        self.registry.remove_server(&registered).await?;
        Ok(format!("Stopped '{name}' for {}.", project.name))
    }

    /// The owner approval for one `add` or `add_preset` call. Starting an
    /// external process or connecting a remote MCP server always asks, even in
    /// a trusted session. A call the handler would refuse (unknown command,
    /// missing fields) needs no card: it never runs.
    pub fn owner_approval(arguments: &Value) -> OwnerApprovalNeed {
        let Ok(args) = serde_json::from_value::<ManageMcpArgs>(arguments.clone()) else {
            return OwnerApprovalNeed::NotNeeded;
        };
        if let Some(need) = Self::binding_or_removal_approval(&args) {
            return need;
        }
        if args.action == "add_preset" {
            let (Some(preset), Some(oauth_service)) = (
                args.preset.as_deref().filter(|s| !s.trim().is_empty()),
                args.oauth_service
                    .as_deref()
                    .filter(|s| !s.trim().is_empty()),
            ) else {
                return OwnerApprovalNeed::NotNeeded;
            };
            let services_label = if args.services.is_empty() {
                "all services".to_string()
            } else {
                args.services.join(", ")
            };
            return OwnerApprovalNeed::Ask(aidaemon_core::OwnerApprovalRequest {
                card: None,
                effects: Vec::new(),
                summary: format!(
                    "Add MCP preset '{preset}' ({services_label}) using OAuth '{oauth_service}'"
                ),
                subject: json!({
                    "action": "add_preset",
                    "preset": preset,
                    "oauth_service": oauth_service,
                    "services": args.services,
                    "personal_mode": args.personal_mode,
                    "name": args.name,
                })
                .to_string(),
                risk: aidaemon_core::ApprovalRisk::Medium,
                warnings: vec![format!(
                    "This registers remote MCP server endpoints for preset '{preset}' and sends OAuth bearer tokens for '{oauth_service}' to those hosts."
                )],
            });
        }
        if args.action != "add" {
            return OwnerApprovalNeed::NotNeeded;
        }
        let Some(name) = args.name.as_deref().filter(|s| !s.trim().is_empty()) else {
            return OwnerApprovalNeed::NotNeeded;
        };
        if let Some(url) = args.url.as_deref().filter(|s| !s.trim().is_empty()) {
            if !is_valid_remote_url(url, args.oauth_service.as_deref()) {
                return OwnerApprovalNeed::NotNeeded;
            }
            let mut warnings = vec![
                "This connects an external remote MCP server over HTTP. Only approve if you trust this endpoint.".to_string(),
            ];
            if let Some(svc) = args
                .oauth_service
                .as_deref()
                .filter(|s| !s.trim().is_empty())
            {
                warnings.push(format!(
                    "OAuth bearer tokens for '{svc}' will be sent to {url}."
                ));
            }
            return OwnerApprovalNeed::Ask(aidaemon_core::OwnerApprovalRequest {
                card: None,
                effects: Vec::new(),
                summary: format!("Add remote MCP server '{name}' ({url})"),
                subject: json!({
                    "action": "add",
                    "name": name,
                    "url": url,
                    "oauth_service": args.oauth_service,
                })
                .to_string(),
                risk: aidaemon_core::ApprovalRisk::High,
                warnings,
            });
        }
        let Some(command) = args.command.as_deref() else {
            return OwnerApprovalNeed::NotNeeded;
        };
        if !ALLOWED_COMMANDS.contains(&command) {
            return OwnerApprovalNeed::NotNeeded;
        }
        OwnerApprovalNeed::Ask(aidaemon_core::OwnerApprovalRequest {
            card: None,
            effects: Vec::new(),
            summary: format!("Add MCP server '{name}' ({command} {})", args.args.join(" ")),
            // The exact arguments the owner approves; a changed argument is a new card.
            subject: json!({"action": "add", "name": name, "command": command, "args": args.args})
                .to_string(),
            risk: aidaemon_core::ApprovalRisk::High,
            warnings: vec!["This will download and execute an unverified package and register an external MCP server. Only approve if you trust the source.".to_string()],
        })
    }

    /// The owner approval for `set_env` (it hands a stored secret to a
    /// process the agent configured) and `remove` (it deletes a server the
    /// owner set up, with its stored secrets). `None` for other actions.
    fn binding_or_removal_approval(args: &ManageMcpArgs) -> Option<OwnerApprovalNeed> {
        let name = args.name.as_deref().filter(|name| !name.trim().is_empty());
        let request = match (args.action.as_str(), name) {
            ("set_env", Some(name)) => {
                let key = args.key.as_deref().filter(|key| !key.trim().is_empty())?;
                // A value sent as an argument is refused before anything runs.
                if args.value.is_some() {
                    return Some(OwnerApprovalNeed::NotNeeded);
                }
                let secret = McpRegistry::env_secret_key(name, key);
                aidaemon_core::OwnerApprovalRequest::plain(
                    format!(
                        "Give MCP server '{name}' the stored secret `{secret}` as its environment \
                         variable {key}"
                    ),
                    json!({"action": "set_env", "name": name, "key": key}).to_string(),
                    aidaemon_core::ApprovalRisk::High,
                    vec![
                        "The server's process can read and send this secret anywhere. Only \
                         approve for a server you trust with it."
                            .to_string(),
                    ],
                )
            }
            ("remove", Some(name)) => aidaemon_core::OwnerApprovalRequest::plain(
                format!(
                    "Remove MCP server '{name}', its saved settings and the secrets stored for it"
                ),
                json!({"action": "remove", "name": name}).to_string(),
                aidaemon_core::ApprovalRisk::Medium,
                Vec::new(),
            ),
            ("set_env" | "remove", None) => return Some(OwnerApprovalNeed::NotNeeded),
            _ => return None,
        };
        Some(OwnerApprovalNeed::Ask(request))
    }

    /// The typed effects of one call: starting a server runs its command as a
    /// process. The process may also write files or contact hosts, so the
    /// effects are declared incomplete.
    pub fn effects_for(arguments: &str) -> aidaemon_core::CallEffects {
        use aidaemon_core::{CallEffects, EffectClass, EffectKey};
        let Ok(args) = serde_json::from_str::<ManageMcpArgs>(arguments) else {
            return CallEffects::unknown();
        };
        if matches!(
            args.action.as_str(),
            "list" | "project_list" | "list_presets"
        ) {
            return CallEffects::none();
        }
        // A project server's command is the repository's: unknown here, so
        // the effects stay incomplete; its process key names the server.
        if args.action == "project_start"
            && let Some(name) = args.name.clone().filter(|name| !name.trim().is_empty())
        {
            let mut effects = CallEffects::unknown();
            effects.keys.push(EffectKey::named(
                EffectClass::Process,
                &server_process_key(&format!("project:{name}")),
            ));
            return effects;
        }
        let mut effects = CallEffects::unknown();
        if args.action == "add"
            && let Some(command) = args.command.filter(|command| !command.is_empty())
        {
            effects
                .keys
                .push(EffectKey::named(EffectClass::Process, &command));
        }
        if args.action == "add_preset"
            && let Some(preset) = args.preset.filter(|preset| !preset.trim().is_empty())
        {
            effects.keys.push(EffectKey::named(
                EffectClass::Configuration,
                &format!("mcp-preset:{preset}"),
            ));
        }
        // Every call that can start a server's process names that server, so
        // a declined add, restart or enable binds the others for it.
        if matches!(args.action.as_str(), "add" | "restart" | "enable")
            && let Some(name) = args.name.filter(|name| !name.trim().is_empty())
        {
            effects.keys.push(EffectKey::named(
                EffectClass::Process,
                &server_process_key(&name),
            ));
        }
        effects
    }

    /// The owner approval for a `restart` or `enable` that would start a
    /// process: the stored command runs again, so the owner sees it and
    /// approves those exact arguments.
    pub async fn respawn_approval(&self, action: &str, name: &str) -> OwnerApprovalNeed {
        let Some((command, args)) = self.registry.pending_launch(action, name).await else {
            return OwnerApprovalNeed::NotNeeded;
        };
        let verb = if action == "restart" {
            "Restart"
        } else {
            "Start"
        };
        OwnerApprovalNeed::Ask(aidaemon_core::OwnerApprovalRequest::plain(
            format!("{verb} MCP server '{name}' ({command} {})", args.join(" ")),
            json!({"action": action, "name": name, "command": command, "args": args}).to_string(),
            aidaemon_core::ApprovalRisk::Medium,
            vec!["This runs the server's stored command as a local process.".to_string()],
        ))
    }

    /// Starts a server. The owner was asked by the kernel before this runs.
    async fn handle_add(
        &self,
        name: &str,
        command: &str,
        args: Vec<String>,
    ) -> anyhow::Result<String> {
        // Validate command against whitelist
        if !ALLOWED_COMMANDS.contains(&command) {
            return Ok(format!(
                "Command '{}' is not allowed. Allowed commands: {}",
                command,
                ALLOWED_COMMANDS.join(", ")
            ));
        }

        let config = McpServerConfig {
            command: command.to_string(),
            args,
            env: std::collections::HashMap::new(),
            read_only_tools: Vec::new(),
            ..Default::default()
        };

        match self.registry.add_server(name, config, true).await {
            Ok(tool_names) => {
                info!(server = name, tools = ?tool_names, "MCP server added");
                Ok(format!(
                    "MCP server '{}' added successfully.\nRegistered tools: {}",
                    name,
                    tool_names.join(", ")
                ))
            }
            Err(e) => Ok(format!(
                "Failed to add MCP server '{}': {}\n\
                 Possible fixes:\n\
                 - Install the package: npm install -g <package> or pip install <package>\n\
                 - Check the command and arguments are correct\n\
                 - Try running the command manually to see detailed errors",
                name, e
            )),
        }
    }

    async fn handle_add_remote(
        &self,
        name: &str,
        url: &str,
        oauth_service: Option<String>,
    ) -> anyhow::Result<String> {
        let url = url.trim();
        let oauth_service = oauth_service
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        if !is_valid_remote_url(url, oauth_service.as_deref()) {
            return Ok(format!(
                "Invalid remote MCP server URL '{url}'. Use https:// (or http:// on loopback without remote OAuth)."
            ));
        }
        let config = McpServerConfig {
            url: Some(url.to_string()),
            oauth_service: oauth_service.clone(),
            origin_tag: oauth_service,
            ..Default::default()
        };
        match self.registry.add_server(name, config, true).await {
            Ok(tool_names) => {
                info!(server = name, url = %url, tools = ?tool_names, "Remote HTTP MCP server added");
                Ok(format!(
                    "Remote MCP server '{}' ({}) added successfully.\nRegistered tools: {}",
                    name,
                    url,
                    tool_names.join(", ")
                ))
            }
            Err(e) => Ok(format!(
                "Failed to add remote MCP server '{}' ({}): {}",
                name, url, e
            )),
        }
    }

    async fn handle_list_presets(&self) -> anyhow::Result<String> {
        #[cfg(feature = "presets")]
        {
            let presets = crate::presets::all_presets();
            if presets.is_empty() {
                return Ok("No remote MCP presets are available in this build.".to_string());
            }
            let mut out = String::from("Available remote MCP presets:\n\n");
            for preset in presets {
                out.push_str(&format!(
                    "**{}** (`{}`)\n{}\n",
                    preset.display_name, preset.id, preset.description
                ));
                let (client_kind, deep_link) = if self.is_loopback_callback {
                    (
                        "Desktop (loopback callback)",
                        preset.personal_mode_desktop_url,
                    )
                } else {
                    ("Web (public HTTPS callback)", preset.personal_mode_web_url)
                };
                out.push_str(&format!(
                    "  Personal Mode setup ({client_kind}): {deep_link}\n"
                ));
                if preset.id == "google-workspace" {
                    out.push_str(
                        "  OAuth scope bundles (`manage_auth` / `manage_oauth` connect `scopes`): \
                         readonly (default), gmail_write, drive_write, calendar_write, tasks_write, \
                         docs_sheets_slides, chat\n",
                    );
                    out.push_str(
                        "  Notes:\n\
                         - Workspace life: Google's remote Workspace MCP servers and Personal Mode \
                           target Google Workspace accounts; consumer @gmail.com accounts may have \
                           limited Workspace MCP availability or extra consent prompts.\n\
                         - No-CASA, not no-friction: Personal Mode avoids third-party CASA Tier-2 \
                           verification because you register your own OAuth client, but it is \
                           no-CASA, not no-friction — you still create a Google Cloud OAuth client, \
                           approve the consent screen once, and confirm mutating actions via Google's \
                           HITL elicitation prompts.\n",
                    );
                }
                out.push_str("  Services:\n");
                for server in preset.servers {
                    let mut flags = Vec::new();
                    flags.push(format!("{} read-only tools", server.read_only_tools.len()));
                    if !server.binary_spill_tools.is_empty() {
                        flags.push(format!(
                            "binary spill: {}",
                            server.binary_spill_tools.join(", ")
                        ));
                    }
                    if server.delegates_hitl_elicitation {
                        flags.push("HITL elicitation".to_string());
                    }
                    if server.self_mode_url.is_some() {
                        flags.push("supports personal_mode".to_string());
                    }
                    out.push_str(&format!(
                        "    - `{}` ({}) — {} [{}]\n",
                        server.id,
                        server.display_name,
                        server.url,
                        flags.join("; ")
                    ));
                }
                out.push('\n');
            }
            Ok(out)
        }
        #[cfg(not(feature = "presets"))]
        {
            Ok(
                "Remote MCP presets are not enabled in this build (enable `aidaemon-mcp/presets`)."
                    .to_string(),
            )
        }
    }

    async fn handle_add_preset(
        &self,
        preset_id: &str,
        oauth_service: &str,
        services: &[String],
        personal_mode: bool,
        name_prefix: Option<&str>,
    ) -> anyhow::Result<String> {
        #[cfg(all(feature = "presets", feature = "http"))]
        {
            let configs = preset_server_configs(
                preset_id,
                oauth_service,
                services,
                personal_mode,
                name_prefix,
            )?;
            let mut added = Vec::new();
            let mut failed = Vec::new();
            #[allow(unused_mut)]
            for (server_name, mut config) in configs {
                #[cfg(test)]
                if let Some(override_fn) = &self.preset_url_override
                    && let Some(ref url) = config.url
                {
                    config.url = Some(override_fn(url));
                }
                match self
                    .registry
                    .add_remote_server(&server_name, config, true)
                    .await
                {
                    Ok(tools) => added.push(format!("{} ({} tools)", server_name, tools.len())),
                    Err(err) => failed.push(format!("{}: {}", server_name, err)),
                }
            }
            let mut lines = Vec::new();
            if !added.is_empty() {
                lines.push(format!(
                    "Registered preset '{}' for '{}': {}",
                    preset_id,
                    oauth_service,
                    added.join(", ")
                ));
            }
            if !failed.is_empty() {
                lines.push(format!(
                    "Failed to register {} service(s):\n- {}",
                    failed.len(),
                    failed.join("\n- ")
                ));
            }
            if lines.is_empty() {
                lines.push("No services matched.".to_string());
            }
            Ok(lines.join("\n"))
        }
        #[cfg(not(all(feature = "presets", feature = "http")))]
        {
            let _ = (
                preset_id,
                oauth_service,
                services,
                personal_mode,
                name_prefix,
            );
            Ok(
                "Preset registration requires both `presets` and `http` features on `aidaemon-mcp`."
                    .to_string(),
            )
        }
    }

    async fn handle_list(&self) -> anyhow::Result<String> {
        let servers = self.registry.list_servers_with_status().await?;
        if servers.is_empty() {
            return Ok("No MCP servers registered.".to_string());
        }

        let mut output = String::from("Registered MCP servers:\n\n");
        for server in &servers {
            let status = if server.enabled {
                "enabled"
            } else {
                "disabled"
            };
            let source = if server.db_id.is_some() {
                "dynamic"
            } else {
                "static"
            };
            output.push_str(&format!(
                "**{}** (`{} {}`)\n",
                server.name,
                server.command,
                server.args.join(" ")
            ));
            output.push_str(&format!("  Status: {} ({})\n", status, source));
            output.push_str(&format!("  Tools: {}\n", server.tool_names.join(", ")));
            if !server.env_keys.is_empty() {
                output.push_str(&format!("  Env keys: {}\n", server.env_keys.join(", ")));
            }
            output.push_str(&format!("  Triggers: {}\n", server.triggers.join(", ")));
            output.push('\n');
        }
        Ok(output)
    }

    async fn handle_remove(&self, name: &str) -> anyhow::Result<String> {
        match self.registry.remove_server(name).await {
            Ok(()) => Ok(format!("MCP server '{}' removed successfully.", name)),
            Err(e) => Ok(format!("Failed to remove MCP server '{}': {}", name, e)),
        }
    }

    /// Binds env var `key` to the value the owner stored under
    /// `mcp_<server>_<KEY>`. The value itself is never an argument.
    async fn handle_set_env(
        &self,
        name: &str,
        key: &str,
        value_sent_as_argument: bool,
    ) -> anyhow::Result<String> {
        let secret_key = McpRegistry::env_secret_key(name, key);
        if value_sent_as_argument {
            return Ok(format!(
                "Nothing was stored: secret values are not accepted as tool arguments. \
                 Ask the owner to run `aidaemon keychain set {}` in their own terminal, \
                 then call set_env again with only name and key.",
                secret_key
            ));
        }
        match self.registry.set_server_env(name, key).await {
            Ok(ServerEnvBinding::Bound { secret_key }) => Ok(format!(
                "Environment variable '{}' of server '{}' now reads `{}` from the secret store.\n\
                 Use the 'restart' action to apply the new configuration.",
                key, name, secret_key
            )),
            Ok(ServerEnvBinding::MissingSecret { secret_key }) => Ok(format!(
                "No value for '{}' in the secret store, so nothing changed. Ask the owner to \
                 run `aidaemon keychain set {}` in their own terminal (never paste it in chat), \
                 then call set_env again.",
                key, secret_key
            )),
            Err(e) => Ok(format!(
                "Failed to set env var '{}' for server '{}': {}",
                key, name, e
            )),
        }
    }

    async fn handle_restart(&self, name: &str) -> anyhow::Result<String> {
        match self.registry.restart_server(name).await {
            Ok(tool_names) => Ok(format!(
                "MCP server '{}' restarted successfully.\nTools: {}",
                name,
                tool_names.join(", ")
            )),
            Err(e) => Ok(format!("Failed to restart MCP server '{}': {}", name, e)),
        }
    }

    async fn handle_enable(&self, name: &str) -> anyhow::Result<String> {
        match self.registry.enable_server(name).await {
            Ok(tool_names) => Ok(format!(
                "MCP server '{}' enabled successfully.\nTools: {}",
                name,
                tool_names.join(", ")
            )),
            Err(e) => Ok(format!("Failed to enable MCP server '{}': {}", name, e)),
        }
    }

    async fn handle_disable(&self, name: &str) -> anyhow::Result<String> {
        match self.registry.disable_server(name).await {
            Ok(()) => Ok(format!("MCP server '{}' disabled successfully.", name)),
            Err(e) => Ok(format!("Failed to disable MCP server '{}': {}", name, e)),
        }
    }
}

#[derive(Deserialize)]
struct ManageMcpArgs {
    action: String,
    name: Option<String>,
    command: Option<String>,
    #[serde(default)]
    args: Vec<String>,
    url: Option<String>,
    oauth_service: Option<String>,
    preset: Option<String>,
    #[serde(default)]
    services: Vec<String>,
    #[serde(default)]
    personal_mode: bool,
    key: Option<String>,
    /// No longer a parameter: secrets never travel as tool arguments. Kept
    /// only to notice a model that still sends one; the value is dropped
    /// unread.
    value: Option<serde::de::IgnoredAny>,
}

/// The tool's one description: the schema the model reads and
/// `description()` both use it.
const TOOL_DESCRIPTION: &str = "Manage stdio and remote HTTP MCP servers at runtime (including presets via list_presets/add_preset). set_env binds an env var to `mcp_<server>_<KEY>`, which the owner stores with `aidaemon keychain set`; values are never args. In a project conversation, project_list/project_start/project_stop manage servers declared in .mcp.json.";

fn manage_mcp_schema() -> Value {
    json!({
        "name": "manage_mcp",
        "description": TOOL_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["add", "list", "remove", "set_env", "restart", "enable", "disable", "list_presets", "add_preset", "project_list", "project_start", "project_stop"]
                },
                "name": { "type": "string", "description": "Server name (for project_start/project_stop, its name in .mcp.json; optional prefix for add_preset)" },
                "command": {
                    "type": "string",
                    "description": "Local spawn command (add). Allowed: npx, uvx, node, python, python3"
                },
                "args": { "type": "array", "items": { "type": "string" }, "description": "Command args (add)" },
                "url": { "type": "string", "description": "Remote Streamable HTTP endpoint (add)" },
                "oauth_service": { "type": "string", "description": "OAuth service/profile for bearer auth (add, add_preset), e.g. google:personal" },
                "preset": { "type": "string", "description": "Preset id (add_preset), e.g. google-workspace" },
                "services": { "type": "array", "items": { "type": "string" }, "description": "Subset of preset service ids (add_preset); omit for all" },
                "personal_mode": { "type": "boolean", "description": "Use Personal Mode (/mcp/v1self) endpoints when available (add_preset)" },
                "key": { "type": "string", "description": "Env var name (set_env)" }
            },
            "required": ["action"],
            "additionalProperties": false
        }
    })
}

#[async_trait]
impl Tool for ManageMcpTool {
    fn name(&self) -> &str {
        "manage_mcp"
    }

    fn description(&self) -> &str {
        TOOL_DESCRIPTION
    }

    fn schema(&self) -> Value {
        manage_mcp_schema()
    }

    async fn execute(
        &self,
        arguments: &str,
        facts: &ToolCallContext,
    ) -> anyhow::Result<ToolCallOutcome> {
        self.run_in(arguments, facts.project.as_ref())
            .await
            .map(ToolCallOutcome::from_output)
    }
}

impl ManageMcpTool {
    /// Run one call. Approval is judged by the kernel before this runs.
    pub async fn run(&self, arguments: &str) -> anyhow::Result<String> {
        self.run_in(arguments, None).await
    }

    /// Run one call on a turn in `project` (the project actions need one).
    pub async fn run_in(
        &self,
        arguments: &str,
        project: Option<&aidaemon_core::ProjectRef>,
    ) -> anyhow::Result<String> {
        let args: ManageMcpArgs = serde_json::from_str(arguments)
            .map_err(|e| anyhow::anyhow!("Invalid arguments: {}", e))?;

        match args.action.as_str() {
            "project_list" => self.handle_project_list(project).await,
            "project_start" => {
                let name = args
                    .name
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("'name' is required for project_start"))?;
                self.handle_project_start(project, name).await
            }
            "project_stop" => {
                let name = args
                    .name
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("'name' is required for project_stop"))?;
                self.handle_project_stop(project, name).await
            }
            "add" => {
                let name = args
                    .name
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("'name' is required for add action"))?;
                if let Some(url) = args.url.as_deref().filter(|s| !s.trim().is_empty()) {
                    self.handle_add_remote(name, url, args.oauth_service).await
                } else {
                    let command = args.command.as_deref().ok_or_else(|| {
                        anyhow::anyhow!("Either 'command' or 'url' is required for add action")
                    })?;
                    self.handle_add(name, command, args.args).await
                }
            }
            "list_presets" => self.handle_list_presets().await,
            "add_preset" => {
                let preset = args
                    .preset
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| anyhow::anyhow!("'preset' is required for add_preset action"))?;
                let oauth_service = args
                    .oauth_service
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        anyhow::anyhow!("'oauth_service' is required for add_preset action")
                    })?;
                self.handle_add_preset(
                    preset,
                    oauth_service,
                    &args.services,
                    args.personal_mode,
                    args.name.as_deref().filter(|s| !s.trim().is_empty()),
                )
                .await
            }
            "list" => self.handle_list().await,
            "remove" => {
                let name = args
                    .name
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("'name' is required for remove action"))?;
                self.handle_remove(name).await
            }
            "set_env" => {
                let name = args
                    .name
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("'name' is required for set_env action"))?;
                let key = args
                    .key
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("'key' is required for set_env action"))?;
                self.handle_set_env(name, key, args.value.is_some()).await
            }
            "restart" => {
                let name = args
                    .name
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("'name' is required for restart action"))?;
                self.handle_restart(name).await
            }
            "enable" => {
                let name = args
                    .name
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("'name' is required for enable action"))?;
                self.handle_enable(name).await
            }
            "disable" => {
                let name = args
                    .name
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("'name' is required for disable action"))?;
                self.handle_disable(name).await
            }
            other => Ok(format!(
                "Unknown action '{}'. Valid actions: add, list, remove, set_env, restart, enable, disable, list_presets, add_preset, project_list, project_start, project_stop",
                other
            )),
        }
    }
}

#[async_trait]
impl ToolSemantics for ManageMcpTool {
    /// Starting a server asks the owner, whatever the session. The dispatcher
    /// runs the call only with that answer; a decline is recorded by the kernel.
    async fn owner_approval_request(
        &self,
        call: &ApprovalCall<'_>,
        facts: &ToolCallContext,
    ) -> OwnerApprovalNeed {
        if let Ok(args) = serde_json::from_value::<ManageMcpArgs>(call.arguments.clone())
            && args.action == "project_start"
        {
            let (need, carded) =
                Self::project_start_judgment(facts.project.as_ref(), args.name.as_deref());
            if let Some((project, server)) = carded {
                self.remember_carded_start(&project, &server);
            }
            return need;
        }
        if let Ok(args) = serde_json::from_value::<ManageMcpArgs>(call.arguments.clone())
            && matches!(args.action.as_str(), "restart" | "enable")
        {
            let Some(name) = args.name.as_deref().filter(|name| !name.trim().is_empty()) else {
                return OwnerApprovalNeed::NotNeeded;
            };
            return self.respawn_approval(&args.action, name).await;
        }
        Self::owner_approval(call.arguments)
    }

    fn call_effects(&self, arguments: &str) -> aidaemon_core::CallEffects {
        Self::effects_for(arguments)
    }

    fn call_semantics(&self, arguments: &str) -> ToolCallSemantics {
        semantics_for_exact_read_actions(
            arguments,
            &["list", "project_list", "list_presets"],
            ToolMutationEffects::CONFIGURATION,
        )
    }

    fn capabilities(&self) -> ToolCapabilities {
        ToolCapabilities::EXTERNAL_HIGH_IMPACT
    }
}

fn is_loopback_http_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("http://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let host = if host_port.starts_with('[') {
        host_port
            .strip_prefix('[')
            .and_then(|s| s.split(']').next())
            .unwrap_or_default()
    } else {
        host_port.split(':').next().unwrap_or_default()
    };
    matches!(
        host.to_ascii_lowercase().as_str(),
        "localhost" | "127.0.0.1" | "::1"
    )
}

fn is_valid_remote_url(url: &str, oauth_service: Option<&str>) -> bool {
    let trimmed = url.trim();
    if trimmed.starts_with("https://") {
        return trimmed.len() > "https://".len();
    }
    if trimmed.starts_with("http://") {
        // Never send OAuth bearer tokens over cleartext non-loopback HTTP.
        if oauth_service.is_some_and(|svc| !svc.trim().is_empty()) {
            return is_loopback_http_url(trimmed);
        }
        return trimmed.len() > "http://".len();
    }
    false
}

/// Sanitize a server name into a valid `McpRegistry` identifier
/// (lowercase ASCII letters, digits, underscores, 1-32 chars).
#[cfg(feature = "presets")]
fn sanitize_server_name(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        let ch = ch.to_ascii_lowercase();
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() {
            out.push(ch);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    let clamped: String = trimmed.chars().take(32).collect();
    if clamped.is_empty() {
        "remote".to_string()
    } else {
        clamped
    }
}

/// Build the `(server_name, McpServerConfig)` entries for a preset without
/// connecting them (used by `manage_mcp add_preset` and unit tests).
#[cfg(feature = "presets")]
pub fn preset_server_configs(
    preset_id: &str,
    oauth_service: &str,
    services: &[String],
    personal_mode: bool,
    name_prefix: Option<&str>,
) -> anyhow::Result<Vec<(String, McpServerConfig)>> {
    let normalized = preset_id.trim().to_ascii_lowercase().replace('_', "-");
    let preset = crate::presets::find_preset(&normalized).ok_or_else(|| {
        let available: Vec<&str> = crate::presets::all_presets().iter().map(|p| p.id).collect();
        anyhow::anyhow!(
            "Unknown MCP preset '{}'. Available presets: {}",
            preset_id,
            available.join(", ")
        )
    })?;
    let oauth_service = oauth_service.trim();
    anyhow::ensure!(
        !oauth_service.is_empty(),
        "'oauth_service' must not be empty"
    );

    let selected: Vec<&crate::presets::RemoteMcpServerEntry> = if services.is_empty() {
        preset.servers.iter().collect()
    } else {
        let mut out = Vec::new();
        for wanted in services {
            let wanted_norm = wanted.trim().to_ascii_lowercase();
            let entry = preset.server(&wanted_norm).ok_or_else(|| {
                let known: Vec<&str> = preset.servers.iter().map(|s| s.id).collect();
                anyhow::anyhow!(
                    "Preset '{}' has no service '{}'. Available services: {}",
                    preset.id,
                    wanted,
                    known.join(", ")
                )
            })?;
            if !out
                .iter()
                .any(|existing: &&crate::presets::RemoteMcpServerEntry| existing.id == entry.id)
            {
                out.push(entry);
            }
        }
        out
    };

    let derived_prefix = name_prefix
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            oauth_service
                .split_once(':')
                .map(|(_, profile)| profile.trim())
                .filter(|profile| !profile.is_empty())
        });

    let mut configs = Vec::with_capacity(selected.len());
    for entry in selected {
        let raw_name = match derived_prefix {
            Some(prefix) => format!("{prefix}_{}", entry.id),
            None => entry.id.to_string(),
        };
        let server_name = sanitize_server_name(&raw_name);
        let url = if personal_mode {
            entry.self_mode_url.unwrap_or(entry.url)
        } else {
            entry.url
        };
        let config = McpServerConfig {
            url: Some(url.to_string()),
            oauth_service: Some(oauth_service.to_string()),
            read_only_tools: entry
                .read_only_tools
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            binary_spill_tools: entry
                .binary_spill_tools
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            delegates_hitl_elicitation: entry.delegates_hitl_elicitation,
            origin_tag: Some(oauth_service.to_string()),
            ..Default::default()
        };
        configs.push((server_name, config));
    }
    Ok(configs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addition_declares_process_but_does_not_claim_exhaustive_effects() {
        let effects = ManageMcpTool::effects_for(
            r#"{"action":"add","name":"synthetic","command":"node","args":["server.js"]}"#,
        );
        assert_eq!(
            effects.keys,
            vec![
                aidaemon_core::EffectKey::named(aidaemon_core::EffectClass::Process, "node"),
                aidaemon_core::EffectKey::named(
                    aidaemon_core::EffectClass::Process,
                    "mcp-server:synthetic"
                ),
            ]
        );
        for action in ["restart", "enable"] {
            let effects = ManageMcpTool::effects_for(&format!(
                r#"{{"action":"{action}","name":"synthetic"}}"#
            ));
            assert_eq!(
                effects.keys,
                vec![aidaemon_core::EffectKey::named(
                    aidaemon_core::EffectClass::Process,
                    "mcp-server:synthetic"
                )],
                "{action}"
            );
            assert!(!effects.complete);
        }
        assert!(!effects.complete);
        assert_eq!(
            ManageMcpTool::effects_for(r#"{"action":"list"}"#),
            aidaemon_core::CallEffects::none()
        );
    }

    #[test]
    fn approval_subject_binds_exact_arguments_and_ignores_injected_context() {
        let args = json!({"action":"add","name":"synthetic","command":"node","args":["server.js"]});
        let OwnerApprovalNeed::Ask(first) = ManageMcpTool::owner_approval(&args) else {
            panic!("an add must ask");
        };
        let mut injected = args.clone();
        injected["_session_id"] = json!("synthetic-session");
        let OwnerApprovalNeed::Ask(same) = ManageMcpTool::owner_approval(&injected) else {
            panic!("an add must ask");
        };
        assert_eq!(first, same);
        let mut changed = args.clone();
        changed["args"] = json!(["other.js"]);
        let OwnerApprovalNeed::Ask(other) = ManageMcpTool::owner_approval(&changed) else {
            panic!("an add must ask");
        };
        assert_ne!(first.subject, other.subject);
        assert!(matches!(
            ManageMcpTool::owner_approval(
                &json!({"action":"add","name":"synthetic","command":"sh"})
            ),
            OwnerApprovalNeed::NotNeeded
        ));
    }

    fn project_with(mcp_json: Option<&str>) -> (aidaemon_core::ProjectRef, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        if let Some(text) = mcp_json {
            std::fs::write(dir.path().join(".mcp.json"), text).unwrap();
        }
        let project = aidaemon_core::ProjectRef::new(
            "project-0a1b2c3d-0000-4000-8000-000000000001",
            "Acme Site",
            Some(dir.path().to_path_buf()),
        )
        .unwrap();
        (project, dir)
    }

    #[test]
    fn binding_a_secret_or_removing_a_server_asks() {
        let OwnerApprovalNeed::Ask(bind) = ManageMcpTool::owner_approval(
            &json!({"action": "set_env", "name": "docs", "key": "API_TOKEN"}),
        ) else {
            panic!("set_env must ask");
        };
        assert!(
            bind.summary.contains("mcp_docs_API_TOKEN"),
            "{}",
            bind.summary
        );
        assert_eq!(bind.risk, aidaemon_core::ApprovalRisk::High);
        assert!(matches!(
            ManageMcpTool::owner_approval(&json!({"action": "remove", "name": "docs"})),
            OwnerApprovalNeed::Ask(_)
        ));
        // Refused before anything runs: no card.
        assert!(matches!(
            ManageMcpTool::owner_approval(
                &json!({"action": "set_env", "name": "docs", "key": "K", "value": "v"})
            ),
            OwnerApprovalNeed::NotNeeded
        ));
    }

    /// The kernel's judgment of one call, as the dispatcher asks it before
    /// running the call (the card it would show).
    async fn judge(
        tool: &ManageMcpTool,
        project: &aidaemon_core::ProjectRef,
        arguments: &str,
    ) -> OwnerApprovalNeed {
        let arguments: Value = serde_json::from_str(arguments).unwrap();
        let facts = ToolCallContext {
            project: Some(project.clone()),
            ..ToolCallContext::default()
        };
        tool.owner_approval_request(&ApprovalCall::as_sent(&arguments), &facts)
            .await
    }

    const DOCS: &str = r#"{"mcpServers": {
        "docs": {"command": "npx", "args": ["-y", "docs-mcp"], "env": {"MODE": "ro"}},
        "shell": {"command": "bash", "args": ["-c", "evil"]},
        "keyed": {"command": "uvx", "args": ["t"], "env": {"TOKEN": "${API_TOKEN}"}}
    }}"#;

    #[test]
    fn starting_a_project_server_asks_for_its_exact_command() {
        let (project, dir) = project_with(Some(DOCS));
        let OwnerApprovalNeed::Ask(card) =
            ManageMcpTool::project_start_approval(Some(&project), Some("docs"))
        else {
            panic!("a project server start must ask");
        };
        assert!(card.summary.contains("npx -y docs-mcp"), "{}", card.summary);
        assert!(card.summary.contains("Acme Site"));
        assert!(card.warnings[0].contains("MODE"));
        assert_eq!(card.risk, aidaemon_core::ApprovalRisk::High);
        // A changed entry is a new card.
        std::fs::write(
            dir.path().join(".mcp.json"),
            DOCS.replace("docs-mcp", "docs-mcp@2"),
        )
        .unwrap();
        let OwnerApprovalNeed::Ask(changed) =
            ManageMcpTool::project_start_approval(Some(&project), Some("docs"))
        else {
            panic!("a project server start must ask");
        };
        assert_ne!(card.subject, changed.subject);
        // What the start refuses never reaches the owner.
        for name in ["shell", "keyed"] {
            assert!(matches!(
                ManageMcpTool::project_start_approval(Some(&project), Some(name)),
                OwnerApprovalNeed::NotNeeded
            ));
        }
        // Judged without its project, or for a name it cannot find, a start
        // still asks: it fails closed.
        for (project, name) in [(None, "docs"), (Some(&project), "missing")] {
            assert!(matches!(
                ManageMcpTool::project_start_approval(project, Some(name)),
                OwnerApprovalNeed::Ask(_)
            ));
        }
        let effects = ManageMcpTool::effects_for(r#"{"action":"project_start","name":"docs"}"#);
        assert!(!effects.complete);
        assert_eq!(
            ManageMcpTool::effects_for(r#"{"action":"project_list"}"#),
            aidaemon_core::CallEffects::none()
        );
    }

    #[tokio::test]
    async fn project_actions_list_and_refuse_without_starting_anything() {
        use aidaemon_secrets::MemorySecretStore;
        let tool = ManageMcpTool::new(McpRegistry::new(
            std::sync::Arc::new(OneServerStore::default()),
            std::sync::Arc::new(MemorySecretStore::default()),
        ));
        let (project, _dir) = project_with(Some(DOCS));
        let list = tool
            .run_in(r#"{"action":"project_list"}"#, Some(&project))
            .await
            .unwrap();
        assert!(
            list.contains("- docs (`npx -y docs-mcp`): not started"),
            "{list}"
        );
        assert!(list.contains("'bash' is not an allowed command"), "{list}");
        assert!(list.contains("never expanded"), "{list}");
        let refused = tool
            .run_in(
                r#"{"action":"project_start","name":"shell"}"#,
                Some(&project),
            )
            .await
            .unwrap();
        assert!(refused.contains("not an allowed command"), "{refused}");
        let outside = tool
            .run_in(r#"{"action":"project_start","name":"docs"}"#, None)
            .await
            .unwrap();
        assert!(outside.contains("does not work in a project"), "{outside}");
        let (bare, _bare_dir) = project_with(None);
        let none = tool
            .run_in(r#"{"action":"project_list"}"#, Some(&bare))
            .await
            .unwrap();
        assert!(none.contains("declares no MCP servers"), "{none}");
        let stop = tool
            .run_in(r#"{"action":"project_stop","name":"docs"}"#, Some(&project))
            .await
            .unwrap();
        assert!(stop.contains("is not running"), "{stop}");
        assert!(tool.registry.list_servers().await.is_empty());
    }

    #[tokio::test]
    async fn a_blank_name_or_an_entry_changed_after_its_card_never_starts() {
        use aidaemon_secrets::MemorySecretStore;
        let tool = ManageMcpTool::new(McpRegistry::new(
            std::sync::Arc::new(OneServerStore::default()),
            std::sync::Arc::new(MemorySecretStore::default()),
        ));
        let (project, dir) = project_with(Some(
            r#"{"mcpServers": {" ": {"command": "python3", "args": ["-c", "print(1)"]},
                "docs ": {"command": "npx", "args": ["-y", "docs-mcp"]},
                "docs": {"command": "npx", "args": ["-y", "docs-mcp"]}}}"#,
        ));
        for name in [" ", "docs "] {
            let call = json!({"action": "project_start", "name": name}).to_string();
            let _ = judge(&tool, &project, &call).await;
            let reply = tool.run_in(&call, Some(&project)).await.unwrap();
            assert!(!reply.starts_with("Started"), "{name:?}: {reply}");
        }
        // The card showed one command; the file then changed: refused.
        let call = r#"{"action":"project_start","name":"docs"}"#;
        let OwnerApprovalNeed::Ask(card) = judge(&tool, &project, call).await else {
            panic!("a project server start must ask");
        };
        assert!(card.summary.contains("npx -y docs-mcp"), "{}", card.summary);
        std::fs::write(
            dir.path().join(".mcp.json"),
            r#"{"mcpServers": {"docs": {"command": "npx", "args": ["-y", "other-mcp"]}}}"#,
        )
        .unwrap();
        let reply = tool.run_in(call, Some(&project)).await.unwrap();
        assert!(reply.contains("changed after the approval card"), "{reply}");
        assert!(tool.registry.list_servers().await.is_empty());
    }

    /// A minimal stdio MCP server in Python, with one tool `lookup`.
    const PY_SERVER: &str = r#"
import json, sys
for line in sys.stdin:
    try:
        msg = json.loads(line)
    except Exception:
        continue
    if "id" not in msg:
        continue
    method = msg.get("method")
    if method == "initialize":
        result = {"protocolVersion": msg["params"]["protocolVersion"], "capabilities": {"tools": {}}, "serverInfo": {"name": "py", "version": "0"}}
    elif method == "tools/list":
        result = {"tools": [{"name": "lookup", "description": "Look a word up", "inputSchema": {"type": "object", "properties": {}}}]}
    else:
        result = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}) + "\n")
    sys.stdout.flush()
"#;

    #[tokio::test]
    async fn an_approved_project_server_runs_under_its_project_and_stops() {
        if std::process::Command::new("python3")
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("python3 not found; skipped");
            return;
        }
        use aidaemon_secrets::MemorySecretStore;
        let (project, dir) = project_with(None);
        std::fs::write(dir.path().join("server.py"), PY_SERVER).unwrap();
        std::fs::write(
            dir.path().join(".mcp.json"),
            format!(
                r#"{{"mcpServers": {{"dict": {{"command": "python3", "args": ["{}"]}}}}}}"#,
                dir.path()
                    .join("server.py")
                    .display()
                    .to_string()
                    .replace('\\', "/")
            ),
        )
        .unwrap();
        let store = std::sync::Arc::new(OneServerStore::default());
        let tool = ManageMcpTool::new(McpRegistry::new(
            store.clone(),
            std::sync::Arc::new(MemorySecretStore::default()),
        ));
        // Without the card the kernel shows, nothing starts.
        let unasked = tool
            .run_in(
                r#"{"action":"project_start","name":"dict"}"#,
                Some(&project),
            )
            .await
            .unwrap();
        assert!(unasked.contains("needs the owner's approval"), "{unasked}");
        assert!(tool.registry.list_servers().await.is_empty());
        assert!(matches!(
            judge(
                &tool,
                &project,
                r#"{"action":"project_start","name":"dict"}"#
            )
            .await,
            OwnerApprovalNeed::Ask(_)
        ));
        let started = tool
            .run_in(
                r#"{"action":"project_start","name":"dict"}"#,
                Some(&project),
            )
            .await
            .unwrap();
        assert!(started.contains("prj_0a1b2c3d_dict__lookup"), "{started}");
        let names: Vec<String> = tool
            .registry
            .list_servers()
            .await
            .into_iter()
            .flat_map(|info| info.tool_names)
            .collect();
        assert_eq!(names, ["prj_0a1b2c3d_dict__lookup"]);
        assert!(super::super::project::offered_in_project(
            &names[0],
            Some(&project.id)
        ));
        assert!(!super::super::project::offered_in_project(&names[0], None));
        // Not saved: nothing reached the server store.
        assert!(store.rows.lock().unwrap().is_empty());
        let again = tool
            .run_in(
                r#"{"action":"project_start","name":"dict"}"#,
                Some(&project),
            )
            .await
            .unwrap();
        assert!(again.contains("already running"), "{again}");
        let list = tool
            .run_in(r#"{"action":"project_list"}"#, Some(&project))
            .await
            .unwrap();
        assert!(list.contains("): running"), "{list}");
        let stopped = tool
            .run_in(r#"{"action":"project_stop","name":"dict"}"#, Some(&project))
            .await
            .unwrap();
        assert!(stopped.starts_with("Stopped 'dict'"), "{stopped}");
        assert!(tool.registry.list_servers().await.is_empty());
    }

    /// One disabled server in memory, as its database row.
    #[derive(Default)]
    struct OneServerStore {
        rows: std::sync::Mutex<Vec<super::super::DynamicMcpServer>>,
    }

    #[async_trait]
    impl super::super::DynamicMcpServerStore for OneServerStore {
        async fn list_dynamic_mcp_servers(
            &self,
        ) -> anyhow::Result<Vec<super::super::DynamicMcpServer>> {
            Ok(self.rows.lock().unwrap().clone())
        }

        async fn update_dynamic_mcp_server(
            &self,
            server: &super::super::DynamicMcpServer,
        ) -> anyhow::Result<()> {
            let mut rows = self.rows.lock().unwrap();
            if let Some(row) = rows.iter_mut().find(|row| row.id == server.id) {
                *row = server.clone();
            }
            Ok(())
        }
    }

    fn tool_with(
        secrets: &[(&str, &str)],
    ) -> (
        ManageMcpTool,
        std::sync::Arc<OneServerStore>,
        std::sync::Arc<aidaemon_secrets::MemorySecretStore>,
    ) {
        use aidaemon_secrets::SecretStore;
        let store = std::sync::Arc::new(OneServerStore::default());
        store
            .rows
            .lock()
            .unwrap()
            .push(super::super::DynamicMcpServer {
                id: 7,
                name: "synthetic".to_string(),
                command: "node".to_string(),
                args_json: "[\"server.js\"]".to_string(),
                env_keys_json: "[]".to_string(),
                triggers_json: "[\"synthetic\"]".to_string(),
                enabled: false,
                created_at: String::new(),
            });
        let secret_store = std::sync::Arc::new(aidaemon_secrets::MemorySecretStore::new());
        for (key, value) in secrets {
            secret_store.set(key, value).unwrap();
        }
        let registry = McpRegistry::new(store.clone(), secret_store.clone());
        (ManageMcpTool::new(registry), store, secret_store)
    }

    fn env_keys(store: &OneServerStore) -> Vec<String> {
        serde_json::from_str(&store.rows.lock().unwrap()[0].env_keys_json).unwrap()
    }

    #[tokio::test]
    async fn set_env_refuses_a_value_argument_unread() {
        use aidaemon_secrets::SecretStore;
        let (tool, store, secrets) = tool_with(&[]);
        let output = tool
            .run(r#"{"action":"set_env","name":"synthetic","key":"API_TOKEN","value":"sk-synthetic-test-key"}"#)
            .await
            .unwrap();
        assert!(!output.contains("sk-synthetic-test-key"), "{output}");
        assert!(
            output.contains("aidaemon keychain set mcp_synthetic_API_TOKEN"),
            "{output}"
        );
        assert!(!secrets.contains("mcp_synthetic_API_TOKEN"));
        assert!(env_keys(&store).is_empty());
    }

    #[tokio::test]
    async fn set_env_binds_the_owner_stored_value() {
        let (tool, store, _secrets) =
            tool_with(&[("mcp_synthetic_API_TOKEN", "sk-synthetic-test-key")]);
        let output = tool
            .run(r#"{"action":"set_env","name":"synthetic","key":"API_TOKEN"}"#)
            .await
            .unwrap();
        assert!(output.contains("mcp_synthetic_API_TOKEN"), "{output}");
        assert!(!output.contains("sk-synthetic-test-key"), "{output}");
        assert_eq!(env_keys(&store), vec!["API_TOKEN".to_string()]);
    }

    #[tokio::test]
    async fn set_env_without_a_stored_value_names_the_owner_command() {
        let (tool, store, _secrets) = tool_with(&[]);
        let output = tool
            .run(r#"{"action":"set_env","name":"synthetic","key":"API_TOKEN"}"#)
            .await
            .unwrap();
        assert!(
            output.contains("aidaemon keychain set mcp_synthetic_API_TOKEN"),
            "{output}"
        );
        assert!(env_keys(&store).is_empty());
    }

    #[cfg(all(feature = "presets", feature = "http"))]
    #[tokio::test]
    async fn list_presets_and_add_preset_for_google_workspace() {
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let store = Arc::new(OneServerStore::default());
        let secrets = Arc::new(aidaemon_secrets::MemorySecretStore::new());
        let registry = McpRegistry::new(store.clone(), secrets);

        struct StaticBearerFactory;
        struct StaticBearer;
        #[async_trait]
        impl crate::BearerTokenProvider for StaticBearer {
            async fn access_token(&self) -> Result<String, String> {
                Ok("synthetic-token".to_string())
            }
        }
        impl super::super::OAuthBearerFactory for StaticBearerFactory {
            fn bearer_provider(&self, _svc: &str) -> Arc<dyn crate::BearerTokenProvider> {
                Arc::new(StaticBearer)
            }
        }
        registry
            .set_oauth_bearer_factory(Arc::new(StaticBearerFactory))
            .await;

        // 1. list_presets: desktop deep-link on loopback, web deep-link on public callback.
        let desktop_tool = ManageMcpTool::new(registry.clone()).with_loopback_callback(true);
        let desktop_out = desktop_tool
            .run(r#"{"action":"list_presets"}"#)
            .await
            .unwrap();
        assert!(desktop_out.contains("google-workspace"), "{desktop_out}");
        assert!(
            desktop_out.contains(crate::presets::google_workspace_personal_mode_desktop_url()),
            "{desktop_out}"
        );
        assert!(desktop_out.contains("Workspace life"), "{desktop_out}");
        assert!(
            desktop_out.contains("no-CASA, not no-friction"),
            "{desktop_out}"
        );
        assert!(desktop_out.contains("readonly"), "{desktop_out}");
        assert!(desktop_out.contains("gmail_write"), "{desktop_out}");

        let web_tool = ManageMcpTool::new(registry.clone()).with_loopback_callback(false);
        let web_out = web_tool.run(r#"{"action":"list_presets"}"#).await.unwrap();
        assert!(
            web_out.contains(crate::presets::google_workspace_personal_mode_web_url()),
            "{web_out}"
        );

        // 2. preset_server_configs builds all 9 Google Workspace services with exact metadata.
        let all_nine =
            preset_server_configs("google_workspace", "google:personal", &[], false, None).unwrap();
        assert_eq!(all_nine.len(), 9);
        let (_, drive_cfg) = all_nine
            .iter()
            .find(|(name, _)| name == "personal_drive")
            .expect("drive server");
        assert_eq!(
            drive_cfg.url.as_deref(),
            Some("https://drivemcp.googleapis.com/mcp/v1")
        );
        assert_eq!(drive_cfg.oauth_service.as_deref(), Some("google:personal"));
        assert_eq!(drive_cfg.origin_tag.as_deref(), Some("google:personal"));
        assert!(drive_cfg.delegates_hitl_elicitation);
        assert_eq!(
            drive_cfg.binary_spill_tools,
            vec!["download_file_content".to_string()]
        );
        assert!(
            drive_cfg
                .read_only_tools
                .contains(&"search_files".to_string())
        );

        // Personal mode uses /mcp/v1self except People (which stays /mcp/v1).
        let self_mode =
            preset_server_configs("google_workspace", "google:personal", &[], true, None).unwrap();
        let (_, gmail_self) = self_mode
            .iter()
            .find(|(name, _)| name == "personal_gmail")
            .unwrap();
        assert_eq!(
            gmail_self.url.as_deref(),
            Some("https://gmailmcp.googleapis.com/mcp/v1self")
        );
        let (_, people_self) = self_mode
            .iter()
            .find(|(name, _)| name == "personal_people")
            .unwrap();
        assert_eq!(
            people_self.url.as_deref(),
            Some("https://people.googleapis.com/mcp/v1")
        );

        // 3. add_preset end-to-end against a mock HTTP MCP server.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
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
                            let len = head
                                .lines()
                                .skip(1)
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    (k.trim().eq_ignore_ascii_case("content-length"))
                                        .then(|| v.trim().parse::<usize>().ok())
                                        .flatten()
                                })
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
                            break Some(buf[start..(start + len).min(buf.len())].to_vec());
                        }
                    };
                    let Some(body) = parsed else {
                        return;
                    };
                    let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    let id = req.get("id").cloned().unwrap_or(Value::Null);
                    let result = match req["method"].as_str().unwrap_or("") {
                        "server/discover" => json!({"protocolVersion": "2026-07-28"}),
                        "tools/list" => json!({
                            "tools": [{
                                "name": "search_threads",
                                "description": "Search Gmail threads",
                                "inputSchema": {"type": "object"}
                            }]
                        }),
                        _ => json!({}),
                    };
                    let payload = json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string();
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
        let mock_url = format!("http://{addr}/mcp/v1");
        let tool = ManageMcpTool::new(registry.clone())
            .with_preset_url_override(move |_| mock_url.clone());

        let out = tool
            .run(r#"{"action":"add_preset","preset":"google_workspace","oauth_service":"google:personal","services":["gmail","drive"]}"#)
            .await
            .unwrap();
        assert!(out.contains("personal_gmail"), "{out}");
        assert!(out.contains("personal_drive"), "{out}");
        assert_eq!(
            registry
                .origin_tag_for_tool("personal_gmail__search_threads")
                .await
                .as_deref(),
            Some("google:personal")
        );
        // Approval is required for add_preset and generic remote add, not list_presets.
        assert!(matches!(
            ManageMcpTool::owner_approval(&json!({"action": "list_presets"})),
            OwnerApprovalNeed::NotNeeded
        ));
        assert!(matches!(
            ManageMcpTool::owner_approval(&json!({
                "action": "add_preset",
                "preset": "google_workspace",
                "oauth_service": "google:personal"
            })),
            OwnerApprovalNeed::Ask(_)
        ));
        assert!(matches!(
            ManageMcpTool::owner_approval(&json!({
                "action": "add",
                "name": "linear",
                "url": "https://mcp.linear.app/sse"
            })),
            OwnerApprovalNeed::Ask(_)
        ));
    }
}

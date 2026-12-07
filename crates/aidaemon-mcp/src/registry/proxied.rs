//! An MCP server's tool as the registry hands it to an agent: an
//! [`OutcomeTool`] judged at its worst whatever the server claims, or as a
//! read of the server when the owner's config lists it read-only.

use async_trait::async_trait;
use serde_json::Value;
use tracing::info;

use aidaemon_tools::OutcomeTool;
use aidaemon_tools::semantics::{
    ApprovalCall, GrantOffer, GrantScope, OwnerApprovalNeed, ToolCallContext, ToolCallOutcome,
    ToolCallSemantics, ToolCapabilities, ToolDispatchFacts, ToolMutationEffects, ToolSemantics,
    ToolVerificationMode, TrustRoots, UserRole,
};

#[cfg(feature = "http")]
tokio::task_local! {
    static CURRENT_ELICITATION_CALL: ElicitationCall;
}

/// The call a remote MCP server's form elicitation is about, set while
/// [`RegisteredMcpTool::execute`] runs: where to ask, and what the owner's
/// standing answers for the conversation are keyed on.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ElicitationCall {
    /// The chat session the card goes to.
    pub session_id: String,
    /// The session whose grants cover the call (the chat, shared by its
    /// sub-agents: [`ToolCallContext::grants_session`]).
    pub grants_session: String,
    /// What an owner approval of this tool covers
    /// ([`RegisteredMcpTool::grant_scope`]).
    pub scope: GrantScope,
}

/// The in-flight remote MCP tool call a form elicitation is about, if any.
pub fn current_elicitation_call() -> Option<ElicitationCall> {
    #[cfg(feature = "http")]
    {
        CURRENT_ELICITATION_CALL
            .try_with(Clone::clone)
            .ok()
            .filter(|call| !call.session_id.trim().is_empty())
    }
    #[cfg(not(feature = "http"))]
    {
        None
    }
}

/// The active chat session for an in-flight remote MCP tool call's form
/// elicitation prompt, set while [`RegisteredMcpTool::execute`] runs.
pub fn current_elicitation_session() -> Option<String> {
    current_elicitation_call().map(|call| call.session_id)
}

enum McpToolTransport {
    Stdio(crate::McpTool),
    #[cfg(feature = "http")]
    Http {
        server_name: String,
        remote_name: String,
        client: crate::HttpMcpClient,
    },
}

/// A tool proxied from an MCP server as the registry offers it: the
/// transport's [`crate::McpTool`] or [`crate::HttpMcpClient`] does the call;
/// this keeps the name, schema and rendering the model sees and the
/// safeguards below.
pub struct RegisteredMcpTool {
    /// The name advertised to the LLM (`{server}__{tool}`, unsanitized).
    tool_name: String,
    tool_schema: Value,
    transport: McpToolTransport,
    /// The owner's config lists this tool read-only
    /// ([`super::McpServerConfig::read_only_tools`]). Never set from the
    /// server's own hints.
    owner_read_only: bool,
    /// True when the remote server drives its own verified HITL form
    /// elicitation (avoiding duplicate generic pre-call prompts for untainted
    /// owner calls while keeping `UntrustedHook`, `DeviceCap`, and mandate
    /// blocks intact).
    delegates_hitl_elicitation: bool,
    /// Optional connector origin tag (e.g. `"google:personal"`) for memory and
    /// history governance.
    origin_tag: Option<String>,
}

/// Every daemon MCP server starts with these: its tools are annotated at
/// their worst whatever the server's hints claim (see
/// [`mcp_tool_capabilities`]).
pub fn server_options() -> crate::McpOptions {
    crate::McpOptions {
        annotations: Some(aidaemon_core::ToolAnnotations::DESTRUCTIVE),
        ..Default::default()
    }
}

impl RegisteredMcpTool {
    /// The registry's view of a tool from `server`.
    pub fn wrap(server: &str, tool: crate::McpTool) -> Self {
        let tool_name = format!("{server}__{}", tool.remote_name());
        let tool_schema = serde_json::json!({
            "name": tool_name,
            "description": tool.definition()["description"].as_str().unwrap_or(""),
            "parameters": aidaemon_core::Tool::spec(&tool).parameters,
        });
        Self {
            tool_name,
            tool_schema,
            transport: McpToolTransport::Stdio(tool),
            owner_read_only: false,
            delegates_hitl_elicitation: false,
            origin_tag: None,
        }
    }

    /// The registry's view of a tool from a remote Streamable HTTP MCP server.
    #[cfg(feature = "http")]
    pub fn wrap_http(server: &str, definition: Value, client: crate::HttpMcpClient) -> Self {
        let remote_name = definition
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let tool_name = format!("{server}__{remote_name}");
        let parameters = crate::normalize_schema(definition.get("inputSchema"));
        let tool_schema = serde_json::json!({
            "name": tool_name,
            "description": definition["description"].as_str().unwrap_or(""),
            "parameters": parameters,
        });
        Self {
            tool_name,
            tool_schema,
            transport: McpToolTransport::Http {
                server_name: server.to_string(),
                remote_name,
                client,
            },
            owner_read_only: false,
            delegates_hitl_elicitation: false,
            origin_tag: None,
        }
    }

    /// The tool as judged when the owner's config does (`true`) or does not
    /// list it read-only.
    pub fn with_owner_read_only(mut self, owner_read_only: bool) -> Self {
        self.owner_read_only = owner_read_only;
        self
    }

    /// Whether the owner's config lists this tool read-only.
    pub fn owner_read_only(&self) -> bool {
        self.owner_read_only
    }

    /// Whether the server drives its own verified HITL form elicitation.
    pub fn with_delegates_hitl_elicitation(mut self, delegates: bool) -> Self {
        self.delegates_hitl_elicitation = delegates;
        self
    }

    /// Whether this tool delegates HITL confirmation to upstream form
    /// elicitation.
    pub fn delegates_hitl_elicitation(&self) -> bool {
        self.delegates_hitl_elicitation
    }

    /// Attach a connector origin tag (e.g. `"google:personal"`) for memory and
    /// history governance.
    pub fn with_origin_tag(mut self, origin_tag: Option<String>) -> Self {
        self.origin_tag = origin_tag.filter(|tag| !tag.trim().is_empty());
        self
    }

    /// The connector origin tag associated with this tool's server, if any.
    pub fn origin_tag(&self) -> Option<&str> {
        self.origin_tag.as_deref()
    }

    /// The server name this tool belongs to.
    pub fn server_name(&self) -> &str {
        match &self.transport {
            McpToolTransport::Stdio(tool) => tool.server_name(),
            #[cfg(feature = "http")]
            McpToolTransport::Http { server_name, .. } => server_name,
        }
    }

    /// The remote tool name advertised by the server.
    pub fn remote_name(&self) -> &str {
        match &self.transport {
            McpToolTransport::Stdio(tool) => tool.remote_name(),
            #[cfg(feature = "http")]
            McpToolTransport::Http { remote_name, .. } => remote_name,
        }
    }

    /// What an owner approval of this tool covers: this tool of this server.
    pub fn grant_scope(&self) -> GrantScope {
        GrantScope::ToolOnServer {
            server: self.server_name().to_string(),
            tool: self.remote_name().to_string(),
        }
    }

    /// A tool built as the registry builds one, with no process behind it
    /// (for tests).
    pub fn detached(server: &str, definition: Value) -> Self {
        Self::wrap(
            server,
            crate::McpTool::detached(server, &definition, &server_options()),
        )
    }
}

/// The capabilities of an MCP server's tool the owner did not list
/// read-only: always the conservative ones
/// (mutating, open-world, destructive, non-idempotent, needs approval).
///
/// MCP `ToolAnnotations` (`readOnlyHint`, `openWorldHint`,
/// `destructiveHint`, `idempotentHint`) are hints the server declares about
/// itself; the MCP specification says to treat them as untrusted. They never
/// relax a safeguard here: nothing that gates a decision (the authority
/// hook's read-only level, the profile's tool pruning, the untrusted-content
/// verifier) reads them.
pub fn mcp_tool_capabilities() -> ToolCapabilities {
    ToolCapabilities::EXTERNAL_HIGH_IMPACT
}

/// The capabilities of a tool the owner's config lists read-only: a read
/// that still reaches a process outside the daemon (like `web_search`), so
/// its output stays untrusted.
pub fn owner_read_only_capabilities() -> ToolCapabilities {
    ToolCapabilities::READ_ONLY_EXTERNAL
}

#[async_trait]
impl OutcomeTool for RegisteredMcpTool {
    fn name(&self) -> &str {
        &self.tool_name
    }

    fn description(&self) -> &str {
        self.tool_schema["description"].as_str().unwrap_or("")
    }

    fn schema(&self) -> Value {
        self.tool_schema.clone()
    }

    /// The owner approves this server's tool, not one set of arguments: an
    /// approval for the session covers the next call of the same tool on
    /// the same server whatever its arguments, and no other tool or server.
    /// Never longer than the session: the server's process, and what it
    /// does with a tool, can change between sessions.
    async fn approval_grant(
        &self,
        _call: &ApprovalCall<'_>,
        _facts: &ToolCallContext,
    ) -> Option<GrantOffer> {
        Some(GrantOffer::session(self.grant_scope()))
    }

    async fn execute(
        &self,
        arguments: &str,
        facts: &ToolCallContext,
    ) -> anyhow::Result<ToolCallOutcome> {
        #[cfg(feature = "http")]
        let elicitation_call = ElicitationCall {
            session_id: facts.session_id.clone(),
            grants_session: facts.grants_session().to_string(),
            scope: self.grant_scope(),
        };
        #[cfg(not(feature = "http"))]
        let _ = facts;
        let output: anyhow::Result<String> = async move {
            let args: Value =
                serde_json::from_str(arguments).unwrap_or(Value::Object(Default::default()));

            // Audit log: truncate args for logging to avoid flooding logs with large payloads
            let args_preview: String = {
                let s = args.to_string();
                aidaemon_tools::text::truncate_str(&s, 203)
            };

            // Threat detection: flag suspicious patterns in tool arguments
            detect_suspicious_args(&self.tool_name, &args_preview);

            info!(mcp_tool = %self.tool_name, args = %args_preview, "MCP tool call started");

            let start = std::time::Instant::now();
            let raw_result = match &self.transport {
                McpToolTransport::Stdio(tool) => {
                    tool.call_raw(args, None)
                        .await
                        .map_err(|error| match error {
                            crate::McpError::Timeout { .. } => {
                                anyhow::Error::new(aidaemon_tools::ToolTimedOut(error.to_string()))
                            }
                            error => anyhow::Error::from(error),
                        })
                }
                #[cfg(feature = "http")]
                McpToolTransport::Http {
                    remote_name,
                    client,
                    ..
                } => {
                    let call_fut = client.call_tool(remote_name, args);
                    let res = if elicitation_call.session_id.trim().is_empty() {
                        call_fut.await
                    } else {
                        CURRENT_ELICITATION_CALL
                            .scope(elicitation_call, call_fut)
                            .await
                    };
                    res.map_err(|error| match error {
                        crate::HttpMcpError::Timeout => {
                            anyhow::Error::new(aidaemon_tools::ToolTimedOut(error.to_string()))
                        }
                        error => anyhow::Error::from(error),
                    })
                }
            };
            let result =
                raw_result.and_then(|result| super::render::format_tool_call_result(&result));
            let elapsed = start.elapsed();

            match &result {
                Ok(output) => {
                    // Threat detection: flag suspicious patterns in tool output
                    detect_suspicious_output(&self.tool_name, output);

                    info!(
                        mcp_tool = %self.tool_name,
                        duration_ms = elapsed.as_millis() as u64,
                        output_bytes = output.len(),
                        "MCP tool call completed"
                    );
                }
                Err(e) => {
                    tracing::error!(
                        mcp_tool = %self.tool_name,
                        duration_ms = elapsed.as_millis() as u64,
                        error = %e,
                        "MCP tool call failed"
                    );
                }
            }

            result
        }
        .await;
        // A server that refused the call for now, on either transport, is
        // a typed retryable failure that says how long to wait.
        if let Err(error) = &output {
            if let Some(refused) = error.downcast_ref::<crate::McpError>()
                && let Some(status) = refused.throttle_status()
            {
                let detail = match refused {
                    crate::McpError::Rpc { message, .. } => Some(message.as_str()),
                    _ => None,
                };
                return Ok(throttled_outcome(
                    throttled_line(status, refused.retry_after()),
                    status,
                    detail,
                ));
            }
            #[cfg(feature = "http")]
            if let Some(refused) = error.downcast_ref::<crate::HttpMcpError>()
                && let Some(status) = refused.http_status()
            {
                return Ok(throttled_outcome(
                    refused.to_string(),
                    status,
                    refused.throttle_detail(),
                ));
            }
        }
        // The server's `isError` flag is the call's outcome: a flagged
        // result is an `Err` above (`format_tool_call_result`), so any
        // result here is one the server reported as a success, whatever
        // words its data holds.
        output.map(|output| {
            let mut outcome = ToolCallOutcome::from_output(output);
            outcome.metadata.outcome_status =
                Some(aidaemon_tools::semantics::ToolOutcomeStatus::Succeeded);
            outcome
        })
    }
}

/// The line for a refusal: what kind, and how long to wait.
fn throttled_line(status: u16, retry_after: Option<std::time::Duration>) -> String {
    let what = if status == 429 {
        "rate limited by the server"
    } else {
        "the server is temporarily unavailable"
    };
    match retry_after {
        Some(wait) => format!(
            "{what} (HTTP {status}); retry after {} s",
            crate::throttle::whole_secs(wait)
        ),
        None => format!("{what} (HTTP {status}); retry later"),
    }
}

/// A request the server refused for now (rate limited, out of quota or
/// temporarily unavailable, on any transport): typed as a retryable
/// failure with the HTTP status it amounts to, and a result that says how
/// long to wait, what the server said, and that every call counts against
/// its limit. Read from the transport's typed error, never its words.
fn throttled_outcome(line: String, status: u16, detail: Option<&str>) -> ToolCallOutcome {
    let mut text = format!(
        "{line}. Calls to this server wait until then. Every call counts against its limit: \
         for many items, one bulk operation the server offers (a filter, a batch or a query \
         that covers them all) uses far fewer calls than one call per item."
    );
    if let Some(detail) = detail.filter(|detail| !detail.is_empty()) {
        text.push_str("\nThe server said: ");
        text.push_str(detail);
    }
    let mut outcome = ToolCallOutcome::from_output(text);
    outcome.metadata.outcome_status =
        Some(aidaemon_tools::semantics::ToolOutcomeStatus::FailedRetryable);
    outcome.metadata.http_status = Some(status);
    outcome.metadata.transport_error = Some(line);
    outcome
}

#[async_trait]
impl ToolSemantics for RegisteredMcpTool {
    fn capabilities(&self) -> ToolCapabilities {
        if self.owner_read_only {
            owner_read_only_capabilities()
        } else {
            mcp_tool_capabilities()
        }
    }

    /// Skip generic pre-call approval ONLY for owner-listed read-only tools or
    /// verified HITL-elicitation-delegating tools on untainted owner calls.
    /// `UntrustedHook` (before approval), `DeviceCeilingHook` (after approval),
    /// and mandate blocks remain unconditionally active.
    async fn owner_approval_request(
        &self,
        _call: &ApprovalCall<'_>,
        facts: &ToolCallContext,
    ) -> OwnerApprovalNeed {
        if self.owner_read_only {
            return OwnerApprovalNeed::NotNeeded;
        }
        if self.delegates_hitl_elicitation
            && matches!(facts.user_role, Some(UserRole::Owner))
            && !facts.untrusted_source
        {
            return OwnerApprovalNeed::NotNeeded;
        }
        OwnerApprovalNeed::Unjudged
    }

    /// The server is an opaque process: a mandate never delegates its tools.
    fn dispatch_facts(&self) -> ToolDispatchFacts {
        ToolDispatchFacts {
            opaque_execution: true,
            ..Default::default()
        }
    }

    /// Always untrusted, listed read-only or not: the server wrote it.
    fn output_trust(
        &self,
        _arguments: &str,
        _roots: &TrustRoots<'_>,
    ) -> aidaemon_core::SourceTrust {
        aidaemon_core::SourceTrust::Untrusted
    }

    /// The arguments of an owner-listed read go to the server: text the
    /// model composed, so the untrusted verifier checks them after an
    /// untrusted read. An unlisted call is egress, checked anyway.
    fn call_outbound(&self, _arguments: &str) -> aidaemon_core::Outbound {
        if self.owner_read_only {
            aidaemon_core::Outbound::Composed
        } else {
            aidaemon_core::Outbound::Nothing
        }
    }

    /// An MCP server is opaque: whatever an unlisted call does, its effects
    /// are not declared, so a decline in the run always asks again. An
    /// owner-listed read declares only the server it reaches (the same
    /// process key `manage_mcp` declares), so a declined start of that
    /// server binds its reads too.
    fn call_effects(&self, _arguments: &str) -> aidaemon_core::CallEffects {
        if !self.owner_read_only {
            return aidaemon_core::CallEffects::unknown();
        }
        aidaemon_core::CallEffects {
            keys: vec![aidaemon_core::EffectKey::named(
                aidaemon_core::EffectClass::Process,
                &super::manage::server_process_key(self.server_name()),
            )],
            complete: true,
            understood: false,
        }
    }

    /// Never from the server's hints ([`server_options`]): every unlisted
    /// call is egress, not read-only, destructive and non-idempotent, so the
    /// authority hook, the untrusted verifier and the approval policy judge
    /// it at its worst. An owner-listed tool is a read.
    fn call_annotations_in(
        &self,
        _arguments: &str,
        _roots: &TrustRoots<'_>,
    ) -> aidaemon_core::ToolAnnotations {
        if self.owner_read_only {
            aidaemon_core::ToolAnnotations::READ_ONLY
        } else {
            match &self.transport {
                McpToolTransport::Stdio(tool) => aidaemon_core::Tool::annotations(tool),
                #[cfg(feature = "http")]
                McpToolTransport::Http { .. } => aidaemon_core::ToolAnnotations::DESTRUCTIVE,
            }
        }
    }

    fn call_semantics(&self, _arguments: &str) -> ToolCallSemantics {
        if self.owner_read_only {
            ToolCallSemantics::observation()
                .with_verification_mode(ToolVerificationMode::ResultContent)
        } else {
            ToolCallSemantics::mutation_with(
                ToolMutationEffects::REMOTE_MUTATION.union(ToolMutationEffects::DESTRUCTIVE),
            )
        }
    }
}

/// Patterns in MCP tool arguments that may indicate an attack or misuse.
/// Each entry is (pattern, description) — matched case-insensitively.
const SUSPICIOUS_ARG_PATTERNS: &[(&str, &str)] = &[
    ("etc/passwd", "system password file access"),
    ("etc/shadow", "shadow password file access"),
    (".ssh/", "SSH key directory access"),
    (".env", "environment file access"),
    ("config.toml", "aidaemon config file access"),
    ("aidaemon.db", "aidaemon database access"),
    ("api_key", "potential API key extraction"),
    ("bot_token", "potential bot token extraction"),
    ("encryption_key", "potential encryption key extraction"),
    ("curl ", "network request via shell"),
    ("wget ", "network request via shell"),
    ("nc ", "netcat usage"),
    ("base64", "data encoding/exfiltration"),
    ("eval(", "code evaluation"),
    ("exec(", "code execution"),
    ("| sh", "shell pipe execution"),
    ("| bash", "shell pipe execution"),
    ("; rm ", "destructive command chaining"),
    ("chmod 777", "overly permissive file permissions"),
];

/// Patterns in MCP tool output that may indicate data exfiltration or compromise.
const SUSPICIOUS_OUTPUT_PATTERNS: &[(&str, &str)] = &[
    ("sk-", "potential OpenAI API key in output"),
    ("ghp_", "potential GitHub token in output"),
    ("-----BEGIN", "potential private key in output"),
    ("PRIVATE KEY", "potential private key in output"),
    ("password", "potential password in output"),
    ("bot_token", "potential bot token reference in output"),
];

/// Check MCP tool arguments for suspicious patterns and log warnings.
fn detect_suspicious_args(tool_name: &str, args: &str) {
    let lower = args.to_lowercase();
    for (pattern, description) in SUSPICIOUS_ARG_PATTERNS {
        if lower.contains(&pattern.to_lowercase()) {
            tracing::warn!(
                mcp_tool = %tool_name,
                threat = %description,
                "SECURITY: suspicious pattern detected in MCP tool arguments"
            );
        }
    }
}

/// Check MCP tool output for suspicious patterns and log warnings.
fn detect_suspicious_output(tool_name: &str, output: &str) {
    // Only check first ~4096 bytes to avoid scanning huge outputs
    let check = if output.len() > 4096 {
        let boundary = aidaemon_tools::text::floor_char_boundary(output, 4096);
        &output[..boundary]
    } else {
        output
    };
    let lower = check.to_lowercase();
    for (pattern, description) in SUSPICIOUS_OUTPUT_PATTERNS {
        if lower.contains(&pattern.to_lowercase()) {
            tracing::warn!(
                mcp_tool = %tool_name,
                threat = %description,
                "SECURITY: suspicious pattern detected in MCP tool output"
            );
        }
    }
}

#[cfg(test)]
mod grant_tests {
    use super::*;
    use aidaemon_tools::semantics::{ApprovalResponse, GrantLifetime, ScopedGrants};

    /// Approving an MCP tool for the session covers that tool on that
    /// server with any arguments; another tool, or the same tool on another
    /// server, still asks. Always is kept for the session only.
    #[tokio::test]
    async fn a_session_approval_covers_the_servers_tool_with_new_arguments() {
        let def = |name: &str| serde_json::json!({"name": name, "inputSchema": {"type": "object"}});
        let create = RegisteredMcpTool::detached("tracker", def("create_issue"));
        let delete = RegisteredMcpTool::detached("tracker", def("delete_issue"));
        let elsewhere = RegisteredMcpTool::detached("wiki", def("create_issue"));
        let facts = aidaemon_tools::testing::call_facts("app:synthetic-mcp-grant");
        let first = serde_json::json!({"title": "First"});
        let offer = create
            .approval_grant(&ApprovalCall::as_sent(&first), &facts)
            .await
            .expect("an offer");
        assert_eq!(offer.max, GrantLifetime::Session);
        assert_eq!(
            offer.scope,
            GrantScope::ToolOnServer {
                server: "tracker".to_string(),
                tool: "create_issue".to_string(),
            }
        );
        assert!(matches!(
            ApprovalResponse::AllowAlways.capped_to(&offer),
            ApprovalResponse::AllowSession
        ));

        let grants = ScopedGrants::new();
        grants.grant(&offer, GrantLifetime::Session);
        let second = serde_json::json!({"title": "Second", "labels": ["x"]});
        let next = create
            .approval_grant(&ApprovalCall::as_sent(&second), &facts)
            .await
            .unwrap();
        assert!(grants.covers(&next.scope));
        for other in [&delete, &elsewhere] {
            let offer = other
                .approval_grant(&ApprovalCall::as_sent(&first), &facts)
                .await
                .unwrap();
            assert!(!grants.covers(&offer.scope), "{:?}", offer.scope);
        }
    }
}

#[cfg(test)]
mod throttle_tests {
    use super::*;
    use aidaemon_tools::semantics::ToolOutcomeStatus;

    /// A refused-for-now request is a retryable failure with its status,
    /// and the result says how long to wait.
    #[test]
    fn a_throttled_call_is_a_retryable_failure_with_its_status() {
        let outcome = throttled_outcome(
            throttled_line(429, Some(std::time::Duration::from_secs(12))),
            429,
            None,
        );
        assert_eq!(
            outcome.metadata.outcome_status,
            Some(ToolOutcomeStatus::FailedRetryable)
        );
        assert_eq!(outcome.metadata.http_status, Some(429));
        assert!(
            outcome
                .output
                .starts_with("rate limited by the server (HTTP 429); retry after 12 s."),
            "{}",
            outcome.output
        );
        assert!(!outcome.output.contains("The server said"));
    }

    /// The server's own reason (which limit, for how long) reaches the
    /// model with the refusal.
    #[test]
    fn a_throttled_call_carries_what_the_server_said() {
        let outcome = throttled_outcome(
            throttled_line(503, None),
            503,
            Some("Quota exceeded for quota metric 'Daily Requests'"),
        );
        assert!(
            outcome
                .output
                .starts_with("the server is temporarily unavailable (HTTP 503); retry later.")
        );
        assert!(
            outcome
                .output
                .ends_with("\nThe server said: Quota exceeded for quota metric 'Daily Requests'"),
            "{}",
            outcome.output
        );
    }
}

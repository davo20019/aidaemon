//! What one tool call runs with: the context the turn hands the dispatcher
//! ([`crate::engine::dispatcher::ToolDispatch`]) and the refusal of an
//! unknown tool.

use std::sync::Arc;

use aidaemon_channels::context::WorkspaceGrant;
use aidaemon_core::ChannelVisibility;
use aidaemon_tools::semantics::UserRole;
use aidaemon_tools::status::StatusUpdate;
use tokio::sync::mpsc;

/// How one tool call runs: the turn's identity, channel, authority and
/// boundaries the tool's call context is built from.
pub struct ToolExecCtx<'a> {
    /// The tree's file fence for this call, when agents share the workspace.
    pub file_fence: Option<Arc<crate::coordination::CallFence>>,
    /// The files the request's own work produced, kept for every run of its
    /// tree (handed to the tools that note or deliver them).
    pub produced_files: Option<aidaemon_tools::semantics::ProducedFiles>,
    pub session_id: &'a str,
    pub task_id: Option<&'a str>,
    /// The model that made this call: the one that reads the result, which a
    /// conversation can pin away from the daemon's own.
    pub model: Option<&'a str>,
    /// The owner/user's message text for this turn, used for synchronous
    /// provenance verification (e.g. `remember_fact` checking `evidence`).
    pub user_text: Option<&'a str>,
    pub status_tx: Option<mpsc::Sender<StatusUpdate>>,
    pub channel_visibility: ChannelVisibility,
    pub channel_id: Option<&'a str>,
    pub project_scope: Option<&'a str>,
    /// See `TurnScope::project`.
    pub project: Option<&'a aidaemon_core::ProjectRef>,
    pub trusted: bool,
    pub user_role: UserRole,
    /// Present only after `ChannelContext::active_workspace_grant` validated
    /// the exact guest/workspace/channel/sender binding.
    pub workspace_grant: Option<&'a WorkspaceGrant>,
    /// Exact action-bound authority for a call made under an autonomous
    /// mandate. It is issued by the execution loop and never model-visible.
    pub mandate_authority: Option<&'a aidaemon_work::mandates::MandateAuthorityGrant>,
    /// Dispatcher-owned identity of the originating model tool call.
    ///
    /// This is general causal lineage, not mandate-specific state: transparent
    /// adapters and detached work must retain it so their result can be joined
    /// back to the request. Mandate validation also binds its grant to this
    /// independently supplied identity.
    pub tool_call_id: Option<&'a str>,
    /// Rust-side hard boundary inherited from the request contract.
    pub mutation_forbidden: bool,
    /// The call came through the agent kernel, whose `ApprovalPolicy` asked
    /// the owner where needed (passed on to the tool as
    /// `ToolCallContext::kernel_approved` as `ApprovalScope::Call`).
    pub owner_approval_by_kernel: bool,
    /// Exact out-of-scope filesystem targets the controller declined to
    /// reject outright. Loop-owned; the tool must obtain user authority for
    /// them before running.
    pub scope_escalation: Option<&'a aidaemon_tools::semantics::ScopeEscalation>,
    /// The turn's actual authority, taint and root request, handed to
    /// `spawn_agent` in its call context's extensions so a child inherits
    /// what this turn had rather than a re-resolution at spawn time.
    pub turn_authority: Option<&'a crate::authority::InheritedAuthority>,
    /// The turn's trusted roots and the cwd relative paths resolve against,
    /// handed to `terminal` as `ToolCallContext::trust_roots`/`trust_cwd` so
    /// a run moved to the background records the trust its launch was
    /// judged with.
    pub trust_roots: Option<(&'a [String], &'a str)>,
    /// The call is the only one in a root turn's model response (passed on
    /// as `ToolCallContext::lone_root_call`).
    pub lone_root_call: bool,
    /// The MCP-registry tool the kernel bridged and judged at turn start
    /// for this call. A kernel call executes exactly this instance, never a
    /// fresh registry lookup, so a server reload mid-turn cannot swap in a
    /// tool nobody judged.
    pub mcp_tool: Option<&'a Arc<dyn aidaemon_tools::OutcomeTool>>,
    /// The kernel's handle for judging calls the tool makes on its own
    /// (a coding agent it drives asking to act), handed to the tool in its
    /// call context's extensions.
    pub nested: Option<&'a aidaemon_core::NestedCalls>,
    /// Owned fallback judge for detached/background coding-agent runs whose
    /// permission requests arrive after the launching tool batch returns.
    pub detached_judge: Option<Arc<crate::approvals::DetachedNestedJudge>>,
    /// Who sent the request this call works for and in which chat, handed
    /// to the tool in its call context's extensions: a tool that starts
    /// work the runtime continues later (a background command) continues
    /// it as that request, never as the internal owner channel.
    pub continuation_origin: Option<crate::device_cap::TurnOrigin>,
    /// The request's device ceiling, handed to the tool in its call
    /// context's extensions: work it continues later stays capped.
    pub device_cap: Option<crate::device_cap::DeviceCap>,
}

/// No adapter (native or MCP) is registered under the requested name, so the
/// call was refused before dispatch. Typed so the receipt boundary can record
/// `RejectedBeforeDispatch` instead of the `Dispatched` stamp it gives legacy
/// adapter errors.
#[derive(Debug)]
pub struct UnknownToolError {
    pub name: String,
    pub available: Vec<String>,
}

impl std::fmt::Display for UnknownToolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Unknown tool '{}'. Available tools: [{}]. Use one of these or respond with text only.",
            self.name,
            self.available.join(", ")
        )
    }
}

impl std::error::Error for UnknownToolError {}

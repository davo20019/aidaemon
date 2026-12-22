//! The one builder of a tool call's turn-wide facts.
//!
//! A tool sees each call twice: when the approval rules ask whether the
//! owner must allow it (`ToolSemantics::owner_approval_request`), and when
//! the dispatcher runs it. Both must hand it the same facts, or it judges
//! one call and runs another. Live 2026-12-21: the rules left out the task,
//! computer_use could not find the window it was asked about, said nothing,
//! and then refused its own click because nobody had approved it.
//!
//! So both sides build the context here, from [`TurnFacts`]. It has no
//! default: a fact added to it does not compile until both supply it. What
//! is only known when the call runs (its id, the live model, the mandate
//! grant, extensions) is set by the dispatcher on the result.

use aidaemon_core::{ChannelVisibility, ProjectRef};
use aidaemon_tools::semantics::{ScopeEscalation, ToolCallContext, UserRole};

/// What a turn knows about every call it makes, judged or run.
pub struct TurnFacts {
    pub session_id: String,
    pub grant_session: String,
    pub task_id: Option<String>,
    pub turn_id: Option<String>,
    pub user_message: Option<String>,
    pub user_role: Option<UserRole>,
    pub channel_visibility: Option<ChannelVisibility>,
    pub channel_id: Option<String>,
    pub trusted_session: bool,
    pub untrusted_source: bool,
    pub project: Option<ProjectRef>,
    pub project_scope: Option<String>,
    pub workspace_collaboration_root: Option<String>,
    pub scope_escalation: Option<ScopeEscalation>,
}

impl TurnFacts {
    /// The context a tool is handed for a call of this turn.
    pub fn into_context(self) -> ToolCallContext {
        let Self {
            session_id,
            grant_session,
            task_id,
            turn_id,
            user_message,
            user_role,
            channel_visibility,
            channel_id,
            trusted_session,
            untrusted_source,
            project,
            project_scope,
            workspace_collaboration_root,
            scope_escalation,
        } = self;
        ToolCallContext {
            session_id,
            grant_session,
            task_id,
            turn_id,
            user_message,
            user_role,
            channel_visibility,
            channel_id,
            trusted_session,
            untrusted_source,
            project,
            project_scope,
            workspace_collaboration_root,
            scope_escalation,
            ..Default::default()
        }
    }
}

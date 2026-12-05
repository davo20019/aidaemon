//! Coding agents an aidaemon agent hands work to: Claude Code, Codex, and
//! any other program the embedding agent can launch.
//!
//! Each agent is a [`CodingAgent`]: it names the program it launches, the
//! [`PermissionMode`]s it can run in, and how to launch it in each
//! ([`CodingAgent::prepare`]). When a mode needs the agent's own approval
//! requests answered, the launch comes with an [`AgentHost`] that speaks
//! the agent's protocol on its stdin and stdout and turns each request into
//! an [`AgentAction`] for the embedding agent's [`ActionJudge`] to decide.
//! This crate decides nothing: the judge is the embedding agent's own
//! safeguards (aidaemon judges an action exactly as it judges its model's
//! tool calls).
//!
//! Adding an agent is one type implementing [`CodingAgent`] and one entry in
//! a [`CodingAgents`] registry ([`CodingAgents::builtin`] holds the ones
//! this crate ships). An agent whose requests nobody can answer runs only
//! with [`PermissionMode::FullAccess`] ([`plain::PlainAgent`]).
//!
//! The process itself is the embedding agent's to run: this crate shapes
//! its arguments, environment and stdin ([`Launch`], [`Plan`]) and reads
//! its output through the host ([`read_through`]).

// Feature unification only (cargo-hakari); keeps the unused-dependency lint quiet.
use workspace_hack as _;

pub mod acp;
mod action;
mod agent;
pub mod claude;
pub mod codex;
pub mod conversations;
mod events;
mod jsonrpc;
mod mode;
mod models;
pub mod peer;
pub mod plain;
pub mod private_files;
mod readiness;
mod registry;
pub mod report;
mod sign_in;
mod stdin;
mod usage;

pub use action::{ActionJudge, AgentAction, AllowAll, TextEdit, Verdict};
pub use agent::{
    AgentHost, CodingAgent, Discovery, HostAnswers, HostStarter, Launch, LaunchArguments,
    McpEndpoint, Plan, PromptPlacement, RunRequest, read_through,
};
pub use events::{
    AgentEvent, AgentStep, BackgroundWork, PlanItem, PlanStatus, SAID_CHARS, StepTool, command_key,
    command_keys, command_words, host_of, is_coordination_tool, is_hand_off_tool, program_of,
};
pub use mode::{PermissionMode, mode_within, modes_within};
pub use models::{ModelListing, list_models};
pub use readiness::{
    AgentEffort, AgentModel, AgentModels, Checked, Probe, Readiness, check, check_models,
};
pub use registry::CodingAgents;
pub use report::{Check, Report};
pub use sign_in::{Delegation, SignIn, SignInMethod, SignInNote, SignedIn};
pub use usage::{UsageCheck, UsageLimit, UsageReadout, UsageWindow, usage_limit, usage_report};

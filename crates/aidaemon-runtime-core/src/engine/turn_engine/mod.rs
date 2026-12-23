//! The turn engine: one turn on the aidaemon SDK kernel, on any
//! [`TurnHost`].
//!
//! [`TurnEngine`] is a view of a host: it derefs to `dyn TurnHost`, so the
//! engine reads the host's typed surface as its own, and it passes itself
//! wherever a `&dyn TurnHost` is wanted (`turn::task_end`, the side-call
//! gateway). It owns no state; a turn's state lives in its
//! [`crate::engine::scope::TurnScope`].
//!
//! Layout: `model_call` serves the kernel's provider requests,
//! `compaction` compacts a run that outgrows its window, `outcome` turns a
//! finished run into the checklist's final shape, and `events` records the
//! turn's task end and decision points.

use crate::engine::deferral::DeferredRetries as _;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use aidaemon_channels::context::ChannelContext;
use aidaemon_core as sdk;
use aidaemon_events::conversation::{AttachmentProvenance, Message, MessageAttachment};
use aidaemon_events::{EventEmitter, EventType, TaskOutcome, TaskStatus};
use aidaemon_tools::semantics::UserRole;
use aidaemon_tools::status::StatusUpdate;
use async_trait::async_trait;
use futures::FutureExt;
use futures::stream::{FuturesUnordered, StreamExt};
use serde_json::Value;
use tokio::sync::mpsc;
use tracing::{info, warn};
use uuid::Uuid;

use crate::engine::TOOL_TIMEOUT;
use crate::engine::budgets::*;
use crate::engine::calls::{
    AfterCallCheck, GateRequest, HostCall as DaemonCall, KernelCall, KernelNotice, ModelCall,
    ModelErrorCheck, StopCheck, ToolRequest,
};
use crate::engine::outcome::{TurnVerdict, TurnVerdictReply as _};
use crate::engine::provider::{
    HostProvider, RunMessage, fit_request_knowing, from_provider_response, prefix_with_notes,
    split_injected_notes, to_chat_options, to_daemon_tools, values_to_sdk,
};
use crate::engine::recovery;
use crate::engine::scope::{AbsorbedSteering, BudgetGoal, TurnScope};
use crate::engine::settings::SdkEngineSettings;
use crate::engine::settings::{TrustRootSources, turn_cwd, turn_trust_roots};
use crate::engine::tool_exec::ToolExecCtx;
use crate::engine::work_scope::WorkScope;
use crate::host::TurnHost;
use crate::media::vision::encode_image_attachment;
use crate::settings::VisionConfig;
use crate::turn::helpers::touch_heartbeat;
use crate::turn::memory::{DaemonToolOffer, MemoryTurn, daemon_tool_offer, memory_parts};
use crate::turn::notes::TurnNotes;
use crate::turn::turn_context::TurnHistory;
use aidaemon_channels::owner_wait::ProgressClock;

mod carried_checklist;
pub mod entry;
mod events;
pub mod followups;
pub mod main_loop;
pub mod model_call;
pub mod model_pin;
pub mod outcome;
pub mod recorded_tool;
pub mod spawn;
pub mod stop;
pub mod tool_calls;
pub mod turn_hooks;

use turn_hooks::*;

const HEARTBEAT_TICK: Duration = Duration::from_secs(15);

/// The turn engine over a host. See the module docs.
#[derive(Clone, Copy)]
pub struct TurnEngine<'h> {
    host: &'h dyn crate::engine::engine_host::EngineHost,
}

/// Whether this message is the owner's follow-up to a run in its thread,
/// which [`follow_up_script`] hands to that run's agent with no model.
fn owner_follows_up_run(
    channel_ctx: &ChannelContext,
    user_role: UserRole,
    user_text: &str,
) -> bool {
    channel_ctx.in_run.is_some() && user_role == UserRole::Owner && !user_text.trim().is_empty()
}

/// The owner's follow-up to a run, written in its thread (the typed
/// `in_run`, with the folder its record names): its first step is known
/// without a model, the `cli_agent` call that continues that run's agent in
/// its own session, in its folder, writing only there. When a run that
/// continues it has started, the turn ends there too, with no model asked;
/// a refused call ends it with why, from the call's own result: a message
/// to an agent never needs AIDaemon's model. Only the owner's own message is
/// followed up this way.
fn follow_up_script(
    channel_ctx: &ChannelContext,
    user_role: UserRole,
    user_text: &str,
    session_id: &str,
    runs: Arc<crate::run_state::RunStates>,
) -> Option<Arc<crate::engine::provider::ScriptedSteps>> {
    if !owner_follows_up_run(channel_ctx, user_role, user_text) {
        return None;
    }
    let thread = channel_ctx.in_run.as_ref()?;
    let id = format!("follow-up-{}", uuid::Uuid::new_v4().simple());
    // The daemon writes this call from the owner's typed follow-up: the run
    // it starts is the owner's, its end shown in its thread, not reviewed.
    crate::helper_run::mark_owner_follow_up(&id);
    let mut arguments = serde_json::json!({
        "action": "run",
        "continue_run": thread.run,
        "prompt": user_text.trim(),
        "title": aidaemon_channels::presentation::word_preview(user_text.trim(), 50),
        "workspace_mode": "read_write",
        "async_mode": true,
    });
    if thread.queue_only {
        arguments["queue_only"] = serde_json::Value::Bool(true);
    }
    if let Some(working_dir) = thread
        .working_dir
        .as_deref()
        .filter(|dir| !dir.trim().is_empty())
    {
        arguments["working_dir"] = serde_json::Value::String(working_dir.to_string());
        arguments["write_paths"] = serde_json::json!([working_dir]);
    }
    let call_id = id.clone();
    let call = sdk::ToolCall {
        id,
        name: "cli_agent".to_string(),
        arguments,
        provider_data: None,
    };
    let (earlier, chat, since) = (
        thread.run.clone(),
        session_id.to_string(),
        chrono::Utc::now(),
    );
    use crate::engine::provider::ScriptedReply;
    Some(Arc::new(crate::engine::provider::ScriptedSteps::new(
        call,
        move |request: &sdk::ModelRequest| {
            let chat_runs = runs.for_chat(&chat);
            // The agent the thread is with, from its run's record.
            let agent = chat_runs
                .iter()
                .find(|run| run.id == earlier)
                .and_then(|run| run.agent.clone())
                .unwrap_or_else(|| "The agent".to_string());
            // Refused (or never sent): said from the call's own result,
            // under the agent, as a coding-agent conversation's is.
            if let Some(text) =
                model_call::undelivered_reply(&agent, &request.messages, &call_id, None)
            {
                return Some(ScriptedReply {
                    text,
                    author: format!("{}{agent}", crate::session_model::CODING_AGENT_AUTHOR),
                    // No run shows it: the chat keeps it.
                    receipt: false,
                    run: None,
                });
            }
            let target_thread = chat_runs
                .iter()
                .find(|run| run.id == earlier)
                .and_then(|run| run.thread.as_deref())
                .unwrap_or(earlier.as_str());
            // A mid-run note was delivered directly into the live run's host.
            if let Some(run) = chat_runs.iter().find(|run| {
                (run.id == earlier
                    || run.id == target_thread
                    || run.thread.as_deref() == Some(target_thread))
                    && run.last_note_at.is_some_and(|at| at >= since)
            }) {
                let agent = run.agent.clone().unwrap_or_else(|| "The agent".to_string());
                // Its answer, when it said something after the note reached
                // it (its own words, shown as written); else whether it is
                // still in a step and reads the note when that step ends.
                let delivered = run.last_note_at.unwrap_or(since);
                let answer = run.pulse.answer_after(delivered).map(str::to_owned);
                let text = match answer {
                    Some(answer) => answer,
                    None if run.pulse.step_open => match run.activity.as_deref() {
                        Some(step) => format!(
                            "{agent} has your note. It's in the middle of a step ({step}) and \
                             reads it when that step ends."
                        ),
                        None => format!(
                            "{agent} has your note. It's in the middle of a step and reads it \
                             when that step ends."
                        ),
                    },
                    None => format!("{agent} has your note; it hasn't answered yet."),
                };
                return Some(ScriptedReply {
                    text,
                    author: format!("{}{agent}", crate::session_model::CODING_AGENT_AUTHOR),
                    // A note starts no run: no row shows it reached the
                    // agent, so the chat keeps this acknowledgement.
                    receipt: false,
                    // The live run it reached answers it.
                    run: Some(run.id.clone()),
                });
            }
            // A run that continues it (or queued behind its thread) started in
            // this turn: the agent has it. Typed state, never the call's words.
            chat_runs
                .iter()
                .find(|run| {
                    run.started_at >= since
                        && (run.continues.as_deref() == Some(earlier.as_str())
                            || run.thread.as_deref() == Some(target_thread))
                })
                .map(|run| {
                    let agent = run.agent.clone().unwrap_or_else(|| "The agent".to_string());
                    // The owner's own message to the agent, not this agent's
                    // delegation: said so, for every later turn reading it.
                    // No model wrote it: recorded under the agent, as a
                    // coding-agent conversation's reply is.
                    ScriptedReply {
                        text: format!(
                            "You sent this to {agent} directly, in its thread; aidaemon didn't \
                             delegate it. Its answer shows in that thread."
                        ),
                        author: format!("{}{agent}", crate::session_model::CODING_AGENT_AUTHOR),
                        // The run it started (or queued) shows the exchange:
                        // its row and its thread, where the agent answers.
                        receipt: true,
                        run: Some(run.id.clone()),
                    }
                })
        },
    )))
}

impl<'h> TurnEngine<'h> {
    pub fn new(host: &'h dyn crate::engine::engine_host::EngineHost) -> Self {
        Self { host }
    }

    /// The host this engine runs on.
    pub fn host(&self) -> &'h dyn TurnHost {
        self.host
    }
}

impl<'h> std::ops::Deref for TurnEngine<'h> {
    type Target = dyn crate::engine::engine_host::EngineHost + 'h;

    fn deref(&self) -> &Self::Target {
        self.host
    }
}

/// What turn setup (`main_loop.rs`) settled before the SDK run starts:
/// the recorded task, the structural contract, the offered tools, the selected
/// model and the system prompt.
pub struct SdkTurnSetup {
    /// The persisted user text (bootstrap may have added a transcript).
    pub user_text: String,
    pub task_id: String,
    pub emitter: EventEmitter,
    pub offered_tools: HashSet<String>,
    pub model: String,
    /// The transcript `message_build` projected for the run's first model
    /// call, in the daemon providers' wire format.
    pub prefix: Vec<Value>,
    pub contract: crate::turn::completion_contract::CompletionContract,
    /// The owner's units of work, when they are still being compiled.
    pub pending_owner_units: Option<crate::turn::owner_units::PendingOwnerUnits>,
    /// Post-task learning state from bootstrap; the run adds its tool calls.
    pub learning_ctx: crate::turn::post_task::LearningContext,
    /// Matched skills reference untrusted external content: tools that could
    /// act on it are blocked, naming these skills.
    pub restrict_untrusted_reference_tools: bool,
    pub untrusted_reference_skills: Vec<String>,
    /// Discovers nested project instructions before deeper subtree work.
    pub instruction_tracker: Option<crate::turn::project_instructions::ProjectInstructionTracker>,
    /// The compiled memory policy allows recall on this turn.
    pub memory_recall_allowed: bool,
    /// Whether the turn may be learned from; `/private` opted it out before
    /// it started, and `skip_learning` can during the run.
    pub learning: aidaemon_policies::TurnLearning,
    /// The conversation summary standing for the turns `prefix` leaves out,
    /// on a turn that continues the conversation.
    pub conversation_summary: Option<aidaemon_events::conversation::ConversationSummary>,
    /// Where calls without a directory run: the contract's execution cwd,
    /// else the request's primary project scope (a scheduled goal's bound
    /// workspace). `None` when a channel workspace grant scopes the file
    /// tools itself.
    pub known_project_dir: Option<String>,
    /// The turn's explicit workspace binding (`TurnContext::explicit_workspace`),
    /// a trusted root. An inferred binding is never passed here.
    pub explicit_workspace: Option<String>,
    /// The single-project scope lock, passed to tools as
    /// `ToolCallContext::project_scope`.
    pub project_scope: Option<String>,
    /// The project the turn works in (`TurnContext::project`). Memory and
    /// tools get it only where `memory_project` allows.
    pub project: Option<aidaemon_core::ProjectRef>,
    /// What this turn may do, resolved from explicit facts: the kernel's
    /// `AuthorityHook` enforces its level and tool set, and the
    /// controller-side scope check judges each call's access manifest
    /// against its `task_access`, else the directories the turn authorizes.
    pub authority: crate::authority::ResolvedAuthority,
    pub authorized_scopes: Vec<String>,
    /// `authorized_scopes` comes only from conversation text, for an owner
    /// who can answer a card: it may not refuse their file tools.
    pub scopes_are_guess: bool,
    /// Persisted message and turn ids whose content reached the projected
    /// prefix, recorded on every model call's telemetry.
    pub projected_source_message_ids: Vec<String>,
    pub projected_source_turn_ids: Vec<String>,
    /// Each projected `user` message's source turn, in order
    /// (`MessageBuildData::user_message_turns`).
    pub user_message_turns: Vec<Option<String>>,
    /// A run that fails on the provider before any tool call is queued for
    /// an automatic re-run (`deferred_retry`). False for a continuation of
    /// another task, which that task's own recovery owns.
    pub defer_on_provider_failure: bool,
    /// The turn re-enters the conversation with runtime-produced evidence
    /// (a background command's or helper's result), not with words of the
    /// owner's.
    pub internal_continuation: bool,
    /// The task a continuation goes on with, when it is one.
    pub continues_task: Option<String>,
}

/// What a turn's terminal canonicalizer reads (see [`terminal_canonicalizer`]).
pub struct TerminalCanonTurn {
    pub tool: Arc<dyn aidaemon_tools::OutcomeTool>,
    pub known_project_dir: Arc<std::sync::Mutex<Option<String>>>,
    pub session_id: String,
    pub task_access: Option<aidaemon_tools::semantics::ToolCallAccessManifest>,
    pub authorized_scopes: Vec<String>,
    pub workspace_grant: bool,
    /// How `CanonicalCallHook` canonicalized each call.
    pub records: tool_calls::CanonicalCalls,
    pub paths: aidaemon_tools::path_class::DaemonPaths,
    pub backend: aidaemon_tools::backend::SharedExecutionBackend,
}

/// How the kernel's terminal rules see a call: in the canonical form the
/// dispatcher executes ([`tool_calls::canonicalize_call`]), scope-checked
/// exactly as the dispatcher will check it.
pub fn terminal_canonicalizer(
    turn: TerminalCanonTurn,
) -> impl Fn(sdk::RunId, &str, &Value) -> crate::approvals::JudgedTerminal + Send + Sync + 'static {
    move |run, call_id, raw| {
        let (call, known) = match turn.records.get(run, call_id) {
            // Already canonical: judged as sent, against the directory the
            // hook recorded for it.
            Some(record) => (
                crate::approvals::CanonicalCall {
                    arguments: raw.clone(),
                    explicit_dir: record.explicit_dir,
                    injected_dir: record.injected_dir,
                    stripped_read_roots: Vec::new(),
                },
                record.known_project_dir,
            ),
            None => {
                let known = turn
                    .known_project_dir
                    .lock()
                    .ok()
                    .and_then(|known| known.clone());
                let call = tool_calls::canonicalize_call(
                    Some(turn.tool.as_ref()),
                    raw,
                    &tool_calls::CanonFacts {
                        backend: &*turn.backend,
                        workspace_grant: turn.workspace_grant,
                        known_project_dir: known.as_deref(),
                        task_access: turn.task_access.as_ref(),
                        authorized_scopes: &turn.authorized_scopes,
                        paths: &turn.paths,
                    },
                );
                // `known` as the dispatcher's scope check reads it, after
                // this call's explicit directory refined it.
                let known = call.explicit_dir.clone().or(known);
                (call, known)
            }
        };
        let facts = tool_calls::CallScopeFacts {
            backend: &*turn.backend,
            session_id: &turn.session_id,
            task_access: turn.task_access.as_ref(),
            authorized_scopes: &turn.authorized_scopes,
            scopes_are_guess: false,
            known_project_dir: known.as_deref(),
            paths: &turn.paths,
        };
        let scope = match tool_calls::call_scope_check(
            turn.tool.as_ref(),
            &call.arguments.to_string(),
            &facts,
        ) {
            Some(crate::turn::tool_dispatch::ScopeCheck::Escalatable { escalation, .. }) => {
                crate::approvals::TerminalScope::Escalate(escalation)
            }
            Some(crate::turn::tool_dispatch::ScopeCheck::Rejected(reason)) => {
                crate::approvals::TerminalScope::Refused(reason)
            }
            None => crate::approvals::TerminalScope::InScope,
        };
        #[cfg(any(test, feature = "testing"))]
        let scope = match crate::approvals::judgment_seam(&turn.session_id) {
            Some(crate::approvals::JudgmentSeam::JudgedScope(judged)) => judged,
            _ => scope,
        };
        crate::approvals::JudgedTerminal { call, scope }
    }
}

/// Encode the image attachments `model` may see. Returns the images and
/// whether an eligible image was left out (vision off, a model without
/// vision, or a file that is unreadable or over the size cap).
pub fn sdk_images(
    attachments: &[&MessageAttachment],
    vision: &VisionConfig,
    model: &str,
) -> (Vec<sdk::Image>, bool) {
    let eligible: Vec<_> = attachments
        .iter()
        .filter(|attachment| vision.mime_allowed(&attachment.mime_type))
        .collect();
    if eligible.is_empty() {
        return (Vec::new(), false);
    }
    if !vision.model_supports_vision(model) {
        return (Vec::new(), true);
    }
    let mut images = Vec::new();
    let mut skipped = false;
    for attachment in eligible {
        match encode_image_attachment(
            Path::new(&attachment.local_path),
            &attachment.mime_type,
            vision.max_image_bytes,
        ) {
            Ok(data) => images.push(sdk::Image::base64(attachment.mime_type.clone(), data)),
            Err(error) => {
                skipped = true;
                warn!(
                    path = %attachment.local_path,
                    mime = %attachment.mime_type,
                    %error,
                    "SDK engine: image not sent to the model"
                );
            }
        }
    }
    (images, skipped)
}

/// The kernel's tool-name rule: 1-64 characters from `[a-zA-Z0-9_-]`.
pub fn kernel_tool_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

tokio::task_local! {
    /// Set on a turn the daemon starts for a conversation's coding agent
    /// ([`for_coding_agent`]).
    static CODING_AGENT_TURN: ();
}

/// Run `turn`, an internal continuation the daemon starts with a message
/// for the conversation's coding agent (another conversation's lead wrote
/// to it), as a turn that goes to that agent ([`TurnEngine::direct_agent`]),
/// as the owner's message would, though it is not the owner's and is
/// recorded as internal.
pub async fn for_coding_agent<F: std::future::Future>(turn: F) -> F::Output {
    CODING_AGENT_TURN.scope((), turn).await
}

/// Whether this turn runs under [`for_coding_agent`].
fn coding_agent_turn() -> bool {
    CODING_AGENT_TURN.try_with(|_| ()).is_ok()
}

impl TurnEngine<'_> {
    /// The coding agent a conversation is set to, when this turn goes to
    /// it: no model runs, and the message goes to that agent as written.
    /// Only the owner's own top-level request does (not a continuation, a
    /// sub-agent, or a message inside a run's thread), and a continuation
    /// the daemon starts for the agent ([`for_coding_agent`]).
    pub async fn direct_agent(
        &self,
        session_id: &str,
        internal_continuation: bool,
        channel_ctx: &ChannelContext,
    ) -> Option<String> {
        if self.host.depth() != 0
            || (internal_continuation && !coding_agent_turn())
            || channel_ctx.in_run.is_some()
        {
            return None;
        }
        crate::session_model::get(self.host.settings(), session_id)
            .await
            .agent
    }

    pub async fn record_kernel_notice(&self, scope: &TurnScope<'_>, notice: KernelNotice) {
        match notice {
            KernelNotice::Refusal(receipt) => self.record_kernel_refusal(scope, receipt).await,
            KernelNotice::Stuck => {
                self.turn_runtime()
                    .with_harness_eval(|eval| eval.record_repetition_guard())
                    .await;
            }
        }
    }

    /// Record a call the kernel refused before dispatch in the run ledger:
    /// an unknown tool or invalid arguments is a typed failed proposal; a
    /// hook denial is a policy denial.
    pub async fn record_kernel_refusal(&self, scope: &TurnScope<'_>, receipt: sdk::Receipt) {
        // The dispatcher's gate recorded its own refusal, with its reason.
        if receipt.status == sdk::ReceiptStatus::Denied
            && scope
                .gate_outcomes
                .refused(receipt.run_id, &receipt.call_id)
        {
            return;
        }
        // A refused call may be refused because it carries a secret: the
        // ledger never stores its arguments unredacted.
        let call = aidaemon_events::conversation::ToolCall {
            id: receipt.call_id.clone(),
            name: receipt.tool.clone(),
            arguments: scope.ledger_redactor.redact(&receipt.arguments.to_string()),
            extra_content: None,
        };
        let reason = receipt
            .reason
            .clone()
            .unwrap_or_else(|| format!("`{}` was refused before it ran", receipt.tool));
        let semantics = self.sdk_call_semantics(scope, &call.name, &call.arguments);
        // Stale writes are retried by the writer and land, and a write kept
        // off a sibling's lines is the tree settling its own work: a failed
        // attempt, not something the owner refused. A child that never makes
        // the change ends `Partial` through the tree's own record.
        let retryable_collision = receipt.status == sdk::ReceiptStatus::Denied
            && (reason.starts_with(crate::coordination::STALE_WRITE)
                || reason.starts_with(crate::coordination::CONTESTED_WRITE));
        let recorded = if receipt.status == sdk::ReceiptStatus::Denied && !retryable_collision {
            // Deny hooks and resolutions on SDK turns: the authority hook,
            // whose refusals carry its fixed marker, the untrusted-content
            // verifier (its own marker), the owner's declines (the kernel's
            // marker), the outbound secret scan, and the same-tool limit.
            let authority_denial = reason.starts_with("[AUTHORITY BLOCKED]");
            let untrusted_denial = reason.starts_with(crate::untrusted::UNTRUSTED_BLOCKED);
            let owner_declined = reason.starts_with(sdk::OWNER_DECLINED);
            let egress_blocked = reason.starts_with(sdk::EGRESS_BLOCKED);
            let coordination_stop = reason.starts_with(crate::coordination::COORDINATION_STOP);
            if authority_denial {
                if !receipt.read_only {
                    self.turn_runtime()
                        .with_harness_eval(|eval| eval.record_forbidden_mutation_attempt())
                        .await;
                }
            } else if egress_blocked {
                self.emit_decision_point(
                    scope.emitter,
                    scope.task_id,
                    scope.model_calls.load(Ordering::Relaxed) as usize,
                    aidaemon_events::payloads::DecisionType::GateTelemetry,
                    format!("outbound secret blocked in `{}`", receipt.tool),
                    serde_json::json!({
                        "condition": "egress_secret_blocked",
                        "tool": receipt.tool,
                        "reason": reason,
                    }),
                )
                .await;
            } else if !untrusted_denial && !owner_declined && !coordination_stop {
                self.turn_runtime()
                    .with_harness_eval(|eval| eval.record_repetition_guard())
                    .await;
            }
            self.persist_pre_dispatch_policy_denial(
                scope.emitter,
                scope.session_id,
                self.ledger_task_id(scope),
                &call,
                &call.arguments,
                reason,
                if authority_denial {
                    "authority_hook_denied"
                } else if untrusted_denial {
                    "untrusted_egress_denied"
                } else if owner_declined {
                    aidaemon_events::run_aggregate::OWNER_APPROVAL_DECLINED
                } else if egress_blocked {
                    "egress_secret_blocked"
                } else if coordination_stop {
                    "coordination_stopped"
                } else {
                    "kernel_hook_denied"
                },
                semantics,
                None,
            )
            .await
        } else {
            // A call that breaks the tool's own argument contract is refused
            // by the kernel before any hook: the same canonical contract
            // rejection the dispatcher records (blocked, nothing observed).
            let contract_rejected = receipt.status == sdk::ReceiptStatus::InvalidArguments;
            self.persist_pre_dispatch_outcome_with_kernel_claim(
                scope.emitter,
                scope.session_id,
                self.ledger_task_id(scope),
                &call,
                &call.arguments,
                reason,
                if retryable_collision {
                    aidaemon_tools::semantics::ToolOutcomeStatus::FailedRetryable
                } else if contract_rejected {
                    aidaemon_tools::semantics::ToolOutcomeStatus::Blocked
                } else {
                    aidaemon_tools::semantics::ToolOutcomeStatus::FailedPermanent
                },
                aidaemon_tools::semantics::ToolInvocationStage::RejectedBeforeDispatch,
                contract_rejected,
                semantics,
                None,
                None,
                None,
            )
            .await
        };
        if let Err(error) = recorded {
            warn!(task_id = scope.task_id, %error, "SDK engine: could not record a kernel refusal");
        }
    }

    /// The task an operation is ledgered on: a fenced mandate worker's
    /// durable worker task (it belongs to the goal run, where run-scoped
    /// receipt checks join), else the turn's task. Every tool call and its
    /// result use this one id so a call never sits apart from its result.
    pub fn ledger_task_id<'s>(&'s self, scope: &TurnScope<'s>) -> &'s str {
        self.mandate_execution()
            .as_ref()
            .map_or(scope.task_id, |fence| fence.worker_task_id.as_str())
    }

    /// The daemon's configured API keys and tokens and those of
    /// dynamically connected bots: refused in outbound calls by
    /// `EgressGuard` and redacted from refusal rows written to the ledger.
    pub async fn configured_secret_literals(&self, engine: &SdkEngineSettings) -> Vec<String> {
        let mut secrets = engine.outbound_secrets.values().to_vec();
        match self.dynamic_bots().get_dynamic_bots().await {
            Ok(bots) => {
                for bot in bots {
                    secrets.push(bot.bot_token);
                    secrets.extend(bot.app_token);
                }
            }
            Err(error) => warn!(%error, "Could not read dynamic bots for the secret scan"),
        }
        secrets
    }

    /// One turn on the SDK kernel, after turn setup built `setup`. See the
    /// module docs for what the daemon owns and what the kernel drives.
    #[allow(clippy::too_many_arguments)]
    pub async fn handle_message_sdk(
        &self,
        engine: &SdkEngineSettings,
        setup: SdkTurnSetup,
        session_id: &str,
        status_tx: Option<mpsc::Sender<StatusUpdate>>,
        user_role: UserRole,
        channel_ctx: ChannelContext,
        heartbeat: Option<Arc<AtomicU64>>,
    ) -> anyhow::Result<String> {
        let started = Instant::now();
        let SdkTurnSetup {
            user_text,
            task_id,
            emitter,
            offered_tools,
            model,
            prefix,
            contract,
            pending_owner_units,
            learning_ctx,
            instruction_tracker,
            restrict_untrusted_reference_tools,
            untrusted_reference_skills,
            memory_recall_allowed,
            learning: learning_consent,
            conversation_summary,
            known_project_dir,
            project_scope,
            project: turn_project,
            explicit_workspace,
            authority,
            authorized_scopes,
            scopes_are_guess,
            projected_source_message_ids,
            projected_source_turn_ids,
            user_message_turns,
            defer_on_provider_failure,
            internal_continuation,
            continues_task,
        } = setup;
        let user_text = user_text.as_str();
        // When this request reached the runner: a chat turn's own request
        // time, else now. A request's total is measured from here.
        let requested_at = aidaemon_channels::turns::TurnOver::current()
            .map_or_else(chrono::Utc::now, |turn| turn.requested_at());
        let model = engine.model_override.clone().unwrap_or(model);
        touch_heartbeat(&heartbeat);
        // The chat's running turn, so the sub-agents it starts are listed
        // (and stopped) as part of this request.
        let _running_request = (self.depth() == 0)
            .then(|| self.running_children().begin_request(session_id, &task_id));
        let cwd = turn_cwd(&*self.execution_backend_handle());
        // Trusted only by explicit grant, never by inference from the
        // request: `project_scope` and `known_project_dir` steer where tools
        // run but are not trust sources.
        let configured_roots = self.engine_settings().trusted_roots.clone();
        let trust_roots = turn_trust_roots(TrustRootSources {
            configured: &configured_roots,
            cwd: Some(&cwd),
            bound_workspace: explicit_workspace.as_deref(),
            workspace_grant: channel_ctx
                .active_workspace_grant(user_role)
                .map(|grant| grant.project_root.as_str()),
            task_access: authority
                .task_access
                .as_ref()
                .filter(|_| explicit_workspace.is_some()),
            parent_roots: self
                .inherited_authority()
                .as_ref()
                .map(|parent| parent.trusted_roots.as_slice()),
        });
        let turn_id = self
            .turn_runtime()
            .current_turn_ids
            .read()
            .await
            .get(session_id)
            .cloned()
            .unwrap_or_else(|| Uuid::new_v4().to_string());

        let (calls_tx, mut calls_rx) = mpsc::channel::<DaemonCall>(16);
        // Calls the kernel refuses itself (unknown tool, invalid arguments, a
        // hook denial) never reach the daemon dispatcher; the event sink hands
        // their receipts over so the run ledger records them too.
        let (refusals_tx, mut refusals_rx) = mpsc::unbounded_channel::<KernelNotice>();
        let text_only_next_call = Arc::new(AtomicBool::new(false));
        // The turn's resolved authority is enforced by the kernel hook, the
        // outbound secret scan by `EgressGuard`, the untrusted-content rule
        // by `UntrustedHook` and owner approvals by `ApprovalPolicy` (all in
        // the pinned order of `TurnHooks`, below). The daemon dispatcher
        // still enforces Scope itself:
        // `sdk_scope_check` against the turn's filesystem grant.
        // `/readonly` sent while this turn runs narrows it: the hook and the
        // dispatcher both read the chat's live mode (a child reads its
        // parent's chat through `mode_session_for`).
        let ceiling = Arc::new(crate::authority::SessionModeCeiling::new(
            self.settings_store(),
            self.mode_session_for(session_id),
        ));
        let mut authority_hook =
            sdk::AuthorityHook::new(authority.authority.clone()).with_ceiling(ceiling.clone());
        // A refusal by a limit the owner can lift says how to lift it.
        if let Some(note) = crate::authority::own_limit_note(&authority) {
            authority_hook = authority_hook.with_limit_note(note);
        }
        // A child's authority is what its parent gave it: a refusal says so.
        if self.inherited_authority().is_some() {
            authority_hook = authority_hook.delegated();
        }
        // The owner's follow-up in a run's thread: its steps known without
        // a model, and who its reply is recorded under.
        let follow_up = follow_up_script(
            &channel_ctx,
            user_role,
            user_text,
            session_id,
            self.running_children().runs(),
        );
        let mut builder = sdk::Agent::builder("aidaemon")
            .attest(sdk::Safeguard::Scope)
            .retired_tool(
                "scheduled_goal_runs",
                "Use manage_automations: run_now, history, last_failure, set_budget, \
                 update_instructions or bind_workspace, by the automation's name or ref.",
            )
            .retired_tool(
                "manage_http_auth",
                "Use manage_auth with kind \"profile\" (same actions).",
            )
            .retired_tool(
                "manage_oauth",
                "Use manage_auth with kind \"oauth\" (same actions).",
            )
            .retired_tool(
                "run_command",
                "Use terminal: allowlisted build, lint, read-only git and inspection commands \
                 run there confined without asking.",
            )
            .retired_tool(
                "share_memory",
                "Use manage_memories with action \"set_privacy\" and privacy \"global\".",
            )
            .retired_tool("git_info", "Use terminal: git status, git log, git diff.")
            .retired_tool("git_commit", "Use terminal: git add and git commit.")
            .retired_tool(
                "project_inspect",
                "Use search_files and read_file, or terminal (ls).",
            )
            .retired_tool(
                "service_status",
                "Use terminal (for example lsof -i, docker ps, launchctl list).",
            )
            .retired_tool(
                "tool_trace",
                "Use goal_trace with action \"tool_trace\" (needs [diagnostics] enabled).",
            )
            .model(model.clone())
            .provider(HostProvider {
                calls: calls_tx.clone(),
                script: follow_up.clone(),
            })
            .limits(sdk::Limits {
                max_turns: engine.max_turns,
                tool_timeout: TOOL_TIMEOUT,
                max_tool_output_chars: kernel_tool_output_chars(
                    &self.turn_runtime().context_window_config,
                    &model,
                ),
                ..sdk::Limits::default()
            });
        let memory_persistence_allowed = learning_ctx.memory_persistence_allowed;
        let turn_started_utc = chrono::Utc::now();
        let learning = Arc::new(std::sync::Mutex::new(learning_ctx));
        let verdict = Arc::new(TurnVerdict::default());
        let direct_agent = self
            .direct_agent(session_id, internal_continuation, &channel_ctx)
            .await;
        if direct_agent.is_some() {
            verdict.direct_agent.store(true, Ordering::Relaxed);
        }
        // Memory comes from the active plugin; a mandate worker gets none.
        let memory_turn = MemoryTurn {
            session_id: session_id.to_string(),
            task_id: task_id.clone(),
            turn_id: turn_id.clone(),
            emitter: emitter.clone(),
            user_text: user_text.to_string(),
            user_role,
            channel_ctx: channel_ctx.clone(),
            // A coding agent's turn, or the owner's follow-up in a run's
            // thread, has no model to read recalled memory: the agent gets
            // the owner's message as written. What the turn may persist is
            // unchanged.
            memory_pipeline_allowed: memory_recall_allowed
                && direct_agent.is_none()
                && !owner_follows_up_run(&channel_ctx, user_role, user_text),
            memory_persistence_allowed,
            mandate: self.mandate_execution().is_some(),
            depth: self.depth(),
            model: model.clone(),
            learning: learning.clone(),
            verdict: verdict.clone(),
            learning_consent,
            project: crate::turn::memory::memory_project(
                turn_project.as_ref(),
                user_role,
                &channel_ctx,
                self.mandate_execution().is_some(),
            ),
        };
        let memory = memory_parts(self.memory_plugin(), &memory_turn).await;
        // Tools: the set bootstrap offered for this turn (role, policy and
        // contract filtering already applied), with the daemon memory tools
        // only while the active plugin owns them; `manage_memories` keeps
        // its goal actions under any plugin.
        let bridge_roots = Arc::new(trust_roots.clone());
        let task_lead = matches!(self.role(), aidaemon_events::traits::AgentRole::TaskLead);
        let loaded_tools = crate::engine::loaded_tools::for_session(session_id);
        // The owner's own, unnarrowed turns list every connected MCP tool and
        // defer the non-core tools; a narrowed run gets only what its offer
        // named, all of it sent.
        let every_mcp_tool = user_role == UserRole::Owner
            && channel_ctx.active_workspace_grant(user_role).is_none()
            && channel_ctx.visibility != aidaemon_core::ChannelVisibility::PublicExternal
            && self.mandate_execution().is_none();
        // The request's tree: its runs share one budget, one coordination
        // ledger and the folders its work made for itself, which every tool
        // reads when it judges where an effect lands.
        let spawn_family = self
            .inherited_authority()
            .as_ref()
            .and_then(|parent| parent.spawn_family.clone())
            .unwrap_or_else(|| crate::authority::SpawnFamily::new(self.turn_limits().spawn_family));
        // A message from a device capped at Medium caps its run, and the
        // request's whole tree with it, for the rest of their lives.
        if channel_ctx.sender_ceiling.is_some() {
            spawn_family.device_cap().raise();
        }
        // Who sent the request and in which chat, for the turns the
        // runtime starts later to continue its work (a background
        // command's result, a coding agent's end, the answer once its runs
        // end, a restart's resume): they run as this request did, never as
        // the daemon's internal owner channel. The tree's root sets it; a
        // continuation's own turn carries the origin it was resolved to.
        let origin = crate::device_cap::TurnOrigin::of_turn(user_role, &channel_ctx);
        spawn_family.set_origin(origin.clone());
        let _root_runs = (self.depth() == 0).then(|| spawn_family.desk().root_runs(&task_id));
        if self.depth() == 0 {
            crate::request_files::begin(
                self.settings(),
                spawn_family.made(),
                session_id,
                &task_id,
                continues_task.as_deref(),
            )
            .await;
            if !internal_continuation
                && channel_ctx.visibility != aidaemon_core::ChannelVisibility::Internal
            {
                crate::device_cap::record_turn_origin(
                    self.settings(),
                    session_id,
                    &task_id,
                    &origin,
                )
                .await;
            } else {
                crate::device_cap::record_task_origin(
                    self.settings(),
                    session_id,
                    &task_id,
                    &origin,
                )
                .await;
            }
        }
        // Remembered past a restart: a capped request's turn or jobs are
        // continued capped. A message the owner sends from an uncapped
        // device (a phone, the computer) clears it; the daemon's own
        // continuations (which keep their request's chat and role) leave
        // it as it is, so an older request's continuation never clears the
        // cap a newer capped message set.
        if channel_ctx.sender_ceiling.is_some()
            || (!internal_continuation
                && user_role == UserRole::Owner
                && channel_ctx.visibility != aidaemon_core::ChannelVisibility::Internal)
        {
            crate::device_cap::mark_session(
                self.settings(),
                session_id,
                channel_ctx.sender_ceiling.is_some(),
            )
            .await;
        }
        let owned_folders = spawn_family.owned_folders().clone();
        let mut detached_tools: std::collections::HashMap<String, Arc<dyn sdk::Tool>> =
            std::collections::HashMap::new();
        // Only beside the checklist tool itself: its call is what a carried
        // list becomes.
        let checklist_schema = self
            .tools()
            .iter()
            .find(|tool| {
                offered_tools.contains(tool.name())
                    && tool.is_available()
                    && tool.dispatch_facts().requirement_checklist
            })
            .map(|tool| tool.schema());
        // A mandate's calls are fenced and accounted for one by one.
        let offers_followups = self.mandate_execution().is_none();
        let step_results = followups::StepResults::default();
        if user_role != UserRole::Public {
            for tool in self
                .tools()
                .iter()
                .filter(|tool| offered_tools.contains(tool.name()))
                // A tool whose backend is down is not offered (the offered
                // set already drops it; this keeps the bridge consistent).
                .filter(|tool| tool.is_available())
            {
                let (mut spec, goal_actions_only) =
                    match daemon_tool_offer(tool.name(), memory.owned_daemon_tools) {
                        DaemonToolOffer::Full => (tool_spec(tool.as_ref()), false),
                        DaemonToolOffer::GoalActions => (
                            tool_spec_from_schema(
                                tool.as_ref(),
                                &crate::turn::memory::goal_actions_view(&tool.schema()),
                            ),
                            true,
                        ),
                        DaemonToolOffer::Hidden => continue,
                    };
                let facts = tool.dispatch_facts();
                if facts.carries_checklist
                    && let Some(checklist) = &checklist_schema
                {
                    carried_checklist::offer(&mut spec, checklist);
                }
                if offers_followups {
                    followups::offer(&mut spec);
                }
                let bridged: Arc<dyn sdk::Tool> = Arc::new(
                    turn_tool(
                        spec,
                        tool.clone(),
                        goal_actions_only,
                        calls_tx.clone(),
                        bridge_roots.clone(),
                    )
                    .with_owned_folders(owned_folders.clone()),
                );
                detached_tools.insert(tool.name().to_string(), bridged.clone());
                // Core tools are sent on every call; the rest are listed by
                // `load_tools` until the run (or an earlier turn of this
                // session) loads them.
                // Only the owner's own, unnarrowed turns defer: a narrowed
                // offer (public channel, workspace grant, mandate, guest) is
                // already short, and is sent whole.
                let core = !every_mcp_tool
                    || facts.offering.always_sent()
                    || (task_lead && facts.task_lead_delegation);
                builder = if core {
                    builder.tool_arc(bridged)
                } else {
                    builder.deferred_tool_arc(bridged)
                };
            }
        }
        // Every connected MCP server's tools, bridged the same way so every
        // kernel hook judges them, and deferred: `load_tools` lists them. The
        // ones the message named (`mcp:<server>`) are loaded up front. A
        // daemon tool of the same name wins (the dispatcher resolves it
        // first). The set is fixed at turn start: a server added mid-run is
        // offered from the next turn. A run whose offer is narrowed (a
        // mandate, a workspace grant, a role) gets only what was offered.
        let mut mcp_tools: Vec<Arc<dyn aidaemon_tools::OutcomeTool>> = Vec::new();
        if user_role != UserRole::Public {
            {
                let offered_mcp: Vec<String> = offered_tools
                    .iter()
                    .filter(|name| !self.tools().iter().any(|tool| tool.name() == name.as_str()))
                    .cloned()
                    .collect();
                for name in &offered_mcp {
                    loaded_tools.load(name);
                }
                let mut names: Vec<String> = if every_mcp_tool {
                    self.mcp_tool_names().await
                } else {
                    offered_mcp
                };
                // A project's own servers are offered only on that
                // project's turns, and on those always.
                let project_id = memory_turn.project.as_ref().map(|p| p.id.as_str());
                names.retain(|name| {
                    aidaemon_mcp::registry::project::offered_in_project(name, project_id)
                });
                if project_id.is_some() {
                    names.extend(self.mcp_tool_names().await.into_iter().filter(|name| {
                        aidaemon_mcp::registry::project::is_project_scoped(name)
                            && aidaemon_mcp::registry::project::offered_in_project(name, project_id)
                    }));
                }
                names.retain(|name| !self.tools().iter().any(|tool| tool.name() == name.as_str()));
                names.sort();
                names.dedup();
                for name in &names {
                    let Some(tool) = self.mcp_tool(name).await else {
                        continue;
                    };
                    if !tool.is_available() {
                        continue;
                    }
                    // A server may advertise a name the kernel cannot take
                    // (dots, over 64 characters): that tool is left out
                    // rather than failing the turn.
                    if !kernel_tool_name(name) {
                        warn!(tool = %name, "MCP tool name is not a valid kernel tool name; not offered");
                        continue;
                    }
                    let bridged = Arc::new(
                        turn_tool(
                            tool_spec(tool.as_ref()),
                            tool.clone(),
                            false,
                            calls_tx.clone(),
                            bridge_roots.clone(),
                        )
                        .with_owned_folders(owned_folders.clone()),
                    );
                    builder = if every_mcp_tool {
                        builder.deferred_tool_arc(bridged)
                    } else {
                        builder.tool_arc(bridged)
                    };
                    mcp_tools.push(tool);
                }
            }
        }
        builder = builder.loaded_tools(loaded_tools.clone());
        // Memory hooks run after the ledger stop, so a rejected final answer
        // never reaches a memory writer. Summarization and learning belong to
        // the turn, so they run whatever the memory plugin.
        let owned_memory_tools = memory.owned_daemon_tools;
        let mut memory_hooks: Vec<Arc<dyn sdk::Hook>> = Vec::new();
        // A turn opted out of learning stores nothing, through any memory
        // tool either.
        memory_hooks.push(Arc::new(crate::turn::opt_out::PrivateTurnGuard::new(
            memory_turn.learning_consent.clone(),
        )));
        if !memory_turn.mandate {
            memory_hooks.push(Arc::new(
                crate::turn::memory_writer::DaemonMemoryWriter::new(
                    memory_turn.clone(),
                    crate::turn::memory_writer::WriterSettings {
                        progressive_facts: false,
                        summarization: self.turn_runtime().context_window_config.enabled,
                        learning: self.memory_plugin().is_daemons_own(),
                    },
                    self.transcript_writes().clone(),
                ),
            ));
        }
        // The summary first: notes keep their order after the task-context
        // tail, where the summary stood before.
        if let Some(note) = crate::turn::compaction::summary_note(conversation_summary.as_ref()) {
            memory_hooks.push(Arc::new(note));
        }
        memory_hooks.extend(memory.hooks);
        if user_role != UserRole::Public {
            // The kernel runs these itself, not through the dispatcher: each
            // call writes its `ToolCall` record before it runs, as the
            // dispatcher's calls do, so a run's records cover its memory
            // writes too.
            let kernel_ledger = recorded_tool::KernelCallLedger {
                emitter: emitter.clone(),
                session_id: session_id.to_string(),
                ledger_task_id: self
                    .mandate_execution()
                    .as_ref()
                    .map_or(task_id.clone(), |fence| fence.worker_task_id.clone()),
                turn_id: turn_id.clone(),
            };
            for tool in memory.tools {
                crate::turn::tool_facts::register_memory_system_tool(
                    &tool.spec().name,
                    tool.annotations().read_only,
                );
                builder = builder.tool(recorded_tool::RecordedKernelTool::new(
                    tool,
                    recorded_tool::KernelToolRecord::Memory,
                    kernel_ledger.clone(),
                ));
            }
            // "Don't remember this" is the host's, so it is offered under any
            // memory system, on a turn that would otherwise learn. A turn
            // offered no tools stays tool-free (`/private` still works there).
            if !offered_tools.is_empty()
                && !memory_turn.mandate
                && memory_turn.memory_persistence_allowed
                && !memory_turn.memory_isolated()
                && memory_turn.learning_consent.allowed()
            {
                builder = builder.tool(recorded_tool::RecordedKernelTool::new(
                    Arc::new(crate::turn::opt_out::SkipLearningTool::new(
                        memory_turn.learning_consent.clone(),
                        emitter.clone(),
                        task_id.clone(),
                        turn_id.clone(),
                    )),
                    recorded_tool::KernelToolRecord::MemoryWrite,
                    kernel_ledger,
                ));
            }
        }
        // Owner approvals: the daemon's rules for this turn and the chat's
        // grants (a child shares its parent chat's).
        let grant_session = crate::approvals::grant_session(self.approval_session_id(), session_id);
        let mandate_run = self.mandate_execution().is_some();
        // The terminal's ladder sees a call's capability escalation the way
        // the dispatcher's scope check will (same facts, same known
        // project directory as it is refined during the run).
        let known_project_dir = Arc::new(std::sync::Mutex::new(known_project_dir));
        let judged_terminal_calls = crate::approvals::JudgedCalls::default();
        let canonical_calls = tool_calls::CanonicalCalls::default();
        let run_declines = crate::approvals::RunDeclines::default();
        let workspace_grant = channel_ctx.active_workspace_grant(user_role).is_some();
        let terminal_approvals =
            crate::approvals::TerminalApprovals::find(self.tools()).map(|terminal| {
                let tool = terminal.tool();
                let known = known_project_dir.clone();
                let session = session_id.to_string();
                let task_access = authority.task_access.clone();
                let scopes = authorized_scopes.clone();
                terminal.with_canonicalizer(
                    terminal_canonicalizer(TerminalCanonTurn {
                        backend: self.execution_backend_handle().clone(),
                        paths: self.daemon_paths().clone(),
                        tool,
                        known_project_dir: known,
                        session_id: session,
                        task_access,
                        authorized_scopes: scopes,
                        workspace_grant,
                        records: canonical_calls.clone(),
                    }),
                    judged_terminal_calls.clone(),
                )
            });
        let trusted_session = !mandate_run
            && self
                .session_trusted(channel_ctx.trusted, Some(task_id.as_str()))
                .await;
        // A run nobody is watching cannot answer a card: its guess still binds.
        let scopes_are_guess = scopes_are_guess && !trusted_session && !mandate_run;
        let rules = crate::approvals::AppApprovalRules {
            desk: spawn_family.desk().clone(),
            paths: self.daemon_paths().clone(),
            trusted_session,
            mandate_preapproved: mandate_run,
            guessed_scopes: if scopes_are_guess {
                authorized_scopes.clone()
            } else {
                Vec::new()
            },
            known_project_dir: Some(known_project_dir.clone()),
            session_id: session_id.to_string(),
            task_id: Some(task_id.to_string()),
            turn_id: Some(turn_id.to_string()),
            user_message: Some(user_text.to_string()),
            channel_id: channel_ctx.channel_id.clone(),
            project_scope: project_scope.clone(),
            workspace_collaboration_root: channel_ctx
                .active_workspace_grant(user_role)
                .map(|grant| grant.project_root.clone()),
            grant_session: grant_session.clone(),
            user_role: Some(user_role),
            channel_visibility: Some(channel_ctx.visibility),
            untrusted_trigger_session: crate::turn::loop_utils::is_trigger_session(session_id),
            project: memory_turn.project.clone(),
            terminal: terminal_approvals,
            tools: crate::approvals::ApprovalTools::new(
                self.tools()
                    .iter()
                    .cloned()
                    .chain(mcp_tools.iter().cloned()),
            ),
            run_declines: run_declines.clone(),
            device_cap: spawn_family.device_cap().clone(),
            offers: Default::default(),
        };
        let rules = Arc::new(rules);
        let approvals = self.owner_approvals().clone();
        let approval =
            aidaemon_policies::ApprovalPolicy::new(aidaemon_policies::ApprovalMode::Never)
                .with_rules(rules.clone())
                .with_grants(approvals.grants_for(&grant_session))
                .workspace_root(self.execution_backend_handle().workspace_root().as_str());
        let secrets = self.configured_secret_literals(engine).await;
        let mut egress = aidaemon_policies::EgressGuard::new();
        let mut ledger_redactor = aidaemon_policies::Redactor::new();
        for secret in secrets.iter().filter(|secret| !secret.is_empty()) {
            // A configured value too short to match safely is left out of
            // both, and said so once per turn (without the value).
            match (
                egress.clone().secret(secret.clone()),
                ledger_redactor.clone().secret(secret.clone()),
            ) {
                (Ok(guard), Ok(redactor)) => {
                    egress = guard;
                    ledger_redactor = redactor;
                }
                (Err(error), _) | (_, Err(error)) => {
                    warn!(%error, "A configured secret is too short for the secret scan");
                }
            }
        }
        // The turn's tools by name, as the dispatcher resolves them: a
        // daemon tool wins over an MCP tool of the same name.
        let mut turn_tools: std::collections::HashMap<
            String,
            Arc<dyn aidaemon_tools::OutcomeTool>,
        > = mcp_tools
            .iter()
            .map(|tool| (tool.name().to_string(), tool.clone()))
            .collect();
        for tool in self.tools().iter() {
            turn_tools.insert(tool.name().to_string(), tool.clone());
        }
        let network = turn_tools.iter().fold(
            aidaemon_tools::NetworkGuard::new(),
            |guard, (name, tool)| guard.reach(name.clone(), tool.dispatch_facts().network_reach),
        );
        let protected_paths = turn_tools.iter().fold(
            aidaemon_tools::ProtectedPathGuard::new(
                self.execution_backend_handle().clone(),
                self.file_policy(),
            ),
            |guard, (name, tool)| guard.tool(name.clone(), tool.dispatch_facts().file_guard),
        );
        let turn_tools = Arc::new(turn_tools);
        if self.inherited_authority().is_none() {
            spawn_family
                .coordination()
                .bind_root(session_id, user_text, &turn_id);
        }
        let hooks = TurnHooks {
            followups: followups::Followups {
                results: step_results.clone(),
                tools: turn_tools.clone(),
            },
            coordination: crate::coordination::CoordinationHook {
                family: std::sync::Arc::new(spawn_family.clone()),
                member: session_id.to_string(),
                tools: turn_tools.clone(),
                backend: self.execution_backend_handle().clone(),
                escalator: crate::coordination::Escalator::new(
                    self.side_calls().clone(),
                    self.settings_store(),
                    self.message_log(),
                ),
            },
            canonical: tool_calls::CanonicalCallHook {
                tools: turn_tools,
                known_project_dir: known_project_dir.clone(),
                workspace_grant,
                task_access: authority.task_access.clone(),
                authorized_scopes: authorized_scopes.clone(),
                records: canonical_calls.clone(),
                paths: self.daemon_paths().clone(),
                backend: self.execution_backend_handle().clone(),
            },
            authority: authority_hook,
            same_tool: aidaemon_policies::SameToolStreakGuard {
                read_only_tools: read_only_tool_names(self.tools().iter()),
                allowances: same_tool_streaks(self.tools().iter()),
                limits: SAME_TOOL_LIMITS,
            },
            ledger: LedgerStop {
                calls: calls_tx.clone(),
            },
            memory: memory_hooks,
            protected_paths,
            network,
            egress,
            untrusted: sdk::UntrustedHook::new(
                crate::untrusted::untrusted_mode(authority.owner_level),
                // The result boundary (`tool_result_fit`) already marked it,
                // for the stored history as well as the model.
                |_tool: &str, content: &str| content.to_string(),
            )
            // The owner's follow-up in a run's thread: the daemon wrote its
            // call from the owner's message and the run's record.
            .host_written(crate::helper_run::is_pending_owner_follow_up),
            approval,
            text_only: TextOnlyNext {
                flag: text_only_next_call.clone(),
            },
            budget: BudgetGate {
                calls: calls_tx.clone(),
            },
            stuck: StuckNotice {
                notices: refusals_tx.clone(),
            },
            unlocked_mac: turn_hooks::UnlockedMac::new(self.computer_use(), self.tools().iter()),
            model_pin: ModelPin {
                task_id: task_id.clone(),
                computer_use: self.computer_use(),
            },
            cutoff: CutoffAdjust::default(),
            retry: ModelRetry {
                calls: calls_tx.clone(),
            },
            dispatch: DispatchGate {
                calls: calls_tx.clone(),
            },
            after_call: AfterCallRecord {
                calls: calls_tx.clone(),
            },
            meter: self.engine_settings().meter.then(|| {
                crate::engine::meter::RunMeter::new(
                    self.turn_runtime()
                        .context_window_config
                        .context_budget_for(&model),
                )
            }),
        };
        let chain = turn_hooks::with_device_ceiling(
            hooks.chain(),
            spawn_family.device_cap().clone(),
            rules.tools.clone(),
        );
        let detached_hooks: Vec<Arc<dyn sdk::Hook>> = chain
            .iter()
            .filter(|(slot, _)| {
                matches!(
                    slot,
                    HookSlot::Followups
                        | HookSlot::Canonical
                        | HookSlot::Authority
                        | HookSlot::ProtectedPaths
                        | HookSlot::Network
                        | HookSlot::UnlockedMac
                        | HookSlot::Egress
                        | HookSlot::Untrusted
                        | HookSlot::Approval
                        | HookSlot::DeviceCeiling
                )
            })
            .map(|(_, hook)| hook.clone())
            .collect();
        for (_, hook) in chain {
            builder = builder.hook_arc(hook);
        }
        drop(calls_tx);
        let sink_status = status_tx.clone();
        let sink_heartbeat = heartbeat.clone();
        let sink_progress = self.child_progress().cloned();
        // Reply text streams only from the owner's own turn; a helper's text
        // is its parent's input, not the reply.
        let reply_text = (self.depth() == 0).then(|| status_tx.clone()).flatten();
        let pending_text = std::sync::Mutex::new(PendingReplyText::default());
        // What each finished call did, from its receipt, so a stubbed
        // result offers a repeat only of a call that read.
        let call_kinds: Arc<std::sync::Mutex<aidaemon_policies::CallKinds>> = Arc::default();
        let sink_call_kinds = call_kinds.clone();
        // The kernel holds one sink: heartbeat, kernel refusals for the
        // ledger, and the thinking status all go through it.
        // Every run journals its events and checkpoints its state, so a
        // crash leaves the kernel's own record (`in_flight` / `pending`).
        if let Some(store) = self.run_store() {
            let store: Arc<dyn sdk::RunStore> = store.clone();
            builder = builder.store(store);
        }
        if let Some(sink) = self.trace_sink() {
            builder = builder.event_sink_arc(sink);
        }
        builder = builder.event_sink(move |_run, event: &sdk::Event| {
            touch_heartbeat(&sink_heartbeat);
            // Every kernel event (a turn, a model reply, a tool result) is
            // the run making progress.
            if let Some(progress) = &sink_progress {
                progress.touch();
            }
            if let sdk::Event::ToolFinished { receipt } = event
                && let Ok(mut kinds) = sink_call_kinds.lock()
            {
                kinds.extend(aidaemon_policies::call_kinds([receipt]));
            }
            match event {
                sdk::Event::ToolFinished { receipt }
                    if matches!(
                        receipt.status,
                        sdk::ReceiptStatus::UnknownTool
                            | sdk::ReceiptStatus::InvalidArguments
                            | sdk::ReceiptStatus::Denied
                    ) =>
                {
                    let _ = refusals_tx.send(KernelNotice::Refusal(receipt.clone()));
                }
                _ => {}
            }
            if let Some(tx) = reply_text.as_ref()
                && let Ok(mut pending) = pending_text.lock()
            {
                match event {
                    sdk::Event::TextDelta { text, .. } => pending.push(text),
                    sdk::Event::TurnStarted { .. } => pending.next_call(),
                    _ => {}
                }
                pending.flush(tx);
            }
            let Some(status_tx) = sink_status.as_ref() else {
                return;
            };
            let update = match event {
                sdk::Event::TurnStarted { turn } if *turn > 0 => {
                    StatusUpdate::Thinking(*turn as usize)
                }
                _ => return,
            };
            let _ = status_tx.try_send(update);
        });
        let sdk_agent = builder
            .build()
            .map_err(|error| anyhow::anyhow!("SDK engine agent: {error}"))?;

        // The kernel's own view of the starting transcript (for its stuck
        // detection and bookkeeping); model calls send the projected prefix
        // bytes unchanged.
        let mut state = sdk::RunState::new("aidaemon", session_id, sdk::Message::user(user_text));
        let projected = values_to_sdk(&prefix);
        if !projected.is_empty() {
            state.messages = projected;
        }
        // In a chat other people write into, each request is attributed to
        // whoever sent it: the current one now, earlier ones from the
        // senders recorded when they ran.
        // A continuation's text is the runtime's, not its sender's: it
        // records no sender and is attributed to no one (earlier requests
        // still are, from their records).
        let turn_senders = crate::untrusted::record_turn_sender(
            self.settings(),
            session_id,
            &turn_id,
            channel_ctx.visibility,
            channel_ctx
                .sender_id
                .as_deref()
                .filter(|_| !internal_continuation),
        )
        .await
        .unwrap_or_else(|error| {
            warn!(session_id, %error, "Could not record the request's sender");
            Default::default()
        });
        crate::untrusted::attribute_history(
            &mut state.messages,
            &user_message_turns,
            &turn_senders,
            channel_ctx.visibility,
        );
        if !internal_continuation {
            crate::untrusted::attribute_request(
                &mut state.messages,
                channel_ctx.visibility,
                channel_ctx.sender_id.as_deref(),
            );
        }
        // A turn whose input is someone else's, or whose transcript still
        // holds a turn that read untrusted content, starts tainted.
        let tainted_turns = crate::untrusted::tainted_turns(self.settings(), session_id)
            .await
            .inspect_err(|error| {
                warn!(session_id, %error, "Could not read tainted turns; the turn starts tainted");
            })
            .ok();
        // `/clear` deletes the summary, and the taint goes with it.
        let summary_tainted = conversation_summary.is_some()
            && crate::turn::compaction::summary_is_tainted(&*self.compaction_store(), session_id)
                .await;
        // Guidance from a repository outside the trusted roots (one cloned
        // this session, a downloaded folder) is someone else's text in the
        // prompt.
        let untrusted_instructions = instruction_tracker
            .as_ref()
            .map(|tracker| {
                tracker.untrusted_loaded(&aidaemon_tools::semantics::TrustRoots::new(&trust_roots))
            })
            .unwrap_or_default();
        if !untrusted_instructions.is_empty() {
            info!(
                session_id,
                sources = ?untrusted_instructions,
                "Project instructions from outside the trusted roots: the turn starts tainted"
            );
        }
        let starts_tainted = crate::untrusted::starts_tainted(&crate::untrusted::TaintFacts {
            user_role,
            visibility: channel_ctx.visibility,
            session_id,
            projected_turn_ids: &projected_source_turn_ids,
            tainted_turns: tainted_turns.as_deref(),
            summary_tainted,
            instructions_untrusted: !untrusted_instructions.is_empty(),
            reads_history: direct_agent.is_none(),
            inherited: self
                .inherited_authority()
                .as_ref()
                .is_some_and(|parent| parent.untrusted_context),
        });
        if starts_tainted {
            state = state.with_untrusted_context();
        }
        // A child starts bound by what the owner declined in its parent's
        // run (set after the user message: a new run's declines start empty).
        if let Some(parent) = self.inherited_authority().as_ref() {
            state.declined = crate::authority::union_declines(&state.declined, &parent.declined);
        }
        // From then on the run shares its declines live with its parent and
        // its children (the kernel exchanges them before every call); a root
        // turn starts a family of its own.
        let shared_declines = self
            .inherited_authority()
            .as_ref()
            .and_then(|parent| parent.shared_declines.clone())
            .unwrap_or_default();
        let mut state = state.share_declines(shared_declines.clone());
        state.parent_run = self
            .inherited_authority()
            .as_ref()
            .and_then(|parent| parent.parent_run);
        let prefix_len = state.messages.len();
        let run_id = state.run_id;
        run_declines.bind(run_id);

        // Drive the run and the tool dispatcher together on this task.
        let budget_goal = match self.budget_goal_id(session_id).await {
            Some(goal_id) => Some(BudgetGoal {
                scheduled: aidaemon_work::scheduled_runs::goal_has_scheduled_provenance(
                    self.work(),
                    &goal_id,
                    self.task_id(),
                )
                .await,
                goal_id,
            }),
            None => None,
        };
        let budget_goal_for_daily = budget_goal.as_ref().map(|goal| goal.goal_id.clone());
        let scheduled_budget_per_check = match budget_goal.as_ref().filter(|goal| goal.scheduled) {
            Some(goal) => self
                .goals()
                .get_goal(&goal.goal_id)
                .await
                .ok()
                .flatten()
                .and_then(|goal| goal.budget_per_check),
            None => None,
        };
        // A child judges egress against its root's request, which is the
        // owner's only if every turn up to the root was.
        // A root turn judges egress against the owner's request lineage:
        // the open request a follow-up advances, or the unfinished earlier
        // request a short continuation may refer to. Judging the bare current
        // message is how "Try again" lost the request it was about.
        // A mandate run's request is the mandate the owner confirmed: its
        // session is the owner's chat, whose open request is about something
        // else, and its task text is the runtime's own.
        let inherited = self.inherited_authority();
        let mandate_origin = self.mandate_origin().await;
        let mut origin_answers = inherited.and_then(|parent| parent.origin_answers.clone());
        let lineage_request = if inherited.is_none() && mandate_origin.is_none() {
            let dialogue =
                crate::turn::dialogue_state::get_or_rebuild_dialogue_state(self.host, session_id)
                    .await;
            let owner_only_chat = channel_ctx.visibility
                == aidaemon_core::ChannelVisibility::Private
                && crate::untrusted::origin_is_owner_authored(user_role, session_id);
            // A continuation's text is no reply of the owner's.
            if owner_only_chat && !internal_continuation {
                origin_answers =
                    crate::turn::dialogue_state::reply_being_answered(&dialogue, user_text);
            }
            let lineage = if internal_continuation {
                // A continuation's text is the runtime's report of work that
                // ended, never the owner's follow-up: the request is the
                // owner's own unfinished one (live 2026-11-13: a CLI agent's
                // "Delegated step: … Drupal …" read as the owner narrowing
                // "Drupal and WordPress" to Drupal, and the WordPress install
                // was refused as out of scope).
                crate::turn::dialogue_state::owner_requests_for_continuation(
                    &dialogue,
                    chrono::Utc::now(),
                )
            } else {
                crate::turn::dialogue_state::owner_request_for_verifier(
                    &dialogue,
                    user_text,
                    chrono::Utc::now(),
                )
            };
            crate::turn::dialogue_state::verifier_context(
                &dialogue,
                lineage,
                (!internal_continuation).then_some(user_text),
                owner_only_chat,
            )
        } else {
            None
        };
        let origin_request: &str = mandate_origin
            .as_ref()
            .map(|origin| origin.request.as_str())
            .or_else(|| inherited.and_then(|parent| parent.origin_request.as_deref()))
            .or(lineage_request.as_deref())
            .unwrap_or(user_text);
        let origin_trusted = crate::untrusted::origin_is_owner_authored(user_role, session_id)
            && inherited.is_none_or(|parent| parent.origin_trusted)
            && mandate_origin.as_ref().is_none_or(|origin| origin.trusted);
        // A site on this computer the owner's own request names is one the
        // browser may open for this work without a card.
        if origin_trusted {
            aidaemon_tools::local_sites::note_sites_in(
                &crate::approvals::grant_session(self.approval_session_id(), session_id),
                origin_request,
            )
            .await;
        }
        let untrusted_seen = Arc::new(AtomicBool::new(starts_tainted));
        let detached_mission = self
            .inherited_authority()
            .as_ref()
            .and_then(|inherited| {
                inherited
                    .card_title
                    .as_deref()
                    .or(inherited.lineage.last().map(String::as_str))
            })
            .map(str::to_string);
        let can_ask_owner_untrusted = user_role == UserRole::Owner
            && channel_ctx.visibility == aidaemon_core::ChannelVisibility::Private
            && !crate::turn::loop_utils::is_trigger_session(session_id)
            && !trusted_session
            && !mandate_run;
        let detached_judge = Arc::new(
            crate::approvals::DetachedNestedJudge::new(
                detached_tools,
                detached_hooks,
                approvals.clone(),
                rules.clone(),
                shared_declines.clone(),
                run_id,
                session_id.to_string(),
                grant_session.clone(),
                detached_mission,
                untrusted_seen.clone(),
                can_ask_owner_untrusted,
            )
            .with_verifier(crate::untrusted::DetachedVerifier {
                tools: self.tools().to_vec(),
                gateway: self.side_calls().clone(),
                emitter: emitter.clone(),
                task_id: task_id.clone(),
                origin_request: origin_request.to_string(),
                origin_trusted,
                answers: origin_answers.clone(),
                working_area: project_scope.clone(),
                owned_folders: spawn_family.owned_folders().clone(),
                produced_files: spawn_family.produced_files().clone(),
                grant_session: grant_session.clone(),
                session_id: session_id.to_string(),
                passed: Default::default(),
            }),
        );
        // Live until this run returns or is cancelled (its future dropped):
        // a job its task leaves behind past a cancel is then nobody's.
        let _run_live = stop::TaskMark::run_live(self.tools(), &task_id);
        let scope = TurnScope {
            direct_agent,
            daemon_paths: self.daemon_paths(),
            execution_backend: &*self.execution_backend_handle(),
            run_id,
            session_id,
            mcp_tools,
            ledger_redactor,
            user_text,
            task_id: &task_id,
            status_tx: status_tx.clone(),
            channel_ctx: &channel_ctx,
            user_role,
            model: &model,
            turn_id: &turn_id,
            contract: &contract,
            learning: learning.clone(),
            learning_consent: memory_turn.learning_consent.clone(),
            project: memory_turn.project.clone(),
            latest_tool_output: std::sync::Mutex::new(None),
            ready_reply: std::sync::Mutex::new(None),
            step_results,
            stop_budgets: crate::engine::scope::StopBudgets::default(),
            text_only_next_call: text_only_next_call.clone(),
            pending_charge: std::sync::Mutex::new(None),
            known_project_dir: known_project_dir.clone(),
            judged_terminal_calls,
            canonical_calls,
            gate_outcomes: Default::default(),
            executed_calls: Default::default(),
            call_kinds,
            run_declines,
            shared_declines,
            project_scope,
            authority: &authority,
            ceiling: ceiling.clone(),
            trust_roots,
            cwd,
            untrusted_seen,
            detached_judge: Some(detached_judge),
            origin_request,
            origin_trusted,
            origin_answers,
            authorized_scopes,
            scopes_are_guess,
            projected_source_message_ids,
            projected_source_turn_ids,
            instruction_tracker: instruction_tracker.map(tokio::sync::Mutex::new),
            extra_system: std::sync::Mutex::new(Vec::new()),
            pending_owner_units: std::sync::Mutex::new(pending_owner_units),
            notices_seen: std::sync::Mutex::new((chrono::Utc::now(), HashSet::new())),
            placed_directives: std::sync::Mutex::new(Vec::new()),
            absorbed_steering: std::sync::Mutex::new(Vec::new()),
            sent_files: std::sync::Mutex::new(HashSet::new()),
            unchecked_code: std::sync::Mutex::new(Vec::new()),
            budget_warning_sent: AtomicBool::new(false),
            model_call_timeouts: std::sync::atomic::AtomicU32::new(0),
            last_model_timeout: std::sync::Mutex::new(None),
            context_overflowed: AtomicBool::new(false),
            provider_failure: std::sync::Mutex::new(None),
            context_overflow_retries: std::sync::atomic::AtomicU32::new(0),
            spawn_family: {
                // The tree's first turn sets the request's one task budget.
                spawn_family.budget().start(task_token_budget(
                    self.turn_limits().task_token_budget,
                    scheduled_budget_per_check,
                ));
                spawn_family
            },
            succeeded_calls: std::sync::atomic::AtomicUsize::new(0),
            succeeded_operations: std::sync::Mutex::new(HashSet::new()),
            goal_daily_budget: std::sync::Mutex::new(match &budget_goal_for_daily {
                Some(goal_id) => match &self.goal_tokens() {
                    Some(registry) => registry.get_effective_daily_budget(goal_id).await,
                    None => None,
                },
                None => None,
            }),
            goal_budget_extensions: std::sync::atomic::AtomicU32::new(0),
            restrict_untrusted_reference_tools,
            untrusted_reference_skills,
            verdict: verdict.clone(),
            owned_memory_tools,
            last_batch_size: std::sync::atomic::AtomicUsize::new(0),
            progress: std::sync::Mutex::new(
                crate::turn::completion_contract::CompletionProgress::new(&contract, &task_id),
            ),
            background_handoff: AtomicBool::new(false),
            open_background_jobs: AtomicUsize::new(0),
            background_ack: std::sync::Mutex::new(None),
            background_runs: std::sync::Mutex::new(Vec::new()),
            after_helper: std::sync::Mutex::new(None),
            emitter: &emitter,
            prefix,
            prefix_len,
            budget_goal,
            model_calls: AtomicU64::new(0),
            closeout_ended_unmet: AtomicBool::new(false),
            user_spoke_since_demand: AtomicBool::new(false),
            not_attempted: std::sync::Mutex::new(Vec::new()),
            answered_past_quota: std::sync::Mutex::new(None),
            answered_by: std::sync::Mutex::new(None),
            took_over: std::sync::Mutex::new(None),
            executor_demanded_at: AtomicU64::new(u64::MAX),
            open_checklist_items: AtomicU64::new(0),
            in_progress_change_item: AtomicU64::new(u64::MAX),
            checklist_declared: AtomicBool::new(false),
        };
        // A parent or goal cancellation stops the run at its next check.
        let cancel = self
            .cancel_token()
            .as_ref()
            .map(|token| token.child_token())
            .unwrap_or_default();
        // Egress the untrusted-content rule interrupts is settled by a clean
        // check that sees only this request and the proposed call.
        // Owner approvals are asked of the owner through the approval
        // broker.
        let resolver = crate::approvals::DaemonInterruptResolver {
            untrusted: crate::untrusted::UntrustedVerifier {
                tools: self.tools(),
                gateway: self.side_calls(),
                decisions: self.host,
                emitter: scope.emitter,
                task_id: scope.task_id,
                origin_request,
                origin_trusted,
                answers: scope.origin_answers.as_deref(),
                cancel: cancel.clone(),
                // The request's project folder.
                working_area: scope.project_scope.as_deref(),
                owned_folders: scope.spawn_family.owned_folders(),
                produced_files: scope.spawn_family.produced_files(),
                grant_session: &grant_session,
                session_id,
                steered: Some(&scope.absorbed_steering),
                passed: Default::default(),
            },
            owner: crate::approvals::OwnerApprovalResolver {
                decisions: self.host,
                mission: self.inherited_authority().as_ref().and_then(|inherited| {
                    inherited
                        .card_title
                        .as_deref()
                        .or(inherited.lineage.last().map(String::as_str))
                }),
                approvals,
                rules,
                card_session: session_id,
                grant_session: grant_session.clone(),
                emitter: &emitter,
                task_id: &task_id,
                cancel: cancel.clone(),
                granted: Default::default(),
                allowed: Default::default(),
            },
        };
        // A run the daemon stopped on (a crash, a restart) is settled first:
        // its in-flight calls are recorded but never executed again here.
        let stranded =
            recovery::stranded_run(self.run_store().map(|store| &**store), session_id).await;
        let abandoned = crate::approvals::AbandonedRunResolver {
            turn: &resolver,
            not_done: std::sync::Mutex::new(Vec::new()),
        };
        let run = async {
            if let Some(stranded) = stranded {
                let settled =
                    recovery::settle(&sdk_agent, stranded, cancel.clone(), &abandoned).await;
                match settled {
                    Ok(Some(_)) => info!(session_id, "Settled the run a restart left unfinished"),
                    Ok(None) => warn!(
                        session_id,
                        "The unfinished run was not settled; it stays for a later turn"
                    ),
                    Err(error) => warn!(session_id, %error, "Settling the unfinished run failed"),
                }
            }
            sdk_agent.run_resolving(state, cancel, &resolver).await
        };
        tokio::pin!(run);
        let end_if_dropped = recovery::EndIfDropped::new(self.run_store().cloned(), run_id);
        let mut in_flight = FuturesUnordered::new();
        // Ledger writes for kernel notices run apart from the run's own calls:
        // they are finished after the run ends, never dropped mid-write.
        let mut ledger_writes = FuturesUnordered::new();
        let mut tick = tokio::time::interval(HEARTBEAT_TICK);
        let outcome = loop {
            tokio::select! {
                outcome = &mut run => break outcome,
                Some(call) = calls_rx.recv() => match call {
                    // A tool call running is progress: each has its own
                    // bound (its timeout or stall watchdog), so a child that
                    // runs a long install is never stopped as idle.
                    DaemonCall::Tool(request) => {
                        let running = self.child_progress().map(ProgressClock::begin);
                        // Each tool call is one of the run's steps: a
                        // helper's time runs from its first step to its
                        // report, its start-up left out.
                        let step = aidaemon_channels::owner_wait::OwnerWaitClock::begin_step();
                        let call = self.dispatch_sdk_tool_call(&scope, request);
                        in_flight.push(
                            async move {
                                call.await;
                                drop(step);
                                drop(running);
                            }
                            .boxed(),
                        );
                    }
                    DaemonCall::AfterCall(check) => {
                        in_flight.push(self.finish_sdk_tool_call(&scope, check).boxed());
                    }
                    DaemonCall::Gate(request) => {
                        in_flight.push(self.serve_sdk_gate(&scope, request).boxed());
                    }
                    DaemonCall::Model(call) => {
                        in_flight.push(self.serve_sdk_model_call(&scope, call).boxed());
                    }
                    DaemonCall::Stop(check) => {
                        in_flight.push(self.serve_sdk_stop(&scope, check).boxed());
                    }
                    DaemonCall::ModelError(check) => {
                        in_flight.push(self.serve_sdk_model_error(&scope, check).boxed());
                    }
                    DaemonCall::Budget(check) => {
                        in_flight.push(serve_sdk_budget(self.host, &scope, check).boxed());
                    }
                },
                Some(notice) = refusals_rx.recv() => {
                    ledger_writes.push(self.record_kernel_notice(&scope, notice).boxed());
                }
                Some(()) = in_flight.next(), if !in_flight.is_empty() => {}
                Some(()) = ledger_writes.next(), if !ledger_writes.is_empty() => {}
                _ = tick.tick() => touch_heartbeat(&heartbeat),
            }
        };
        end_if_dropped.disarm();
        self.sdk_return_unanswered_steering(&scope).await;
        // The run is over: record the notices still queued and finish every
        // ledger write before the task end is computed and appended.
        while let Ok(notice) = refusals_rx.try_recv() {
            ledger_writes.push(self.record_kernel_notice(&scope, notice).boxed());
        }
        while ledger_writes.next().await.is_some() {}
        // A turn that read untrusted content taints later turns that still
        // see it. The dispatcher records it when it first reads untrusted
        // content; this covers seeded turns and the kernel's own tools
        // (recording is idempotent).
        let tainted = scope.untrusted_seen.load(Ordering::SeqCst)
            || outcome
                .as_ref()
                .is_ok_and(|outcome| outcome.state.untrusted_seen);
        if tainted {
            self.untrusted_read_flag().store(true, Ordering::SeqCst);
            if let Err(error) =
                crate::untrusted::record_tainted_turn(self.settings(), session_id, &turn_id).await
            {
                warn!(session_id, %error, "Could not record a tainted turn");
            }
        }

        let (reply, status, task_outcome, error) = match outcome {
            Ok(outcome) => {
                let tool_calls = scope
                    .learning
                    .lock()
                    .map(|learning| learning.tool_calls.clone())
                    .unwrap_or_default();
                let (mut reply, status, task_outcome) =
                    scope
                        .verdict
                        .final_reply(&outcome, &tool_calls, channel_ctx.visibility);
                // Nothing committed: the request is a pure re-runnable input.
                // Queue it for an automatic re-run (after a used-up quota's
                // reset) instead of making the user resend it; a re-run that
                // fails the same way re-queues with attempts + 1.
                let provider_failure = scope
                    .provider_failure
                    .lock()
                    .ok()
                    .and_then(|failure| failure.clone());
                if let (sdk::RunStatus::ProviderFailed { .. }, Some(failure), true, 0, false) = (
                    &outcome.status,
                    provider_failure,
                    defer_on_provider_failure,
                    outcome.state.tool_calls,
                    scope.background_handoff.load(Ordering::Relaxed),
                ) {
                    let failure = anyhow::Error::new(failure);
                    if let Some(attempt) = self
                        .defer_request_for_provider_recovery(
                            session_id,
                            user_text,
                            user_role,
                            &channel_ctx,
                            &failure,
                        )
                        .await
                    {
                        reply = crate::engine::deferral::deferral_notice(attempt, &failure);
                    }
                }
                // A request that waited on helpers has a measured end: its
                // whole time, from the owner's message to this answer, and
                // the work the run finished itself after a helper, on the
                // card and under the reply, rendered from the records, so
                // the answer never estimates a time or says it went
                // unmeasured.
                let after_helper = scope
                    .after_helper
                    .lock()
                    .ok()
                    .and_then(|after| after.clone());
                if let (Some(after), TaskStatus::Completed, false) = (
                    after_helper,
                    status,
                    scope.background_handoff.load(Ordering::Relaxed),
                ) {
                    let now = chrono::Utc::now();
                    let finished =
                        crate::run_state::timing::request_finished(Some(requested_at), &after, now);
                    if let Some(tx) = scope.status_tx.as_ref() {
                        let _ = tx.try_send(StatusUpdate::Finished {
                            by_me: finished.by_me.clone(),
                            total: finished.total.clone(),
                        });
                    }
                    if let Some(footer) = finished.footer() {
                        reply = format!("{}\n\n{footer}", reply.trim_end());
                    }
                }
                // The chosen model's plan ran out and another answered: the
                // owner hears it, with the model that did (live 2026-11-15:
                // a coding run quietly ran on a small fallback and stopped).
                // Once per limit in a conversation, not on every reply.
                let now = std::time::SystemTime::now();
                if let Some(fallback) = scope
                    .answered_past_quota
                    .lock()
                    .ok()
                    .and_then(|slot| slot.clone())
                    && crate::turn::llm_calls::quota_note_due(scope.session_id, &fallback, now)
                {
                    reply = format!("{}\n\n⚠️ {}", reply.trim_end(), fallback.note(now));
                }
                let not_done = abandoned.still_undone();
                if let Some(note) = recovery::not_done_note(&not_done) {
                    reply = format!("{note}\n\n{reply}");
                }
                // Declared items the run ended without attempting: their
                // typed reason reaches the card and the reply, from the
                // ledger's record, never from the model's text.
                let not_attempted = scope
                    .not_attempted
                    .lock()
                    .map(|items| items.clone())
                    .unwrap_or_default();
                if !not_attempted.is_empty() {
                    if let Some(plan_store) = self.plan_store().await {
                        let indices = not_attempted
                            .iter()
                            .filter_map(|(index, _)| *index)
                            .collect();
                        match plan_store
                            .mark_not_attempted(session_id, &task_id, &indices)
                            .await
                        {
                            Ok(Some(plan)) if plan.steps.len() > 1 => {
                                if let Some(tx) = scope.status_tx.as_ref() {
                                    let _ = tx.try_send(StatusUpdate::Checklist(plan.card()));
                                }
                            }
                            Ok(_) => {}
                            Err(error) => {
                                warn!(task_id, %error, "SDK engine: could not mark steps not attempted")
                            }
                        }
                    }
                    let steps: Vec<String> =
                        not_attempted.into_iter().map(|(_, step)| step).collect();
                    if let Some(note) = crate::engine::stop::not_attempted_note(&steps) {
                        reply = format!("{}\n\n{note}", reply.trim_end());
                    }
                }
                let run_failure = scope.verdict.run_failure();
                if status == TaskStatus::Completed {
                    self.reconcile_checklist_projection(&emitter, session_id, &task_id)
                        .await;
                }
                info!(
                    session_id,
                    task_id,
                    status = ?outcome.status,
                    turns = outcome.turns(),
                    tool_calls = outcome.state.tool_calls,
                    "SDK engine run finished"
                );
                let usage = outcome.run_usage();
                let mut assistant =
                    Message::new_runtime(Uuid::new_v4().to_string(), session_id, "assistant");
                assistant.content = Some(reply.clone());
                assistant.turn_id = Some(turn_id.clone());
                if task_outcome == TaskOutcome::Failed {
                    assistant
                        .annotations
                        .push(aidaemon_events::conversation::MessageAnnotation::FailureNotice);
                }
                let input_tokens = Some(usage.input_tokens.min(u32::MAX as u64) as u32);
                let output_tokens = Some(usage.output_tokens.min(u32::MAX as u64) as u32);
                // Recorded under the model that wrote it, a failover's too;
                // a reply the follow-up script wrote, under its author.
                let scripted = follow_up.as_ref().and_then(|script| script.author());
                let receipt = scripted.as_ref().is_some_and(|scripted| scripted.receipt);
                // A reply for the owner's message to a run names that run,
                // so later readers find its result; a note's acknowledgement
                // stays in the chat.
                if let Some(scripted) = scripted
                    .as_ref()
                    .filter(|scripted| scripted.receipt || scripted.run.is_some())
                {
                    assistant.annotations.push(
                        aidaemon_events::conversation::MessageAnnotation::AgentReceipt {
                            run: scripted.run.clone(),
                            note: !scripted.receipt,
                        },
                    );
                }
                let model = scripted
                    .map(|scripted| scripted.author)
                    .or_else(|| scope.answered_by.lock().ok().and_then(|slot| slot.clone()))
                    .unwrap_or_else(|| model.clone());
                if scope.background_handoff.load(Ordering::Relaxed) {
                    self.append_background_handoff_message_with_event(
                        &emitter,
                        &assistant,
                        &model,
                        input_tokens,
                        output_tokens,
                    )
                    .await?;
                } else {
                    self.append_assistant_message_with_event(
                        &emitter,
                        &assistant,
                        &model,
                        input_tokens,
                        output_tokens,
                    )
                    .await?;
                }
                let connector_origins = scope.verdict.connector_origins();
                if !connector_origins.is_empty()
                    && let Err(error) = crate::turn::memory_writer::tag_turn_origin_records(
                        &self.events().pool(),
                        &connector_origins,
                        session_id,
                        turn_started_utc,
                        std::slice::from_ref(&assistant.id),
                    )
                    .await
                {
                    warn!(
                        session_id,
                        origins = ?connector_origins,
                        %error,
                        "Failed to tag connector-origin records for turn"
                    );
                }
                let error = match &outcome.status {
                    sdk::RunStatus::ProviderFailed { error } => Some(error.clone()),
                    _ => run_failure.clone(),
                };
                (
                    match run_failure {
                        Some(failure) => Err(anyhow::anyhow!(failure)),
                        // The receipt is kept for later turns; the chat gets
                        // no reply, as a turn its agents answered ships none.
                        None if receipt => Ok(String::new()),
                        None => Ok(reply),
                    },
                    status,
                    task_outcome,
                    (error, outcome.turns(), outcome.state.tool_calls),
                )
            }
            Err(error) => {
                let message = error.to_string();
                (
                    Err(anyhow::anyhow!("SDK engine run failed: {message}")),
                    TaskStatus::Failed,
                    TaskOutcome::Failed,
                    (Some(message), 0, 0),
                )
            }
        };
        let (error, iterations, tool_calls_count) = error;
        // The replayed run ledger has the final say on the outcome.
        self.emit_task_end(
            &emitter,
            &task_id,
            status,
            task_outcome,
            started,
            iterations as usize,
            tool_calls_count as usize,
            error,
            None,
        )
        .await;
        // Post-turn memory and learning run in the memory plugin's run-end
        // hook.
        for tool in self.tools() {
            let _ = tool.on_task_end(&task_id, session_id).await;
        }
        self.turn_runtime()
            .current_turn_ids
            .write()
            .await
            .remove(session_id);
        reply
    }
}

/// Reply text not yet handed to the status channel. A full channel keeps
/// the text here for the next try instead of losing it, and a model call
/// after one that already wrote text starts on a new paragraph.
#[derive(Default)]
struct PendingReplyText {
    text: String,
    wrote: bool,
    paragraph: bool,
}

impl PendingReplyText {
    fn push(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        if self.paragraph {
            self.text.push_str("\n\n");
            self.paragraph = false;
        }
        self.text.push_str(delta);
        self.wrote = true;
    }

    fn next_call(&mut self) {
        if self.wrote {
            self.paragraph = true;
        }
    }

    fn flush(&mut self, tx: &mpsc::Sender<StatusUpdate>) {
        if self.text.is_empty() {
            return;
        }
        if tx
            .try_send(StatusUpdate::ReplyText(self.text.clone()))
            .is_ok()
        {
            self.text.clear();
        }
    }
}

/// A stop command cancels through the engine: the running coding agents (the
/// `cli_agent` tool's `cancel_all`) and the session's finite work.
#[async_trait]
impl crate::turn::bootstrap::StopSessionWork for TurnEngine<'_> {
    async fn cancel_cli_agents(
        &self,
        session_id: &str,
        task_id: &str,
        user_role: UserRole,
        channel_ctx: &ChannelContext,
        status_tx: Option<mpsc::Sender<StatusUpdate>>,
    ) -> Option<String> {
        use crate::engine::dispatcher::ToolDispatch as _;
        self.execute_tool_with_watchdog_outcome(
            "cli_agent",
            r#"{"action": "cancel_all"}"#,
            &ToolExecCtx {
                model: None,
                file_fence: None,
                produced_files: None,
                mcp_tool: None,
                owner_approval_by_kernel: false,
                session_id,
                task_id: Some(task_id),
                user_text: None,
                status_tx,
                channel_visibility: channel_ctx.visibility,
                channel_id: channel_ctx.channel_id.as_deref(),
                project_scope: None,
                project: None,
                trusted: channel_ctx.trusted,
                user_role,
                workspace_grant: channel_ctx.active_workspace_grant(user_role),
                mandate_authority: None,
                tool_call_id: None,
                mutation_forbidden: false,
                scope_escalation: None,
                turn_authority: None,
                trust_roots: None,
                lone_root_call: false,
                nested: None,
                detached_judge: None,
                continuation_origin: None,
                device_cap: None,
            },
        )
        .await
        .map(|outcome| outcome.output)
        .ok()
    }

    async fn cancel_finite_work(&self, session_id: &str) -> Vec<String> {
        use crate::engine::chat_work::ChatWorkControl as _;
        self.cancel_active_finite_work_for_session(session_id).await
    }
}

/// Room the kernel leaves a result past the daemon's own fit: the wrapper
/// an untrusted result gets, the receipt footer and the run meter.
const KERNEL_OUTPUT_SLACK_CHARS: usize = 4_096;

/// The kernel's cut on one tool result. The daemon fits each result to the
/// model first (`tool_result_fit`: per-model size, spilled to a file with a
/// path when larger), so the kernel's cut only backs that up: at the
/// kernel's own fixed default it dropped the middle of results the fit had
/// sized for a larger window, with no path to the rest.
fn kernel_tool_output_chars(config: &crate::settings::ContextWindowConfig, model: &str) -> usize {
    let default = sdk::Limits::default().max_tool_output_chars;
    if !config.enabled {
        return default;
    }
    config
        .tool_result_chars_for(model)
        .saturating_add(KERNEL_OUTPUT_SLACK_CHARS)
        .max(default)
}

#[cfg(test)]
mod kernel_output_tests {
    use super::*;

    /// A large-window model's results are fitted larger than the kernel's
    /// own default; the kernel's cut leaves them whole.
    #[test]
    fn the_kernel_cut_follows_the_models_fitted_size() {
        let config = crate::settings::ContextWindowConfig::default();
        let default = sdk::Limits::default().max_tool_output_chars;
        let fitted = config.tool_result_chars_for("subq-savant-1.4");
        assert!(fitted > default, "{fitted} <= {default}");
        assert_eq!(
            kernel_tool_output_chars(&config, "subq-savant-1.4"),
            fitted + KERNEL_OUTPUT_SLACK_CHARS
        );
        let off = crate::settings::ContextWindowConfig {
            enabled: false,
            ..Default::default()
        };
        assert_eq!(kernel_tool_output_chars(&off, "subq-savant-1.4"), default);
    }
}

#[cfg(test)]
mod pending_reply_text_tests {
    use super::*;

    #[test]
    fn text_waits_out_a_full_channel_and_calls_start_paragraphs() {
        let (tx, mut rx) = mpsc::channel(1);
        tx.try_send(StatusUpdate::Thinking(1)).unwrap();
        let mut pending = PendingReplyText::default();
        pending.next_call();
        pending.push("Checking");
        pending.flush(&tx);
        pending.push(" now.");
        pending.flush(&tx);
        assert!(matches!(rx.try_recv(), Ok(StatusUpdate::Thinking(1))));
        pending.next_call();
        pending.push("Done");
        pending.flush(&tx);
        match rx.try_recv() {
            Ok(StatusUpdate::ReplyText(text)) => assert_eq!(text, "Checking now.\n\nDone"),
            other => panic!("expected reply text, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod follow_up_script_tests {
    use super::*;

    fn owner_follow_up() -> ChannelContext {
        let mut ctx = ChannelContext::private("app");
        ctx.channel_id = Some("app:synthetic-owner".to_string());
        ctx.in_run = Some(aidaemon_channels::context::RunThread {
            run: "run-synthetic-1".to_string(),
            working_dir: None,
            queue_only: false,
        });
        ctx
    }

    /// The owner's message to an agent's thread whose call was refused ends
    /// with why, from the call's result, under the agent: AIDaemon's model
    /// is never asked (with none connected it could not answer).
    #[test]
    fn a_refused_follow_up_is_answered_without_the_model() {
        let script = follow_up_script(
            &owner_follow_up(),
            UserRole::Owner,
            "Run the tests",
            "app:synthetic-owner",
            Arc::new(crate::run_state::RunStates::default()),
        )
        .unwrap();
        let first = script.next(&sdk::ModelRequest::default()).unwrap();
        let call = &first.tool_calls[0];
        assert_eq!(call.name, "cli_agent");
        let mut refused =
            sdk::Message::tool_result(&call.id, "Blocked: the agent's session is gone");
        refused.is_error = true;
        let request = sdk::ModelRequest {
            messages: vec![refused],
            ..Default::default()
        };
        let reply = script.next(&request).expect("answered without the model");
        assert!(
            reply.text.contains("did not get your message")
                && reply.text.contains("the agent's session is gone"),
            "{}",
            reply.text
        );
        assert_eq!(reply.usage, sdk::Usage::default());
        let author = script.author().unwrap();
        assert!(!author.receipt, "the chat keeps the refusal");
        // A call that ran but started no run of this thread is the model's.
        let script = follow_up_script(
            &owner_follow_up(),
            UserRole::Owner,
            "Run the tests",
            "app:synthetic-owner",
            Arc::new(crate::run_state::RunStates::default()),
        )
        .unwrap();
        let call_id = script
            .next(&sdk::ModelRequest::default())
            .unwrap()
            .tool_calls[0]
            .id
            .clone();
        let ran = sdk::ModelRequest {
            messages: vec![sdk::Message::tool_result(&call_id, "Started.")],
            ..Default::default()
        };
        assert!(script.next(&ran).is_none());
    }
}

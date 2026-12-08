//! Deferred / circular wiring performed during startup.
//!
//! Several runtime components hold references to each other in cycles that
//! cannot be expressed with plain owning `Arc`s during construction:
//!
//! - **Agent ↔ SpawnAgentTool**: the agent owns the spawn tool (via its tool
//!   list), and the spawn tool needs a child-agent runtime. The tool therefore
//!   holds a weak runtime-port reference, installed *after* the concrete agent
//!   is constructed.
//! - **Agent ↔ self**: the agent spawns background tasks that re-enter the
//!   agent loop, so it keeps a `Weak<Agent>` self-reference (`set_self_ref`).
//! - **Tools / Agent ↔ outbound routing**: the concrete `ChannelHub` is built
//!   after the agent and tools, but those components need to push
//!   notifications and progress through it. They hold weak `OutboundRouter`
//!   references installed once the hub exists.
//!
//! Using `Weak` references breaks the reference cycles so the graph can be
//! dropped cleanly, but it forces the wiring to be *deferred* until both
//! endpoints exist. This module centralizes those deferred calls so the
//! ordering and arguments live in one place rather than being scattered
//! through `core.rs`. The two phases mirror the two construction moments:
//! [`wire_agent_cycles`] runs right after the agent is built (before the hub
//! exists), and [`wire_hub_cycles`] runs right after the `ChannelHub` is built.

use std::sync::Arc;

use crate::agent::Agent;
use crate::channels::ChannelHub;
use crate::runtime_ports::{ChildAgentRuntime, ConversationRuntime, OutboundRouter};

/// Phase 1: wiring that only needs the constructed [`Agent`] (no hub yet).
///
/// Must be called immediately after the agent is constructed: it gives the
/// spawn tool a weak child-runtime reference, and checks the agent holds
/// its weak self-reference (the runtime preset's `build` sets it).
pub async fn wire_agent_cycles(
    agent: &Arc<Agent>,
    spawn_tool: Option<&Arc<crate::tools::SpawnAgentTool>>,
) -> anyhow::Result<()> {
    // Close the loop through the narrow child-agent runtime port.
    if let Some(st) = spawn_tool {
        let runtime: Arc<dyn ChildAgentRuntime> = agent.clone();
        st.set_agent(Arc::downgrade(&runtime));
    }

    validate_components(&[
        ("agent.self_ref", agent.self_reference_ready().await),
        (
            "spawn_agent.agent",
            spawn_tool.is_none_or(|tool| tool.agent_wired()),
        ),
    ])
}

/// Phase 2: wiring that needs the constructed [`ChannelHub`].
///
/// Must be called immediately after the hub is constructed, in the same order
/// as the original inline calls:
/// 1. spawn tool → hub (background mode notifications),
/// 2. terminal tool → hub + agent (background command progress/completion and
///    loop re-engagement),
/// 3. CLI-agent tool → hub,
/// 4. agent → hub (background task notifications).
///
/// Takes ownership of the optional tool handles since they are not needed after
/// this point in startup (matching the original inline consumption).
pub async fn wire_hub_cycles(
    agent: &Arc<Agent>,
    hub: &Arc<ChannelHub>,
    spawn_tool: Option<&Arc<crate::tools::SpawnAgentTool>>,
    terminal_tool: Option<&Arc<crate::tools::TerminalTool>>,
    cli_agent_tool: Option<&Arc<crate::tools::CliAgentTool>>,
    plan_store: Arc<crate::plans::PlanStore>,
) -> anyhow::Result<()> {
    let outbound: Arc<dyn OutboundRouter> = hub.clone();

    // Give the spawn tool a reference to the hub for background mode notifications.
    if let Some(st) = spawn_tool {
        st.set_hub(Arc::downgrade(&outbound));
        st.set_plan_store(plan_store.clone());
    }

    // Give terminal a reference to the hub so background command progress/completion
    // can be delivered immediately (not only via heartbeat queue polling).
    // Also give it a weak agent reference so background completions can re-engage
    // the agent loop to process the output and continue the original task.
    // A command or agent left running in the background is a run in the
    // same records as a background helper, on its turn's card.
    let runs = crate::runtime_ports::ChildAgentRuntime::helper_runs(agent.as_ref());
    if let Some(tt) = terminal_tool {
        tt.set_runs(runs.clone());
        tt.set_hub(Arc::downgrade(&outbound));
        let runtime: Arc<dyn ConversationRuntime> = agent.clone();
        tt.set_agent(Arc::downgrade(&runtime));
        // Durable plan store for completion-time deliverable attribution and the
        // conservative delivery-step write-back.
        tt.set_plan_store(plan_store.clone());
    }
    if let Some(cat) = cli_agent_tool {
        cat.set_runs(runs);
        cat.set_plan_store(plan_store);
        cat.set_hub(Arc::downgrade(&outbound));
        let runtime: Arc<dyn ConversationRuntime> = agent.clone();
        cat.set_agent(Arc::downgrade(&runtime));
        // A conversation's own turns work in the worktree its coding agents
        // use.
        let places: Arc<dyn aidaemon_runtime::host::ConversationWorkspaces> = cat.clone();
        agent.set_conversation_workspaces(places);
    }

    // Give the agent a reference to the hub for background task notifications.
    agent.set_hub(Arc::downgrade(&outbound)).await;

    validate_components(&[
        ("agent.runtime", agent.runtime_wiring_ready().await),
        (
            "spawn_agent.runtime",
            spawn_tool.is_none_or(|tool| tool.wiring_ready()),
        ),
        (
            "terminal.runtime",
            terminal_tool.is_none_or(|tool| tool.wiring_ready()),
        ),
        (
            "cli_agent.runtime",
            cli_agent_tool.is_none_or(|tool| tool.wiring_ready()),
        ),
    ])
}

fn validate_components(components: &[(&str, bool)]) -> anyhow::Result<()> {
    let missing: Vec<&str> = components
        .iter()
        .filter_map(|(name, ready)| (!ready).then_some(*name))
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        anyhow::bail!("incomplete runtime wiring: {}", missing.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::validate_components;

    #[test]
    fn complete_wiring_is_accepted() {
        assert!(validate_components(&[("agent", true), ("hub", true)]).is_ok());
    }

    #[test]
    fn incomplete_wiring_lists_every_missing_component() {
        let error = validate_components(&[("agent", false), ("hub", true), ("terminal", false)])
            .unwrap_err()
            .to_string();
        assert!(error.contains("agent"));
        assert!(error.contains("terminal"));
        assert!(!error.contains("hub,"));
    }
}

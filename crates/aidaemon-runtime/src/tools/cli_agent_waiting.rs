//! Whether a coding agent is waiting on work it started, read from its typed
//! events the same way for every agent (Claude Code, Codex, ACP agents).
//!
//! An agent prints nothing while a step it started is still running (a long
//! build, a CI watch) or while it waits on work it left running in the
//! background. That silence is waiting, not a stall, so a run's idle clock
//! does not count it. Its own tools bound how long one step runs. A turn's end
//! closes whatever steps it left without an end, so a missing end event cannot
//! keep a run waiting.

use std::collections::HashSet;

use aidaemon_coding_agents::AgentEvent;

#[derive(Debug, Default)]
pub(crate) struct Waiting {
    /// Steps started, by the agent's own id, with no end seen yet.
    open_steps: HashSet<String>,
    /// How many pieces of background work its latest list holds
    /// ([`AgentEvent::Background`]).
    background: usize,
}

impl Waiting {
    /// Take in one of its events.
    pub(crate) fn see(&mut self, event: &AgentEvent) {
        match event {
            AgentEvent::Step(step) => {
                if let Some(id) = &step.id {
                    self.open_steps.insert(id.clone());
                }
            }
            AgentEvent::StepEnded { id, .. } => {
                self.open_steps.remove(id);
            }
            // Its turn is over: no step of it is still running. Background
            // work can outlive the turn and is kept by its own list.
            AgentEvent::TurnEnded { .. } => self.open_steps.clear(),
            AgentEvent::Background(open) => self.background = open.len(),
            _ => {}
        }
    }

    /// Whether it is waiting on a step it started or on background work.
    pub(crate) fn is_waiting(&self) -> bool {
        !self.open_steps.is_empty() || self.background > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aidaemon_coding_agents::CodingAgents;

    fn waiting_after(program: &str, lines: &[&str]) -> Waiting {
        let agent = CodingAgents::builtin().for_program(program);
        let mut waiting = Waiting::default();
        for line in lines {
            for event in agent.read_events(line) {
                waiting.see(&event);
            }
        }
        waiting
    }

    /// Claude Code: a foreground command in flight, then background work
    /// that outlives its turn's end.
    #[test]
    fn claude_code_waits_on_its_command_and_its_background_work() {
        let start = r#"{"type":"assistant","message":{"content":[{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"cargo test -q"}}]}}"#;
        let end = r#"{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"t1","is_error":false}]}}"#;
        let opened = r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"b1","description":"Wait for CI on a synthetic commit","start_time":1700000000000}]}"#;
        let result =
            r#"{"type":"result","is_error":false,"usage":{"input_tokens":1,"output_tokens":2}}"#;
        let closed = r#"{"type":"system","subtype":"background_tasks_changed","tasks":[]}"#;
        assert!(waiting_after("claude", &[start]).is_waiting());
        assert!(!waiting_after("claude", &[start, end]).is_waiting());
        assert!(waiting_after("claude", &[start, end, opened, result]).is_waiting());
        assert!(!waiting_after("claude", &[start, end, opened, result, closed]).is_waiting());
    }

    /// Codex: a command item started and not yet completed.
    #[test]
    fn codex_waits_on_a_command_in_flight() {
        let start = r#"{"type":"item.started","item":{"id":"i1","type":"command_execution","command":"gh run watch","status":"in_progress"}}"#;
        let end = r#"{"type":"item.completed","item":{"id":"i1","type":"command_execution","command":"gh run watch","status":"completed","exit_code":0}}"#;
        let edit = r#"{"type":"item.completed","item":{"id":"i2","type":"file_change","changes":[{"path":"/w/synthetic/a.rs"}]}}"#;
        assert!(waiting_after("codex", &[start]).is_waiting());
        assert!(!waiting_after("codex", &[start, end]).is_waiting());
        // An item seen only completed started and ended.
        assert!(!waiting_after("codex", &[edit]).is_waiting());
    }

    /// An ACP agent (Antigravity, Gemini CLI, OpenCode, ...): a tool call
    /// in progress until its update says it completed, and a turn's end
    /// closes one whose end never came.
    #[test]
    fn an_acp_agent_waits_on_a_tool_call_in_progress() {
        // The lines the ACP host writes from the agent's `session/update`s.
        for program in ["agy", "gemini", "opencode"] {
            let start = r#"{"type":"tool_call","id":"c1","kind":"execute","status":"in_progress","command":"pytest"}"#;
            let end = r#"{"type":"tool_call_update","id":"c1","status":"completed"}"#;
            let done_at_once = r#"{"type":"tool_call","id":"c2","kind":"read","status":"completed","paths":["/w/synthetic/a.py"]}"#;
            let turn_end =
                r#"{"type":"result","subtype":"success","result":"Done.","final_message":"Done."}"#;
            assert!(waiting_after(program, &[start]).is_waiting(), "{program}");
            assert!(
                !waiting_after(program, &[start, end]).is_waiting(),
                "{program}"
            );
            assert!(
                !waiting_after(program, &[done_at_once]).is_waiting(),
                "{program}"
            );
            assert!(
                !waiting_after(program, &[start, turn_end]).is_waiting(),
                "{program}"
            );
        }
    }
}

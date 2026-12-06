//! Claude Code's stream-json output read into [`AgentEvent`]s.
//!
//! Its lines are typed messages: `system`/`init` (its session id and
//! model), `assistant` (with `tool_use` blocks: a tool's name, input and
//! id; `parent_tool_use_id` when one of its own helpers runs it), `user`
//! (with `tool_result` blocks: the call's id and `is_error`) and `result`
//! (its turn's end, cost and usage, and its final message: `result`, the
//! text, and `structured_output`, the report when it was held to the
//! schema with `--json-schema`). A tool is told apart by its name, the
//! protocol's identifier for it. Its own `text` blocks are its progress
//! lines, and `system`/`background_tasks_changed` lists the work it left
//! running (each task's id, `description` and `start_time`; live probe,
//! 2.1.337: one process ends a turn, with its own `result`, while that
//! work runs, and starts another when it reports back).

use serde_json::Value;

use crate::events::{
    AgentEvent, AgentStep, BackgroundWork, PlanItem, PlanStatus, StepTool, host_of, said, text,
};

/// The events one stdout line carries.
pub fn read_events(line: &str) -> Vec<AgentEvent> {
    let Ok(message) = serde_json::from_str::<Value>(line.trim()) else {
        return Vec::new();
    };
    let parent = text(&message, "/parent_tool_use_id");
    match message.get("type").and_then(Value::as_str) {
        Some("system") if text(&message, "/subtype").as_deref() == Some("init") => {
            text(&message, "/session_id")
                .map(|id| AgentEvent::Session {
                    id,
                    model: text(&message, "/model"),
                    resumable: None,
                })
                .into_iter()
                .collect()
        }
        // Its own text between steps is what it tells the owner as it
        // works; a helper's text (under a parent tool call) is the helper's
        // talk with it, not shown.
        Some("assistant") => blocks(&message)
            .flat_map(|block| match block.get("type").and_then(Value::as_str) {
                Some("tool_use") => tool_use(block, parent.clone()),
                Some("text") if parent.is_none() => text(block, "/text")
                    .and_then(|t| said(&t))
                    .into_iter()
                    .collect(),
                _ => Vec::new(),
            })
            .collect(),
        // The work it left running, the whole list each time it changes.
        Some("system")
            if text(&message, "/subtype").as_deref() == Some("background_tasks_changed") =>
        {
            vec![AgentEvent::Background(
                message
                    .get("tasks")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|task| {
                        Some(BackgroundWork {
                            id: text(task, "/task_id")?,
                            // A background shell command's description is
                            // its command line when the agent gave none:
                            // never kept (it can carry a credential).
                            what: text(task, "/description").filter(|_| {
                                text(task, "/task_type").as_deref() != Some("local_bash")
                            }),
                            since_ms: task.get("start_time").and_then(Value::as_u64),
                        })
                    })
                    .collect(),
            )]
        }
        // Which of its steps started a piece of background work.
        Some("system") if text(&message, "/subtype").as_deref() == Some("task_started") => {
            match (text(&message, "/task_id"), text(&message, "/tool_use_id")) {
                (Some(work), Some(step)) => vec![AgentEvent::BackgroundStep { work, step }],
                _ => Vec::new(),
            }
        }
        // Its echo of a message it took from its input (with
        // `--replay-user-messages`).
        Some("user") if message.get("isReplay").and_then(Value::as_bool) == Some(true) => {
            vec![AgentEvent::InputTaken]
        }
        Some("user") => blocks(&message)
            .filter(|block| block.get("type").and_then(Value::as_str) == Some("tool_result"))
            .filter_map(|block| {
                Some(AgentEvent::StepEnded {
                    id: text(block, "/tool_use_id")?,
                    failed: block.get("is_error").and_then(Value::as_bool) == Some(true),
                })
            })
            .collect(),
        Some("result") => {
            let mut events = Vec::new();
            let count = |key: &str| {
                message
                    .pointer(&format!("/usage/{key}"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            };
            if message.get("usage").is_some() || message.get("total_cost_usd").is_some() {
                events.push(AgentEvent::Usage {
                    input_tokens: count("input_tokens")
                        + count("cache_read_input_tokens")
                        + count("cache_creation_input_tokens"),
                    cached_input_tokens: count("cache_read_input_tokens"),
                    output_tokens: count("output_tokens"),
                    cost_usd: message.get("total_cost_usd").and_then(Value::as_f64),
                });
            }
            events.push(reported(&message));
            events.push(AgentEvent::TurnEnded {
                failed: message.get("is_error").and_then(Value::as_bool) == Some(true),
            });
            events
        }
        _ => Vec::new(),
    }
}

/// Its final message, from its `result` event: the report in
/// `structured_output` (live probe, 2.1.327: a run with `--json-schema`
/// writes the report there, and its JSON as `result`), the text in
/// `result`. Text that is the report's own JSON reads as its summary.
fn reported(result: &Value) -> AgentEvent {
    let report = result
        .get("structured_output")
        .and_then(crate::Report::from_value);
    let text = result
        .get("result")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let text = match &report {
        Some(report) if text.is_empty() || serde_json::from_str::<Value>(text).is_ok() => {
            report.summary.clone()
        }
        _ => text.trim().to_string(),
    };
    AgentEvent::Reported { text, report }
}

fn blocks(message: &Value) -> impl Iterator<Item = &Value> {
    message
        .pointer("/message/content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

/// A `tool_use` block's step, and its plan when it writes one. The tool's
/// name is Claude Code's identifier for it (a protocol value).
fn tool_use(block: &Value, parent: Option<String>) -> Vec<AgentEvent> {
    let name = text(block, "/name").unwrap_or_default();
    let input = block.get("input").unwrap_or(&Value::Null);
    let field = |key: &str| text(input, &format!("/{key}"));
    let mut events = Vec::new();
    let tool = match name.as_str() {
        "Read" | "NotebookRead" => StepTool::Read {
            path: field("file_path").or_else(|| field("notebook_path")),
        },
        "Grep" | "Glob" => StepTool::Search {
            pattern: field("pattern"),
        },
        "LS" => StepTool::Search { pattern: None },
        "Edit" | "MultiEdit" | "Write" | "NotebookEdit" => StepTool::Edit {
            path: field("file_path").or_else(|| field("notebook_path")),
        },
        "Bash" => StepTool::run(field("command").as_deref()),
        "WebFetch" => StepTool::Fetch {
            host: field("url").as_deref().and_then(host_of),
        },
        "WebSearch" => StepTool::Fetch { host: None },
        "Task" | "Agent" => StepTool::Delegate {
            what: field("description"),
        },
        "TodoWrite" => {
            let items = input
                .get("todos")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|todo| {
                    Some(PlanItem {
                        text: text(todo, "/content")?,
                        status: match todo.get("status").and_then(Value::as_str) {
                            Some("completed") => PlanStatus::Done,
                            Some("in_progress") => PlanStatus::InProgress,
                            _ => PlanStatus::Pending,
                        },
                    })
                })
                .collect();
            events.push(AgentEvent::Plan(items));
            StepTool::Plan
        }
        // The tool its final answer is written with when held to a schema:
        // its report, read from the `result` event, is not a step.
        "" | "StructuredOutput" => return events,
        other => StepTool::Other {
            name: other.to_string(),
        },
    };
    events.insert(
        0,
        AgentEvent::Step(AgentStep {
            id: text(block, "/id"),
            parent,
            tool,
        }),
    );
    events
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn its_session_steps_and_end_are_read_from_typed_fields() {
        assert_eq!(
            read_events(
                r#"{"type":"system","subtype":"init","session_id":"s-1","model":"synthetic-model"}"#
            ),
            vec![AgentEvent::Session {
                id: "s-1".into(),
                model: Some("synthetic-model".into()),
                resumable: None,
            }]
        );
        let steps = read_events(
            r#"{"type":"assistant","parent_tool_use_id":"t-0","message":{"content":[{"type":"text","text":"Let me run the tests with my token"},{"type":"tool_use","id":"t-1","name":"Bash","input":{"command":"API_TOKEN=abc cargo test -q"}},{"type":"tool_use","id":"t-2","name":"Edit","input":{"file_path":"/w/synthetic/src/lib.rs","old_string":"a","new_string":"b"}}]}}"#,
        );
        assert_eq!(
            steps,
            vec![
                AgentEvent::Step(AgentStep {
                    id: Some("t-1".into()),
                    parent: Some("t-0".into()),
                    tool: StepTool::Run {
                        program: Some("cargo".into()),
                        subcommand: Some("test".into()),
                        also: Vec::new(),
                    },
                }),
                AgentEvent::Step(AgentStep {
                    id: Some("t-2".into()),
                    parent: Some("t-0".into()),
                    tool: StepTool::Edit {
                        path: Some("/w/synthetic/src/lib.rs".into())
                    },
                }),
            ]
        );
        assert_eq!(
            read_events(
                r#"{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"t-1","is_error":true,"content":"failed"}]}}"#
            ),
            vec![AgentEvent::StepEnded {
                id: "t-1".into(),
                failed: true
            }]
        );
        assert_eq!(
            read_events(
                r#"{"type":"result","subtype":"success","is_error":false,"total_cost_usd":0.25,"usage":{"input_tokens":10,"cache_read_input_tokens":90,"output_tokens":5}}"#
            ),
            vec![
                AgentEvent::Usage {
                    input_tokens: 100,
                    cached_input_tokens: 90,
                    output_tokens: 5,
                    cost_usd: Some(0.25)
                },
                AgentEvent::Reported {
                    text: String::new(),
                    report: None
                },
                AgentEvent::TurnEnded { failed: false }
            ]
        );
    }

    fn reported_of(line: &str) -> Vec<AgentEvent> {
        read_events(line)
            .into_iter()
            .filter(|event| matches!(event, AgentEvent::Reported { .. }))
            .collect()
    }

    #[test]
    fn its_final_result_is_its_report_when_held_to_the_schema() {
        // As a `--json-schema` run writes it (live probe shape, 2.1.327).
        let held = r#"{"type":"result","subtype":"success","is_error":false,"result":"{\"summary\":\"Added a test.\",\"changed_files\":[\"tests/test_slug.py\"],\"checks\":[{\"command\":\"pytest -q\",\"passed\":true}],\"open_questions\":[],\"needs_owner\":false}","structured_output":{"summary":"Added a test.","changed_files":["tests/test_slug.py"],"checks":[{"command":"pytest -q","passed":true}],"open_questions":[],"needs_owner":false}}"#;
        assert_eq!(
            reported_of(held),
            vec![AgentEvent::Reported {
                text: "Added a test.".into(),
                report: Some(crate::Report {
                    summary: "Added a test.".into(),
                    changed_files: vec!["tests/test_slug.py".into()],
                    checks: vec![crate::Check {
                        command: "pytest -q".into(),
                        passed: true,
                    }],
                    open_questions: Vec::new(),
                    needs_owner: false,
                }),
            }]
        );
        // Without the schema: its text alone, even when it looks like JSON
        // (only `structured_output` is a report).
        assert_eq!(
            reported_of(
                r#"{"type":"result","subtype":"success","result":"Added a test.\n","structured_output":null}"#
            ),
            vec![AgentEvent::Reported {
                text: "Added a test.".into(),
                report: None
            }]
        );
        assert_eq!(
            reported_of(r#"{"type":"result","subtype":"success","result":"{\"summary\":\"x\"}"}"#),
            vec![AgentEvent::Reported {
                text: "{\"summary\":\"x\"}".into(),
                report: None
            }]
        );
        // The tool it writes the report with is not a step.
        assert!(
            read_events(
                r#"{"type":"assistant","message":{"content":[{"type":"tool_use","id":"t-9","name":"StructuredOutput","input":{"summary":"x"}}]}}"#
            )
            .is_empty()
        );
        // Only its `result` event ends a run with a report.
        assert!(
            reported_of(
                r#"{"type":"assistant","message":{"content":[{"type":"text","text":"Done."}]}}"#
            )
            .is_empty()
        );
    }

    #[test]
    fn its_todo_list_is_its_plan_and_an_unknown_tool_keeps_its_name() {
        let events = read_events(
            r#"{"type":"assistant","message":{"content":[{"type":"tool_use","id":"p","name":"TodoWrite","input":{"todos":[{"content":"Bump the version","status":"completed"},{"content":"Tag it","status":"in_progress"}]}}]}}"#,
        );
        assert!(matches!(&events[0], AgentEvent::Step(step) if step.tool == StepTool::Plan));
        assert_eq!(
            events[1],
            AgentEvent::Plan(vec![
                PlanItem {
                    text: "Bump the version".into(),
                    status: PlanStatus::Done
                },
                PlanItem {
                    text: "Tag it".into(),
                    status: PlanStatus::InProgress
                },
            ])
        );
        let other = read_events(
            r#"{"type":"assistant","message":{"content":[{"type":"tool_use","id":"m","name":"mcp__synthetic__lookup","input":{}}]}}"#,
        );
        assert!(
            matches!(&other[0], AgentEvent::Step(step) if step.tool == StepTool::Other { name: "mcp__synthetic__lookup".into() })
        );
        assert!(read_events("plain text").is_empty());
    }

    #[test]
    fn its_own_text_is_a_progress_line_and_its_background_work_a_list() {
        assert_eq!(
            read_events(
                r#"{"type":"assistant","message":{"content":[{"type":"text","text":"  Waiting on CI for abc123.\n"},{"type":"tool_use","id":"t-1","name":"Read","input":{"file_path":"/w/a.rs"}}]}}"#
            )[0],
            AgentEvent::Said {
                text: "Waiting on CI for abc123.".into()
            }
        );
        // A helper's text is its talk with the agent, not the owner's line.
        assert!(
            read_events(
                r#"{"type":"assistant","parent_tool_use_id":"t-0","message":{"content":[{"type":"text","text":"Looking."}]}}"#
            )
            .is_empty()
        );
        // Live shape (2.1.337).
        assert_eq!(
            read_events(
                r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"b1","run_id":"r","task_type":"local_bash","description":"Wait for CI","start_time":1796510446521}],"written_at":"2026-12-05T22:40:45Z"}"#
            ),
            vec![AgentEvent::Background(vec![BackgroundWork {
                id: "b1".into(),
                // A shell command's description may be its command line.
                what: None,
                since_ms: Some(1_796_510_446_521),
            }])]
        );
        assert_eq!(
            read_events(
                r#"{"type":"system","subtype":"background_tasks_changed","tasks":[{"task_id":"m1","task_type":"monitor","description":"Watch the CI run","start_time":5}]}"#
            ),
            vec![AgentEvent::Background(vec![BackgroundWork {
                id: "m1".into(),
                what: Some("Watch the CI run".into()),
                since_ms: Some(5),
            }])]
        );
        assert_eq!(
            read_events(
                r#"{"type":"system","subtype":"task_started","task_id":"b1","run_id":"r","tool_use_id":"toolu_1","description":"sleep 20","is_backgrounded":true,"task_type":"local_bash"}"#
            ),
            vec![AgentEvent::BackgroundStep {
                work: "b1".into(),
                step: "toolu_1".into()
            }]
        );
        // Live shape (2.1.337, --replay-user-messages).
        assert_eq!(
            read_events(
                r#"{"type":"user","message":{"role":"user","content":"Note"},"parent_tool_use_id":null,"uuid":"u","isReplay":true}"#
            ),
            vec![AgentEvent::InputTaken]
        );
        assert_eq!(
            read_events(r#"{"type":"system","subtype":"background_tasks_changed","tasks":[]}"#),
            vec![AgentEvent::Background(Vec::new())]
        );
    }
}

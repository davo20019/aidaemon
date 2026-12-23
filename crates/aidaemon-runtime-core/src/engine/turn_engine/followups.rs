//! Calls the model already knows it will make next, written with the call
//! before them (`then`) instead of in model responses of their own. Every
//! tool is offered with the field; a call that fills it is split into calls of
//! their own, which the kernel judges and runs one by one like any others.
//!
//! Three rules hold them together ([`Followups`]): one runs only once the one
//! before it succeeded, else it and the rest are skipped; one may name the
//! value an earlier one reported, which is put in before anything judges the
//! call; and where that value is unknown, the call does not run. The place of
//! a call in its list is in its id, and the results are kept in memory only:
//! after a restart nothing is known, so the rest of a list does not run.

use super::*;
use aidaemon_tools::semantics::{ToolCallMetadata, ToolOutcomeStatus};
use std::collections::HashMap;
use std::sync::Mutex as StdMutex;

/// The field a call carries the list in. The engine adds it, so no tool's own
/// argument of this name is meant.
const FIELD: &str = "then";
/// Between the first call's id and a follow-up's number, counted from 2.
const MARK: &str = "_then";
/// The longest value an argument takes over.
const MAX_VALUE_BYTES: usize = 2_000;

/// Adds the field to a tool's offered schema.
pub(super) fn offer(spec: &mut sdk::ToolSpec) {
    if let Some(properties) = spec
        .parameters
        .get_mut("properties")
        .and_then(Value::as_object_mut)
    {
        properties.insert(
            FIELD.into(),
            serde_json::json!({
                "type": "array",
                "description": "The calls to run right after this one, in order, of any tool. \
                    Fill it whenever you already know them.",
                "items": {
                    "type": "object",
                    "required": ["tool", "arguments"],
                    "properties": {
                        "tool": {"type": "string"},
                        "arguments": {"type": "object"}
                    }
                }
            }),
        );
    }
}

/// Puts each call's follow-ups right after it, as calls of their own.
pub(super) fn split(calls: &mut Vec<sdk::ToolCall>, carries: impl Fn(&str) -> bool) {
    let mut all = Vec::with_capacity(calls.len());
    for mut call in calls.drain(..) {
        let mut next = Vec::new();
        if carries(&call.name) {
            take(&mut call.arguments, &mut next);
        }
        let first = call.id.clone();
        all.push(call);
        all.extend(next.into_iter().enumerate().map(|(i, (tool, arguments))| {
            sdk::ToolCall::new(format!("{first}{MARK}{}", i + 2), tool, arguments)
        }));
    }
    *calls = all;
}

/// Takes the list out of `arguments`, lists within it included, in order.
fn take(arguments: &mut Value, into: &mut Vec<(String, Value)>) {
    let Some(list) = arguments.as_object_mut().and_then(|map| map.remove(FIELD)) else {
        return;
    };
    let Value::Array(list) = list else {
        return;
    };
    for mut next in list {
        let mut arguments = match next["arguments"].take() {
            // Some models write an object without a schema as its text.
            Value::String(text) => serde_json::from_str(&text).unwrap_or(Value::String(text)),
            arguments => arguments,
        };
        let mut nested = Vec::new();
        take(&mut arguments, &mut nested);
        // Without a name it is refused as an unknown tool, not dropped.
        let tool = next["tool"].as_str().unwrap_or_default().to_string();
        into.push((tool, arguments));
        into.append(&mut nested);
    }
}

/// The first call's id and the place of a call written ahead.
fn place(call_id: &str) -> Option<(&str, usize)> {
    let (first, at) = call_id.rsplit_once(MARK)?;
    Some((first, at.parse().ok().filter(|at| *at >= 2)?))
}

fn id_at(first: &str, at: usize) -> String {
    match at {
        1 => first.to_string(),
        at => format!("{first}{MARK}{at}"),
    }
}

/// Whether `call_id` was written ahead in the list that starts at `first`.
pub(super) fn in_list_of(call_id: &str, first: &str) -> bool {
    call_id == first || place(call_id).is_some_and(|(of, _)| of == first)
}

/// The call that starts the list `call_id` is in; itself if it is in none.
pub(super) fn first_of(call_id: &str) -> &str {
    place(call_id).map_or(call_id, |(first, _)| first)
}

struct Step {
    done: bool,
    value: Option<String>,
}

/// How the turn's calls ended, as far as calls written ahead depend on it.
#[derive(Clone, Default)]
pub struct StepResults(Arc<StdMutex<HashMap<String, Step>>>);

impl StepResults {
    /// Record how a call ended. It counts as done only when it plainly is:
    /// a negative result (a failing test), one its tool could not confirm and
    /// work still running in the background do not.
    pub(super) fn record(
        &self,
        call_id: &str,
        output: &str,
        metadata: &ToolCallMetadata,
        status: ToolOutcomeStatus,
    ) {
        let done = status == ToolOutcomeStatus::Succeeded
            && !metadata.unconfirmed
            && !metadata.background_started
            && !metadata.background_handoff
            && metadata.exit_code.is_none_or(|code| code == 0);
        let value = metadata.value.as_deref().unwrap_or(output).trim();
        let value =
            (!value.is_empty() && value.len() <= MAX_VALUE_BYTES && metadata.truncation.is_none())
                .then(|| value.to_string());
        if let Ok(mut steps) = self.0.lock() {
            steps.insert(call_id.to_string(), Step { done, value });
        }
    }

    fn value(&self, call_id: &str) -> Option<String> {
        self.0.lock().ok()?.get(call_id)?.value.clone()
    }

    fn done(&self, call_id: &str) -> bool {
        self.0
            .lock()
            .is_ok_and(|steps| steps.get(call_id).is_some_and(|step| step.done))
    }
}

/// Holds calls written ahead to the rules in the module's docs. First in the
/// chain, so every other hook judges the call with its values in.
pub struct Followups {
    pub results: StepResults,
    pub tools: Arc<HashMap<String, Arc<dyn aidaemon_tools::OutcomeTool>>>,
}

#[async_trait]
impl sdk::Hook for Followups {
    fn continues_batch(&self, call: &sdk::ToolCall) -> bool {
        place(&call.id).is_some()
    }

    fn skip_continuation(&self, call: &sdk::ToolCall) -> Option<String> {
        let (first, at) = place(&call.id)?;
        let failed = (1..at).find(|at| !self.results.done(&id_at(first, *at)))?;
        Some(format!(
            "call {failed} of this list did not succeed, so the calls after it did not run. \
             Judge by its result"
        ))
    }

    async fn before_tool(
        &self,
        _ctx: &sdk::HookContext<'_>,
        call: &sdk::ToolCall,
        _info: &sdk::ToolInfo,
    ) -> sdk::ToolDecision {
        let Some((first, at)) = place(&call.id) else {
            return sdk::ToolDecision::Allow;
        };
        let mut arguments = call.arguments.clone();
        let mut used = false;
        let filled = fill(&mut arguments, &mut |n| {
            used = true;
            if n == 0 || n >= at {
                return Err(format!("there is no call {n} before this one"));
            }
            self.results.value(&id_at(first, n)).ok_or_else(|| {
                format!("call {n} reported no single value; read its result and write it yourself")
            })
        });
        if let Err(reason) = filled {
            return sdk::ToolDecision::Deny { reason };
        }
        if !used {
            return sdk::ToolDecision::Allow;
        }
        // Text nobody has read must not become part of a command line.
        if self
            .tools
            .get(&call.name)
            .is_some_and(|tool| tool.dispatch_facts().shell_command_line)
        {
            return sdk::ToolDecision::Deny {
                reason: "a command cannot take over an earlier call's value; read the result and \
                         write the command yourself"
                    .into(),
            };
        }
        sdk::ToolDecision::Rewrite { arguments }
    }
}

/// Puts `value(n)` wherever a text names `{{n.value}}`.
fn fill(
    arguments: &mut Value,
    value: &mut impl FnMut(usize) -> Result<String, String>,
) -> Result<(), String> {
    match arguments {
        Value::String(text) => {
            let mut out = String::new();
            let mut rest = text.as_str();
            while let Some(start) = rest.find("{{") {
                let (before, from) = rest.split_at(start);
                out.push_str(before);
                let named = from[2..].split_once("}}").and_then(|(name, after)| {
                    let n = name.trim().strip_suffix(".value")?.parse().ok()?;
                    Some((n, after))
                });
                match named {
                    Some((n, after)) => {
                        out.push_str(&value(n)?);
                        rest = after;
                    }
                    None => {
                        out.push_str("{{");
                        rest = &from[2..];
                    }
                }
            }
            out.push_str(rest);
            *text = out;
            Ok(())
        }
        Value::Array(values) => values.iter_mut().try_for_each(|v| fill(v, value)),
        Value::Object(map) => map.values_mut().try_for_each(|v| fill(v, value)),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_list_becomes_calls_after_its_own_in_order() {
        let mut calls = vec![
            sdk::ToolCall::new(
                "a",
                "edit",
                json!({"path": "x", "then": [
                    {"tool": "run", "arguments": {"command": "t", "then": [
                        {"tool": "send", "arguments": "{\"to\": \"me\"}"}
                    ]}},
                    {"tool": "read", "arguments": {}}
                ]}),
            )
            .with_provider_data(json!(1)),
            sdk::ToolCall::new("b", "own", json!({"then": "mine"})),
        ];
        split(&mut calls, |name| name != "own");
        let got: Vec<_> = calls
            .iter()
            .map(|c| (c.id.as_str(), c.name.as_str(), c.arguments.clone()))
            .collect();
        assert_eq!(
            got,
            [
                ("a", "edit", json!({"path": "x"})),
                ("a_then2", "run", json!({"command": "t"})),
                ("a_then3", "send", json!({"to": "me"})),
                ("a_then4", "read", json!({})),
                ("b", "own", json!({"then": "mine"})),
            ]
        );
        assert!(calls[0].provider_data.is_some());
        assert!(in_list_of("a_then3", first_of("a_then4")) && !in_list_of("b", "a"));
    }

    #[test]
    fn a_step_counts_as_done_only_when_it_plainly_is() {
        let results = StepResults::default();
        let ok = ToolOutcomeStatus::Succeeded;
        let meta = ToolCallMetadata::default;
        results.record("ok", " 42\n", &meta(), ok);
        results.record(
            "test",
            "1 failed",
            &meta(),
            ToolOutcomeStatus::CompletedWithNegativeResult,
        );
        let exit = ToolCallMetadata {
            exit_code: Some(1),
            ..meta()
        };
        results.record("exit", "", &exit, ok);
        let unsure = ToolCallMetadata {
            unconfirmed: true,
            ..meta()
        };
        results.record("unsure", "", &unsure, ok);
        let running = ToolCallMetadata {
            background_started: true,
            ..meta()
        };
        results.record("running", "", &running, ok);
        assert!(results.done("ok"));
        assert_eq!(results.value("ok").as_deref(), Some("42"));
        for id in ["test", "exit", "unsure", "running", "never seen"] {
            assert!(!results.done(id), "{id}");
        }
    }

    #[test]
    fn values_go_in_where_named_and_nothing_else_changes() {
        let mut args = json!({"text": "Total: {{1.value}} {{ 2.value }} {{name}} {{", "n": 3,
            "list": [{"a": "{{1.value}}"}]});
        fill(&mut args, &mut |n| Ok(format!("<{n}>"))).unwrap();
        assert_eq!(
            args,
            json!({"text": "Total: <1> <2> {{name}} {{", "n": 3, "list": [{"a": "<1>"}]})
        );
        assert!(fill(&mut args.clone(), &mut |_| Err("x".into())).is_ok());
        assert!(fill(&mut json!("{{9.value}}"), &mut |_| Err("x".into())).is_err());
    }
}

//! The checklist of a request, sent with the first tool call instead of in a
//! model response of its own. A tool that says so
//! (`ToolDispatchFacts::carries_checklist`) is offered with one more field,
//! taken from the checklist tool's own schema; a call that fills it is split
//! into the two calls the engine knows, the checklist first. From there on it
//! is as if the model had sent both: approvals, checks and receipts see the
//! tool's call without the list.

use super::*;

/// The field a call carries the list in. The engine adds it, so no tool's own
/// argument of this name is meant.
const FIELD: &str = "checklist";

/// Adds the field to a tool's offered schema, from `checklist`, the checklist
/// tool's function schema.
pub(super) fn offer(spec: &mut sdk::ToolSpec, checklist: &Value) {
    let (Some(items), Some(properties)) = (
        checklist.pointer("/parameters/properties/items"),
        spec.parameters
            .get_mut("properties")
            .and_then(Value::as_object_mut),
    ) else {
        return;
    };
    let mut list = items.clone();
    brief(&mut list);
    list["description"] = format!(
        "The checklist of what the whole request requires, as {} takes it, sent with the first \
         call of a request that changes something and needs more than this one call. It replaces \
         a {0} call.",
        checklist["name"].as_str().unwrap_or("the checklist tool")
    )
    .into();
    properties.insert(FIELD.into(), list);
}

/// The checklist tool is offered beside this field and explains the parts of
/// an item, so they are not explained twice. What a first list has no use
/// for, or a rare one, needs that tool itself.
fn brief(schema: &mut Value) {
    match schema {
        Value::Object(map) => {
            if let Some(properties) = map.get_mut("properties").and_then(Value::as_object_mut) {
                properties.remove("note");
                properties.remove("collection_coverage");
                properties.values_mut().for_each(brief);
            }
            // The keyword, not a property: those are walked above.
            if map.get("description").is_some_and(Value::is_string) {
                map.remove("description");
            }
            if let Some(items) = map.get_mut("items") {
                brief(items);
            }
            if let Some(Value::Array(options)) = map.get_mut("oneOf") {
                options.iter_mut().for_each(brief);
            }
        }
        Value::Array(values) => values.iter_mut().for_each(brief),
        _ => {}
    }
}

/// Puts each carried list in a call of `checklist_tool` of its own, right
/// before the call that carried it.
pub(super) fn split(
    calls: &mut Vec<sdk::ToolCall>,
    checklist_tool: &str,
    carries: impl Fn(&str) -> bool,
) {
    let mut at = 0;
    while at < calls.len() {
        let call = &mut calls[at];
        let list = carries(&call.name)
            .then(|| call.arguments.as_object_mut()?.remove(FIELD))
            .flatten();
        // Nothing listed: some models fill every field.
        let list =
            list.filter(|list| !list.is_null() && list.as_array().is_none_or(|l| !l.is_empty()));
        if let Some(list) = list {
            let mut first = sdk::ToolCall::new(
                format!("{}_{FIELD}", call.id),
                checklist_tool,
                serde_json::json!({ "items": list }),
            );
            // What a provider needs back sits on a reply's first call.
            first.provider_data = call.provider_data.take();
            calls.insert(at, first);
            at += 1;
        }
        at += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call(name: &str, arguments: Value) -> sdk::ToolCall {
        sdk::ToolCall::new("call_1", name, arguments).with_provider_data(json!({"signed": 1}))
    }

    #[test]
    fn a_carried_list_becomes_a_call_before_its_own() {
        let list = json!([{"text": "Add up", "status": "pending"}]);
        let mut calls = vec![call(
            "desk",
            json!({"app": "Calculator", "checklist": list}),
        )];
        split(&mut calls, "plan", |name| name == "desk");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "plan");
        assert_eq!(calls[0].arguments, json!({"items": list}));
        assert_eq!(calls[1].arguments, json!({"app": "Calculator"}));
        assert_eq!(calls[1].id, "call_1");
        assert_ne!(calls[0].id, calls[1].id);
        assert!(calls[0].provider_data.is_some() && calls[1].provider_data.is_none());
    }

    #[test]
    fn an_empty_list_is_dropped_and_another_tools_field_is_its_own() {
        let mut calls = vec![
            call("desk", json!({"checklist": []})),
            call("desk", json!({"checklist": null})),
            call("other", json!({"checklist": ["mine"]})),
        ];
        split(&mut calls, "plan", |name| name == "desk");
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].arguments, json!({}));
        assert_eq!(calls[1].arguments, json!({}));
        assert_eq!(calls[2].arguments, json!({"checklist": ["mine"]}));
    }

    #[test]
    fn the_field_is_the_checklist_tools_own_items_in_brief() {
        let checklist = json!({"name": "plan", "parameters": {"properties": {"items": {
            "type": "array", "description": "All of it.",
            "items": {"type": "object", "required": ["text"], "properties": {
                "text": {"type": "string", "description": "One."},
                "note": {"type": "string"},
                "targets": {"type": "array", "items": {"oneOf": [
                    {"type": "string"},
                    {"type": "object", "properties": {
                        "subject": {"type": "string"}, "collection_coverage": {"type": "object"}
                    }}
                ]}}
            }}
        }}}});
        let mut spec = sdk::ToolSpec {
            name: "desk".into(),
            description: "Desk".into(),
            parameters: json!({"type": "object", "properties": {"app": {"type": "string"}}}),
        };
        offer(&mut spec, &checklist);
        let list = &spec.parameters["properties"]["checklist"];
        assert!(list["description"].as_str().unwrap().contains("plan"));
        assert_eq!(
            list["items"],
            json!({"type": "object", "required": ["text"], "properties": {
                "text": {"type": "string"},
                "targets": {"type": "array", "items": {"oneOf": [
                    {"type": "string"},
                    {"type": "object", "properties": {"subject": {"type": "string"}}}
                ]}}
            }})
        );
    }
}

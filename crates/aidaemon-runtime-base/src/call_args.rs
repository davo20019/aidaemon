//! A tool call's arguments as the dispatcher executes them, below the engine
//! so approvals can name the canonical form.

use serde_json::Value;

/// A call as the dispatcher executes it: the model's `_` keys and unset
/// optional arguments dropped, the turn's project directory injected and
/// unauthorized read roots dropped (`sdk_engine::tool_calls::canonicalize_call`).
#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalCall {
    pub arguments: serde_json::Value,
    /// The model's own explicit directory; it refines the turn's known
    /// project directory when the call is dispatched.
    pub explicit_dir: Option<String>,
    /// The project directory injected into the call, if any.
    pub injected_dir: Option<String>,
    /// Declared read roots dropped as unauthorized.
    pub stripped_read_roots: Vec<String>,
}

impl CanonicalCall {
    /// Only the model's `_` keys and unset optional arguments dropped (no
    /// turn to anchor against).
    pub fn stripped(
        tool: Option<&dyn aidaemon_tools::OutcomeTool>,
        raw: &serde_json::Value,
    ) -> Self {
        let mut arguments = raw.clone();
        if let serde_json::Value::Object(map) = &mut arguments {
            strip_model_arguments(map, tool);
        }
        Self {
            arguments,
            explicit_dir: None,
            injected_dir: None,
            stripped_read_roots: Vec::new(),
        }
    }
}

/// Drop optional top-level arguments the model filled with an empty string
/// or an empty list. Some models send every declared field and use `""` or
/// `[]` for "not provided"; a tool would otherwise read them as values (an
/// empty session filter that matches nothing, an empty `schedules` list that
/// hides `schedule`). Required fields, numbers and booleans are untouched.
/// The model's arguments as the dispatcher reads them: any `_`-prefixed key
/// the model sent is dropped (no tool reads one: the dispatcher's facts
/// reach a tool as its typed `ToolCallContext`), and optional arguments the
/// model left unset are dropped against the tool's schema. Every kernel hook
/// judges a call after this same step (`sdk_engine::tool_calls::canonicalize_call`),
/// so the judged call is the executed one.
pub fn strip_model_arguments(
    map: &mut serde_json::Map<String, Value>,
    tool: Option<&dyn aidaemon_tools::OutcomeTool>,
) {
    // The kernel's own rule, so the daemon and the SDK strip alike.
    aidaemon_core::strip_reserved_arguments(map);
    if let Some(tool) = tool {
        drop_unset_optional_arguments(map, &tool.schema());
    }
}

pub fn drop_unset_optional_arguments(map: &mut serde_json::Map<String, Value>, schema: &Value) {
    let parameters = schema.get("parameters").unwrap_or(schema);
    for (key, value) in map.iter_mut() {
        if let Some(items) = value.as_array_mut() {
            strip_null_item_fields(items, &parameters["properties"][key]["items"]);
        }
    }
    let required: Vec<&str> = parameters
        .get("required")
        .and_then(Value::as_array)
        .map(|names| names.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    map.retain(|key, value| {
        if required.contains(&key.as_str()) {
            return true;
        }
        match value {
            Value::Null => false,
            Value::String(text) => !text.trim().is_empty(),
            Value::Array(items) => !items.is_empty(),
            _ => true,
        }
    });
}

/// Strict tool protocols can fill missing fields in a typed list of steps
/// with null. Review and execute the same projection. Preserve unknown or
/// nullable fields, explicit empty values, and free-form payloads.
fn strip_null_item_fields(items: &mut [Value], schema: &Value) {
    if schema["type"] != "object" || schema["additionalProperties"] != false {
        return;
    }
    let Some(properties) = schema["properties"].as_object() else {
        return;
    };
    let required = schema["required"].as_array();
    for item in items.iter_mut().filter_map(Value::as_object_mut) {
        item.retain(|name, value| {
            if !value.is_null()
                || required.is_some_and(|keys| keys.iter().any(|k| k == name.as_str()))
            {
                return true;
            }
            !properties.get(name).is_some_and(|property| {
                matches!(
                    property["type"].as_str(),
                    Some("string" | "number" | "integer" | "boolean" | "array" | "object")
                )
            })
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn optional_nulls_in_typed_steps_are_absent_before_review() {
        let schema = json!({"properties":{"actions":{"items":{
            "type":"object","additionalProperties":false,"required":["action"],"properties":{
                "action":{"type":"string"}, "key":{"type":"string"},
                "text":{"type":"string"}, "nullable":{"type":["string","null"]}
            }
        }}}});
        let mut args = json!({"actions":[
            {"action":"press_key","key":"7","text":null},
            {"action":null,"key":"","nullable":null,"unknown":null}
        ], "data":[{"text":null}]});
        drop_unset_optional_arguments(args.as_object_mut().unwrap(), &schema);
        assert_eq!(
            args,
            json!({"actions":[
            {"action":"press_key","key":"7"},
            {"action":null,"key":"","nullable":null,"unknown":null}
        ], "data":[{"text":null}]})
        );
    }
}

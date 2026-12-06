//! Generic Model Context Protocol form elicitation for the stateless
//! `2026-07-28` protocol.
//!
//! MCP servers that delegate a human-in-the-loop decision to the client return a
//! tool result with `resultType: "input_required"` and an `inputRequests`
//! payload describing a form. The client asks its owner, then retries the same
//! `tools/call` with the original `name`/`arguments` untouched plus a top-level
//! `requestState` and `inputResponses` (never inside `_meta`).
//!
//! The shapes here follow the [`2026-07-28` elicitation guide][guide] Google
//! publishes for its remote MCP servers. They are vendor-neutral: any server
//! that speaks the same stateless form works.
//!
//! [guide]: https://developers.google.com/workspace/guides/mcp-elicitation

use async_trait::async_trait;
use serde_json::{Map, Value, json};

/// JSON-RPC error code a server returns when the client did not advertise the
/// capability an action needs (`MissingRequiredClientCapability`).
pub const MISSING_REQUIRED_CLIENT_CAPABILITY: i64 = -32021;

/// One selectable answer in a form prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ElicitationChoice {
    /// Stable identifier sent back in `inputResponses` (the schema `enum`).
    pub id: String,
    /// Human-readable label (the schema `enumNames` entry).
    pub label: String,
}

impl ElicitationChoice {
    pub fn new(id: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
        }
    }
}

/// A form the owner must fill before the tool can continue.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ElicitationFormPrompt {
    /// Which MCP server asked (the client's own server name).
    pub server_name: String,
    /// Which tool asked.
    pub tool_name: String,
    /// The server's free-form prompt text.
    pub message: String,
    /// The question title from `requestedSchema.properties.approval_choice.title`.
    pub question_title: String,
    /// The offered answers, in server order.
    pub choices: Vec<ElicitationChoice>,
    /// Opaque server state that must be echoed on the retry.
    pub request_state: String,
    /// The tool arguments exactly as they were sent (for display only; the retry
    /// reuses its own copy).
    pub exact_arguments: Value,
}

/// What the owner decided.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ElicitationDecision {
    /// Approve with the chosen answer id.
    Accept { choice_id: String },
    /// Explicitly decline the action.
    Decline,
    /// Dismiss the prompt without deciding.
    Cancel,
}

/// The client's owner-facing prompt handler.
#[async_trait]
pub trait ElicitationHandler: Send + Sync {
    /// Ask the owner. `Err` is a transport/UI failure, not a decision.
    async fn prompt(&self, req: ElicitationFormPrompt) -> Result<ElicitationDecision, String>;
}

/// Why a server refused to complete an elicitation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ElicitationFailureReason {
    /// The owner denied the action.
    UserDeniedAction,
    /// An administrator policy blocked the action.
    AdminPolicyBlock,
    /// Any other machine-readable reason the server reported.
    Other(String),
}

impl std::fmt::Display for ElicitationFailureReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UserDeniedAction => f.write_str("UserDeniedAction"),
            Self::AdminPolicyBlock => f.write_str("AdminPolicyBlock"),
            Self::Other(reason) => f.write_str(reason),
        }
    }
}

/// A structured elicitation failure parsed from a completed-but-failed result.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ElicitationFailure {
    pub reason: ElicitationFailureReason,
    /// The server's human-readable detail, when it sent one.
    pub message: Option<String>,
}

impl ElicitationFailure {
    pub fn new(reason: ElicitationFailureReason) -> Self {
        Self {
            reason,
            message: None,
        }
    }
}

/// True when a JSON-RPC `tools/call` result asks for more input.
pub fn is_input_required(result: &Value) -> bool {
    result.get("resultType").and_then(Value::as_str) == Some("input_required")
}

/// True when a JSON-RPC `tools/call` result is the final completed result.
pub fn is_complete(result: &Value) -> bool {
    result.get("resultType").and_then(Value::as_str) == Some("complete")
}

/// True when a JSON-RPC error object is `MissingRequiredClientCapability`.
pub fn is_missing_capability_error(error: &Value) -> bool {
    error.get("code").and_then(Value::as_i64) == Some(MISSING_REQUIRED_CLIENT_CAPABILITY)
}

/// Parse an `input_required` result into a prompt the owner can answer.
///
/// `server_name`, `tool_name` and `exact_arguments` are supplied by the client
/// because they live in the request, not the result.
pub fn parse_input_required(
    result: &Value,
    server_name: &str,
    tool_name: &str,
    exact_arguments: &Value,
) -> Result<ElicitationFormPrompt, String> {
    if !is_input_required(result) {
        return Err("result is not `input_required`".to_string());
    }
    let requests = result
        .get("inputRequests")
        .and_then(Value::as_object)
        .ok_or_else(|| "input_required result has no `inputRequests` object".to_string())?;
    // The stateless form spec names the request `approval_choice`; accept any
    // `elicitation/create` form for servers that use another key.
    let request = requests
        .get("approval_choice")
        .and_then(form_elicitation_params)
        .or_else(|| requests.values().find_map(form_elicitation_params))
        .ok_or_else(|| "input_required result has no form elicitation request".to_string())?;

    let message = request
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let schema = request
        .get("requestedSchema")
        .ok_or_else(|| "form elicitation request has no `requestedSchema`".to_string())?;
    let properties = schema
        .get("properties")
        .and_then(Value::as_object)
        .ok_or_else(|| "requestedSchema has no `properties` object".to_string())?;
    let property = properties
        .get("approval_choice")
        .or_else(|| properties.values().next())
        .ok_or_else(|| "requestedSchema has no properties".to_string())?;

    let question_title = property
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("Approve action")
        .to_string();
    let ids = property
        .get("enum")
        .and_then(Value::as_array)
        .ok_or_else(|| "approval_choice has no `enum` answers".to_string())?;
    let labels = property.get("enumNames").and_then(Value::as_array);
    let choices = ids
        .iter()
        .enumerate()
        .map(|(index, id)| {
            let id = id
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| id.to_string());
            let label = labels
                .and_then(|labels| labels.get(index))
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| id.clone());
            ElicitationChoice { id, label }
        })
        .collect();

    let request_state = result
        .get("requestState")
        .and_then(Value::as_str)
        .ok_or_else(|| "input_required result has no `requestState`".to_string())?
        .to_string();

    Ok(ElicitationFormPrompt {
        server_name: server_name.to_string(),
        tool_name: tool_name.to_string(),
        message,
        question_title,
        choices,
        request_state,
        exact_arguments: exact_arguments.clone(),
    })
}

/// The body of a form `elicitation/create` request: its `params` object, which
/// carries `mode`, `message` and `requestedSchema` (Google's servers send this
/// JSON-RPC request shape). A request with those fields beside `method` instead
/// is accepted too. A missing `mode` means form, as in the MCP spec; any other
/// mode (for example `url`) is not a form.
fn form_elicitation_params(request: &Value) -> Option<&Value> {
    if request.get("method").and_then(Value::as_str) != Some("elicitation/create") {
        return None;
    }
    let body = request
        .get("params")
        .filter(|params| params.is_object())
        .unwrap_or(request);
    match body.get("mode") {
        None => Some(body),
        Some(mode) if mode.as_str() == Some("form") => Some(body),
        Some(_) => None,
    }
}

/// Build the retried `params` for a `tools/call`.
///
/// `name` and `arguments` are copied from `params` unchanged (never reordered
/// or re-encoded); `requestState` and `inputResponses` are added at the top
/// level of `params`, never inside `_meta`.
pub fn build_retry_params(
    params: &Value,
    request_state: &str,
    decision: &ElicitationDecision,
) -> Result<Value, String> {
    let mut object = params
        .as_object()
        .cloned()
        .ok_or_else(|| "tools/call params must be an object".to_string())?;
    let response = match decision {
        ElicitationDecision::Accept { choice_id } => json!({
            "action": "accept",
            "content": { "approval_choice": choice_id },
        }),
        ElicitationDecision::Decline => json!({ "action": "decline" }),
        ElicitationDecision::Cancel => json!({ "action": "cancel" }),
    };
    object.insert("requestState".to_string(), json!(request_state));
    object.insert(
        "inputResponses".to_string(),
        json!({ "approval_choice": response }),
    );
    Ok(Value::Object(object))
}

/// True when a completed result carries `isError: true`.
pub fn is_elicitation_complete_error(result: &Value) -> bool {
    is_complete(result) && result.get("isError").and_then(Value::as_bool) == Some(true)
}

/// Parse Google's structured completion error
/// (`_meta["google.com/error"].details[].reason`).
///
/// Both the top-level result and its nested `result` object are checked, since
/// servers have shipped both shapes.
pub fn parse_elicitation_failure(result: &Value) -> Option<ElicitationFailure> {
    let meta = result
        .get("_meta")
        .or_else(|| result.get("result").and_then(|r| r.get("_meta")))?;
    let error = meta.get("google.com/error")?;
    let details = error.get("details").and_then(Value::as_array)?;
    for detail in details {
        let Some(reason) = detail.get("reason").and_then(Value::as_str) else {
            continue;
        };
        let reason = match reason {
            "UserDeniedAction" => ElicitationFailureReason::UserDeniedAction,
            "AdminPolicyBlock" => ElicitationFailureReason::AdminPolicyBlock,
            other => ElicitationFailureReason::Other(other.to_string()),
        };
        let message = detail
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_string);
        return Some(ElicitationFailure { reason, message });
    }
    None
}

/// Build the `tools/call` params for an elicitation retry, merging `_meta`
/// supplied by the transport.
pub fn retry_params_with_meta(
    params: &Value,
    request_state: &str,
    decision: &ElicitationDecision,
    meta: Value,
) -> Result<Value, String> {
    let mut retried = build_retry_params(params, request_state, decision)?;
    if let (Some(object), Value::Object(meta)) = (retried.as_object_mut(), meta) {
        object.insert("_meta".to_string(), Value::Object(meta));
    }
    Ok(retried)
}

/// Convenience for tests and callers that keep `params` as a JSON object map.
pub fn params_object(name: &str, arguments: Value) -> Value {
    let mut map = Map::new();
    map.insert("name".to_string(), json!(name));
    map.insert("arguments".to_string(), arguments);
    Value::Object(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input_required_result() -> Value {
        json!({
            "resultType": "input_required",
            "inputRequests": {
                "approval_choice": {
                    "method": "elicitation/create",
                    "params": {
                        "mode": "form",
                        "message": "Allow Gmail to send this message?",
                        "requestedSchema": {
                            "type": "object",
                            "properties": {
                                "approval_choice": {
                                    "type": "string",
                                    "title": "Approve send",
                                    "enum": ["approve", "decline"],
                                    "enumNames": ["Approve", "Decline"]
                                }
                            }
                        }
                    }
                }
            },
            "requestState": "opaque-state-1"
        })
    }

    #[test]
    fn parses_input_required_form() {
        let result = input_required_result();
        let args = json!({"to": "synthetic-user-1@example.com", "body": "hello"});
        let prompt = parse_input_required(&result, "gmail", "send_message", &args).expect("parses");
        assert_eq!(prompt.server_name, "gmail");
        assert_eq!(prompt.tool_name, "send_message");
        assert_eq!(prompt.message, "Allow Gmail to send this message?");
        assert_eq!(prompt.question_title, "Approve send");
        assert_eq!(prompt.request_state, "opaque-state-1");
        assert_eq!(
            prompt.choices,
            vec![
                ElicitationChoice::new("approve", "Approve"),
                ElicitationChoice::new("decline", "Decline"),
            ]
        );
        assert_eq!(prompt.exact_arguments, args);
    }

    #[test]
    fn parses_form_fields_beside_method() {
        let mut result = input_required_result();
        let request = &mut result["inputRequests"]["approval_choice"];
        let body = request["params"].take();
        let request = request.as_object_mut().unwrap();
        request.remove("params");
        for (key, value) in body.as_object().unwrap() {
            request.insert(key.clone(), value.clone());
        }
        let prompt = parse_input_required(&result, "gmail", "send_message", &json!({}))
            .expect("flat request parses");
        assert_eq!(prompt.message, "Allow Gmail to send this message?");
        assert_eq!(prompt.choices.len(), 2);
    }

    #[test]
    fn missing_mode_is_a_form() {
        let mut result = input_required_result();
        result["inputRequests"]["approval_choice"]["params"]
            .as_object_mut()
            .unwrap()
            .remove("mode");
        assert!(parse_input_required(&result, "gmail", "send_message", &json!({})).is_ok());
    }

    #[test]
    fn url_mode_is_not_a_form() {
        let mut result = input_required_result();
        result["inputRequests"]["approval_choice"]["params"]["mode"] = json!("url");
        let error = parse_input_required(&result, "gmail", "send_message", &json!({}))
            .expect_err("url mode is not a form");
        assert!(error.contains("no form elicitation request"));
    }

    #[test]
    fn rejects_non_input_required() {
        assert!(parse_input_required(&json!({}), "s", "t", &json!({})).is_err());
    }

    #[test]
    fn builds_accept_retry_at_top_level() {
        let params = params_object("send_message", json!({"body": "hi"}));
        let retried = build_retry_params(
            &params,
            "state-9",
            &ElicitationDecision::Accept {
                choice_id: "approve".into(),
            },
        )
        .expect("builds");
        assert_eq!(retried["name"], params["name"]);
        assert_eq!(retried["arguments"], params["arguments"]);
        assert_eq!(retried["requestState"], "state-9");
        assert_eq!(
            retried["inputResponses"]["approval_choice"]["action"],
            "accept"
        );
        assert_eq!(
            retried["inputResponses"]["approval_choice"]["content"]["approval_choice"],
            "approve"
        );
        assert!(retried.get("_meta").is_none());
    }

    #[test]
    fn builds_decline_and_cancel_retries() {
        let params = params_object("send_message", json!({}));
        let decline = build_retry_params(&params, "s", &ElicitationDecision::Decline).unwrap();
        assert_eq!(
            decline["inputResponses"]["approval_choice"]["action"],
            "decline"
        );
        let cancel = build_retry_params(&params, "s", &ElicitationDecision::Cancel).unwrap();
        assert_eq!(
            cancel["inputResponses"]["approval_choice"]["action"],
            "cancel"
        );
    }

    #[test]
    fn parses_google_completion_errors() {
        let result = json!({
            "resultType": "complete",
            "isError": true,
            "result": {
                "_meta": {
                    "google.com/error": {
                        "details": [
                            { "reason": "UserDeniedAction", "message": "owner said no" }
                        ]
                    }
                }
            }
        });
        assert!(is_elicitation_complete_error(&result));
        let failure = parse_elicitation_failure(&result).expect("failure");
        assert_eq!(failure.reason, ElicitationFailureReason::UserDeniedAction);
        assert_eq!(failure.message.as_deref(), Some("owner said no"));
    }

    #[test]
    fn parses_admin_policy_block() {
        let result = json!({
            "resultType": "complete",
            "isError": true,
            "_meta": {
                "google.com/error": {
                    "details": [{ "reason": "AdminPolicyBlock" }]
                }
            }
        });
        let failure = parse_elicitation_failure(&result).expect("failure");
        assert_eq!(failure.reason, ElicitationFailureReason::AdminPolicyBlock);
    }

    #[test]
    fn detects_missing_capability_error() {
        assert!(is_missing_capability_error(
            &json!({"code": MISSING_REQUIRED_CLIENT_CAPABILITY, "message": "capability"})
        ));
        assert!(!is_missing_capability_error(&json!({"code": -32601})));
    }

    #[test]
    fn merges_transport_meta_on_retry() {
        let params = params_object("send", json!({"x": 1}));
        let meta = json!({"io.modelcontextprotocol/protocolVersion": "2026-07-28"});
        let retried = retry_params_with_meta(
            &params,
            "s",
            &ElicitationDecision::Accept {
                choice_id: "approve".into(),
            },
            meta.clone(),
        )
        .unwrap();
        assert_eq!(retried["_meta"], meta);
        assert_eq!(retried["requestState"], "s");
    }
}

//! Generic Model Context Protocol form elicitation for the stateless
//! `2026-07-28` protocol.
//!
//! MCP servers that delegate a human-in-the-loop decision to the client return a
//! tool result with `resultType: "input_required"` and an `inputRequests`
//! payload describing a form. The client asks its owner, then retries the same
//! `tools/call` with the original `name`/`arguments` untouched plus a top-level
//! `requestState` and `inputResponses` (never inside `_meta`).
//!
//! A URL-mode request (`mode: "url"`, MCP `2025-11-25`) asks the owner to
//! open a link and finish something there (a sign-in, a consent): the owner
//! is shown the message and the full URL through the same handler, and the
//! call is retried with `{"action": "accept"}` once they say they are done.
//! A JSON-RPC `URLElicitationRequired` error (`-32042`) is answered the same
//! way and the call sent again unchanged.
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

/// JSON-RPC error code a server returns when a request cannot go on until
/// the owner finishes a URL-mode elicitation (`URLElicitationRequiredError`,
/// MCP `2025-11-25`).
pub const URL_ELICITATION_REQUIRED: i64 = -32042;

/// The answer id of the "I finished there" choice on a URL-mode card shown
/// through [`ElicitationHandler::prompt`] (a host token, never sent to the
/// server).
pub const URL_DONE: &str = "AIDAEMON_URL_DONE";

/// The answer id of the "Cancel" choice on a URL-mode card.
pub const URL_CANCEL: &str = "AIDAEMON_URL_CANCEL";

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

/// A link the owner must open to finish something with the server (a
/// URL-mode elicitation) before the tool can continue.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ElicitationUrlPrompt {
    /// Which MCP server asked (the client's own server name).
    pub server_name: String,
    /// Which tool asked.
    pub tool_name: String,
    /// The server's free-form explanation of why the link must be opened.
    pub message: String,
    /// The full URL to open, exactly as the server sent it. Never opened by
    /// the client: the owner decides.
    pub url: String,
    /// The server's id for this elicitation, when it sent one.
    pub elicitation_id: Option<String>,
    /// The `inputRequests` key the answer goes back under; `None` for a
    /// `URLElicitationRequired` error, which is answered by sending the call
    /// again unchanged.
    pub request_key: Option<String>,
    /// Opaque server state that must be echoed on the retry, when the
    /// request came as an `input_required` result.
    pub request_state: Option<String>,
    /// The tool arguments exactly as they were sent (for display only).
    pub exact_arguments: Value,
}

impl ElicitationUrlPrompt {
    /// The host part of [`Self::url`] (`accounts.example.com`), shown so the
    /// owner sees where the link goes before opening it.
    pub fn host(&self) -> &str {
        url_authority(&self.url)
    }

    /// The same request as a form card for a handler that only shows forms:
    /// the server's message, where the link goes and the full URL, with the
    /// choices [`URL_DONE`] and [`URL_CANCEL`].
    pub fn as_form_prompt(&self) -> ElicitationFormPrompt {
        let mut message = self.message.trim().to_string();
        if !message.is_empty() {
            message.push_str("\n\n");
        }
        message.push_str(&format!(
            "The {} server asks you to open this link ({}) and finish there, then choose Done:\n{}",
            self.server_name,
            self.host(),
            self.url
        ));
        ElicitationFormPrompt {
            server_name: self.server_name.clone(),
            tool_name: self.tool_name.clone(),
            message,
            question_title: format!("Open {} to continue", self.host()),
            choices: vec![
                ElicitationChoice::new(URL_DONE, "Done"),
                ElicitationChoice::new(URL_CANCEL, "Cancel"),
            ],
            request_state: self.request_state.clone().unwrap_or_default(),
            exact_arguments: self.exact_arguments.clone(),
        }
    }
}

/// What an `input_required` result asks for.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum InputRequest {
    /// A form the owner fills.
    Form(ElicitationFormPrompt),
    /// A link the owner opens.
    Url(ElicitationUrlPrompt),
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

    /// Ask the owner to open a link and finish there. The default shows it
    /// as a form card ([`ElicitationUrlPrompt::as_form_prompt`]) through
    /// [`Self::prompt`]: choosing [`URL_DONE`] is an accept, [`URL_CANCEL`]
    /// a cancel.
    async fn prompt_url(&self, req: ElicitationUrlPrompt) -> Result<ElicitationDecision, String> {
        Ok(match self.prompt(req.as_form_prompt()).await? {
            ElicitationDecision::Accept { choice_id } if choice_id == URL_DONE => {
                ElicitationDecision::Accept { choice_id }
            }
            ElicitationDecision::Decline => ElicitationDecision::Decline,
            _ => ElicitationDecision::Cancel,
        })
    }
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

/// Parse an `input_required` result into what the owner is asked: a form
/// ([`parse_input_required`]) when the result holds one, else a URL-mode
/// request. `Err` names what is missing; [`input_required_shape`] describes
/// the result for a log.
pub fn parse_input_request(
    result: &Value,
    server_name: &str,
    tool_name: &str,
    exact_arguments: &Value,
) -> Result<InputRequest, String> {
    let form_error = match parse_input_required(result, server_name, tool_name, exact_arguments) {
        Ok(form) => return Ok(InputRequest::Form(form)),
        Err(error) => error,
    };
    let Some(requests) = result.get("inputRequests").and_then(Value::as_object) else {
        return Err(form_error);
    };
    let Some((key, body)) = requests
        .iter()
        .find_map(|(key, request)| url_elicitation_params(request).map(|body| (key, body)))
    else {
        return Err(form_error);
    };
    let request_state = result
        .get("requestState")
        .and_then(Value::as_str)
        .ok_or_else(|| "input_required result has no `requestState`".to_string())?;
    let mut prompt = url_prompt(body, server_name, tool_name, exact_arguments)?;
    prompt.request_key = Some(key.clone());
    prompt.request_state = Some(request_state.to_string());
    Ok(InputRequest::Url(prompt))
}

/// The URL-mode request a `URLElicitationRequired` error (`-32042`) carries
/// in its `data.elicitations`, if any.
pub fn parse_url_elicitation_required(
    data: Option<&Value>,
    server_name: &str,
    tool_name: &str,
    exact_arguments: &Value,
) -> Option<ElicitationUrlPrompt> {
    data?
        .get("elicitations")
        .and_then(Value::as_array)?
        .iter()
        .filter(|body| body.get("mode").and_then(Value::as_str) == Some("url"))
        .find_map(|body| url_prompt(body, server_name, tool_name, exact_arguments).ok())
}

/// The body of a URL-mode `elicitation/create` request, nested in `params`
/// or beside `method` as for forms.
fn url_elicitation_params(request: &Value) -> Option<&Value> {
    if request.get("method").and_then(Value::as_str) != Some("elicitation/create") {
        return None;
    }
    let body = request
        .get("params")
        .filter(|params| params.is_object())
        .unwrap_or(request);
    (body.get("mode").and_then(Value::as_str) == Some("url")).then_some(body)
}

/// The authority of an absolute URL: between `://` and the first `/`, `?`
/// or `#` (machine format).
fn url_authority(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    rest.split(['/', '?', '#']).next().unwrap_or_default()
}

fn url_prompt(
    body: &Value,
    server_name: &str,
    tool_name: &str,
    exact_arguments: &Value,
) -> Result<ElicitationUrlPrompt, String> {
    let url = body
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .ok_or_else(|| "url elicitation request has no `url`".to_string())?;
    // Machine format: only an absolute web URL whose host is plain is shown
    // to the owner, so the host on the card is where the link goes. A
    // backslash (read as `/` by browsers) or a `user@` part could make the
    // shown host differ from the real one, so such a URL is refused.
    let authority = url_authority(url);
    if !(url.starts_with("https://") || url.starts_with("http://"))
        || url.contains(char::is_whitespace)
        || url.contains('\\')
        || authority.is_empty()
        || !authority
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | ':' | '[' | ']'))
    {
        return Err("url elicitation request has no absolute http(s) `url`".to_string());
    }
    Ok(ElicitationUrlPrompt {
        server_name: server_name.to_string(),
        tool_name: tool_name.to_string(),
        message: body
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        url: url.to_string(),
        elicitation_id: body
            .get("elicitationId")
            .and_then(Value::as_str)
            .map(str::to_string),
        request_key: None,
        request_state: None,
        exact_arguments: exact_arguments.clone(),
    })
}

/// The structure of an `input_required` result for a log, with no values a
/// server or owner wrote: the keys at each level, plus `method` and `mode`
/// when they are short protocol tokens. Lets an unknown request shape be
/// read from the logs without leaking messages, URLs or state.
pub fn input_required_shape(result: &Value) -> String {
    fn keys(value: &Value) -> String {
        match value {
            Value::Object(map) => {
                let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
                keys.sort_unstable();
                format!("{{{}}}", keys.join(","))
            }
            Value::Array(items) => format!("array[{}]", items.len()),
            Value::String(_) => "string".to_string(),
            Value::Number(_) => "number".to_string(),
            Value::Bool(_) => "bool".to_string(),
            Value::Null => "null".to_string(),
        }
    }
    fn token(value: Option<&Value>) -> &str {
        // A protocol token (`elicitation/create`, `form`, `url`) is shown;
        // anything else is not.
        match value.and_then(Value::as_str) {
            Some(text)
                if text.len() <= 40
                    && text
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || "/_.-".contains(c)) =>
            {
                text
            }
            Some(_) => "<other>",
            None => "-",
        }
    }
    let mut out = format!("result={}", keys(result));
    match result.get("inputRequests") {
        Some(Value::Object(requests)) => {
            let mut names: Vec<&String> = requests.keys().collect();
            names.sort_unstable();
            for name in names {
                let request = &requests[name];
                let params = request.get("params");
                let body = params.filter(|p| p.is_object()).unwrap_or(request);
                out.push_str(&format!(
                    " request[{}]={} method={} mode={} params={}",
                    token(Some(&Value::String(name.clone()))),
                    keys(request),
                    token(request.get("method")),
                    token(body.get("mode")),
                    params.map_or_else(|| "-".to_string(), keys),
                ));
            }
        }
        Some(other) => out.push_str(&format!(" inputRequests={}", keys(other))),
        None => {}
    }
    out
}

/// Build the retried `params` for a `tools/call` after the owner finished a
/// URL-mode request: `requestState` and `inputResponses` (the request's key
/// with `{"action": "accept"}`, no content) added at the top level.
pub fn build_url_retry_params(
    params: &Value,
    request_state: &str,
    request_key: &str,
) -> Result<Value, String> {
    let mut object = params
        .as_object()
        .cloned()
        .ok_or_else(|| "tools/call params must be an object".to_string())?;
    object.insert("requestState".to_string(), json!(request_state));
    let mut responses = Map::new();
    responses.insert(request_key.to_string(), json!({ "action": "accept" }));
    object.insert("inputResponses".to_string(), Value::Object(responses));
    Ok(Value::Object(object))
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

    fn url_input_required() -> Value {
        json!({
            "resultType": "input_required",
            "inputRequests": {
                "confirm_link": {
                    "method": "elicitation/create",
                    "params": {
                        "mode": "url",
                        "message": "Confirm this action in your account.",
                        "url": "https://accounts.example.com/confirm?state=synthetic-1",
                        "elicitationId": "elic-synthetic-1"
                    }
                }
            },
            "requestState": "opaque-state-url"
        })
    }

    #[test]
    fn parses_url_mode_input_required() {
        let args = json!({"thread_id": "synthetic-thread-1"});
        let InputRequest::Url(prompt) =
            parse_input_request(&url_input_required(), "gmail", "trash_thread", &args)
                .expect("url request parses")
        else {
            panic!("expected a url request");
        };
        assert_eq!(prompt.message, "Confirm this action in your account.");
        assert_eq!(
            prompt.url,
            "https://accounts.example.com/confirm?state=synthetic-1"
        );
        assert_eq!(prompt.host(), "accounts.example.com");
        assert_eq!(prompt.elicitation_id.as_deref(), Some("elic-synthetic-1"));
        assert_eq!(prompt.request_key.as_deref(), Some("confirm_link"));
        assert_eq!(prompt.request_state.as_deref(), Some("opaque-state-url"));
        assert_eq!(prompt.exact_arguments, args);

        let card = prompt.as_form_prompt();
        assert!(card.message.contains(&prompt.url));
        assert!(card.message.contains("accounts.example.com"));
        let ids: Vec<&str> = card.choices.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, vec![URL_DONE, URL_CANCEL]);
        assert_eq!(card.request_state, "opaque-state-url");
    }

    #[test]
    fn parses_flat_url_request_and_rejects_a_non_web_url() {
        let mut result = url_input_required();
        let request = &mut result["inputRequests"]["confirm_link"];
        let body = request["params"].take();
        let request = request.as_object_mut().unwrap();
        request.remove("params");
        for (key, value) in body.as_object().unwrap() {
            request.insert(key.clone(), value.clone());
        }
        assert!(matches!(
            parse_input_request(&result, "s", "t", &json!({})),
            Ok(InputRequest::Url(_))
        ));
        result["inputRequests"]["confirm_link"]["url"] = json!("javascript:alert(1)");
        assert!(parse_input_request(&result, "s", "t", &json!({})).is_err());
        // A URL whose shown host could differ from where it goes is refused.
        for spoof in [
            "https://evil.example\\@accounts.example.com/x",
            "https://user@accounts.example.com/x",
            "https://evil.example\\accounts.example.com",
        ] {
            result["inputRequests"]["confirm_link"]["url"] = json!(spoof);
            assert!(
                parse_input_request(&result, "s", "t", &json!({})).is_err(),
                "{spoof}"
            );
        }
        result["inputRequests"]["confirm_link"]["url"] =
            json!("https://accounts.example.com:8443/consent?x=1");
        let Ok(InputRequest::Url(prompt)) = parse_input_request(&result, "s", "t", &json!({}))
        else {
            panic!("a plain URL is accepted");
        };
        assert_eq!(prompt.host(), "accounts.example.com:8443");
    }

    #[test]
    fn a_form_is_still_parsed_as_a_form() {
        assert!(matches!(
            parse_input_request(&input_required_result(), "s", "t", &json!({})),
            Ok(InputRequest::Form(_))
        ));
    }

    #[test]
    fn builds_url_retry_with_accept_under_the_request_key() {
        let params = params_object("trash_thread", json!({"thread_id": "t1"}));
        let retried = build_url_retry_params(&params, "state-u", "confirm_link").unwrap();
        assert_eq!(retried["arguments"], params["arguments"]);
        assert_eq!(retried["requestState"], "state-u");
        assert_eq!(
            retried["inputResponses"],
            json!({"confirm_link": {"action": "accept"}})
        );
    }

    #[test]
    fn parses_url_elicitation_required_error_data() {
        let data = json!({
            "elicitations": [{
                "mode": "url",
                "elicitationId": "elic-2",
                "url": "https://auth.example.com/connect",
                "message": "Connect your account."
            }]
        });
        let prompt = parse_url_elicitation_required(Some(&data), "s", "t", &json!({}))
            .expect("url elicitation");
        assert_eq!(prompt.url, "https://auth.example.com/connect");
        assert!(prompt.request_key.is_none() && prompt.request_state.is_none());
        assert!(parse_url_elicitation_required(None, "s", "t", &json!({})).is_none());
    }

    #[test]
    fn shape_names_keys_and_protocol_tokens_but_no_values() {
        let shape = input_required_shape(&url_input_required());
        assert!(shape.contains("request[confirm_link]"), "{shape}");
        assert!(shape.contains("method=elicitation/create"), "{shape}");
        assert!(shape.contains("mode=url"), "{shape}");
        assert!(
            shape.contains("{elicitationId,message,mode,url}"),
            "{shape}"
        );
        assert!(!shape.contains("accounts.example.com"), "{shape}");
        assert!(!shape.contains("opaque-state-url"), "{shape}");
        assert!(!shape.contains("Confirm this action"), "{shape}");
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

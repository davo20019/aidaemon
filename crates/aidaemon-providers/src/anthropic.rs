//! Anthropic Messages API provider.

use std::collections::BTreeMap;
use std::time::Duration;

use aidaemon_core::{
    Image, Message, MessageOrigin, ModelRequest, ModelResponse, Provider, ProviderError,
    ResponseFormat, Role, StreamEvent, ToolCall, ToolChoice, Usage, collect_stream,
};
use async_trait::async_trait;
use futures::stream::BoxStream;
use reqwest::header::HeaderMap;
use serde_json::{Value, json};

use crate::sse::SseEvent;
use crate::timing;
use crate::transport::{
    ConfigError, DEFAULT_CONNECT_TIMEOUT, DEFAULT_TIMEOUT, Secret, SseDecoder, body_excerpt,
    build_client, drive, header_map, parse_arguments,
};

pub const ANTHROPIC_DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
pub const ANTHROPIC_VERSION: &str = "2023-06-01";
pub const ANTHROPIC_DEFAULT_MAX_TOKENS: u32 = 4096;

/// A provider for the Anthropic Messages API (`POST {base_url}/v1/messages`)
/// with SSE streaming and prompt caching of the stable prefix (system
/// prompt and tool definitions).
///
/// Usage mapping: Anthropic reports `input_tokens` *excluding* cache reads
/// and writes. To match the core convention (where `input_tokens` includes
/// cached input and [`Usage::billable_tokens`] subtracts it), the reported
/// `input_tokens` here is `input_tokens + cache_read_input_tokens +
/// cache_creation_input_tokens`.
#[derive(Debug, Clone)]
pub struct Anthropic {
    name: String,
    client: reqwest::Client,
    endpoint: String,
    headers: HeaderMap,
    timeout: Duration,
    max_tokens: u32,
    prompt_caching: bool,
    reasoning_effort: Option<String>,
}

impl Anthropic {
    pub fn builder() -> AnthropicBuilder {
        AnthropicBuilder::default()
    }

    /// The JSON body this provider would send for `request`.
    pub fn request_body(&self, request: &ModelRequest) -> Value {
        build_body(
            request,
            self.max_tokens,
            self.prompt_caching,
            self.reasoning_effort.as_deref(),
        )
    }
}

/// Builder for [`Anthropic`].
#[derive(Debug, Clone)]
pub struct AnthropicBuilder {
    name: String,
    base_url: String,
    api_key: Option<Secret>,
    version: String,
    headers: Vec<(String, String)>,
    timeout: Duration,
    connect_timeout: Duration,
    max_tokens: u32,
    prompt_caching: bool,
    reasoning_effort: Option<String>,
}

impl Default for AnthropicBuilder {
    fn default() -> Self {
        Self {
            name: "anthropic".into(),
            base_url: ANTHROPIC_DEFAULT_BASE_URL.into(),
            api_key: None,
            version: ANTHROPIC_VERSION.into(),
            headers: Vec::new(),
            timeout: DEFAULT_TIMEOUT,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            max_tokens: ANTHROPIC_DEFAULT_MAX_TOKENS,
            prompt_caching: true,
            reasoning_effort: None,
        }
    }
}

impl AnthropicBuilder {
    /// Name reported by [`Provider::name`] (default `anthropic`).
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Required. Sent as `x-api-key`.
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(Secret(key.into()));
        self
    }

    /// API root, without `/v1/messages` (default `https://api.anthropic.com`).
    /// A root ending in `/v1` (the provider catalog's form, shared with the
    /// model listing) is accepted: the version segment is dropped here so the
    /// endpoint is never `/v1/v1/messages`.
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        let url = url.into();
        let root = url.trim_end_matches('/');
        self.base_url = root.strip_suffix("/v1").unwrap_or(root).to_string();
        self
    }

    /// `anthropic-version` header (default `2023-06-01`).
    pub fn version(mut self, version: impl Into<String>) -> Self {
        self.version = version.into();
        self
    }

    /// Extra header on every request (e.g. `anthropic-beta`).
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// `max_tokens` used when the request does not set `max_output_tokens`
    /// (default 4096; the API requires a value).
    pub fn max_tokens(mut self, tokens: u32) -> Self {
        self.max_tokens = tokens.max(1);
        self
    }

    /// Mark the system prompt and tool definitions with `cache_control`
    /// (default on).
    pub fn prompt_caching(mut self, enabled: bool) -> Self {
        self.prompt_caching = enabled;
        self
    }

    /// Whole-request timeout, including the streamed body (default 10 min).
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Connection timeout (default 30 s).
    pub fn connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// Extended thinking for requests that set no effort of their own
    /// ([`aidaemon_core::RequestOptions::reasoning_effort`]): `low`,
    /// `medium` or `high` budgets, `off` for none. Default: no thinking.
    pub fn reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        let effort = effort.into();
        self.reasoning_effort = (!effort.trim().is_empty()).then_some(effort);
        self
    }

    pub fn build(self) -> Result<Anthropic, ConfigError> {
        crate::transport::check_base_url(&self.base_url)?;
        let api_key = self
            .api_key
            .filter(|k| !k.0.is_empty())
            .ok_or(ConfigError::MissingApiKey)?;
        let mut headers = header_map(&[
            ("x-api-key".to_string(), api_key.0),
            ("anthropic-version".to_string(), self.version),
        ])?;
        headers.extend(header_map(&self.headers)?);
        Ok(Anthropic {
            name: self.name,
            client: build_client(self.connect_timeout)?,
            endpoint: format!("{}/v1/messages", self.base_url.trim_end_matches('/')),
            headers,
            timeout: self.timeout,
            max_tokens: self.max_tokens,
            prompt_caching: self.prompt_caching,
            reasoning_effort: self.reasoning_effort,
        })
    }
}

#[async_trait]
impl Provider for Anthropic {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(&self, request: &ModelRequest) -> Result<ModelResponse, ProviderError> {
        collect_stream(self.stream(request)).await
    }

    fn stream<'a>(
        &'a self,
        request: &'a ModelRequest,
    ) -> BoxStream<'a, Result<StreamEvent, ProviderError>> {
        let mut headers = self.headers.clone();
        if surfaces_tools(request) {
            let beta = match headers.get("anthropic-beta").and_then(|v| v.to_str().ok()) {
                Some(existing) if !existing.is_empty() => {
                    format!("{existing},{INLINE_TOOLS_BETA}")
                }
                _ => INLINE_TOOLS_BETA.to_string(),
            };
            if let Ok(value) = reqwest::header::HeaderValue::from_str(&beta) {
                headers.insert("anthropic-beta", value);
            }
        }
        let http = self
            .client
            .post(&self.endpoint)
            .timeout(self.timeout)
            .headers(headers)
            .header("accept", "text/event-stream")
            .json(&self.request_body(request));
        drive(http, MessagesDecoder::default())
    }
}

/// Anthropic rejects `oneOf`, `anyOf`, `allOf` and `not` at the top level of
/// `input_schema`. Drop them there: they only express cross-field rules, which
/// the tool's own `validate` still enforces when it is called. Nested
/// combinators are accepted and kept.
fn input_schema(parameters: &Value) -> Value {
    let mut schema = parameters.clone();
    if let Some(object) = schema.as_object_mut() {
        for key in ["oneOf", "anyOf", "allOf", "not"] {
            object.remove(key);
        }
        object
            .entry("type")
            .or_insert_with(|| Value::String("object".to_string()));
    }
    schema
}

/// The beta that keeps `tools` fixed while tools are added mid-conversation.
const INLINE_TOOLS_BETA: &str = "inline-tools-2026-09-15";

/// Whether `model` takes `tool_addition` blocks and `defer_loading` tools
/// (the inline-tools beta): the Claude 5 family except Sonnet 5, and Opus
/// 4.8. Model ids are a machine format; matched by family prefix.
fn takes_tool_additions(model: &str) -> bool {
    let model = model.rsplit('/').next().unwrap_or(model);
    [
        "claude-fable-5",
        "claude-mythos-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "claude-opus-4-8",
    ]
    .iter()
    .any(|family| model.starts_with(family))
}

/// Whether this request declares its deferred tools hidden and surfaces
/// loaded ones in the transcript, so the tool block (the front of the
/// cached prefix) never changes when a tool is loaded.
fn surfaces_tools(request: &ModelRequest) -> bool {
    request
        .tool_surfacing
        .as_ref()
        .is_some_and(|s| !s.deferred.is_empty())
        && takes_tool_additions(&request.model)
}

/// Whether `model` constrains its reply to a JSON schema
/// (`output_config.format`): the Claude 5 family, Opus 4.8, and the 4.5
/// Haiku and Opus; other models get the schema only through the prompt.
fn takes_structured_output(model: &str) -> bool {
    let model = model.rsplit('/').next().unwrap_or(model);
    [
        "claude-fable-5",
        "claude-mythos-5",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-haiku-5",
        "claude-opus-4-8",
        "claude-haiku-4-5",
        "claude-opus-4-5",
        "claude-opus-4-1",
    ]
    .iter()
    .any(|family| model.starts_with(family))
}

/// A JSON schema in the subset structured outputs accept: every object
/// closed (`additionalProperties: false`), numeric, string and array-size
/// constraints dropped (the caller still validates what it reads).
/// Whether `schema` has an object that lists no properties and does not
/// forbid extra ones. Structured outputs close every object, so such an
/// object could only be `{}`: the schema is then left to the prompt.
fn has_open_object(schema: &Value) -> bool {
    match schema {
        Value::Object(map) => {
            let is_object = map.get("type").is_some_and(|kind| {
                kind == "object"
                    || kind
                        .as_array()
                        .is_some_and(|kinds| kinds.iter().any(|k| k == "object"))
            });
            let open = is_object
                && !map.contains_key("properties")
                && map.get("additionalProperties") != Some(&Value::Bool(false));
            open || map.values().any(has_open_object)
        }
        Value::Array(items) => items.iter().any(has_open_object),
        _ => false,
    }
}

fn output_schema(schema: &Value) -> Value {
    match schema {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (key, value) in map {
                match key.as_str() {
                    "minimum"
                    | "maximum"
                    | "exclusiveMinimum"
                    | "exclusiveMaximum"
                    | "multipleOf"
                    | "minLength"
                    | "maxLength"
                    | "pattern"
                    | "minItems"
                    | "maxItems"
                    | "uniqueItems"
                    | "minProperties"
                    | "maxProperties"
                    | "additionalProperties" => {}
                    _ => {
                        out.insert(key.clone(), output_schema(value));
                    }
                }
            }
            let is_object = out.get("type").is_some_and(|kind| {
                kind == "object"
                    || kind
                        .as_array()
                        .is_some_and(|kinds| kinds.iter().any(|k| k == "object"))
            }) || out.contains_key("properties");
            if is_object {
                out.insert("additionalProperties".into(), Value::Bool(false));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(output_schema).collect()),
        other => other.clone(),
    }
}

fn ephemeral() -> Value {
    json!({"type": "ephemeral"})
}

/// The breakpoint on the fixed prefix (tools, system prompt): kept an hour,
/// so a reply after a pause of more than five minutes, or a new
/// conversation within the hour, still reads it. The conversation tail
/// stays on the five-minute default; one-hour entries come before it.
fn ephemeral_hour() -> Value {
    json!({"type": "ephemeral", "ttl": "1h"})
}

/// Where tool calls carry the signed thinking blocks of the turn that made
/// them: they must lead the assistant message when the turn is replayed
/// with thinking enabled.
pub const THINKING_BLOCKS_KEY: &str = "anthropic_thinking_blocks";

/// The extended-thinking budget for a reasoning effort.
/// Whether `model` predates adaptive thinking (Claude 4.6). Those models
/// take a fixed `budget_tokens`; every later one (the whole Claude 5 family)
/// rejects that with a 400 and takes `{"type": "adaptive"}` with
/// `output_config.effort` instead. Matching the id is the API's own contract
/// here: the request shape is fixed per model generation.
fn takes_thinking_budget(model: &str) -> bool {
    const BUDGET_GENERATIONS: &[&str] = &[
        "claude-3",
        "claude-opus-4-0",
        "claude-opus-4-1",
        "claude-opus-4-5",
        "claude-opus-4-2025",
        "claude-sonnet-4-0",
        "claude-sonnet-4-5",
        "claude-sonnet-4-2025",
        "claude-haiku-4-5",
    ];
    BUDGET_GENERATIONS
        .iter()
        .any(|generation| model.contains(generation))
}

/// The `output_config.effort` level for a provider-neutral effort label.
fn adaptive_effort(effort: &str) -> &'static str {
    match effort {
        "low" => "low",
        "high" => "high",
        "xhigh" => "xhigh",
        "max" => "max",
        // "medium" and unknown labels get the balanced default.
        _ => "medium",
    }
}

fn thinking_budget(effort: &str) -> u32 {
    match effort {
        "low" => 2_048,
        "high" => 16_384,
        // "medium" and unknown labels get the balanced default.
        _ => 8_192,
    }
}

/// Messages before the first non-system message: the system prompt.
fn leading_system(messages: &[Message]) -> usize {
    messages
        .iter()
        .position(|m| m.role != Role::System)
        .unwrap_or(messages.len())
}

fn build_body(
    request: &ModelRequest,
    default_max_tokens: u32,
    caching: bool,
    default_effort: Option<&str>,
) -> Value {
    let leading = leading_system(&request.messages);
    let mut system: Vec<Value> = request.messages[..leading]
        .iter()
        .filter(|m| !m.content.is_empty())
        .map(|m| json!({"type": "text", "text": m.content}))
        .collect();
    if caching && let Some(last) = system.last_mut() {
        last["cache_control"] = ephemeral_hour();
    }

    // Anthropic rejects thinking with a forced tool choice, and a forced
    // choice is a contract the caller relies on: it wins.
    let forced = !request.tools.is_empty()
        && matches!(
            request.tool_choice,
            ToolChoice::Required | ToolChoice::Specific(_)
        );
    let effort = request
        .options
        .reasoning_effort
        .as_deref()
        .or(default_effort)
        .filter(|effort| *effort != "off" && !forced);
    let legacy_thinking = takes_thinking_budget(&request.model);
    let budget = effort.filter(|_| legacy_thinking).map(thinking_budget);
    let mut max_tokens = request.max_output_tokens.unwrap_or(default_max_tokens);
    if let Some(effort) = effort {
        // Thinking counts against max_tokens, adaptive thinking included;
        // keep room for the answer.
        max_tokens = max_tokens.max(thinking_budget(effort) + 4_096);
    }

    let transcript = &request.messages[leading..];
    let mut messages = wire_messages(transcript);
    if caching {
        // The tail breakpoint only ever lands inside the turn running now
        // (after its per-turn context), so without this the next turn
        // reused only the system prompt and tools (live 2026-11-20: a
        // 7-turn chat read 27k of 31-35k on every turn's first call).
        if let Some(history) = history_breakpoint(transcript, &messages) {
            tail_breakpoint(&mut messages[history]);
        }
        if let Some(last) = messages.last_mut() {
            tail_breakpoint(last);
        }
    }
    // Loaded deferred tools are surfaced where they were loaded; one whose
    // anchor is gone (the transcript was edited) is sent as an ordinary tool.
    let surfacing = request
        .tool_surfacing
        .as_ref()
        .filter(|_| surfaces_tools(request));
    let mut unanchored: Vec<&str> = Vec::new();
    if let Some(surfacing) = surfacing {
        for load in &surfacing.loads {
            let at = messages.iter().position(|m| {
                m["role"] == "user"
                    && m["content"].as_array().is_some_and(|blocks| {
                        blocks.iter().any(|b| {
                            is_tool_result(b) && b["tool_use_id"] == load.after_tool_call.as_str()
                        })
                    })
            });
            let names = load
                .names
                .iter()
                .filter(|name| surfacing.deferred.iter().any(|d| &d.name == *name));
            match at {
                Some(at) => {
                    let blocks: Vec<Value> = names
                        .map(|name| {
                            json!({
                                "type": "tool_addition",
                                "tool": {"type": "tool_reference", "name": name},
                            })
                        })
                        .collect();
                    if !blocks.is_empty() {
                        messages.insert(at + 1, json!({"role": "system", "content": blocks}));
                    }
                }
                None => unanchored.extend(names.map(String::as_str)),
            }
        }
    }
    let mut body = json!({
        "model": request.model,
        "max_tokens": max_tokens,
        "messages": messages,
        "stream": true,
    });
    match (effort, budget) {
        (_, Some(budget)) => {
            body["thinking"] = json!({"type": "enabled", "budget_tokens": budget});
        }
        (Some(effort), None) => {
            // Claude 5 models omit the thinking text by default; a summary
            // costs nothing extra (thinking bills the same either way) and is
            // the only record of why the model chose what it did.
            body["thinking"] = json!({"type": "adaptive", "display": "summarized"});
            body["output_config"] = json!({"effort": adaptive_effort(effort)});
        }
        (None, None) => {}
    }
    if let ResponseFormat::JsonSchema { schema, .. } = &request.options.response_format
        && takes_structured_output(&request.model)
        && !has_open_object(schema)
    {
        if !body["output_config"].is_object() {
            body["output_config"] = json!({});
        }
        body["output_config"]["format"] =
            json!({"type": "json_schema", "schema": output_schema(schema)});
    }
    if !system.is_empty() {
        body["system"] = Value::Array(system);
    }
    let wire_tool = |spec: &aidaemon_core::ToolSpec| {
        json!({
            "name": spec.name,
            "description": spec.description,
            "input_schema": input_schema(&spec.parameters),
        })
    };
    let mut tools: Vec<Value> = match surfacing {
        // The ordinary tools, then every deferred tool hidden: the same
        // block on every call, whatever the run loads.
        Some(surfacing) => {
            let deferred = |name: &str| surfacing.deferred.iter().any(|d| d.name == name);
            let mut tools: Vec<Value> = request
                .tools
                .iter()
                .filter(|spec| !deferred(&spec.name))
                .map(wire_tool)
                .collect();
            tools.extend(surfacing.deferred.iter().map(|spec| {
                let mut tool = wire_tool(spec);
                if !unanchored.contains(&spec.name.as_str()) {
                    tool["defer_loading"] = json!(true);
                }
                tool
            }));
            tools
        }
        None => request.tools.iter().map(wire_tool).collect(),
    };
    if !tools.is_empty() {
        // A deferred tool is not rendered into the prompt: the breakpoint
        // goes on the last tool that is.
        if caching
            && let Some(last) = tools
                .iter_mut()
                .rev()
                .find(|tool| tool.get("defer_loading").is_none())
        {
            last["cache_control"] = ephemeral_hour();
        }
        body["tools"] = Value::Array(tools);
        body["tool_choice"] = match &request.tool_choice {
            ToolChoice::Auto => json!({"type": "auto"}),
            ToolChoice::None => json!({"type": "none"}),
            ToolChoice::Required => json!({"type": "any"}),
            ToolChoice::Specific(name) => json!({"type": "tool", "name": name}),
        };
    }
    body
}

/// The wire message that ends the turns before the previous one. The
/// daemon renders the previous turn with its tool evidence and compacts it
/// once a newer turn follows, so only the turns before it read the same on
/// the next turn: the breakpoint goes there, just before the previous user
/// message (typed by `origin`, never by text), when that is a message of
/// its own.
fn history_breakpoint(transcript: &[Message], wire: &[Value]) -> Option<usize> {
    let typed = |message: &Message| {
        message.role == Role::User && matches!(message.origin, None | Some(MessageOrigin::User))
    };
    let current = transcript.iter().rposition(typed)?;
    let previous = transcript[..current].iter().rposition(typed)?;
    if previous == 0 {
        return None;
    }
    let earlier = wire_messages(&transcript[..previous]);
    let end = earlier.len().checked_sub(1)?;
    // Those turns end on the model's reply, so the wire keeps them a
    // message of their own; anything else may have merged into the next.
    let own = earlier[end]["role"] == "assistant" && wire.get(end) == Some(&earlier[end]);
    (own && end + 1 < wire.len()).then_some(end)
}

/// Mark the conversation's last block as a cache breakpoint, so the next
/// call reuses this one's prefix. Thinking blocks cannot carry one.
fn tail_breakpoint(message: &mut Value) {
    if let Some(block) = message
        .get_mut("content")
        .and_then(Value::as_array_mut)
        .and_then(|blocks| blocks.last_mut())
    {
        let kind = block.get("type").and_then(Value::as_str);
        if !matches!(kind, Some("thinking" | "redacted_thinking")) {
            block["cache_control"] = ephemeral();
        }
    }
}

/// Map the transcript (after the system prompt) to Anthropic's strictly
/// alternating user/assistant messages of content blocks. A later system
/// message (a hook note, a mid-run directive) stays in place inside a user
/// turn, delimited as harness context: lifting it into `system` would
/// rewrite the cached prefix of every request and lose its position. Tool
/// results become `tool_result` blocks in a user message; consecutive
/// messages with the same wire role are merged.
fn wire_messages(messages: &[Message]) -> Vec<Value> {
    let mut out: Vec<(&'static str, Vec<Value>)> = Vec::new();
    for message in messages {
        let (role, blocks) = match message.role {
            Role::System => (
                "user",
                text_block(&format!(
                    "<system-reminder>\n{}\n</system-reminder>",
                    message.content
                ))
                .into_iter()
                .filter(|_| !message.content.trim().is_empty())
                .collect(),
            ),
            Role::User => {
                // Images first: Anthropic recommends them before the text
                // that refers to them.
                let mut blocks: Vec<Value> = message.images.iter().map(image_block).collect();
                blocks.extend(text_block(&message.content));
                ("user", blocks)
            }
            Role::Tool => (
                "user",
                vec![{
                    let content = if message.images.is_empty() {
                        json!(message.content)
                    } else {
                        let mut parts = text_block(&message.content);
                        parts.extend(message.images.iter().map(image_block));
                        Value::Array(parts)
                    };
                    let mut block = json!({
                        "type": "tool_result",
                        "tool_use_id": message.tool_call_id.clone().unwrap_or_default(),
                        "content": content,
                    });
                    if message.is_error {
                        block["is_error"] = json!(true);
                    }
                    block
                }],
            ),
            Role::Assistant => {
                // Signed thinking blocks lead the message on replay.
                let mut blocks: Vec<Value> = message
                    .tool_calls
                    .iter()
                    .filter_map(|call| call.provider_data.as_ref())
                    .filter_map(|data| data.get(THINKING_BLOCKS_KEY))
                    .filter_map(Value::as_array)
                    .flatten()
                    .cloned()
                    .collect();
                blocks.extend(text_block(&message.content));
                blocks.extend(message.tool_calls.iter().map(|call| {
                    let input = if call.arguments.is_object() {
                        call.arguments.clone()
                    } else {
                        json!({})
                    };
                    json!({"type": "tool_use", "id": call.id, "name": call.name, "input": input})
                }));
                ("assistant", blocks)
            }
        };
        if blocks.is_empty() {
            continue;
        }
        match out.last_mut() {
            Some((last_role, last_blocks)) if *last_role == role => {
                // Anthropic wants tool_result blocks before any text in a
                // user turn.
                if role == "user" && is_tool_result(&blocks[0]) {
                    let split = last_blocks
                        .iter()
                        .position(|b| !is_tool_result(b))
                        .unwrap_or(last_blocks.len());
                    for (offset, block) in blocks.into_iter().enumerate() {
                        last_blocks.insert(split + offset, block);
                    }
                } else {
                    last_blocks.extend(blocks);
                }
            }
            _ => out.push((role, blocks)),
        }
    }
    out.into_iter()
        .map(|(role, content)| json!({"role": role, "content": content}))
        .collect()
}

fn text_block(text: &str) -> Vec<Value> {
    if text.trim().is_empty() {
        Vec::new()
    } else {
        vec![json!({"type": "text", "text": text})]
    }
}

fn image_block(image: &Image) -> Value {
    let source = match image {
        Image::Base64 { media_type, data } => {
            json!({"type": "base64", "media_type": media_type, "data": data})
        }
        Image::Url { url } => json!({"type": "url", "url": url}),
    };
    json!({"type": "image", "source": source})
}

fn is_tool_result(block: &Value) -> bool {
    block.get("type").and_then(Value::as_str) == Some("tool_result")
}

#[derive(Debug)]
enum Block {
    Text,
    ToolUse {
        id: String,
        name: String,
        initial_input: Value,
        json: String,
    },
    Thinking {
        thinking: String,
        signature: String,
    },
    RedactedThinking(Value),
    Other,
}

#[derive(Debug, Default)]
struct MessagesDecoder {
    text: String,
    blocks: BTreeMap<u64, Block>,
    input_tokens: u64,
    output_tokens: u64,
    cache_read: u64,
    cache_creation: u64,
    /// `stop_reason` was `max_tokens`.
    cut_off: bool,
}

impl MessagesDecoder {
    fn absorb_usage(&mut self, usage: &Value) {
        let set = |slot: &mut u64, key: &str| {
            if let Some(v) = usage.get(key).and_then(Value::as_u64) {
                *slot = v;
            }
        };
        set(&mut self.input_tokens, "input_tokens");
        set(&mut self.output_tokens, "output_tokens");
        set(&mut self.cache_read, "cache_read_input_tokens");
        set(&mut self.cache_creation, "cache_creation_input_tokens");
    }
}

impl SseDecoder for MessagesDecoder {
    fn on_event(
        &mut self,
        event: &SseEvent,
        deltas: &mut Vec<String>,
    ) -> Result<bool, ProviderError> {
        let data: Value = match serde_json::from_str(&event.data) {
            Ok(data) => data,
            Err(err) => {
                return Err(ProviderError::Transient(format!(
                    "malformed stream event ({err}): {}",
                    body_excerpt(&event.data)
                )));
            }
        };
        let kind = data
            .get("type")
            .and_then(Value::as_str)
            .or(event.event.as_deref())
            .unwrap_or_default();
        let index = data.get("index").and_then(Value::as_u64).unwrap_or(0);
        match kind {
            "message_start" => {
                if let Some(usage) = data.pointer("/message/usage") {
                    self.absorb_usage(usage);
                }
            }
            "content_block_start" => {
                let block = data.get("content_block").cloned().unwrap_or(Value::Null);
                let parsed = match block.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        let text = block.get("text").and_then(Value::as_str).unwrap_or("");
                        if !text.is_empty() {
                            self.text.push_str(text);
                            deltas.push(text.to_string());
                        }
                        Block::Text
                    }
                    Some("tool_use") => Block::ToolUse {
                        id: str_field(&block, "id"),
                        name: str_field(&block, "name"),
                        initial_input: block.get("input").cloned().unwrap_or(json!({})),
                        json: String::new(),
                    },
                    Some("thinking") => Block::Thinking {
                        thinking: str_field(&block, "thinking"),
                        signature: str_field(&block, "signature"),
                    },
                    Some("redacted_thinking") => Block::RedactedThinking(block),
                    _ => Block::Other,
                };
                match parsed {
                    Block::Thinking { .. } | Block::RedactedThinking(_) => timing::reasoning(),
                    Block::Text | Block::ToolUse { .. } | Block::Other => timing::visible(),
                }
                self.blocks.insert(index, parsed);
            }
            "content_block_delta" => {
                let delta = data.get("delta").cloned().unwrap_or(Value::Null);
                match delta.get("type").and_then(Value::as_str) {
                    Some("text_delta") => {
                        let text = delta.get("text").and_then(Value::as_str).unwrap_or("");
                        if !text.is_empty() {
                            self.text.push_str(text);
                            deltas.push(text.to_string());
                        }
                    }
                    Some("input_json_delta") => {
                        if let Some(Block::ToolUse { json, .. }) = self.blocks.get_mut(&index) {
                            json.push_str(
                                delta
                                    .get("partial_json")
                                    .and_then(Value::as_str)
                                    .unwrap_or(""),
                            );
                        }
                    }
                    Some("thinking_delta") => {
                        if let Some(Block::Thinking { thinking, .. }) = self.blocks.get_mut(&index)
                        {
                            thinking.push_str(
                                delta.get("thinking").and_then(Value::as_str).unwrap_or(""),
                            );
                        }
                    }
                    Some("signature_delta") => {
                        if let Some(Block::Thinking { signature, .. }) = self.blocks.get_mut(&index)
                        {
                            signature.push_str(
                                delta.get("signature").and_then(Value::as_str).unwrap_or(""),
                            );
                        }
                    }
                    // citations deltas are not part of the response.
                    _ => {}
                }
            }
            "message_delta" => {
                if let Some(usage) = data.get("usage") {
                    self.absorb_usage(usage);
                }
                if data.pointer("/delta/stop_reason").and_then(Value::as_str) == Some("max_tokens")
                {
                    self.cut_off = true;
                }
            }
            "message_stop" => return Ok(true),
            "error" => {
                let message = data
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown error");
                let kind = data
                    .pointer("/error/type")
                    .and_then(Value::as_str)
                    .unwrap_or("error");
                return Err(ProviderError::Transient(format!(
                    "stream error ({kind}): {message}"
                )));
            }
            // ping, content_block_stop, unknown future events
            _ => {}
        }
        Ok(false)
    }

    fn finish(&mut self, terminated: bool) -> Result<ModelResponse, ProviderError> {
        if !terminated {
            return Err(ProviderError::Transient(
                "stream ended before message_stop".into(),
            ));
        }
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        let mut reasoning = String::new();
        let mut thinking_blocks = Vec::new();
        for block in std::mem::take(&mut self.blocks).into_values() {
            match block {
                Block::ToolUse {
                    id,
                    name,
                    initial_input,
                    json,
                } => {
                    let arguments = if json.trim().is_empty() {
                        initial_input
                    } else {
                        parse_arguments(&json)
                    };
                    tool_calls.push(ToolCall::new(id, name, arguments));
                }
                Block::Thinking {
                    thinking,
                    signature,
                } => {
                    reasoning.push_str(&thinking);
                    thinking_blocks.push(
                        json!({"type": "thinking", "thinking": thinking, "signature": signature}),
                    );
                }
                Block::RedactedThinking(block) => thinking_blocks.push(block),
                Block::Text | Block::Other => {}
            }
        }
        // A tool-use turn continued with thinking must replay its signed
        // thinking blocks; they ride on the first tool call.
        if let Some(first) = tool_calls.first_mut()
            && !thinking_blocks.is_empty()
        {
            first.provider_data = Some(json!({ THINKING_BLOCKS_KEY: thinking_blocks }));
        }
        Ok(ModelResponse {
            text: std::mem::take(&mut self.text),
            tool_calls,
            reasoning: (!reasoning.is_empty()).then_some(reasoning),
            usage: Usage {
                input_tokens: self.input_tokens + self.cache_read + self.cache_creation,
                output_tokens: self.output_tokens,
                cached_input_tokens: self.cache_read,
                cache_creation_tokens: self.cache_creation,
            },
            cut_off: self.cut_off,
            ..Default::default()
        })
    }
}

fn str_field(value: &Value, key: &str) -> String {
    value
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

#[cfg(test)]
mod input_schema_tests {
    use super::input_schema;
    use serde_json::json;

    #[test]
    fn top_level_combinators_are_dropped_and_nested_ones_kept() {
        let schema = json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "targets": {"type": "array", "items": {"oneOf": [{"type": "string"}]}}
            },
            "required": ["path"],
            "allOf": [{"not": {"required": ["tail_lines", "start_line"]}}],
            "anyOf": [{"required": ["path"]}]
        });
        let sent = input_schema(&schema);
        assert!(sent.get("allOf").is_none() && sent.get("anyOf").is_none());
        assert_eq!(sent["required"], json!(["path"]));
        assert_eq!(
            sent["properties"]["targets"]["items"]["oneOf"],
            json!([{"type": "string"}])
        );
    }
}

#[cfg(test)]
mod output_format_tests {
    use super::{build_body, output_schema};
    use aidaemon_core::{Message, ModelRequest, ResponseFormat};
    use serde_json::json;

    fn schema() -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {
                "intent": {"type": "string", "enum": ["join", "answer"], "maxLength": 20},
                "answer": {"type": ["string", "null"]},
                "steps": {"type": "array", "maxItems": 3, "items": {
                    "type": "object", "properties": {"n": {"type": "integer", "minimum": 0}}
                }}
            },
            "required": ["intent", "answer"],
            "additionalProperties": true
        })
    }

    fn request(model: &str) -> ModelRequest {
        let mut request = ModelRequest {
            model: model.to_string(),
            messages: vec![Message::user("how's it going?")],
            ..Default::default()
        };
        request.options.response_format = ResponseFormat::JsonSchema {
            name: "verdict".into(),
            schema: schema(),
            strict: true,
        };
        request.options.reasoning_effort = Some("low".into());
        request
    }

    #[test]
    fn a_json_schema_reply_is_constrained_through_output_config() {
        let body = build_body(&request("claude-haiku-5-5"), 1024, false, None);
        let format = &body["output_config"]["format"];
        assert_eq!(format["type"], "json_schema");
        assert_eq!(format["schema"]["required"], json!(["intent", "answer"]));
        // Effort stays next to the format.
        assert!(body["output_config"]["effort"].is_string());
    }

    #[test]
    fn the_schema_is_closed_and_unsupported_constraints_dropped() {
        let sent = output_schema(&schema());
        assert_eq!(sent["additionalProperties"], json!(false));
        assert_eq!(
            sent["properties"]["steps"]["items"]["additionalProperties"],
            json!(false)
        );
        assert!(sent["properties"]["intent"].get("maxLength").is_none());
        assert!(sent["properties"]["steps"].get("maxItems").is_none());
        assert!(
            sent["properties"]["steps"]["items"]["properties"]["n"]
                .get("minimum")
                .is_none()
        );
        assert_eq!(
            sent["properties"]["intent"]["enum"],
            json!(["join", "answer"])
        );
    }

    #[test]
    fn a_model_without_structured_outputs_gets_no_format() {
        let body = build_body(&request("claude-3-5-haiku-latest"), 1024, false, None);
        assert!(body["output_config"].get("format").is_none());
    }
}

#[cfg(test)]
mod endpoint_tests {
    use super::Anthropic;

    #[test]
    fn a_root_with_or_without_v1_posts_to_one_messages_path() {
        for base in [
            "https://api.anthropic.com",
            "https://api.anthropic.com/",
            "https://api.anthropic.com/v1",
            "https://api.anthropic.com/v1/",
        ] {
            let provider = Anthropic::builder()
                .api_key("sk-synthetic")
                .base_url(base)
                .build()
                .unwrap();
            assert_eq!(
                provider.endpoint, "https://api.anthropic.com/v1/messages",
                "{base}"
            );
        }
    }
}

#[cfg(test)]
mod tool_surfacing_tests {
    use super::build_body;
    use aidaemon_core::{Message, ModelRequest, ToolCall, ToolLoad, ToolSpec, ToolSurfacing};
    use serde_json::{Value, json};

    fn spec(name: &str) -> ToolSpec {
        ToolSpec {
            name: name.into(),
            description: format!("{name} tool"),
            parameters: json!({"type": "object", "properties": {}}),
        }
    }

    /// A run that loaded `generate_image` after call `c1`.
    fn request(model: &str, loads: Vec<ToolLoad>) -> ModelRequest {
        let loaded = !loads.is_empty();
        let mut tools = vec![spec("read_file"), spec("load_tools")];
        if loaded {
            tools.push(spec("generate_image"));
        }
        ModelRequest {
            model: model.into(),
            messages: vec![
                Message::system("You are a synthetic test agent."),
                Message::user("draw a cat"),
                Message::assistant(
                    "",
                    vec![ToolCall::new(
                        "c1",
                        "load_tools",
                        json!({"names": ["generate_image"]}),
                    )],
                ),
                Message::tool_result("c1", "loaded"),
            ],
            tools,
            tool_surfacing: Some(ToolSurfacing {
                deferred: vec![spec("browser"), spec("generate_image")],
                loads,
            }),
            ..Default::default()
        }
    }

    fn tool_names(body: &Value) -> Vec<(String, bool)> {
        body["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                (
                    t["name"].as_str().unwrap().to_string(),
                    t.get("defer_loading").is_some(),
                )
            })
            .collect()
    }

    #[test]
    fn the_tool_block_is_the_same_before_and_after_a_load() {
        let before = build_body(&request("claude-opus-5-5", vec![]), 1024, true, None);
        let load = ToolLoad {
            after_tool_call: "c1".into(),
            names: vec!["generate_image".into()],
        };
        let after = build_body(&request("claude-opus-5-5", vec![load]), 1024, true, None);
        assert_eq!(before["tools"], after["tools"]);
        assert_eq!(
            tool_names(&after),
            [
                ("read_file".to_string(), false),
                ("load_tools".to_string(), false),
                ("browser".to_string(), true),
                ("generate_image".to_string(), true),
            ]
        );
        // The breakpoint is on the last rendered tool, not a hidden one, and
        // the fixed prefix is kept an hour; the conversation tail five minutes.
        assert_eq!(
            after["tools"][1]["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );
        assert_eq!(after["system"][0]["cache_control"]["ttl"], "1h");
        let messages = after["messages"].as_array().unwrap();
        let last = messages.last().unwrap();
        assert_eq!(last["role"], "system");
        assert_eq!(
            last["content"],
            json!([{"type": "tool_addition",
                    "tool": {"type": "tool_reference", "name": "generate_image"}}])
        );
        assert_eq!(
            messages[messages.len() - 2]["content"][0]["type"],
            "tool_result"
        );
    }

    #[test]
    fn a_load_whose_anchor_is_gone_is_an_ordinary_tool() {
        let load = ToolLoad {
            after_tool_call: "edited-away".into(),
            names: vec!["generate_image".into()],
        };
        let body = build_body(&request("claude-opus-5-5", vec![load]), 1024, false, None);
        assert!(tool_names(&body).contains(&("generate_image".to_string(), false)));
        assert!(
            body["messages"]
                .as_array()
                .unwrap()
                .iter()
                .all(|m| m["role"] != "system")
        );
    }

    #[test]
    fn a_model_without_the_beta_gets_only_the_loaded_tools() {
        let load = ToolLoad {
            after_tool_call: "c1".into(),
            names: vec!["generate_image".into()],
        };
        let body = build_body(&request("claude-sonnet-5", vec![load]), 1024, false, None);
        assert_eq!(
            tool_names(&body),
            [
                ("read_file".to_string(), false),
                ("load_tools".to_string(), false),
                ("generate_image".to_string(), false),
            ]
        );
    }
}

#[cfg(test)]
mod open_object_tests {
    use super::{build_body, has_open_object};
    use aidaemon_core::{Message, ModelRequest, ResponseFormat};
    use serde_json::json;

    /// An object schema listing no fields could only be answered `{}` once
    /// closed, so it is not sent as structured output.
    #[test]
    fn an_open_object_schema_is_left_to_the_prompt() {
        let open = json!({"type": "object", "additionalProperties": true});
        assert!(has_open_object(&open));
        assert!(has_open_object(
            &json!({"type": "object", "properties": {"rest": {"type": "object"}}})
        ));
        assert!(!has_open_object(
            &json!({"type": "object", "properties": {"n": {"type": "integer"}}})
        ));
        let mut request = ModelRequest {
            model: "claude-haiku-5-5".into(),
            messages: vec![Message::user("classify")],
            ..Default::default()
        };
        request.options.response_format = ResponseFormat::JsonSchema {
            name: "edge".into(),
            schema: open,
            strict: false,
        };
        let body = build_body(&request, 1024, false, None);
        assert!(body["output_config"]["format"].is_null(), "{body}");
    }
}

#[cfg(test)]
mod history_cache_tests {
    use super::build_body;
    use aidaemon_core::{Message, MessageOrigin, ModelRequest, ToolCall};
    use serde_json::{Value, json};

    fn marked(body: &Value) -> Vec<usize> {
        body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .filter(|(_, m)| {
                m["content"]
                    .as_array()
                    .is_some_and(|blocks| blocks.iter().any(|b| b.get("cache_control").is_some()))
            })
            .map(|(i, _)| i)
            .collect()
    }

    fn breakpoints(body: &Value) -> usize {
        body.to_string().matches("cache_control").count()
    }

    fn turn(messages: Vec<Message>) -> Value {
        let request = ModelRequest {
            model: "claude-opus-5-5".into(),
            messages,
            ..Default::default()
        };
        build_body(&request, 1024, true, None)
    }

    /// The turns before the previous one end in a breakpoint (the previous
    /// turn is compacted once a newer one follows, so it is not reusable);
    /// the turn running now keeps the last one. Four breakpoints at most.
    #[test]
    fn the_turns_before_the_previous_one_end_in_a_breakpoint() {
        let call = ToolCall {
            id: "c1".into(),
            name: "read_file".into(),
            arguments: json!({"path": "a.txt"}),
            provider_data: None,
        };
        let body = turn(vec![
            Message::system("You are a synthetic test agent."),
            Message::user("first question"),
            Message::assistant("first answer", vec![]),
            Message::user("second question"),
            Message::assistant("second answer", vec![]),
            Message::user("third question"),
            Message::system("[Task Context] synthetic per-turn context"),
            Message::assistant("", vec![call]),
            Message::tool_result("c1", "file text"),
        ]);
        // wire: 0 user, 1 assistant(first answer), 2 user, 3 assistant,
        // 4 user(third + context), 5 assistant(tool_use), 6 user(result)
        assert_eq!(marked(&body), vec![1, 6], "{body:#}");
        assert!(breakpoints(&body) <= 4, "{body:#}");
        // A second turn has only the previous turn before it: no mark.
        let second = turn(vec![
            Message::user("first question"),
            Message::assistant("first answer", vec![]),
            Message::user("second question"),
        ]);
        assert_eq!(marked(&second), vec![2], "{second:#}");
    }

    /// A first turn has no earlier turns; a hook's injected user message is
    /// not where the turn starts.
    #[test]
    fn no_history_breakpoint_without_earlier_turns() {
        let first = turn(vec![
            Message::system("You are a synthetic test agent."),
            Message::user("only question"),
            Message::assistant("thinking aloud", vec![]),
            Message::from_origin(MessageOrigin::StopHook, "keep going"),
        ]);
        assert_eq!(marked(&first), vec![2], "{first:#}");
    }
}

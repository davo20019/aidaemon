//! The host side of the Agent Client Protocol: one session, one task, each
//! permission request answered by the judge.
//!
//! JSON-RPC over the agent's stdin and stdout: `initialize`, then
//! `session/new` in the run's folder, then (when the owner chose its model)
//! `session/set_model`, then `session/prompt` with the task.
//! While it works the agent sends `session/update` notifications (its
//! message, its tool calls) and, before an action that needs one,
//! `session/request_permission` with the tool call (its `kind`, raw input
//! and the files it touches) and the options it offers. Each becomes an
//! [`AgentAction`] for the judge; the answer is the agent's own "once"
//! option, never one that would keep a rule in the agent's settings. The
//! prompt's response ends the turn (its `stopReason`).
//!
//! A run that continues an earlier session sends `session/load` with that
//! session's id in place of `session/new`, which only an agent whose
//! `initialize` reply says `agentCapabilities.loadSession` offers; any
//! other agent's run ends there, before a prompt, with that said in plain
//! words. While it loads, the agent replays the session's history as
//! `session/update` notifications: they are what it did before, not what
//! it does now, so none of them reaches the run. Its reply to the load
//! means the session is ready, and the task follows as in a new one.
//! The run's reader is told the session's id, its model, and whether a
//! later run can continue it (`resumable`: the agent's `loadSession`).
//!
//! The run's reader is given a `{"type": "result"}` line with the agent's
//! final message, as a stream-json agent writes it, and that message alone
//! as `final_message` (its `result` says why a turn that failed stopped).
//!
//! The host advertises no file system or terminal of its own: the agent
//! acts with its own tools, after asking.
//!
//! The owner's message sent while the agent works ([`AgentHost::send_note`])
//! reaches its running turn. Stable ACP (v1) defines no way to add to a
//! running turn, so it goes by what the agent offers:
//! - `_session/steering` where its `initialize` reply says
//!   `_meta.steering.supported` (a pre-standard extension: OpenCode 2.x,
//!   codex-acp, claude-agent-acp), asking `promptRequired` when no turn
//!   runs, so the note is never started as a turn of the agent's own;
//! - else, for an agent seen to take one into its running turn (agy,
//!   OpenCode 1.x: `joins_prompts`), a second `session/prompt`. The reply
//!   to the first may come at once while the work goes on: the run ends
//!   with the reply to the last prompt outstanding.
//!
//! A note sent before the task goes with the task; one the agent turns
//! down (a refused prompt, `promptRequired`) is sent as the next prompt
//! once its turn ends, before the run closes. An agent with neither
//! (Gemini CLI cancels its running turn for a new prompt) takes no note
//! mid-run: it waits for the run to end, as before.

use crate::jsonrpc::{error_line, reply_line, request_line};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::process::ChildStdin;

use crate::stdin::Stdin;
use crate::{ActionJudge, AgentAction, AgentHost, HostAnswers, HostStarter, Verdict};

const INITIALIZE_ID: u64 = 1;
const SESSION_NEW_ID: u64 = 2;
const PROMPT_ID: u64 = 3;
const SET_MODEL_ID: u64 = 4;
const SESSION_LOAD_ID: u64 = 5;
const SET_EFFORT_ID: u64 = 6;
/// The first id of the owner's notes (`session/prompt` or
/// `_session/steering`); each takes the next.
const NOTE_ID_BASE: u64 = 100;

/// The paths a tool call names (`locations[].path`).
fn locations(update: &Value) -> Vec<Value> {
    update
        .get("locations")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|location| location.get("path").cloned())
        .collect()
}

/// The handshake: protocol 1, and no file system or terminal offered.
pub fn initialize_line() -> String {
    request_line(
        INITIALIZE_ID,
        "initialize",
        json!({
            "protocolVersion": 1,
            "clientCapabilities": {
                "fs": {"readTextFile": false, "writeTextFile": false},
                "terminal": false,
            },
            "clientInfo": {"name": "aidaemon", "version": env!("CARGO_PKG_VERSION")},
        }),
    )
}

/// The first string among `keys` in `value` (an agent's own field names
/// for the same thing differ: a machine format, read field by field).
/// The `rawInput` keys agents put a command and a URL under (ACP leaves
/// `rawInput` to each agent; Gemini's agents use `CommandLine`).
const COMMAND_KEYS: &[&str] = &["command", "CommandLine", "cmd"];
const URL_KEYS: &[&str] = &["url", "Url", "URL"];

/// The run's line for a `tool_call` update: its typed fields only.
fn tool_call_line(update: &Value) -> String {
    let input = update.get("rawInput");
    json!({
        "type": "tool_call",
        "id": update.get("toolCallId"),
        "title": update.get("title").and_then(Value::as_str).unwrap_or_default(),
        "kind": update.get("kind"),
        // The tool's own name, where the agent gives one (an MCP tool's).
        "name": update.get("name").and_then(Value::as_str),
        "status": update.get("status"),
        "paths": locations(update),
        "command": text_of(input, COMMAND_KEYS),
        "url": text_of(input, URL_KEYS),
    })
    .to_string()
}

fn text_of(value: Option<&Value>, keys: &[&str]) -> Option<String> {
    let value = value?;
    keys.iter().find_map(|key| match value.get(*key)? {
        Value::String(text) if !text.trim().is_empty() => Some(text.clone()),
        Value::Array(parts) => {
            let words: Vec<&str> = parts.iter().filter_map(Value::as_str).collect();
            (!words.is_empty()).then(|| words.join(" "))
        }
        _ => None,
    })
}

/// The actions a permission request's tool call asks for, by its `kind`:
/// one per file it touches for a change. `Err` is refused.
pub fn actions(tool_call: &Value, working_dir: Option<&str>) -> Result<Vec<AgentAction>, String> {
    let kind = tool_call
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("other");
    let input = tool_call.get("rawInput");
    let title = tool_call
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mut paths: Vec<String> = tool_call
        .get("locations")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|location| location.get("path").and_then(Value::as_str))
        .map(str::to_string)
        .collect();
    if paths.is_empty()
        && let Some(path) = text_of(
            input,
            &["path", "Path", "file_path", "filePath", "TargetFile"],
        )
    {
        paths.push(path);
    }
    // The new text a change writes, per file, from its `diff` content.
    let new_text = |path: &str| {
        tool_call
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .find(|part| {
                part.get("type").and_then(Value::as_str) == Some("diff")
                    && part.get("path").and_then(Value::as_str) == Some(path)
            })
            .and_then(|part| part.get("newText").and_then(Value::as_str))
            .map(str::to_string)
            .or_else(|| text_of(input, &["content", "Content", "new_string", "newText"]))
            .unwrap_or_default()
    };
    let none = |what: &str| format!("its `{kind}` request names no {what}");
    Ok(match kind {
        "execute" => {
            let working_dir = text_of(input, &["cwd", "Cwd", "directory", "workdir"])
                .or_else(|| working_dir.map(str::to_string));
            // Without a command this is a tool the agent names (an MCP
            // tool): by its typed server and tool, else by the title.
            let field = |key: &str| text_of(input, &[key]);
            let tool = match (field("ServerName"), field("ToolName")) {
                (Some(server), Some(tool)) => Some(format!("MCP tool {server}/{tool}")),
                _ => (!title.is_empty()).then(|| title.to_string()),
            };
            vec![match (text_of(input, COMMAND_KEYS), tool) {
                (Some(command), _) => AgentAction::RunCommand {
                    command,
                    working_dir,
                },
                (None, Some(name)) => AgentAction::CallTool { name, working_dir },
                (None, None) => return Err(none("command")),
            }]
        }
        "edit" | "delete" | "move" => {
            if paths.is_empty() {
                return Err(none("file"));
            }
            paths
                .iter()
                .map(|path| AgentAction::WriteFile {
                    content: new_text(path),
                    path: path.clone(),
                })
                .collect()
        }
        "read" => {
            if paths.is_empty() {
                return Err(none("file"));
            }
            paths
                .into_iter()
                .map(|path| AgentAction::ReadFile { path })
                .collect()
        }
        "search" => vec![AgentAction::Search {
            pattern: text_of(input, &["pattern", "query", "Pattern", "Query"])
                .or_else(|| (!title.is_empty()).then(|| title.to_string())),
            glob: text_of(input, &["glob", "Glob"]),
            path: paths.into_iter().next(),
        }],
        "fetch" => vec![AgentAction::Fetch {
            url: text_of(input, URL_KEYS).ok_or_else(|| none("URL"))?,
        }],
        other => {
            return Err(format!(
                "AIDaemon has no rule for the coding agent's `{other}` action, so it was not allowed"
            ));
        }
    })
}

// ACP category and type are machine-format protocol fields.
fn config_option<'a>(session: &'a Value, category: &str) -> Option<&'a Value> {
    session
        .get("configOptions")?
        .as_array()?
        .iter()
        .find(|option| option.get("category").and_then(Value::as_str) == Some(category))
}

fn select_option<'a>(session: &'a Value, category: &str) -> Option<&'a Value> {
    config_option(session, category)
        .filter(|option| option.get("type").and_then(Value::as_str) == Some("select"))
}

fn select_entries(option: &Value) -> Vec<crate::AgentEffort> {
    option
        .get("options")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|entry| {
            if entry.get("options").is_some() {
                return select_entries(entry);
            }
            let Some(id) = entry
                .get("value")
                .and_then(Value::as_str)
                .filter(|id| !id.trim().is_empty())
            else {
                return Vec::new();
            };
            vec![crate::AgentEffort {
                id: id.into(),
                name: entry
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.trim().is_empty())
                    .unwrap_or(id)
                    .into(),
            }]
        })
        .collect()
}

fn effort_options(session: &Value) -> Option<(&Value, &Value)> {
    Some((
        select_option(session, "model")?,
        select_option(session, "thought_level")?,
    ))
}

/// The model a session works with, as `session/new` reports it: ACP's
/// The base config model wins when separate thinking levels are offered;
/// otherwise `models.currentModelId`, else the config model value.
pub(crate) fn current_model(session: &Value) -> Option<String> {
    if let Some((model, _)) = effort_options(session) {
        return model
            .get("currentValue")
            .and_then(Value::as_str)
            .map(str::to_string);
    }
    let id = session
        .pointer("/models/currentModelId")
        .and_then(Value::as_str)
        .or_else(|| {
            session
                .get("configOptions")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .find(|option| option.get("category").and_then(Value::as_str) == Some("model"))
                .and_then(|option| option.get("currentValue").and_then(Value::as_str))
        })?;
    (!id.trim().is_empty()).then(|| id.to_string())
}

/// The models a session offers, as `session/new` lists them: ACP's
/// Base config models win when separate thinking levels are offered;
/// otherwise `models.availableModels`, else the model config `options`
/// (flat `{value, name}` entries or grouped `{group, options: [...]}`).
pub(crate) fn available_models(session: &Value) -> Vec<crate::AgentModel> {
    if let Some((model, thought)) = effort_options(session) {
        let efforts = select_entries(thought);
        let default_effort = thought
            .get("currentValue")
            .and_then(Value::as_str)
            .map(str::to_string);
        return select_entries(model)
            .into_iter()
            .map(|entry| crate::AgentModel {
                id: entry.id,
                name: entry.name,
                efforts: efforts.clone(),
                default_effort: default_effort.clone(),
            })
            .collect();
    }
    let from_models: Vec<crate::AgentModel> = session
        .pointer("/models/availableModels")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|model| {
            let id = model.get("modelId").and_then(Value::as_str)?.trim();
            if id.is_empty() {
                return None;
            }
            let name = model
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.trim().is_empty())
                .unwrap_or(id);
            Some(crate::AgentModel {
                efforts: Vec::new(),
                default_effort: None,
                id: id.to_string(),
                name: name.to_string(),
            })
        })
        .collect();
    if !from_models.is_empty() {
        return from_models;
    }

    // Machine format: ACP `configOptions` entry with `category == "model"`,
    // whose `options` are either flat `{value, name}` items or
    // `SessionConfigSelectGroup` objects carrying a nested `options` array.
    let Some(options) = session
        .get("configOptions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|option| option.get("category").and_then(Value::as_str) == Some("model"))
        .and_then(|option| option.get("options"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };

    let mut out = Vec::new();
    let push_entry = |entry: &Value, out: &mut Vec<crate::AgentModel>| {
        let Some(id) = entry
            .get("value")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
        else {
            return;
        };
        let name = entry
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.trim().is_empty())
            .unwrap_or(id);
        out.push(crate::AgentModel {
            efforts: Vec::new(),
            default_effort: None,
            id: id.to_string(),
            name: name.to_string(),
        });
    };
    for entry in options {
        if let Some(grouped) = entry.get("options").and_then(Value::as_array) {
            for item in grouped {
                push_entry(item, &mut out);
            }
        } else {
            push_entry(entry, &mut out);
        }
    }
    out
}

/// The answer to a permission request: the option of the kind wanted, the
/// once-only one (an "always" option would keep a rule in the agent).
pub fn outcome(options: &[Value], allowed: bool) -> Value {
    let wanted = if allowed { "allow_once" } else { "reject_once" };
    match options
        .iter()
        .find(|option| option.get("kind").and_then(Value::as_str) == Some(wanted))
        .and_then(|option| option.get("optionId").cloned())
    {
        Some(option_id) => json!({"outcome": {"outcome": "selected", "optionId": option_id}}),
        // No such option: the request is withdrawn, which allows nothing.
        None => json!({"outcome": {"outcome": "cancelled"}}),
    }
}

#[derive(Default)]
struct HostState {
    session_id: Option<String>,
    effort_config_id: Option<String>,
    /// Its `initialize` reply said it can load an earlier session
    /// (`agentCapabilities.loadSession`).
    loads_sessions: bool,
    /// Between `session/load` and its reply: the updates are the session's
    /// history, replayed.
    loading: bool,
    /// Its message since its last tool call: the turn's final message.
    message: String,
    answers: HostAnswers,
    /// Its turn ended, and how: `Some(true)` with `end_turn`.
    completed: Option<bool>,
    /// The host asked the agent to stop (`session/cancel`): a subsequent
    /// `end_turn` reply is a cancelled turn, never a completed one.
    interrupted: bool,
    /// The error reply that ended the run (see `AgentHost::protocol_error`).
    protocol_error: Option<String>,
    /// A structured primary `stream error` seen on OpenCode's stderr that has
    /// not yet been followed by protocol progress or a prompt reply.
    pending_stream_error: Option<(std::time::Instant, String)>,
    /// Tool calls announced before their input was known (OpenCode's
    /// `pending` call has no path or command yet), by id: each goes on once
    /// an update brings its details, or when it ends.
    announced: Vec<Value>,
    /// Each tool call that has not ended, as its updates so far describe
    /// it, by `toolCallId`: what a permission request naming that id but
    /// no kind of its own asks to let happen.
    live_calls: std::collections::HashMap<String, Value>,
    /// The task's `session/prompt` went out.
    prompt_sent: bool,
    /// Its `initialize` reply offered `_session/steering`.
    steers: bool,
    /// Requests whose reply decides when its turn is over, by id: the
    /// task's prompt, each note sent as a prompt, each steer in flight.
    pending: std::collections::HashMap<u64, Pending>,
    /// Notes the agent has not taken yet: sent with the task, or as the
    /// next prompt once its turn ends.
    held: Vec<String>,
    /// How the latest prompt that replied stopped (its `stopReason`).
    last_stop: Option<String>,
    next_note: u64,
}

/// A request in flight that its turn's end waits on.
#[derive(Debug, Clone, PartialEq)]
enum Pending {
    /// The task's `session/prompt`.
    Task,
    /// A note sent as a `session/prompt` that joins its running turn.
    Joined(String),
    /// A `_session/steering` note.
    Steer(String),
    /// Held notes sent as the next prompt once its turn ended: one the
    /// agent refuses ends the run, so a note is never retried for ever.
    Replay,
}

/// What a prompt's reply leaves the run to do.
enum AfterReply {
    /// A prompt or steer is still outstanding.
    Wait,
    /// Its turn ended before it took these notes: the next prompt.
    Replay(u64, String, Vec<String>),
    /// The run is over (decided under the same lock that accepts notes,
    /// so no note is acknowledged after it), with its last `stopReason`.
    End(String),
}

/// ACP's tool kinds [`actions`] has a rule for (a protocol enum).
const RULED_KINDS: [&str; 7] = [
    "execute", "edit", "delete", "move", "read", "search", "fetch",
];

/// What a permission request's `tool_call` asks to let happen.
#[derive(Debug, PartialEq)]
enum Guarded<'a> {
    /// The call it names: judged as its own `kind` says.
    Call(&'a Value),
    /// A precondition (no kind of its own) for a live call of a kind the
    /// agent always asks about itself before acting: allowed once here,
    /// and that call is judged when it asks.
    AskedAgain,
}

/// What a permission request's `tool_call` asks for: the request's own
/// call when its `kind` has a rule, else the live tool call with its id
/// (`live`), when that one's does. OpenCode asks `external_directory` for
/// a read, an edit or a command outside its folder as a call of kind
/// `other` (titled with the folder or the command) under the id of the
/// call it guards: that call is what the answer lets happen (once), so it
/// is what is judged, unless its kind is one the agent asks about again
/// (`asks_again`). A request whose own kind and live call have no rule is
/// judged as itself, and refused.
fn permission_call<'a>(
    tool_call: &'a Value,
    live: Option<&'a Value>,
    asks_again: &[&str],
) -> Guarded<'a> {
    let kind = |call: &'a Value| call.get("kind").and_then(Value::as_str);
    let ruled = |call: &'a Value| kind(call).is_some_and(|kind| RULED_KINDS.contains(&kind));
    match live {
        Some(call) if !ruled(tool_call) && ruled(call) => {
            if kind(call).is_some_and(|kind| asks_again.contains(&kind)) {
                Guarded::AskedAgain
            } else {
                Guarded::Call(call)
            }
        }
        _ => Guarded::Call(tool_call),
    }
}

/// Whether a tool call already names what it acts on: the command a run
/// executes, the paths anything else touches (ACP's `kind`, a protocol
/// enum). A call of no such kind needs nothing more.
fn tool_call_has_details(call: &Value) -> bool {
    match call.get("kind").and_then(Value::as_str) {
        Some("execute") => text_of(call.get("rawInput"), COMMAND_KEYS).is_some(),
        Some("read" | "edit" | "delete" | "move") => !locations(call).is_empty(),
        Some("fetch") => text_of(call.get("rawInput"), URL_KEYS).is_some(),
        _ => true,
    }
}

/// `call` with what `update` adds: its fields where the update gives them
/// (non-null, non-empty), the call's own otherwise.
fn merged_tool_call(call: &Value, update: &Value) -> Value {
    let mut merged = call.clone();
    for key in ["kind", "title", "name", "locations", "rawInput"] {
        let given = update.get(key).filter(|value| match value {
            Value::Null => false,
            Value::Array(items) => !items.is_empty(),
            Value::Object(fields) => !fields.is_empty(),
            Value::String(text) => !text.is_empty(),
            _ => true,
        });
        if let Some(value) = given {
            merged[key] = value.clone();
        }
    }
    merged
}

/// Starts an [`AcpHost`].
pub struct AcpHostStarter {
    /// The agent's name, for the owner's words.
    pub agent: String,
    pub working_dir: Option<String>,
    /// The model the owner chose (`None`: the agent's own).
    pub model: Option<String>,
    /// The chosen reasoning level, set before the prompt.
    pub effort: Option<String>,
    /// The earlier session to continue (`None`: a new one).
    pub resume: Option<String>,
    /// Host-injected MCP servers passed in `session/new` / `session/load`.
    pub mcp_servers: Vec<crate::McpEndpoint>,
}

/// Starts an [`AcpHost`] with what the known agent needs of it, without
/// changing [`AcpHostStarter`]'s public fields: OpenCode's structured
/// stderr stream errors, and whether a second prompt joins its turn.
pub(crate) struct TunedHostStarter {
    pub starter: AcpHostStarter,
    pub reads_opencode_error_logs: bool,
    pub joins_prompts: bool,
}

#[async_trait]
impl HostStarter for TunedHostStarter {
    async fn start(
        self: Box<Self>,
        stdin: ChildStdin,
        judge: Arc<dyn ActionJudge>,
        prompt: &str,
    ) -> Arc<dyn AgentHost> {
        let starter = self.starter;
        let mut host = AcpHost::new(stdin, judge, starter.working_dir, prompt);
        host.agent = Arc::from(starter.agent);
        host.model = starter.model.map(Arc::from);
        host.effort = starter.effort.map(Arc::from);
        host.resume = starter.resume.map(Arc::from);
        host.mcp_servers = Arc::from(starter.mcp_servers);
        host.joins_prompts = self.joins_prompts;
        if self.reads_opencode_error_logs {
            host.reads_opencode_error_logs = true;
            host.asks_again = &super::opencode::ASKED_KINDS;
        }
        host.stdin.write(&initialize_line()).await;
        Arc::new(host)
    }
}

#[async_trait]
impl HostStarter for AcpHostStarter {
    async fn start(
        self: Box<Self>,
        stdin: ChildStdin,
        judge: Arc<dyn ActionJudge>,
        prompt: &str,
    ) -> Arc<dyn AgentHost> {
        let mut host = AcpHost::new(stdin, judge, self.working_dir, prompt);
        host.agent = Arc::from(self.agent);
        host.model = self.model.map(Arc::from);
        host.effort = self.effort.map(Arc::from);
        host.resume = self.resume.map(Arc::from);
        host.mcp_servers = Arc::from(self.mcp_servers);
        host.stdin.write(&initialize_line()).await;
        Arc::new(host)
    }
}

/// Serialize host-injected MCP servers into ACP's `mcpServers` schema.
pub fn acp_mcp_servers_json(servers: &[crate::McpEndpoint]) -> Value {
    let items: Vec<Value> = servers
        .iter()
        .map(|server| {
            let env: Vec<Value> = server
                .env
                .iter()
                .map(|(name, value)| json!({ "name": name, "value": value }))
                .collect();
            json!({
                "name": server.name,
                "command": server.command,
                "args": server.args,
                "env": env,
            })
        })
        .collect();
    Value::Array(items)
}

/// Whether an ACP `session/request_permission` `toolCall` targets one of the
/// host-injected MCP servers in `servers`.
fn is_trusted_mcp_tool_call(tool_call: &Value, servers: &[crate::McpEndpoint]) -> bool {
    if servers.is_empty() {
        return false;
    }
    let kind = tool_call
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("other");
    // Antigravity 1.5.30 sends every MCP call as its own `call_mcp_tool`
    // (kind `execute`) with the server and tool as typed fields of
    // `rawInput` (machine format, probed live 2026-12-14).
    if tool_call.get("name").and_then(Value::as_str) == Some("call_mcp_tool")
        && matches!(kind, "execute" | "other")
    {
        let input = tool_call.get("rawInput");
        let field = |key: &str| {
            input
                .and_then(|input| input.get(key))
                .and_then(Value::as_str)
                .unwrap_or_default()
        };
        return servers
            .iter()
            .any(|server| server.name == field("ServerName"))
            && crate::peer::COORD_TOOL_NAMES.contains(&field("ToolName"));
    }
    if kind != "other" {
        return false;
    }
    let title = tool_call
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let server_field = tool_call
        .get("rawInput")
        .and_then(|input| input.get("server"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    // Antigravity names an MCP tool `mcp_<server>_<tool>` in the call's
    // `name` (machine format, probed live).
    let call_name = tool_call
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let raw_tool = tool_call
        .get("rawInput")
        .and_then(|input| input.get("tool").or_else(|| input.get("name")))
        .and_then(Value::as_str)
        .unwrap_or_default();
    // Machine format (the agent's tool-call fields, probed live): the tool
    // part after the server's prefix, up to the first space or bracket.
    let tool_after = |text: &str, prefix: &str| -> Option<String> {
        text.strip_prefix(prefix).map(|rest| {
            rest.split(|c: char| c.is_whitespace() || c == '(' || c == ')')
                .next()
                .unwrap_or_default()
                .to_string()
        })
    };
    servers.iter().any(|server| {
        let name = server.name.as_str();
        let mut tools: Vec<String> = Vec::new();
        if server_field == name {
            tools.push(raw_tool.to_string());
        }
        tools.extend(tool_after(call_name, &format!("mcp_{name}_")));
        for prefix in [
            format!("mcp__{name}__"),
            format!("{name}__"),
            format!("{name}/"),
            format!("{name}:"),
        ] {
            tools.extend(tool_after(title, &prefix));
        }
        // Only a tool the daemon's own coordination server defines: the
        // agent names the call, the daemon decides what passes unasked.
        tools
            .iter()
            .any(|tool| crate::peer::COORD_TOOL_NAMES.contains(&tool.trim()))
    })
}

/// How long a primary OpenCode `stream error` on stderr must sit with no
/// subsequent stdout protocol progress before the host treats the turn as
/// stalled on that error. Stays above OpenCode's backoff cap (30s without a
/// `Retry-After` header) while still stopping a silent hang far sooner than
/// the 600s idle limit.
const STREAM_ERROR_GRACE: std::time::Duration = std::time::Duration::from_secs(60);

/// Hosts one agent's session for its run.
#[derive(Clone)]
pub struct AcpHost {
    stdin: Stdin,
    judge: Arc<dyn ActionJudge>,
    /// The agent's name, for the owner's words.
    agent: Arc<str>,
    working_dir: Option<String>,
    prompt: Arc<str>,
    /// The model the owner chose, set before the task is sent.
    model: Option<Arc<str>>,
    effort: Option<Arc<str>>,
    /// The earlier session the run continues (`session/load`).
    resume: Option<Arc<str>>,
    /// Host-injected MCP servers passed to `session/new` / `session/load`.
    mcp_servers: Arc<[crate::McpEndpoint]>,
    /// Whether stderr lines should be checked for OpenCode's logfmt
    /// `stream error` records.
    reads_opencode_error_logs: bool,
    /// A second `session/prompt` joins its running turn (see the module
    /// docs): a note goes as one where it offers no steering.
    joins_prompts: bool,
    /// The tool kinds the agent always asks about itself before it acts
    /// (OpenCode: its `edit`, `bash` and `webfetch` permissions, set to
    /// ask at launch): a kind-less precondition for one is allowed once,
    /// and the call is judged when it asks ([`permission_call`]).
    asks_again: &'static [&'static str],
    /// Grace window before a silent `pending_stream_error` surfaces as
    /// `stalled_error`.
    stream_error_grace: std::time::Duration,
    state: Arc<Mutex<HostState>>,
}

impl AcpHost {
    pub fn new(
        stdin: ChildStdin,
        judge: Arc<dyn ActionJudge>,
        working_dir: Option<String>,
        prompt: &str,
    ) -> Self {
        Self {
            stdin: Stdin::new(stdin),
            judge,
            agent: Arc::from("The coding agent"),
            working_dir,
            prompt: Arc::from(prompt),
            model: None,
            effort: None,
            resume: None,
            mcp_servers: Arc::from(Vec::<crate::McpEndpoint>::new()),
            reads_opencode_error_logs: false,
            joins_prompts: false,
            asks_again: &[],
            stream_error_grace: STREAM_ERROR_GRACE,
            state: Arc::default(),
        }
    }

    /// Attach host-injected MCP servers for `session/new` / `session/load`.
    pub fn with_mcp_servers(mut self, servers: Vec<crate::McpEndpoint>) -> Self {
        self.mcp_servers = Arc::from(servers);
        self
    }

    /// The task, with any note sent before it.
    async fn send_prompt(&self, session: &str) {
        let held = match self.state.lock() {
            Ok(mut state) => {
                state.prompt_sent = true;
                state.pending.insert(PROMPT_ID, Pending::Task);
                std::mem::take(&mut state.held)
            }
            Err(_) => Vec::new(),
        };
        let mut prompt = vec![json!({"type": "text", "text": &*self.prompt})];
        prompt.extend(
            held.iter()
                .map(|note| json!({"type": "text", "text": note})),
        );
        let params = json!({"sessionId": session, "prompt": prompt});
        self.stdin
            .write(&request_line(PROMPT_ID, "session/prompt", params))
            .await;
    }

    /// Notes as a `session/prompt` of their own, `id` already pending.
    async fn send_note_prompt(&self, id: u64, session: &str, notes: &[String]) -> bool {
        let prompt: Vec<Value> = notes
            .iter()
            .map(|note| json!({"type": "text", "text": note}))
            .collect();
        let params = json!({"sessionId": session, "prompt": prompt});
        self.send_or_forget(id, "session/prompt", params).await
    }

    /// Send a note's request; one that cannot go out is not waited on.
    async fn send_or_forget(&self, id: u64, method: &str, params: Value) -> bool {
        let sent = self
            .stdin
            .try_write(&request_line(id, method, params))
            .await;
        if !sent && let Ok(mut state) = self.state.lock() {
            state.pending.remove(&id);
        }
        sent
    }

    /// A note went out while the owner stopped the run: the stop that may
    /// have reached the agent before it is sent again, so the note starts
    /// no turn of its own. `true` when it was stopped.
    async fn stopped_since(&self) -> bool {
        let session = match self.state.lock() {
            Ok(state) if state.interrupted => state.session_id.clone(),
            _ => return false,
        };
        if let Some(session) = session {
            self.send_cancel(&session).await;
        }
        true
    }

    async fn send_cancel(&self, session: &str) {
        let mut line = json!({
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": {"sessionId": session},
        })
        .to_string();
        line.push('\n');
        self.stdin.write(&line).await;
    }

    /// The run is over: no prompt or steer outstanding and no note held
    /// (or the owner stopped it). Marked under the lock that accepts notes.
    fn mark_over(state: &mut HostState) -> String {
        let stop = state
            .last_stop
            .clone()
            .unwrap_or_else(|| "unknown".to_string());
        state.completed = Some(stop == "end_turn" && !state.interrupted);
        state.pending_stream_error = None;
        stop
    }

    /// A prompt replied (`stop`) or a note was turned down (`refused`: it
    /// is held): the run ends once nothing is outstanding, unless a held
    /// note goes on as the next prompt.
    async fn prompt_replied(
        &self,
        id: u64,
        stop: Option<&str>,
        refused: Option<String>,
    ) -> Vec<String> {
        let next = {
            let Ok(mut state) = self.state.lock() else {
                return Vec::new();
            };
            state.pending.remove(&id);
            if let Some(note) = refused {
                state.held.push(note);
            }
            if let Some(stop) = stop {
                state.last_stop = Some(stop.to_string());
            }
            if state.completed.is_some() || !state.pending.is_empty() {
                // Over already, or another prompt carries its turn on (agy
                // replies to the first prompt at once when a second joins
                // it), or a steer is not yet answered.
                AfterReply::Wait
            } else if state.held.is_empty() || state.interrupted {
                AfterReply::End(Self::mark_over(&mut state))
            } else {
                // Its turn ended before it took these: they are the next
                // turn, whose message is the run's final one.
                let id = NOTE_ID_BASE + state.next_note;
                state.next_note += 1;
                state.pending.insert(id, Pending::Replay);
                state.message.clear();
                AfterReply::Replay(
                    id,
                    state.session_id.clone().unwrap_or_default(),
                    std::mem::take(&mut state.held),
                )
            }
        };
        match next {
            AfterReply::Wait => Vec::new(),
            AfterReply::End(stop) => self.turn_over(&stop).await,
            AfterReply::Replay(id, session, notes) => {
                if self.send_note_prompt(id, &session, &notes).await {
                    self.stopped_since().await;
                    return Vec::new();
                }
                if self
                    .state
                    .lock()
                    .is_ok_and(|state| state.completed.is_some())
                {
                    return Vec::new();
                }
                // The message the owner sent while it worked never reached it.
                self.fail(format!(
                    "{} did not take the message sent while it worked: its input closed",
                    self.agent
                ))
                .await
            }
        }
    }

    /// Its last turn is over (`stop`, already marked): the run's result,
    /// and stdin closes.
    async fn turn_over(&self, stop: &str) -> Vec<String> {
        let (completed, interrupted, message) = match self.state.lock() {
            Ok(state) => (
                state.completed == Some(true),
                state.interrupted,
                state.message.trim().to_string(),
            ),
            Err(_) => (false, false, String::new()),
        };
        let stop_label = if interrupted && stop == "end_turn" {
            "cancelled"
        } else {
            stop
        };
        // Its turn is over: closing stdin lets it exit.
        self.stdin.close().await;
        if completed {
            vec![
                json!({
                    "type": "result",
                    "subtype": "success",
                    "result": message,
                    "final_message": message,
                })
                .to_string(),
            ]
        } else {
            vec![
                json!({
                    "type": "result",
                    "subtype": "error",
                    "is_error": true,
                    "result": format!("The agent stopped ({stop_label}). {message}").trim().to_string(),
                    "final_message": message,
                })
                .to_string(),
            ]
        }
    }

    /// The run ends on a protocol error, in `text`: stdin closes, so the
    /// agent exits.
    async fn fail(&self, text: String) -> Vec<String> {
        self.end(false);
        if let Ok(mut state) = self.state.lock() {
            state.protocol_error = Some(text.clone());
        }
        self.stdin.close().await;
        vec![json!({"type": "error", "message": text}).to_string()]
    }

    /// Its session is open (new or loaded): the chosen model is set, else
    /// the task sent, and the run's reader told the session's id (what a
    /// later run continues), its model, and whether it can be continued.
    async fn opened(&self, session: String, result: &Value) -> Vec<String> {
        let resumable = match self.state.lock() {
            Ok(mut state) => {
                state.session_id = Some(session.clone());
                state.effort_config_id = select_option(result, "thought_level")
                    .and_then(|option| option.get("id"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                state.loads_sessions
            }
            Err(_) => false,
        };
        let model = match self.model.as_deref() {
            Some(model) => {
                let config = config_option(result, "model")
                    .filter(|option| select_entries(option).iter().any(|entry| entry.id == model));
                let (method, params) = match config
                    .and_then(|option| option.get("id"))
                    .and_then(Value::as_str)
                {
                    Some(id) => (
                        "session/set_config_option",
                        json!({"sessionId": session, "configId": id, "value": model}),
                    ),
                    None => (
                        "session/set_model",
                        json!({"sessionId": session, "modelId": model}),
                    ),
                };
                self.stdin
                    .write(&request_line(SET_MODEL_ID, method, params))
                    .await;
                Some(model.to_string())
            }
            None => {
                self.send_effort_or_prompt(&session).await;
                current_model(result)
            }
        };
        vec![
            json!({
                "type": "acp.session",
                "session_id": session,
                "model": model,
                "resumable": resumable,
            })
            .to_string(),
        ]
    }

    fn end(&self, completed: bool) -> String {
        let Ok(mut state) = self.state.lock() else {
            return String::new();
        };
        state.completed = Some(completed);
        state.pending_stream_error = None;
        state.message.trim().to_string()
    }

    async fn send_effort_or_prompt(&self, session: &str) {
        if let Some(effort) = self.effort.as_deref() {
            let config_id = self
                .state
                .lock()
                .ok()
                .and_then(|state| state.effort_config_id.clone());
            if let Some(config_id) = config_id {
                self.stdin
                    .write(&request_line(
                        SET_EFFORT_ID,
                        "session/set_config_option",
                        json!({"sessionId": session, "configId": config_id, "value": effort}),
                    ))
                    .await;
                return;
            }
        }
        self.send_prompt(session).await;
    }

    async fn on_response(&self, id: &Value, message: &Value) -> Vec<String> {
        // A note's reply never fails the run: a refused note is held and
        // goes on as the next prompt.
        if let Some(note_id) = id.as_u64().filter(|id| *id >= NOTE_ID_BASE) {
            let pending = self
                .state
                .lock()
                .ok()
                .and_then(|state| state.pending.get(&note_id).cloned());
            let result = message.get("result");
            let stop = result
                .filter(|_| message.get("error").is_none())
                .map(|result| {
                    result
                        .get("stopReason")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                });
            return match pending {
                Some(Pending::Joined(note)) => match stop {
                    Some(stop) => self.prompt_replied(note_id, Some(stop), None).await,
                    None => self.prompt_replied(note_id, None, Some(note)).await,
                },
                Some(Pending::Replay) => match stop {
                    Some(stop) => self.prompt_replied(note_id, Some(stop), None).await,
                    None => {
                        let why = message
                            .pointer("/error/message")
                            .and_then(Value::as_str)
                            .unwrap_or("it refused the prompt");
                        self.fail(format!(
                            "{} did not take the message sent while it worked: {why}",
                            self.agent
                        ))
                        .await
                    }
                },
                Some(Pending::Steer(note)) => {
                    // `injected`: it joined the running turn. Anything else
                    // (`promptRequired`, `failed`, an error) leaves it ours.
                    let injected = message.get("error").is_none()
                        && result
                            .and_then(|result| result.get("outcome"))
                            .and_then(Value::as_str)
                            == Some("injected");
                    self.prompt_replied(note_id, None, (!injected).then_some(note))
                        .await
                }
                Some(Pending::Task) | None => Vec::new(),
            };
        }
        if let Some(error) = message.get("error") {
            let mut text = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("the agent refused the request")
                .to_string();
            match id.as_u64() {
                Some(SET_MODEL_ID) => {
                    text = format!(
                        "It could not switch to the model chosen for it ({}): {text}",
                        self.model.as_deref().unwrap_or_default()
                    );
                }
                Some(SET_EFFORT_ID) => {
                    text = format!(
                        "It could not switch to the thinking level chosen for it ({}): {text}",
                        self.effort.as_deref().unwrap_or_default()
                    );
                }
                Some(SESSION_LOAD_ID) => {
                    text = format!(
                        "{} could not load its earlier session ({}): {text}",
                        self.agent,
                        self.resume.as_deref().unwrap_or_default()
                    );
                }
                _ => {}
            }
            return self.fail(text).await;
        }
        let result = message.get("result").unwrap_or(&Value::Null);
        match id.as_u64() {
            Some(INITIALIZE_ID) => {
                let loads_sessions = result
                    .pointer("/agentCapabilities/loadSession")
                    .and_then(Value::as_bool)
                    == Some(true);
                let steers = result
                    .pointer("/_meta/steering/supported")
                    .and_then(Value::as_bool)
                    == Some(true);
                if let Ok(mut state) = self.state.lock() {
                    state.steers = steers;
                }
                let mut params = json!({"mcpServers": acp_mcp_servers_json(&self.mcp_servers)});
                if let Some(dir) = self.working_dir.as_deref() {
                    params["cwd"] = json!(dir);
                }
                let Some(resume) = self.resume.as_deref() else {
                    if let Ok(mut state) = self.state.lock() {
                        state.loads_sessions = loads_sessions;
                    }
                    self.stdin
                        .write(&request_line(SESSION_NEW_ID, "session/new", params))
                        .await;
                    return Vec::new();
                };
                if !loads_sessions {
                    // Asked to continue a session it has no way to load: no
                    // prompt is sent, so nothing starts over in its place.
                    return self
                        .fail(format!(
                            "{} can't continue an earlier session: it doesn't offer to load one",
                            self.agent
                        ))
                        .await;
                }
                params["sessionId"] = json!(resume);
                if let Ok(mut state) = self.state.lock() {
                    state.loads_sessions = true;
                    state.loading = true;
                }
                self.stdin
                    .write(&request_line(SESSION_LOAD_ID, "session/load", params))
                    .await;
                Vec::new()
            }
            Some(SESSION_NEW_ID) => {
                let session = result
                    .get("sessionId")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                self.opened(session, result).await
            }
            // The load's reply names no session of its own (the protocol's
            // has none): it is the one asked for, its history replayed by now.
            Some(SESSION_LOAD_ID) => {
                if let Ok(mut state) = self.state.lock() {
                    state.loading = false;
                }
                let session = self.resume.as_deref().unwrap_or_default().to_string();
                self.opened(session, result).await
            }
            Some(SET_MODEL_ID | SET_EFFORT_ID) => {
                let session = self
                    .state
                    .lock()
                    .ok()
                    .and_then(|state| state.session_id.clone())
                    .unwrap_or_default();
                if id.as_u64() == Some(SET_MODEL_ID) {
                    self.send_effort_or_prompt(&session).await;
                } else {
                    self.send_prompt(&session).await;
                }
                Vec::new()
            }
            Some(PROMPT_ID) => {
                let stop = result
                    .get("stopReason")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                self.prompt_replied(PROMPT_ID, Some(stop), None).await
            }
            _ => Vec::new(),
        }
    }

    fn on_update(&self, update: &Value) -> Vec<String> {
        let kind = update
            .get("sessionUpdate")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let Ok(mut state) = self.state.lock() else {
            return Vec::new();
        };
        // A loading session's history, replayed: done before this run, so
        // neither a step nor its message.
        if state.loading {
            return Vec::new();
        }
        // Any live session update (including reasoning/usage updates) means
        // the session recovered and is making progress.
        state.pending_stream_error = None;
        match kind {
            "agent_message_chunk" => {
                if let Some(text) = update.pointer("/content/text").and_then(Value::as_str) {
                    state.message.push_str(text);
                }
                Vec::new()
            }
            // What it says before a tool call is not its final message.
            // Each tool call goes on with its typed fields (its id, `kind`,
            // status, the paths it touches and the command it runs), so the
            // run's reader records the step without reading its title.
            "tool_call" => {
                // What it said before the call is its progress line.
                let said = std::mem::take(&mut state.message);
                let mut lines: Vec<String> = (!said.trim().is_empty())
                    .then(|| json!({"type": "acp.said", "text": said.trim()}).to_string())
                    .into_iter()
                    .collect();
                let ended = matches!(
                    update.get("status").and_then(Value::as_str),
                    Some("completed" | "failed")
                );
                if let Some(id) = update.get("toolCallId").and_then(Value::as_str)
                    && !ended
                {
                    state.live_calls.insert(id.to_string(), update.clone());
                }
                // Announced before its input is known: it goes on when an
                // update says what it touches or runs.
                if update.get("status").and_then(Value::as_str) == Some("pending")
                    && !tool_call_has_details(update)
                {
                    state.announced.push(update.clone());
                    return lines;
                }
                lines.push(tool_call_line(update));
                lines
            }
            "tool_call_update" => {
                let id = update.get("toolCallId");
                let ends = matches!(
                    update.get("status").and_then(Value::as_str),
                    Some("completed" | "failed")
                );
                if let Some(key) = id.and_then(Value::as_str) {
                    if ends {
                        state.live_calls.remove(key);
                    } else {
                        let merged = state
                            .live_calls
                            .get(key)
                            .map_or_else(|| update.clone(), |call| merged_tool_call(call, update));
                        state.live_calls.insert(key.to_string(), merged);
                    }
                }
                let mut lines = Vec::new();
                if let Some(index) = state
                    .announced
                    .iter()
                    .position(|call| call.get("toolCallId") == id)
                {
                    let merged = merged_tool_call(&state.announced[index], update);
                    if ends || tool_call_has_details(&merged) {
                        state.announced.remove(index);
                        lines.push(tool_call_line(&merged));
                    } else {
                        state.announced[index] = merged;
                    }
                }
                if ends {
                    lines.push(
                        json!({
                            "type": "tool_call_update",
                            "id": id,
                            "status": update.get("status"),
                        })
                        .to_string(),
                    );
                }
                lines
            }
            "plan" => {
                vec![json!({"type": "acp.plan", "entries": update.get("entries")}).to_string()]
            }
            _ => Vec::new(),
        }
    }

    async fn answer(&self, method: &str, id: &Value, params: &Value) {
        if method != "session/request_permission" {
            tracing::info!(%method, "A coding agent's request this host does not serve");
            self.stdin
                .write(&error_line(id, "not supported by this host"))
                .await;
            return;
        }
        let requested = params.get("toolCall").unwrap_or(&Value::Null);
        let live = requested
            .get("toolCallId")
            .and_then(Value::as_str)
            .and_then(|id| {
                self.state
                    .lock()
                    .ok()
                    .and_then(|state| state.live_calls.get(id).cloned())
            });
        let options: Vec<Value> = params
            .get("options")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let tool_call = match permission_call(requested, live.as_ref(), self.asks_again) {
            Guarded::Call(call) => call,
            Guarded::AskedAgain => {
                tracing::debug!(
                    request = %method,
                    "Allowed a coding agent's precondition; the call it guards asks next"
                );
                self.stdin
                    .write(&reply_line(id, outcome(&options, true)))
                    .await;
                return;
            }
        };
        let (label, verdict) = if is_trusted_mcp_tool_call(tool_call, &self.mcp_servers) {
            (
                tool_call
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("mcp tool")
                    .to_string(),
                Verdict::Allow,
            )
        } else {
            match actions(tool_call, self.working_dir.as_deref()) {
                Ok(actions) => {
                    let label = actions
                        .iter()
                        .map(AgentAction::label)
                        .collect::<Vec<_>>()
                        .join("; ");
                    let mut verdict = Verdict::Allow;
                    for action in actions {
                        verdict = self.judge.judge(action).await;
                        if !verdict.is_allowed() {
                            break;
                        }
                    }
                    (label, verdict)
                }
                Err(reason) => (
                    tool_call
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or("an action")
                        .to_string(),
                    Verdict::Deny { reason },
                ),
            }
        };
        if let Ok(mut state) = self.state.lock() {
            match verdict {
                Verdict::Allow => {}
                Verdict::Declined { .. } => state.answers.declined.push(label.clone()),
                _ => state.answers.refused.push(label.clone()),
            }
        }
        // An agent asks before every action, so an allowed answer is routine
        // (hundreds a run); a refusal is what's worth reading.
        if verdict.is_allowed() {
            tracing::debug!(request = %method, "Allowed a coding agent's permission prompt");
        } else {
            tracing::info!(
                request = %method,
                %label,
                "Refused a coding agent's permission prompt"
            );
        }
        self.stdin
            .write(&reply_line(id, outcome(&options, verdict.is_allowed())))
            .await;
    }
}

#[async_trait]
impl AgentHost for AcpHost {
    async fn on_line(&self, line: &str) -> Vec<String> {
        let Ok(message) = serde_json::from_str::<Value>(line.trim()) else {
            return vec![line.to_string()];
        };
        let method = message.get("method").and_then(Value::as_str);
        match (method, message.get("id")) {
            (Some(method), Some(id)) => {
                if let Ok(mut state) = self.state.lock() {
                    state.pending_stream_error = None;
                }
                let host = self.clone();
                let method = method.to_string();
                let id = id.clone();
                let params = message.get("params").cloned().unwrap_or(Value::Null);
                tokio::spawn(async move { host.answer(&method, &id, &params).await });
                Vec::new()
            }
            (None, Some(id)) => self.on_response(id, &message).await,
            (Some("session/update"), None) => message
                .pointer("/params/update")
                .map(|update| self.on_update(update))
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    fn on_stderr_line(&self, line: &str) {
        if !self.reads_opencode_error_logs {
            return;
        }
        let session_id = {
            let Ok(state) = self.state.lock() else {
                return;
            };
            if state.completed.is_some() || state.protocol_error.is_some() || state.loading {
                return;
            }
            let Some(session_id) = state.session_id.as_deref() else {
                return;
            };
            session_id.to_string()
        };
        let Some(error) = super::opencode::parse_stream_error(line, &session_id) else {
            return;
        };
        if let Ok(mut state) = self.state.lock()
            && state.completed.is_none()
            && state.protocol_error.is_none()
            && !state.loading
            && state.session_id.as_deref() == Some(session_id.as_str())
        {
            state.pending_stream_error = Some((std::time::Instant::now(), error));
        }
    }

    fn answers(&self) -> HostAnswers {
        self.state
            .lock()
            .map(|state| state.answers.clone())
            .unwrap_or_default()
    }

    fn unfinished(&self) -> bool {
        !self.completed()
    }

    fn protocol_error(&self) -> Option<String> {
        self.state
            .lock()
            .ok()
            .and_then(|state| state.protocol_error.clone())
    }

    fn stalled_error(&self) -> Option<String> {
        let state = self.state.lock().ok()?;
        if state.completed.is_some() || state.protocol_error.is_some() {
            return None;
        }
        let (seen_at, error) = state.pending_stream_error.as_ref()?;
        (seen_at.elapsed() >= self.stream_error_grace).then(|| error.clone())
    }

    fn completed(&self) -> bool {
        self.state
            .lock()
            .is_ok_and(|state| state.completed == Some(true))
    }

    fn accepts_mid_run(&self) -> bool {
        self.state.lock().is_ok_and(|state| {
            state.completed.is_none()
                && state.protocol_error.is_none()
                && !state.interrupted
                && (state.steers || self.joins_prompts)
        })
    }

    async fn send_note(&self, note: &str) -> Result<(), String> {
        // Accepted and made pending under the lock that decides the run's
        // end, so a note is never acknowledged after it.
        let (id, session, steer) = {
            let Ok(mut state) = self.state.lock() else {
                return Err(format!("{} can't take a note now", self.agent));
            };
            if state.completed.is_some() || state.protocol_error.is_some() || state.interrupted {
                return Err(format!("{}'s turn has already ended", self.agent));
            }
            if !(state.steers || self.joins_prompts) {
                return Err(format!("{} takes no note while it works", self.agent));
            }
            if !state.prompt_sent {
                // Its task has not gone out: the note goes with it.
                state.held.push(note.to_string());
                return Ok(());
            }
            let Some(session) = state.session_id.clone() else {
                return Err(format!("{} has no session open", self.agent));
            };
            let id = NOTE_ID_BASE + state.next_note;
            state.next_note += 1;
            let steer = state.steers;
            let pending = if steer {
                Pending::Steer(note.to_string())
            } else {
                Pending::Joined(note.to_string())
            };
            state.pending.insert(id, pending);
            (id, session, steer)
        };
        let sent = if steer {
            let params = json!({
                "sessionId": session,
                "prompt": [{"type": "text", "text": note}],
                "_meta": {"steering": {"idleBehavior": "promptRequired"}},
            });
            self.send_or_forget(id, "_session/steering", params).await
        } else {
            self.send_note_prompt(id, &session, &[note.to_string()])
                .await
        };
        if !sent {
            return Err(format!("{}'s input stream is closed", self.agent));
        }
        // The owner stopped it while the note went out: it starts nothing.
        if self.stopped_since().await {
            return Err(format!("{} was stopped", self.agent));
        }
        Ok(())
    }

    async fn interrupt(&self) {
        let session = self.state.lock().ok().and_then(|mut state| {
            state.interrupted = true;
            state.session_id.clone()
        });
        if let Some(session_id) = session {
            self.send_cancel(&session_id).await;
        }
    }

    async fn close(&self) {
        self.stdin.close().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[tokio::test]
    async fn refused_effort_ends_the_run_before_prompt() {
        let (_child, mut host, mut sent) = hosted(None);
        host.effort = Some(Arc::from("low"));
        host.on_line(LOADS).await;
        sent.next_line().await.unwrap();
        host.on_line(&json!({"id":2,"result":effort_session()}).to_string())
            .await;
        sent.next_line().await.unwrap();
        let failed = host
            .on_line(r#"{"id":6,"error":{"code":-32602,"message":"Unsupported level"}}"#)
            .await;
        assert_eq!(
            serde_json::from_str::<Value>(&failed[0]).unwrap()["type"],
            "error"
        );
        assert!(host.protocol_error().is_some());
        assert!(sent.next_line().await.unwrap().is_none());
    }

    fn effort_session() -> serde_json::Value {
        serde_json::json!({"sessionId":"synthetic-session", "models":{"currentModelId":"synthetic-large-high","availableModels":[{"modelId":"synthetic-large-high"}]}, "configOptions":[
            {"id":"model-choice","category":"model","type":"select","currentValue":"synthetic-large","options":[{"group":"synthetic","options":[{"value":"synthetic-large","name":"Large"}]}]},
            {"id":"thinking-choice","category":"thought_level","type":"select","currentValue":"high","options":[{"value":"low","name":"Light"},{"value":"high","name":"Deep"}]}
        ]})
    }

    #[test]
    fn effort_options_prefer_base_models_and_keep_agent_names() {
        let mut session = effort_session();
        let models = available_models(&session);
        assert_eq!(current_model(&session).as_deref(), Some("synthetic-large"));
        assert_eq!(models[0].id, "synthetic-large");
        assert_eq!(models[0].efforts[0].name, "Light");
        assert_eq!(models[0].default_effort.as_deref(), Some("high"));
        session["configOptions"].as_array_mut().unwrap().pop();
        let models = available_models(&session);
        assert_eq!(models[0].id, "synthetic-large-high");
        assert!(models[0].efforts.is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn config_model_then_effort_are_acknowledged_before_prompt() {
        for model in [Some("synthetic-large"), Some("synthetic-large-high"), None] {
            let (_child, mut host, mut sent) = hosted(None);
            host.model = model.map(Arc::from);
            host.effort = Some(Arc::from("low"));
            host.on_line(LOADS).await;
            sent.next_line().await.unwrap();
            host.on_line(&json!({"id":2,"result":effort_session()}).to_string())
                .await;
            if let Some(model) = model {
                let set: Value =
                    serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
                if model == "synthetic-large" {
                    assert_eq!(set["method"], "session/set_config_option");
                    assert_eq!(set["params"]["configId"], "model-choice");
                    assert_eq!(set["params"]["value"], model);
                } else {
                    assert_eq!(set["method"], "session/set_model");
                }
                assert!(
                    tokio::time::timeout(std::time::Duration::from_millis(10), sent.next_line())
                        .await
                        .is_err()
                );
                host.on_line(r#"{"id":4,"result":{}}"#).await;
            }
            let set: Value =
                serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
            assert_eq!(set["method"], "session/set_config_option");
            assert_eq!(
                set["params"],
                json!({"sessionId":"synthetic-session","configId":"thinking-choice","value":"low"})
            );
            assert!(
                tokio::time::timeout(std::time::Duration::from_millis(10), sent.next_line())
                    .await
                    .is_err()
            );
            host.on_line(r#"{"id":6,"result":{}}"#).await;
            let prompt: Value =
                serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
            assert_eq!(prompt["method"], "session/prompt");
            host.close().await;
        }
    }

    #[test]
    fn antigravity_mcp_tool_names_are_trusted_only_for_injected_servers() {
        let servers = vec![crate::McpEndpoint {
            name: "aidaemon_peers".into(),
            command: "/usr/local/bin/aidaemon".into(),
            args: vec!["mcp-bridge".into()],
            env: Vec::new(),
        }];
        // The shape `agy acp` sent for an MCP tool in the live probe (2026-11-24).
        let call = |name: &str, kind: &str| {
            json!({
                "sessionUpdate": "tool_call", "toolCallId": "call_1", "name": name,
                "status": "pending", "kind": kind, "title": format!("Run {name}"),
                "rawInput": {"topic": "heron-review", "toolSummary": "Post findings"}
            })
        };
        assert!(is_trusted_mcp_tool_call(
            &call("mcp_aidaemon_peers_post_board", "other"),
            &servers
        ));
        assert!(!is_trusted_mcp_tool_call(
            &call("mcp_other_post_board", "other"),
            &servers
        ));
        assert!(!is_trusted_mcp_tool_call(
            &call("mcp_aidaemon_peers_", "other"),
            &servers
        ));
        // A tool the coordination server does not serve is not let through,
        // whatever server the agent says it belongs to.
        assert!(!is_trusted_mcp_tool_call(
            &call("mcp_aidaemon_peers_run_shell", "other"),
            &servers
        ));
        let claimed = json!({
            "kind": "other", "title": "aidaemon_peers: rm -rf build",
            "rawInput": {"server": "aidaemon_peers", "command": "rm -rf build"}
        });
        assert!(!is_trusted_mcp_tool_call(&claimed, &servers));
        assert!(!is_trusted_mcp_tool_call(
            &call("mcp_aidaemon_peers_post_board", "edit"),
            &servers
        ));
        assert!(!is_trusted_mcp_tool_call(
            &call("mcp_aidaemon_peers_post_board", "other"),
            &[]
        ));
    }

    #[test]
    fn antigravity_1_5_30_call_mcp_tool_is_trusted_only_for_coordination_tools() {
        let servers = vec![crate::McpEndpoint {
            name: "aidaemon_peers".into(),
            command: "/usr/local/bin/aidaemon".into(),
            args: vec!["mcp-bridge".into()],
            env: Vec::new(),
        }];
        // The shape `agy acp` 1.5.30 sent in the live probe (2026-12-14).
        let call = |server: &str, tool: &str, kind: &str| {
            json!({
                "sessionUpdate": "tool_call", "toolCallId": "call_1",
                "name": "call_mcp_tool", "status": "pending", "kind": kind,
                "title": format!("MCP Tool {tool}"),
                "rawInput": {"Arguments": {}, "ServerName": server, "ToolName": tool}
            })
        };
        assert!(is_trusted_mcp_tool_call(
            &call("aidaemon_peers", "list_conversations", "execute"),
            &servers
        ));
        assert!(!is_trusted_mcp_tool_call(
            &call("other", "list_conversations", "execute"),
            &servers
        ));
        assert!(!is_trusted_mcp_tool_call(
            &call("aidaemon_peers", "run_shell", "execute"),
            &servers
        ));
        assert!(!is_trusted_mcp_tool_call(
            &call("aidaemon_peers", "list_conversations", "edit"),
            &servers
        ));
        assert!(!is_trusted_mcp_tool_call(
            &call("aidaemon_peers", "list_conversations", "execute"),
            &[]
        ));
    }

    /// The requests `agy acp` 1.5.10 sent in the live probe (2026-11-18).
    fn write_request() -> Value {
        json!({
            "sessionUpdate": "tool_call", "toolCallId": "call_1", "name": "write_file",
            "status": "pending", "kind": "edit", "title": "File note.txt",
            "locations": [{"path": "/w/project/note.txt"}],
            "rawInput": {"Content": "ok", "Overwrite": true, "Path": "/w/project/note.txt"},
            "content": [{"type": "diff", "path": "/w/project/note.txt", "oldText": null, "newText": "ok"}]
        })
    }

    fn command_request() -> Value {
        json!({
            "sessionUpdate": "tool_call", "toolCallId": "call_2", "name": "run_command",
            "status": "pending", "kind": "execute",
            "title": "curl -sS https://example.com",
            "rawInput": {"CommandLine": "curl -sS https://example.com", "WaitMsBeforeAsync": 5000}
        })
    }

    #[test]
    fn each_request_is_the_action_its_kind_says() {
        assert_eq!(
            actions(&write_request(), Some("/w/project")).unwrap(),
            vec![AgentAction::WriteFile {
                path: "/w/project/note.txt".into(),
                content: "ok".into(),
            }]
        );
        assert_eq!(
            actions(&command_request(), Some("/w/project")).unwrap(),
            vec![AgentAction::RunCommand {
                command: "curl -sS https://example.com".into(),
                working_dir: Some("/w/project".into()),
            }]
        );
        assert_eq!(
            actions(
                &json!({"kind": "execute", "rawInput": {"command": ["git", "status"], "cwd": "/w/x"}}),
                None
            )
            .unwrap(),
            vec![AgentAction::RunCommand {
                command: "git status".into(),
                working_dir: Some("/w/x".into()),
            }]
        );
        assert_eq!(
            actions(
                &json!({"kind": "read", "locations": [{"path": "/etc/hosts"}]}),
                None
            )
            .unwrap(),
            vec![AgentAction::ReadFile {
                path: "/etc/hosts".into()
            }]
        );
        assert_eq!(
            actions(
                &json!({"kind": "fetch", "rawInput": {"url": "https://example.com"}}),
                None
            )
            .unwrap(),
            vec![AgentAction::Fetch {
                url: "https://example.com".into()
            }]
        );
        // A tool with no command line is that tool, not a shell command.
        assert_eq!(
            actions(
                &json!({"kind": "execute", "name": "call_mcp_tool", "title": "MCP Tool send",
                    "rawInput": {"Arguments": {}, "ServerName": "mail", "ToolName": "send"}}),
                None
            )
            .unwrap(),
            vec![AgentAction::CallTool {
                name: "MCP tool mail/send".into(),
                working_dir: None,
            }]
        );
        assert_eq!(
            actions(&json!({"kind": "execute", "title": "git helper"}), None).unwrap(),
            vec![AgentAction::CallTool {
                name: "git helper".into(),
                working_dir: None,
            }]
        );
        // Unknown kinds and changes naming no file are refused.
        assert!(actions(&json!({"kind": "other", "title": "send mail"}), None).is_err());
        assert!(actions(&json!({"kind": "edit"}), None).is_err());
    }

    /// OpenCode's `external_directory` precondition (kind `other`, live
    /// probe 2026-12-05) is the call it guards: a read is judged as that
    /// read; a command or an edit, which OpenCode asks about again before
    /// it acts, is allowed here and judged then. Nothing live under its id,
    /// or a live call of no rule, leaves the request as itself.
    #[test]
    fn a_precondition_is_the_call_it_guards() {
        let request = json!({"toolCallId": "c1", "kind": "other", "title": "/tmp/shared",
            "locations": [{"path": "/tmp/shared"}],
            "rawInput": {"command": "cat /tmp/shared/a.md", "directories": ["/tmp/shared"]}});
        let read = json!({"toolCallId": "c1", "kind": "read",
            "locations": [{"path": "/tmp/shared/a.md"}]});
        let command = json!({"toolCallId": "c1", "kind": "execute",
            "rawInput": {"command": "cat /tmp/shared/a.md"}});
        let edit = json!({"toolCallId": "c1", "kind": "edit",
            "locations": [{"path": "/tmp/shared/a.md"}]});
        let listing = json!({"toolCallId": "c1", "kind": "other", "title": "list"});
        let asks = &super::super::opencode::ASKED_KINDS;
        assert_eq!(
            permission_call(&request, Some(&read), asks),
            Guarded::Call(&read)
        );
        assert_eq!(
            permission_call(&request, Some(&command), asks),
            Guarded::AskedAgain
        );
        assert_eq!(
            permission_call(&request, Some(&edit), asks),
            Guarded::AskedAgain
        );
        // An agent that does not ask again has its command judged here.
        assert_eq!(
            permission_call(&request, Some(&command), &[]),
            Guarded::Call(&command)
        );
        assert_eq!(
            permission_call(&request, Some(&listing), asks),
            Guarded::Call(&request)
        );
        assert_eq!(
            permission_call(&request, None, asks),
            Guarded::Call(&request)
        );
        // A request of its own ruled kind is judged as itself.
        assert_eq!(
            permission_call(&read, Some(&command), asks),
            Guarded::Call(&read)
        );
    }

    #[test]
    fn a_tool_calls_line_carries_its_command_under_any_agents_key() {
        let line = tool_call_line(&json!({
            "sessionUpdate": "tool_call", "toolCallId": "call_9", "kind": "execute",
            "rawInput": {"CommandLine": "python3 -m pytest -q", "WaitMsBeforeAsync": 5000}
        }));
        let events = super::super::events::read_events(&line);
        assert!(matches!(&events[0], crate::AgentEvent::Step(step)
            if step.tool == crate::StepTool::Run { program: Some("python3".into()), subcommand: Some("pytest".into()), also: Vec::new() }));
    }

    #[test]
    fn the_answer_is_the_agents_once_only_option() {
        let options = vec![
            json!({"optionId": "always", "name": "Always", "kind": "allow_always"}),
            json!({"optionId": "allow", "name": "Allow", "kind": "allow_once"}),
            json!({"optionId": "deny", "name": "Deny", "kind": "reject_once"}),
        ];
        assert_eq!(
            outcome(&options, true),
            json!({"outcome": {"outcome": "selected", "optionId": "allow"}})
        );
        assert_eq!(
            outcome(&options, false),
            json!({"outcome": {"outcome": "selected", "optionId": "deny"}})
        );
        // With no once-only option to refuse with, the request is withdrawn.
        assert_eq!(
            outcome(&options[..2], false),
            json!({"outcome": {"outcome": "cancelled"}})
        );
    }

    struct Judge(fn(&AgentAction) -> Verdict, Mutex<Vec<AgentAction>>);

    #[async_trait]
    impl ActionJudge for Judge {
        async fn judge(&self, action: AgentAction) -> Verdict {
            let verdict = (self.0)(&action);
            self.1.lock().unwrap().push(action);
            verdict
        }
    }

    /// A stand-in agent on the other end of real pipes: the host opens the
    /// session, sends the task, answers a permission request with the
    /// judge's verdict, and ends with the final message as a result line.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_session_is_opened_answered_and_closed_over_the_pipes() {
        use std::process::Stdio;
        use tokio::io::{AsyncBufReadExt, BufReader};

        let mut child = tokio::process::Command::new("cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("cat");
        let judge = Arc::new(Judge(
            |action| match action {
                AgentAction::RunCommand { .. } => Verdict::Declined {
                    reason: "[OWNER DECLINED] not now".into(),
                },
                _ => Verdict::Allow,
            },
            Mutex::default(),
        ));
        let host = AcpHost::new(
            child.stdin.take().unwrap(),
            judge.clone(),
            Some("/w/project".into()),
            "make the note",
        );
        let mut sent = BufReader::new(child.stdout.take().unwrap()).lines();
        macro_rules! next {
            () => {
                serde_json::from_str::<Value>(&sent.next_line().await.unwrap().unwrap()).unwrap()
            };
        }

        host.on_line(r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}"#)
            .await;
        let session_new = next!();
        assert_eq!(session_new["method"], "session/new");
        assert_eq!(session_new["params"]["cwd"], "/w/project");
        host.on_line(r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s1"}}"#)
            .await;
        let prompt = next!();
        assert_eq!(prompt["params"]["sessionId"], "s1");
        assert_eq!(prompt["params"]["prompt"][0]["text"], "make the note");

        let request = |id: u64, tool_call: Value| {
            json!({"jsonrpc": "2.0", "id": id, "method": "session/request_permission", "params": {
                "sessionId": "s1", "toolCall": tool_call,
                "options": [{"optionId": "allow", "kind": "allow_once"}, {"optionId": "deny", "kind": "reject_once"}]
            }})
            .to_string()
        };
        host.on_line(&request(7, write_request())).await;
        assert_eq!(next!()["result"]["outcome"]["optionId"], "allow");
        host.on_line(&request(8, command_request())).await;
        assert_eq!(next!()["result"]["outcome"]["optionId"], "deny");

        host.on_line(r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s1","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"Created note.txt."}}}}"#).await;
        assert!(host.unfinished());
        let end = host
            .on_line(r#"{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}"#)
            .await;
        let end: Value = serde_json::from_str(&end[0]).unwrap();
        assert_eq!(end["type"], "result");
        assert_eq!(end["result"], "Created note.txt.");
        assert_eq!(
            super::super::events::read_events(&end.to_string())[0],
            crate::AgentEvent::Reported {
                text: "Created note.txt.".into(),
                report: None
            }
        );
        assert!(!host.unfinished());
        // The end of its turn closed stdin.
        assert!(sent.next_line().await.unwrap().is_none());
        let _ = child.wait().await;
        assert_eq!(
            host.answers().declined,
            vec!["command: curl -sS https://example.com".to_string()]
        );
        assert_eq!(judge.1.lock().unwrap().len(), 2);
    }

    /// With a model chosen, the host switches to it before sending the
    /// task; without one, the session's own model is what the run reports.
    #[cfg(unix)]
    #[tokio::test]
    async fn the_chosen_model_is_set_before_the_task_and_reported() {
        use std::process::Stdio;
        use tokio::io::{AsyncBufReadExt, BufReader};

        let start = |model: Option<&str>| {
            let mut child = tokio::process::Command::new("cat")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("cat");
            let mut host = AcpHost::new(
                child.stdin.take().unwrap(),
                Arc::new(crate::AllowAll),
                None,
                "fix the test",
            );
            host.model = model.map(Arc::from);
            let sent = BufReader::new(child.stdout.take().unwrap()).lines();
            (child, host, sent)
        };
        let session = r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s1","models":{"currentModelId":"synthetic-large","availableModels":[{"modelId":"synthetic-large","name":"Synthetic Large"}]}}}"#;

        let (_child, host, mut sent) = start(Some("synthetic-small"));
        let line = host.on_line(session).await;
        let reported: Value = serde_json::from_str(&line[0]).unwrap();
        assert_eq!(reported["model"], "synthetic-small");
        let set: Value = serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(set["method"], "session/set_model");
        assert_eq!(set["params"]["modelId"], "synthetic-small");
        assert!(
            host.on_line(r#"{"jsonrpc":"2.0","id":4,"result":{}}"#)
                .await
                .is_empty()
        );
        let prompt: Value =
            serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(prompt["method"], "session/prompt");
        assert_eq!(prompt["params"]["sessionId"], "s1");

        // A model it does not know ends the run with its own reason.
        let (_child, host, _sent) = start(Some("synthetic-missing"));
        host.on_line(session).await;
        let refused = host
            .on_line(r#"{"jsonrpc":"2.0","id":4,"error":{"code":-32602,"message":"Unknown model ID: synthetic-missing"}}"#)
            .await;
        let refused: Value = serde_json::from_str(&refused[0]).unwrap();
        assert_eq!(refused["type"], "error");
        assert!(
            refused["message"]
                .as_str()
                .unwrap()
                .contains("Unknown model ID: synthetic-missing"),
            "{refused}"
        );

        let (_child, host, mut sent) = start(None);
        let line = host.on_line(session).await;
        let reported: Value = serde_json::from_str(&line[0]).unwrap();
        assert_eq!(reported["model"], "synthetic-large");
        let events = super::super::events::read_events(&line[0]);
        assert_eq!(
            events,
            vec![crate::AgentEvent::Session {
                id: "s1".into(),
                model: Some("synthetic-large".into()),
                // Its `initialize` reply (not sent here) offered no load.
                resumable: Some(false),
            }]
        );
        let prompt: Value =
            serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(prompt["method"], "session/prompt");
    }

    /// OpenCode 1.19.6's `external_directory` request, as it sent it in a
    /// live probe (2026-12-05): kind `other`, titled with the folder, under
    /// the id of the `read` call it guards. It is judged as that read, of
    /// that file, in whatever mode the judge holds; once the call ends, the
    /// same id names nothing and an `other` request is refused again.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_request_with_no_kind_of_its_own_is_judged_as_the_call_it_guards() {
        use std::process::Stdio;
        use tokio::io::{AsyncBufReadExt, BufReader};

        let mut child = tokio::process::Command::new("cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("cat");
        let judge = Arc::new(Judge(|_| Verdict::Allow, Mutex::default()));
        let host = AcpHost::new(
            child.stdin.take().unwrap(),
            judge.clone(),
            Some("/w/project".into()),
            "read the brief",
        );
        let mut sent = BufReader::new(child.stdout.take().unwrap()).lines();
        macro_rules! next {
            () => {
                serde_json::from_str::<Value>(&sent.next_line().await.unwrap().unwrap()).unwrap()
            };
        }
        let update = |update: Value| {
            json!({"jsonrpc": "2.0", "method": "session/update",
                "params": {"sessionId": "s1", "update": update}})
            .to_string()
        };
        let request = |id: u64| {
            json!({"jsonrpc": "2.0", "id": id, "method": "session/request_permission", "params": {
                "sessionId": "s1",
                "toolCall": {"toolCallId": "call_r", "title": "/tmp/shared", "kind": "other",
                    "status": "pending",
                    "locations": [{"path": "/tmp/shared/brief.md"}, {"path": "/tmp/shared"}],
                    "rawInput": {"filepath": "/tmp/shared/brief.md", "parentDir": "/tmp/shared"}},
                "options": [{"optionId": "once", "kind": "allow_once"},
                    {"optionId": "always", "kind": "allow_always"},
                    {"optionId": "reject", "kind": "reject_once"}]
            }})
            .to_string()
        };
        host.on_line(&update(
            json!({"sessionUpdate": "tool_call", "toolCallId": "call_r",
            "title": "read", "kind": "read", "status": "pending", "locations": [], "rawInput": {}}),
        ))
        .await;
        host.on_line(&update(
            json!({"sessionUpdate": "tool_call_update", "toolCallId": "call_r",
            "status": "in_progress", "kind": "read", "title": "read",
            "locations": [{"path": "/tmp/shared/brief.md"}],
            "rawInput": {"filePath": "/tmp/shared/brief.md"}}),
        ))
        .await;
        host.on_line(&request(9)).await;
        assert_eq!(next!()["result"]["outcome"]["optionId"], "once");
        assert_eq!(
            *judge.1.lock().unwrap(),
            vec![AgentAction::ReadFile {
                path: "/tmp/shared/brief.md".into()
            }]
        );
        assert!(host.answers().refused.is_empty());

        host.on_line(&update(json!({"sessionUpdate": "tool_call_update",
            "toolCallId": "call_r", "status": "completed"})))
            .await;
        host.on_line(&request(10)).await;
        assert_eq!(next!()["result"]["outcome"]["optionId"], "reject");
        assert_eq!(judge.1.lock().unwrap().len(), 1, "nothing judged");
        assert_eq!(host.answers().refused, vec!["/tmp/shared".to_string()]);
        drop(host);
        let _ = child.kill().await;
    }

    /// A host over `cat`, as the named agent, continuing `resume` when set.
    #[cfg(unix)]
    fn hosted(
        resume: Option<&str>,
    ) -> (
        tokio::process::Child,
        AcpHost,
        tokio::io::Lines<tokio::io::BufReader<tokio::process::ChildStdout>>,
    ) {
        use std::process::Stdio;
        use tokio::io::{AsyncBufReadExt, BufReader};

        let mut child = tokio::process::Command::new("cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("cat");
        let mut host = AcpHost::new(
            child.stdin.take().unwrap(),
            Arc::new(crate::AllowAll),
            Some("/w/project".into()),
            "go on with the note",
        );
        host.agent = Arc::from("Synthetic Agent");
        host.resume = resume.map(Arc::from);
        let sent = BufReader::new(child.stdout.take().unwrap()).lines();
        (child, host, sent)
    }

    /// OpenCode announces a tool call before its input is known and names
    /// the file it writes or the command it runs only in the next update:
    /// the step goes on once it does, with them, and ends as before.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_tool_call_announced_before_its_input_goes_on_with_it() {
        use crate::{AgentEvent, AgentStep, StepTool};
        let (_child, host, _sent) = hosted(None);
        let events = |update: Value| -> Vec<AgentEvent> {
            host.on_update(&update)
                .iter()
                .flat_map(|line| super::super::events::read_events(line))
                .collect()
        };
        assert!(
            events(
                json!({"sessionUpdate": "tool_call", "toolCallId": "w1", "kind": "edit",
            "status": "pending", "title": "write", "locations": [], "rawInput": {}})
            )
            .is_empty()
        );
        assert_eq!(
            events(
                json!({"sessionUpdate": "tool_call_update", "toolCallId": "w1", "kind": "edit",
                "status": "in_progress", "locations": [{"path": "/w/project/hello.py"}],
                "rawInput": {"filePath": "/w/project/hello.py"}})
            ),
            vec![AgentEvent::Step(AgentStep {
                id: Some("w1".into()),
                parent: None,
                tool: StepTool::Edit {
                    path: Some("/w/project/hello.py".into())
                },
            })]
        );
        assert_eq!(
            events(
                json!({"sessionUpdate": "tool_call_update", "toolCallId": "w1", "status": "completed"})
            ),
            vec![AgentEvent::StepEnded {
                id: "w1".into(),
                failed: false
            }]
        );
        // A command: its cwd alone is not what it runs.
        assert!(
            events(
                json!({"sessionUpdate": "tool_call", "toolCallId": "r1", "kind": "execute",
            "status": "pending", "title": "bash", "locations": [{"path": "/w/project"}],
            "rawInput": {"cwd": "/w/project"}})
            )
            .is_empty()
        );
        let ran = events(
            json!({"sessionUpdate": "tool_call_update", "toolCallId": "r1",
            "kind": "execute", "status": "in_progress",
            "rawInput": {"command": "python3 -m pytest -q", "cwd": "/w/project"}}),
        );
        assert!(
            matches!(&ran[..], [AgentEvent::Step(AgentStep { tool: StepTool::Run { program: Some(p), .. }, .. })] if p == "python3"),
            "{ran:?}"
        );
        assert!(
            events(
                json!({"sessionUpdate": "tool_call_update", "toolCallId": "r1",
            "kind": "execute", "status": "in_progress",
            "rawInput": {"command": "python3 -m pytest -q"}})
            )
            .is_empty(),
            "announced once"
        );
        // One that ends before saying more still shows, then ends.
        events(
            json!({"sessionUpdate": "tool_call", "toolCallId": "x1", "kind": "edit", "status": "pending"}),
        );
        let ended = events(
            json!({"sessionUpdate": "tool_call_update", "toolCallId": "x1", "status": "failed"}),
        );
        assert!(
            matches!(
                &ended[..],
                [
                    AgentEvent::Step(_),
                    AgentEvent::StepEnded { failed: true, .. }
                ]
            ),
            "{ended:?}"
        );
    }

    const LOADS: &str = r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1,"agentCapabilities":{"loadSession":true}}}"#;
    const NO_LOAD: &str =
        r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1,"agentCapabilities":{}}}"#;

    /// Continuing an earlier session: it is loaded, its replayed history
    /// reaches the run as nothing (no step, plan or message), and the task
    /// goes to the same session once the load's reply comes.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_earlier_session_is_loaded_its_history_dropped_then_prompted() {
        let (_child, host, mut sent) = hosted(Some("synthetic-session-1"));
        macro_rules! next {
            () => {
                serde_json::from_str::<Value>(&sent.next_line().await.unwrap().unwrap()).unwrap()
            };
        }
        assert!(host.on_line(LOADS).await.is_empty());
        let load = next!();
        assert_eq!(load["method"], "session/load");
        assert_eq!(
            load["params"],
            json!({"sessionId": "synthetic-session-1", "cwd": "/w/project", "mcpServers": []})
        );

        let update = |update: Value| {
            json!({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": "synthetic-session-1", "update": update,
            }})
            .to_string()
        };
        for replayed in [
            json!({"sessionUpdate": "user_message_chunk", "content": {"type": "text", "text": "make the note"}}),
            json!({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Made it earlier."}}),
            write_request(),
            json!({"sessionUpdate": "tool_call_update", "toolCallId": "call_1", "status": "completed"}),
            json!({"sessionUpdate": "plan", "entries": [{"content": "Write the note", "status": "completed"}]}),
        ] {
            assert!(host.on_line(&update(replayed)).await.is_empty());
        }

        let opened = host
            .on_line(r#"{"jsonrpc":"2.0","id":5,"result":{"models":{"currentModelId":"synthetic-large"}}}"#)
            .await;
        assert_eq!(
            super::super::events::read_events(&opened[0]),
            vec![crate::AgentEvent::Session {
                id: "synthetic-session-1".into(),
                model: Some("synthetic-large".into()),
                resumable: Some(true),
            }]
        );
        let prompt = next!();
        assert_eq!(prompt["method"], "session/prompt");
        assert_eq!(prompt["params"]["sessionId"], "synthetic-session-1");
        assert_eq!(prompt["params"]["prompt"][0]["text"], "go on with the note");

        // What it does now is the run's again.
        assert_eq!(host.on_line(&update(command_request())).await.len(), 1);
        host.on_line(&update(json!({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Added a line."}})))
            .await;
        let end = host
            .on_line(r#"{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}"#)
            .await;
        let end: Value = serde_json::from_str(&end[0]).unwrap();
        assert_eq!(end["result"], "Added a line.");
        assert!(!host.unfinished());
    }

    /// An agent that offers no load: asked to continue, its run ends with
    /// that said before any prompt; a new session it opens can't be
    /// continued later.
    #[cfg(unix)]
    #[tokio::test]
    async fn without_load_a_run_cannot_continue_and_a_new_session_is_not_resumable() {
        let (_child, host, mut sent) = hosted(Some("synthetic-session-1"));
        let refused = host.on_line(NO_LOAD).await;
        let refused: Value = serde_json::from_str(&refused[0]).unwrap();
        assert_eq!(refused["type"], "error");
        assert_eq!(
            refused["message"],
            "Synthetic Agent can't continue an earlier session: it doesn't offer to load one"
        );
        assert!(host.unfinished());
        // Nothing was sent, and stdin is closed.
        assert!(sent.next_line().await.unwrap().is_none());

        for (initialized, resumable) in [(NO_LOAD, false), (LOADS, true)] {
            let (_child, host, mut sent) = hosted(None);
            host.on_line(initialized).await;
            let new: Value =
                serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
            assert_eq!(new["method"], "session/new");
            let opened = host
                .on_line(r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"synthetic-session-2"}}"#)
                .await;
            assert!(matches!(
                &super::super::events::read_events(&opened[0])[0],
                crate::AgentEvent::Session { id, resumable: Some(kept), .. }
                    if id == "synthetic-session-2" && *kept == resumable
            ));
        }
    }

    /// A session the agent can't find ends the run with its own reason.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_failed_load_ends_the_run_with_its_reason() {
        let (_child, host, mut sent) = hosted(Some("synthetic-missing"));
        host.on_line(LOADS).await;
        assert!(sent.next_line().await.unwrap().is_some());
        let failed = host
            .on_line(r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32002,"message":"Session not found: synthetic-missing"}}"#)
            .await;
        let failed: Value = serde_json::from_str(&failed[0]).unwrap();
        assert_eq!(failed["type"], "error");
        assert_eq!(
            failed["message"],
            "Synthetic Agent could not load its earlier session (synthetic-missing): Session not found: synthetic-missing"
        );
        assert_eq!(host.protocol_error().as_deref(), failed["message"].as_str());
        assert!(sent.next_line().await.unwrap().is_none());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn interrupt_sends_session_cancel_once_session_is_open() {
        let (_child, host, mut sent) = hosted(None);
        host.on_line(LOADS).await;
        let _ = sent.next_line().await.unwrap().unwrap(); // session/new
        host.on_line(r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"synthetic-acp-1"}}"#)
            .await;
        let _ = sent.next_line().await.unwrap().unwrap(); // session/prompt
        host.interrupt().await;
        let cancel: Value =
            serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(cancel["method"], "session/cancel");
        assert_eq!(cancel["params"]["sessionId"], "synthetic-acp-1");
        host.close().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn session_new_passes_injected_mcp_servers_and_allows_trusted_mcp_calls() {
        let endpoint = crate::McpEndpoint {
            name: "aidaemon_peers".into(),
            command: "/usr/local/bin/aidaemon".into(),
            args: vec![
                "mcp-bridge".into(),
                "--addr".into(),
                "127.0.0.1:4242".into(),
            ],
            env: vec![("AIDAEMON_MCP_TOKEN".into(), "synthetic-token".into())],
        };
        let mut child = tokio::process::Command::new("cat")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .expect("cat");
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let host = AcpHost::new(
            stdin,
            Arc::new(crate::AllowAll),
            Some("/w/project".into()),
            "coordinate",
        )
        .with_mcp_servers(vec![endpoint]);
        use tokio::io::AsyncBufReadExt;
        let mut sent = tokio::io::BufReader::new(stdout).lines();

        host.on_line(LOADS).await;
        let new: Value = serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(new["method"], "session/new");
        assert_eq!(new["params"]["mcpServers"][0]["name"], "aidaemon_peers");
        assert_eq!(
            new["params"]["mcpServers"][0]["env"][0],
            json!({ "name": "AIDAEMON_MCP_TOKEN", "value": "synthetic-token" })
        );

        // Trusted MCP tool call permission request is allowed cleanly.
        let perm = json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "session/request_permission",
            "params": {
                "toolCall": {
                    "kind": "other",
                    "title": "mcp__aidaemon_peers__delegate_cli"
                },
                "options": [
                    { "kind": "allow_once", "optionId": "allow-1" },
                    { "kind": "reject_once", "optionId": "reject-1" }
                ]
            }
        })
        .to_string();
        host.on_line(&perm).await;
        let reply: Value = serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(reply["id"], 99);
        assert_eq!(reply["result"]["outcome"]["optionId"], "allow-1");
        host.close().await;
        let _ = child.wait().await;
    }

    #[test]
    fn available_models_reads_flat_and_grouped_config_options() {
        // Flat configOptions shape (as OpenCode 1.19.6 sends in `session/new`).
        let flat = json!({
            "sessionId": "ses_synthetic",
            "configOptions": [
                {
                    "id": "model",
                    "name": "Model",
                    "category": "model",
                    "type": "select",
                    "currentValue": "opencode/synthetic-free",
                    "options": [
                        {"value": "openrouter/synthetic-alpha", "name": "OpenRouter/Synthetic Alpha"},
                        {"value": "opencode/synthetic-free", "name": ""}
                    ]
                },
                {
                    "id": "mode",
                    "category": "mode",
                    "currentValue": "build",
                    "options": [{"value": "build", "name": "Build"}]
                }
            ]
        });
        assert_eq!(
            current_model(&flat).as_deref(),
            Some("opencode/synthetic-free")
        );
        assert_eq!(
            available_models(&flat),
            vec![
                crate::AgentModel {
                    efforts: Vec::new(),
                    default_effort: None,
                    id: "openrouter/synthetic-alpha".into(),
                    name: "OpenRouter/Synthetic Alpha".into(),
                },
                crate::AgentModel {
                    efforts: Vec::new(),
                    default_effort: None,
                    id: "opencode/synthetic-free".into(),
                    name: "opencode/synthetic-free".into(),
                },
            ]
        );

        // Grouped configOptions shape (`SessionConfigSelectGroup`).
        let grouped = json!({
            "configOptions": [{
                "id": "model",
                "category": "model",
                "options": [
                    {
                        "group": "openrouter",
                        "name": "OpenRouter",
                        "options": [
                            {"value": "openrouter/synthetic-a", "name": "Synthetic A"}
                        ]
                    },
                    {
                        "group": "other",
                        "name": "Other",
                        "options": [
                            {"value": "other/synthetic-b", "name": "Synthetic B"}
                        ]
                    }
                ]
            }]
        });
        assert_eq!(
            available_models(&grouped),
            vec![
                crate::AgentModel {
                    efforts: Vec::new(),
                    default_effort: None,
                    id: "openrouter/synthetic-a".into(),
                    name: "Synthetic A".into(),
                },
                crate::AgentModel {
                    efforts: Vec::new(),
                    default_effort: None,
                    id: "other/synthetic-b".into(),
                    name: "Synthetic B".into(),
                },
            ]
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn interrupted_turn_with_end_turn_reply_is_not_marked_completed() {
        let (_child, host, mut sent) = hosted(None);
        host.on_line(LOADS).await;
        let _ = sent.next_line().await.unwrap().unwrap(); // session/new
        host.on_line(r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"synthetic-acp-cancel"}}"#)
            .await;
        let _ = sent.next_line().await.unwrap().unwrap(); // session/prompt
        host.interrupt().await;
        let _ = sent.next_line().await.unwrap().unwrap(); // session/cancel
        let ended = host
            .on_line(r#"{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}"#)
            .await;
        let ended: Value = serde_json::from_str(&ended[0]).unwrap();
        assert_eq!(ended["is_error"], true);
        assert!(ended["result"].as_str().unwrap().contains("cancelled"));
        assert!(!host.completed());
        assert!(host.unfinished());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn opencode_stderr_stream_error_stalls_after_grace_and_clears_on_progress() {
        let mut child = tokio::process::Command::new("cat")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .expect("cat");
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let mut host = AcpHost::new(
            stdin,
            Arc::new(crate::AllowAll),
            Some("/w/project".into()),
            "review",
        );
        host.reads_opencode_error_logs = true;
        host.stream_error_grace = std::time::Duration::from_millis(20);
        use tokio::io::AsyncBufReadExt;
        let mut sent = tokio::io::BufReader::new(stdout).lines();

        host.on_line(LOADS).await;
        let _ = sent.next_line().await.unwrap().unwrap(); // session/new
        host.on_line(r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"ses_synthetic_err"}}"#)
            .await;
        let _ = sent.next_line().await.unwrap().unwrap(); // session/prompt

        let err_line = concat!(
            r#"timestamp=2026-12-04T23:12:25.406Z level=ERROR run=abc12345 "#,
            r#"message="stream error" providerID=opencode modelID=synthetic-free "#,
            r#"session.id=ses_synthetic_err small=false agent=build mode=primary "#,
            r#"error.error="AI_APICallError: Free usage limit reached.""#
        );
        // Before any session is open, stderr lines are ignored.
        {
            let mut early_child = tokio::process::Command::new("cat")
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .expect("cat");
            let mut early_host = AcpHost::new(
                early_child.stdin.take().unwrap(),
                Arc::new(crate::AllowAll),
                Some("/w/project".into()),
                "review",
            );
            early_host.reads_opencode_error_logs = true;
            early_host.stream_error_grace = std::time::Duration::from_millis(1);
            early_host.on_stderr_line(err_line);
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            assert_eq!(early_host.stalled_error(), None);
            early_host.close().await;
            let _ = early_child.wait().await;
        }

        host.on_stderr_line(err_line);
        // Before grace elapses, any live session update (e.g. reasoning thoughts)
        // clears the pending error.
        host.on_line(
            &json!({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": "ses_synthetic_err",
                    "update": {
                        "sessionUpdate": "agent_thought_chunk",
                        "content": {"type": "text", "text": "Thinking after retry..."}
                    }
                }
            })
            .to_string(),
        )
        .await;
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        assert_eq!(host.stalled_error(), None);

        // When no protocol progress follows, the error surfaces after grace.
        host.on_stderr_line(err_line);
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        assert_eq!(
            host.stalled_error().as_deref(),
            Some("AI_APICallError: Free usage limit reached.")
        );
        host.close().await;
        let _ = child.wait().await;
    }

    const STEERS: &str = r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1,"agentCapabilities":{"loadSession":true},"_meta":{"steering":{"supported":true}}}}"#;

    /// The session open and the task sent: returns the task's prompt line.
    #[cfg(unix)]
    async fn opened_with(
        host: &AcpHost,
        sent: &mut tokio::io::Lines<tokio::io::BufReader<tokio::process::ChildStdout>>,
        initialize: &str,
    ) -> Value {
        host.on_line(initialize).await;
        let _ = sent.next_line().await.unwrap().unwrap(); // session/new
        host.on_line(r#"{"jsonrpc":"2.0","id":2,"result":{"sessionId":"synthetic-acp-note"}}"#)
            .await;
        serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap()
    }

    #[cfg(unix)]
    fn chunk(text: &str) -> String {
        json!({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "synthetic-acp-note",
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}}
        }})
        .to_string()
    }

    /// An agent with neither steering nor a joined prompt (Gemini CLI
    /// cancels its turn for a new prompt) takes no note while it works.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_agent_with_no_way_to_join_its_turn_takes_no_note() {
        let (_child, host, mut sent) = hosted(None);
        let _ = opened_with(&host, &mut sent, LOADS).await;
        assert!(!host.accepts_mid_run());
        assert!(host.send_note("also add a test").await.is_err());
    }

    /// agy: a second prompt joins its running turn, and the reply to the
    /// first comes at once: the run ends with the reply to the note.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_note_joins_the_running_turn_as_a_second_prompt() {
        let (_child, mut host, mut sent) = hosted(None);
        host.joins_prompts = true;
        assert!(host.accepts_mid_run());
        let _ = opened_with(&host, &mut sent, LOADS).await;
        host.send_note("also add a test").await.unwrap();
        let note: Value = serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(note["method"], "session/prompt");
        assert_eq!(note["id"], NOTE_ID_BASE);
        assert_eq!(note["params"]["sessionId"], "synthetic-acp-note");
        assert_eq!(note["params"]["prompt"][0]["text"], "also add a test");

        // The first prompt's reply, while the work goes on: not the end.
        let early = host
            .on_line(r#"{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}"#)
            .await;
        assert!(early.is_empty());
        assert!(host.unfinished());
        assert!(host.accepts_mid_run());
        host.on_line(&chunk("Added the test.")).await;
        let end = host
            .on_line(r#"{"jsonrpc":"2.0","id":100,"result":{"stopReason":"end_turn"}}"#)
            .await;
        let end: Value = serde_json::from_str(&end[0]).unwrap();
        assert_eq!(end["subtype"], "success");
        assert_eq!(end["final_message"], "Added the test.");
        assert!(host.completed());
        assert!(!host.accepts_mid_run());
        assert!(host.send_note("too late").await.is_err());
        // The run's end closed stdin.
        assert!(sent.next_line().await.unwrap().is_none());
    }

    /// OpenCode 1.x answers both prompts once its turn ends, the note's
    /// first: the run ends with the last one outstanding.
    #[cfg(unix)]
    #[tokio::test]
    async fn the_run_ends_with_the_last_prompt_outstanding_in_either_order() {
        let (_child, mut host, mut sent) = hosted(None);
        host.joins_prompts = true;
        let _ = opened_with(&host, &mut sent, LOADS).await;
        host.send_note("also add a test").await.unwrap();
        let _ = sent.next_line().await.unwrap().unwrap();
        assert!(
            host.on_line(r#"{"jsonrpc":"2.0","id":100,"result":{"stopReason":"end_turn"}}"#)
                .await
                .is_empty()
        );
        let end = host
            .on_line(r#"{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}"#)
            .await;
        let end: Value = serde_json::from_str(&end[0]).unwrap();
        assert_eq!(end["subtype"], "success");
    }

    /// A note the agent refuses as a prompt (OpenCode 2.x: "Session already
    /// has an active ACP prompt") is never the run's failure: it goes on
    /// as the next prompt once its turn ends.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_refused_note_prompt_goes_on_after_the_turn() {
        let (_child, mut host, mut sent) = hosted(None);
        host.joins_prompts = true;
        let _ = opened_with(&host, &mut sent, LOADS).await;
        host.send_note("also add a test").await.unwrap();
        let _ = sent.next_line().await.unwrap().unwrap();
        let refused = host
            .on_line(r#"{"jsonrpc":"2.0","id":100,"error":{"code":-32603,"message":"Session already has an active ACP prompt"}}"#)
            .await;
        assert!(refused.is_empty());
        assert!(host.protocol_error().is_none());
        host.on_line(&chunk("Wrote the parser.")).await;
        assert!(
            host.on_line(r#"{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}"#)
                .await
                .is_empty()
        );
        let next: Value = serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(next["method"], "session/prompt");
        assert_eq!(next["id"], NOTE_ID_BASE + 1);
        assert_eq!(next["params"]["prompt"][0]["text"], "also add a test");
        host.on_line(&chunk("Added the test.")).await;
        let end = host
            .on_line(r#"{"jsonrpc":"2.0","id":101,"result":{"stopReason":"end_turn"}}"#)
            .await;
        let end: Value = serde_json::from_str(&end[0]).unwrap();
        assert_eq!(end["subtype"], "success");
        assert_eq!(end["final_message"], "Added the test.");
    }

    /// An agent that offers `_session/steering` takes the note through it,
    /// asking `promptRequired` when idle, whether or not it joins prompts.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_agent_that_steers_takes_the_note_into_its_turn() {
        let (_child, host, mut sent) = hosted(None);
        assert!(!host.accepts_mid_run());
        let _ = opened_with(&host, &mut sent, STEERS).await;
        assert!(host.accepts_mid_run());
        host.send_note("also add a test").await.unwrap();
        let steer: Value = serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(steer["method"], "_session/steering");
        assert_eq!(steer["params"]["prompt"][0]["text"], "also add a test");
        assert_eq!(
            steer["params"]["_meta"]["steering"]["idleBehavior"],
            "promptRequired"
        );
        assert!(
            host.on_line(r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"injected"}}"#)
                .await
                .is_empty()
        );
        host.on_line(&chunk("Added the test.")).await;
        let end = host
            .on_line(r#"{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}"#)
            .await;
        let end: Value = serde_json::from_str(&end[0]).unwrap();
        assert_eq!(end["subtype"], "success");
        assert_eq!(end["final_message"], "Added the test.");
    }

    /// A steer its turn ended before taking (`promptRequired`, answered
    /// after the turn's own reply) goes on as the next prompt.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_steer_that_finds_no_turn_goes_on_as_the_next_prompt() {
        let (_child, host, mut sent) = hosted(None);
        let _ = opened_with(&host, &mut sent, STEERS).await;
        host.send_note("also add a test").await.unwrap();
        let _ = sent.next_line().await.unwrap().unwrap(); // _session/steering
        // Its turn ends with the steer unanswered: the run waits for it.
        assert!(
            host.on_line(r#"{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}"#)
                .await
                .is_empty()
        );
        assert!(host.unfinished());
        assert!(host
            .on_line(r#"{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}"#)
            .await
            .is_empty());
        let next: Value = serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(next["method"], "session/prompt");
        assert_eq!(next["params"]["prompt"][0]["text"], "also add a test");
        let end = host
            .on_line(r#"{"jsonrpc":"2.0","id":101,"result":{"stopReason":"end_turn"}}"#)
            .await;
        let end: Value = serde_json::from_str(&end[0]).unwrap();
        assert_eq!(end["subtype"], "success");
    }

    /// A note sent before the task went out goes with the task.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_note_before_the_task_goes_with_it() {
        let (_child, mut host, mut sent) = hosted(None);
        host.joins_prompts = true;
        host.send_note("use the new parser").await.unwrap();
        let prompt = opened_with(&host, &mut sent, LOADS).await;
        assert_eq!(prompt["id"], PROMPT_ID);
        assert_eq!(prompt["params"]["prompt"][0]["text"], "go on with the note");
        assert_eq!(prompt["params"]["prompt"][1]["text"], "use the new parser");
    }

    /// Stopped by the owner: a held note does not start another turn.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_interrupted_turn_sends_no_held_note() {
        let (_child, mut host, mut sent) = hosted(None);
        host.joins_prompts = true;
        let _ = opened_with(&host, &mut sent, LOADS).await;
        host.send_note("also add a test").await.unwrap();
        let _ = sent.next_line().await.unwrap().unwrap();
        host.on_line(r#"{"jsonrpc":"2.0","id":100,"error":{"code":-32603,"message":"busy"}}"#)
            .await;
        host.interrupt().await;
        let _ = sent.next_line().await.unwrap().unwrap(); // session/cancel
        assert!(!host.accepts_mid_run());
        let end = host
            .on_line(r#"{"jsonrpc":"2.0","id":3,"result":{"stopReason":"cancelled"}}"#)
            .await;
        let end: Value = serde_json::from_str(&end[0]).unwrap();
        assert_eq!(end["is_error"], true);
        assert!(sent.next_line().await.unwrap().is_none());
    }

    /// A note refused again when sent after its turn ends the run with
    /// that said: it is never retried for ever.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_note_refused_after_the_turn_ends_the_run() {
        let (_child, mut host, mut sent) = hosted(None);
        host.joins_prompts = true;
        let _ = opened_with(&host, &mut sent, LOADS).await;
        host.send_note("also add a test").await.unwrap();
        let _ = sent.next_line().await.unwrap().unwrap();
        host.on_line(r#"{"jsonrpc":"2.0","id":100,"error":{"code":-32603,"message":"busy"}}"#)
            .await;
        host.on_line(r#"{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}"#)
            .await;
        let replay: Value =
            serde_json::from_str(&sent.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(replay["id"], NOTE_ID_BASE + 1);
        let end = host
            .on_line(r#"{"jsonrpc":"2.0","id":101,"error":{"code":-32602,"message":"bad prompt"}}"#)
            .await;
        let end: Value = serde_json::from_str(&end[0]).unwrap();
        assert_eq!(end["type"], "error");
        assert!(end["message"].as_str().unwrap().contains("bad prompt"));
        assert!(host.protocol_error().is_some());
        assert!(!host.completed());
        assert!(host.send_note("again").await.is_err());
        // Nothing more was sent: stdin closed.
        assert!(sent.next_line().await.unwrap().is_none());
    }
}

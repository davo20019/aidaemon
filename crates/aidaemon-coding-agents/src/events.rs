//! What a running coding agent did, in one shape for every agent.
//!
//! Each agent speaks its own protocol (Claude Code's stream-json, Codex's
//! JSON events, the Agent Client Protocol); its [`crate::CodingAgent`]
//! reads each output line, as the embedding agent reads it, into
//! [`AgentEvent`]s ([`crate::CodingAgent::read_events`]). Every field comes
//! from a typed protocol field (a tool's name, an item's type, a status
//! value), never from the agent's prose; a value a reader does not know
//! becomes [`StepTool::Other`], never a guess.
//!
//! A step names what it touched only by what is safe to show the owner: a
//! file's path, a search pattern, a web host, the program a command runs.
//! A command line itself is never kept: it is the agent's own data and can
//! carry a credential.

use serde_json::{Value, json};

/// One thing a coding agent reported about its run.
#[derive(Debug, Clone, PartialEq)]
pub enum AgentEvent {
    /// Its own session (Claude Code's session id, Codex's thread id, an ACP
    /// session id): what resumes it or finds its own transcript.
    /// `resumable`: whether a later run can continue it, when the agent
    /// says so only once it runs (an ACP agent's `loadSession`
    /// capability); `None`: its launch already said
    /// ([`crate::Plan::keeps_session`]).
    Session {
        id: String,
        model: Option<String>,
        resumable: Option<bool>,
    },
    /// It started a step.
    Step(AgentStep),
    /// A step ended.
    StepEnded { id: String, failed: bool },
    /// Its plan, as it last wrote it.
    Plan(Vec<PlanItem>),
    /// Tokens and cost, as it counted them (the run's total so far).
    /// `input_tokens` is every input token its model calls read, summed
    /// over the calls (each call reads its whole context again);
    /// `cached_input_tokens` is the part of that read back from the
    /// provider's prompt cache, billed at a fraction of fresh input.
    Usage {
        input_tokens: u64,
        cached_input_tokens: u64,
        output_tokens: u64,
        cost_usd: Option<f64>,
    },
    /// What it told the owner while it works (a progress line between its
    /// steps, not its final message), as its protocol marks such text:
    /// Claude Code's assistant text, Codex's `commentary` messages, an ACP
    /// agent's message before a tool call. Shown as written, never read
    /// for a decision.
    Said { text: String },
    /// The work it left running while it waits for it (Claude Code's
    /// background commands and monitors), as a whole list each time it
    /// changes; empty once none is open. Its turn can end while the list
    /// is not empty: it goes on when that work reports back.
    Background(Vec<BackgroundWork>),
    /// Work it left running ([`Self::Background`]'s `work` id) was started
    /// by its step `step` (the tool call that launched it): the row names
    /// that work by the step, never by a description that may be the
    /// command line itself.
    BackgroundStep { work: String, step: String },
    /// It took one of the messages written to its input (its task, the
    /// owner's note), as its protocol says (Claude Code's `isReplay` echo).
    /// What it says after this answers that message.
    InputTaken,
    /// Its turn is over.
    TurnEnded { failed: bool },
    /// What it ended its run with: its final message as its protocol gives
    /// it, and the report in it when it was held to the report schema
    /// ([`crate::report`]); `None`: it reported text alone.
    Reported {
        text: String,
        report: Option<crate::Report>,
    },
}

/// One piece of work a coding agent left running while it waits for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundWork {
    /// The agent's own id for it.
    pub id: String,
    /// What it is, as the agent described it ("Wait for CI on e506ebc0");
    /// `None` where that description may be the command line itself (a
    /// background shell command): its step names it instead
    /// ([`AgentEvent::BackgroundStep`]).
    pub what: Option<String>,
    /// When it started (Unix ms), when the agent says.
    pub since_ms: Option<u64>,
}

/// The longest progress line kept ([`AgentEvent::Said`]): a status line,
/// not a report.
pub const SAID_CHARS: usize = 600;

/// `text` as a progress line ([`AgentEvent::Said`]): trimmed and bounded;
/// `None` when nothing is left.
pub(crate) fn said(text: &str) -> Option<AgentEvent> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let text = match text.char_indices().nth(SAID_CHARS) {
        Some((at, _)) => format!("{}…", &text[..at]),
        None => text.to_string(),
    };
    Some(AgentEvent::Said { text })
}

/// One step of a coding agent's work.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentStep {
    /// The agent's own id for it (its tool call's id), when it gives one.
    pub id: Option<String>,
    /// The step it runs inside (one of its own helpers), when it says so.
    pub parent: Option<String>,
    pub tool: StepTool,
}

/// What a step does, and the one thing it names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepTool {
    Read {
        path: Option<String>,
    },
    Search {
        pattern: Option<String>,
    },
    Edit {
        path: Option<String>,
    },
    /// A command; only the program (and optional safe subcommand word) it runs
    /// is kept — never flags, paths, or arguments that could hold secrets.
    Run {
        program: Option<String>,
        subcommand: Option<String>,
        /// The commands after the first in the same command line
        /// (`git status && python3 -m unittest`), each as
        /// [`command_key`] reads one.
        also: Vec<(String, Option<String>)>,
    },
    Fetch {
        host: Option<String>,
    },
    /// One of its own helpers (Claude Code's `Task`).
    Delegate {
        what: Option<String>,
    },
    /// It updated its plan.
    Plan,
    /// A tool of the agent's this crate has no kind for: its name as the
    /// agent's protocol gives it.
    Other {
        name: String,
    },
}

/// One item of an agent's plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanItem {
    pub text: String,
    pub status: PlanStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanStatus {
    Pending,
    InProgress,
    Done,
}

/// What a shell step looks like it does, by the programs its command
/// line runs (machine format: program names from the tokenized command
/// line, [`command_key`]): reading when each only shows files or state,
/// searching when any searches and the rest only read, else running. A
/// mark for the owner's eye only, never a source of authority: `find` can
/// change things too.
fn run_kind(
    program: Option<&str>,
    subcommand: Option<&str>,
    also: &[(String, Option<String>)],
) -> aidaemon_core::card::AgentStepKind {
    use aidaemon_core::card::AgentStepKind as Kind;
    #[derive(PartialEq)]
    enum Does {
        Read,
        Search,
        Other,
    }
    let does = |program: &str, subcommand: Option<&str>| match (program, subcommand) {
        (
            "cat" | "head" | "tail" | "less" | "more" | "bat" | "nl" | "wc" | "ls" | "tree"
            | "stat" | "file" | "pwd",
            _,
        ) => Does::Read,
        ("grep" | "egrep" | "rg" | "ag" | "ack" | "find" | "fd", _) => Does::Search,
        ("git", Some("grep")) => Does::Search,
        ("git", Some("log" | "show" | "diff" | "status" | "blame")) => Does::Read,
        _ => Does::Other,
    };
    let Some(program) = program else {
        return Kind::Run;
    };
    let all: Vec<Does> = std::iter::once(does(program, subcommand))
        .chain(
            also.iter()
                .map(|(program, subcommand)| does(program, subcommand.as_deref())),
        )
        .collect();
    if all.contains(&Does::Other) {
        Kind::Run
    } else if all.contains(&Does::Search) {
        Kind::Search
    } else {
        Kind::Read
    }
}

impl StepTool {
    /// What kind of step it is: what a client draws the run's mark by.
    pub fn kind(&self) -> aidaemon_core::card::AgentStepKind {
        use aidaemon_core::card::AgentStepKind as Kind;
        match self {
            Self::Read { .. } => Kind::Read,
            Self::Search { .. } => Kind::Search,
            Self::Edit { .. } => Kind::Edit,
            Self::Run {
                program,
                subcommand,
                also,
            } => run_kind(program.as_deref(), subcommand.as_deref(), also),
            Self::Fetch { .. } => Kind::Fetch,
            Self::Delegate { .. } => Kind::Delegate,
            Self::Plan => Kind::Plan,
            // Messaging another agent can resume it, but what the owner
            // sees is talk; only starting another agent's work hands off.
            Self::Other { name } if coordination_tool(name) == Some("delegate_cli") => {
                Kind::HandOff
            }
            Self::Other { name } if is_coordination_tool(name) => Kind::Coordinate,
            Self::Other { .. } => Kind::Other,
        }
    }

    /// The step in a few plain words for the owner: "Reading state.rs",
    /// "Running cargo". A path shows its file name only.
    pub fn words(&self) -> String {
        let named = |verb: &str, what: &Option<String>| match what {
            Some(what) if !what.trim().is_empty() => format!("{verb} {}", file_name(what)),
            _ => verb.to_string(),
        };
        match self {
            Self::Read { path } => named("Reading", path),
            Self::Search { pattern: Some(p) } if !p.trim().is_empty() => {
                format!("Searching for “{}”", shorten(p, 40))
            }
            Self::Search { .. } => "Searching files".into(),
            Self::Edit { path } => named("Editing", path),
            // Every program its command line runs, not only the first (a
            // `sed … && cargo doc` spends its time in cargo).
            Self::Run { program, also, .. } => {
                let mut names: Vec<String> = Vec::new();
                let programs = program
                    .iter()
                    .map(String::as_str)
                    .chain(also.iter().map(|(program, _)| program.as_str()));
                for name in programs.map(file_name) {
                    if !name.trim().is_empty() && !names.contains(&name) {
                        names.push(name);
                    }
                }
                match names.as_slice() {
                    [] => "Running".to_string(),
                    [one] => format!("Running {one}"),
                    [first, second] => format!("Running {first} and {second}"),
                    [first, second, rest @ ..] => {
                        format!("Running {first}, {second} +{} more", rest.len())
                    }
                }
            }
            Self::Fetch { host: Some(h) } if !h.is_empty() => format!("Looking at {h}"),
            Self::Fetch { .. } => "Looking things up online".into(),
            Self::Delegate { what: Some(w) } if !w.trim().is_empty() => {
                format!("Asking a helper: {}", shorten(w, 50))
            }
            Self::Delegate { .. } => "Asking a helper".into(),
            Self::Plan => "Updating its plan".into(),
            Self::Other { name } => {
                coordination_words(name).map_or_else(|| format!("Using {name}"), str::to_string)
            }
        }
    }
}

impl AgentEvent {
    /// Its stored form: a kind and a JSON body.
    pub fn to_record(&self) -> (&'static str, Value) {
        match self {
            Self::Session {
                id,
                model,
                resumable,
            } => (
                "session",
                json!({"id": id, "model": model, "resumable": resumable}),
            ),
            Self::Step(step) => (
                "step",
                json!({
                    "id": step.id,
                    "parent": step.parent,
                    "tool": tool_record(&step.tool),
                    "words": step.tool.words(),
                }),
            ),
            Self::StepEnded { id, failed } => ("step_ended", json!({"id": id, "failed": failed})),
            Self::Plan(items) => (
                "plan",
                json!(
                    items
                        .iter()
                        .map(|item| json!({
                            "text": item.text,
                            "status": match item.status {
                                PlanStatus::Pending => "pending",
                                PlanStatus::InProgress => "in_progress",
                                PlanStatus::Done => "done",
                            },
                        }))
                        .collect::<Vec<_>>()
                ),
            ),
            Self::Usage {
                input_tokens,
                cached_input_tokens,
                output_tokens,
                cost_usd,
            } => (
                "usage",
                json!({
                    "input_tokens": input_tokens,
                    "cached_input_tokens": cached_input_tokens,
                    "output_tokens": output_tokens,
                    "cost_usd": cost_usd,
                }),
            ),
            Self::Said { text } => ("said", json!({"text": text})),
            Self::Background(work) => (
                "background",
                json!(
                    work.iter()
                        .map(|work| json!({
                            "id": work.id,
                            "what": work.what,
                            "since_ms": work.since_ms,
                        }))
                        .collect::<Vec<_>>()
                ),
            ),
            Self::BackgroundStep { work, step } => {
                ("background_step", json!({"work": work, "step": step}))
            }
            Self::InputTaken => ("input_taken", json!({})),
            Self::TurnEnded { failed } => ("turn_ended", json!({"failed": failed})),
            Self::Reported { text, report } => (
                "reported",
                json!({"text": text, "report": report.as_ref().map(crate::Report::to_value)}),
            ),
        }
    }
}

fn tool_record(tool: &StepTool) -> Value {
    match tool {
        StepTool::Read { path } => json!({"kind": "read", "path": path}),
        StepTool::Search { pattern } => json!({"kind": "search", "pattern": pattern}),
        StepTool::Edit { path } => json!({"kind": "edit", "path": path}),
        StepTool::Run {
            program,
            subcommand,
            also,
        } => {
            let mut record = json!({"kind": "run", "program": program});
            if let Some(subcommand) = subcommand {
                record["subcommand"] = json!(subcommand);
            }
            if !also.is_empty() {
                record["also"] = also
                    .iter()
                    .map(|(program, subcommand)| match subcommand {
                        Some(subcommand) => json!({"program": program, "subcommand": subcommand}),
                        None => json!({"program": program}),
                    })
                    .collect();
            }
            record
        }
        StepTool::Fetch { host } => json!({"kind": "fetch", "host": host}),
        StepTool::Delegate { what } => json!({"kind": "delegate", "what": what}),
        StepTool::Plan => json!({"kind": "plan"}),
        StepTool::Other { name } => json!({"kind": "other", "name": name}),
    }
}

/// Whether `name` is a tool of the daemon's own coordination server
/// ([`crate::peer`]), as an agent spells it: such a step is the agents
/// working together, not routine work.
pub fn is_coordination_tool(name: &str) -> bool {
    coordination_words(name).is_some()
}

/// Whether `name` is the daemon's own coordination tool that starts or
/// continues another agent's run (`delegate_cli`, `message_peer`): the
/// daemon records each such run itself (a `peer_run` record naming its
/// agent and run), so the call is the same hand-off said twice. Exact
/// tool-call protocol names of the daemon's own server.
pub fn is_hand_off_tool(name: &str) -> bool {
    matches!(
        coordination_tool(name),
        Some("delegate_cli" | "message_peer")
    )
}

/// The daemon's own coordination tool `name` calls, by the tool's name as
/// each agent spells an MCP tool: `mcp__<server>__<tool>` (Claude Code),
/// `<server>.<tool>` (Codex) and `mcp_<server>_<tool>` (Antigravity).
fn coordination_tool(name: &str) -> Option<&str> {
    let server = crate::peer::COORD_MCP_SERVER_NAME;
    [
        format!("mcp__{server}__"),
        format!("{server}."),
        format!("mcp_{server}_"),
    ]
    .iter()
    .find_map(|prefix| name.strip_prefix(prefix.as_str()))
}

/// A call to the daemon's own coordination tools ([`crate::peer`]) in
/// plain words, by the tool's name as each agent spells an MCP tool:
/// `mcp__<server>__<tool>` (Claude Code), `<server>.<tool>` (Codex) and
/// `mcp_<server>_<tool>` (Antigravity). Exact tool-call protocol names of
/// the daemon's own server, never prose.
fn coordination_words(name: &str) -> Option<&'static str> {
    Some(match coordination_tool(name)? {
        "list_peers" => "Looking at the other agents",
        "delegate_cli" => "Handing work to another agent",
        "message_peer" => "Messaging another agent",
        "check_peer" => "Checking on another agent",
        "cancel_peer" => "Stopping another agent",
        "post_board" => "Posting to the agents' board",
        "read_board" => "Reading the agents' board",
        "send_file" => "Sending you a file",
        "ask_owner" => "Asking you a question",
        "list_conversations" => "Looking at your other conversations",
        _ => return None,
    })
}

/// A path's last component.
fn file_name(path: &str) -> String {
    let trimmed = path.trim_end_matches(['/', '\\']);
    trimmed
        .rsplit(['/', '\\'])
        .next()
        .filter(|name| !name.is_empty())
        .unwrap_or(trimmed)
        .to_string()
}

fn shorten(text: &str, max: usize) -> String {
    let text = text.trim();
    if text.chars().count() <= max {
        return text.to_string();
    }
    let cut: String = text.chars().take(max).collect();
    format!("{cut}…")
}

/// The program a command line runs: the first command of its chain
/// (`&&`, `||`, `;`, `|`) that does work, past setup commands that only
/// change the shell (`cd`, `export`, `source`, ...) and variable
/// assignments, as a file name. Machine format (a shell command line),
/// tokenized; the rest of the line is never kept.
pub fn program_of(command: &str) -> Option<String> {
    command_key(command).0
}

/// Whether `word` is a safe subcommand identifier (short ASCII lowercase word
/// with only letters, `_` or `-`, never flags, paths, URLs, digits or secrets).
fn is_safe_subcommand(word: &str) -> bool {
    let bytes = word.as_bytes();
    (2..=24).contains(&bytes.len())
        && bytes[0].is_ascii_lowercase()
        && bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || *b == b'-' || *b == b'_')
}

/// The program and optional safe subcommand word a command line runs (for
/// example `("cargo", Some("test"))`, `("npm", Some("test"))`, or
/// `("pytest", None)`). Machine format (a shell command line), tokenized;
/// flags, paths, URLs, assignments, and arbitrary arguments are never kept.
pub fn command_key(command: &str) -> (Option<String>, Option<String>) {
    let (keys, setup) = scan_command(command, false);
    match keys.into_iter().next() {
        Some((program, subcommand)) => (Some(program), subcommand),
        // Only setup commands: say the first.
        None => (setup, None),
    }
}

/// Every command a command line runs, in order, each as [`command_key`]
/// reads one (`git status && python3 -m unittest` runs `git status` and
/// `python3`). Setup builtins (`cd`, `export`) are left out.
pub fn command_keys(command: &str) -> Vec<(String, Option<String>)> {
    scan_command(command, true).0
}

/// The commands `command` runs (only the first unless `all`), and the first
/// setup builtin it names.
fn scan_command(command: &str, all: bool) -> (Vec<(String, Option<String>)>, Option<String>) {
    // A line break separates commands as `;` does; a here-document's body
    // is data, not commands (machine format: shell grammar).
    if command.contains('\n') {
        let mut keys = Vec::new();
        let mut first = None;
        for line in command_lines(command) {
            let (line_keys, line_setup) = scan_command(&line, all);
            if first.is_none() {
                first = line_setup;
            }
            if !all && !line_keys.is_empty() {
                return (line_keys, first);
            }
            keys.extend(line_keys);
        }
        return (keys, first);
    }
    // Shell builtins that set up the next command rather than do the work
    // (a machine format: command words).
    const SETUP: &[&str] = &[
        "cd", "pushd", "popd", "export", "unset", "set", "source", ".", "alias", "umask",
    ];
    // Shells that only run the command line they are given (`zsh -lc
    // '...'`, as Codex wraps every command): machine format, command words.
    const SHELLS: &[&str] = &["sh", "bash", "zsh", "dash", "ksh", "fish"];
    let words = shell_words::split(command).unwrap_or_else(|_| {
        command
            .split_whitespace()
            .map(str::to_string)
            .collect::<Vec<_>>()
    });
    if let [shell, flags, inner, ..] = words.as_slice()
        && SHELLS.contains(&file_name(shell).as_str())
        && flags.starts_with('-')
        && flags.contains('c')
    {
        let (inner_keys, inner_setup) = scan_command(inner, all);
        if !inner_keys.is_empty() {
            return (inner_keys, inner_setup);
        }
    }
    // Shell grammar words (a machine format): a compound command's header
    // (`for f in a b`, `while cond`, `if cond`) runs no work of its own up
    // to its separator; a body or branch word (`do`, `then`, `{`) comes
    // before the command that does.
    const HEADERS: &[&str] = &["for", "while", "until", "if", "elif", "case", "select"];
    const LEADS: &[&str] = &["do", "then", "else", "{", "(", "!", "time"];
    let mut first: Option<String> = None;
    let mut keys: Vec<(String, Option<String>)> = Vec::new();
    let mut at_start = true;
    let mut in_header = false;
    for (idx, raw_word) in words.iter().enumerate() {
        // A separator glued to a word (`cd x;`) ends its command too.
        let (word, ends) = match raw_word.strip_suffix(';') {
            Some(stripped) => (stripped.to_string(), true),
            None => (raw_word.clone(), false),
        };
        // A subshell's parentheses glued to its words (`(cd x && make)`).
        let word = word
            .trim_start_matches('(')
            .trim_end_matches(')')
            .to_string();
        if matches!(word.as_str(), "&&" | "||" | ";" | "|" | "&") {
            at_start = true;
            in_header = false;
            continue;
        }
        if in_header {
            if ends {
                in_header = false;
                at_start = true;
            }
            continue;
        }
        if at_start && HEADERS.contains(&word.as_str()) {
            in_header = !ends;
            continue;
        }
        if at_start && LEADS.contains(&word.as_str()) {
            continue;
        }
        if at_start && !word.is_empty() {
            let assignment = word
                .split_once('=')
                .is_some_and(|(name, _)| !name.is_empty() && !name.contains('/'));
            if !assignment {
                at_start = false;
                let name = file_name(&word);
                if !SETUP.contains(&name.as_str()) {
                    if name.is_empty() {
                        continue;
                    }
                    let subcommand = if ends {
                        None
                    } else {
                        extract_subcommand(&name, &words[idx + 1..])
                    };
                    keys.push((name, subcommand));
                    if !all {
                        return (keys, first);
                    }
                } else {
                    first.get_or_insert(name);
                }
            }
        }
        if ends {
            at_start = true;
        }
    }
    (keys, first.filter(|name| !name.is_empty()))
}

/// A program and the subcommand [`command_key`] read, as a person reads
/// the command: "cargo test", "python3 -m pytest", "pytest".
pub fn command_words(program: &str, subcommand: Option<&str>) -> String {
    match subcommand {
        Some(module) if program.starts_with("python") => format!("{program} -m {module}"),
        Some(sub) => format!("{program} {sub}"),
        None => program.to_string(),
    }
}

/// A multi-line command line's lines that hold commands: each line, past
/// the body of any here-document (`<<EOF`, `<<'EOF'`, `<<-EOF`) up to its
/// closing word. Machine format: shell grammar.
fn command_lines(command: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut closing: Option<String> = None;
    for line in command.lines() {
        if let Some(word) = &closing {
            if line.trim() == word {
                closing = None;
            }
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }
        lines.push(line.to_string());
        if let Some(at) = line.find("<<")
            && !line[at..].starts_with("<<<")
        {
            let word: String = line[at + 2..]
                .trim_start_matches('-')
                .trim_start()
                .trim_start_matches(['\'', '"'])
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !word.is_empty() {
                closing = Some(word);
            }
        }
    }
    lines
}

/// Extract a safe subcommand word from the tokens following `program`, stopping
/// at command separators. For package script runners (`npm`/`pnpm`/`yarn`/`bun`)
/// followed by `run <script>`, returns the script word when safe.
fn extract_subcommand(program: &str, rest: &[String]) -> Option<String> {
    let next = rest.first()?.as_str();
    let next = next.trim_end_matches([';', ')']);
    // `python3 -m pytest`: the module it runs is what it does.
    if next == "-m"
        && program.starts_with("python")
        && let Some(module) = rest.get(1).map(|s| s.trim_end_matches([';', ')']))
        && is_safe_subcommand(module)
    {
        return Some(module.to_string());
    }
    if matches!(next, "" | "&&" | "||" | ";" | "|" | "&") || next.starts_with('-') {
        return None;
    }
    if !is_safe_subcommand(next) {
        return None;
    }
    if matches!(program, "npm" | "pnpm" | "yarn" | "bun")
        && next == "run"
        && let Some(script) = rest.get(1).map(|s| s.trim_end_matches([';', ')']))
        && is_safe_subcommand(script)
    {
        return Some(format!("run {script}"));
    }
    Some(next.to_string())
}

impl StepTool {
    /// Construct [`StepTool::Run`] from a command line, keeping only its safe
    /// program and optional subcommand word.
    pub fn run(command: Option<&str>) -> Self {
        let (program, subcommand) = command.map(command_key).unwrap_or((None, None));
        let also = match (command, &program) {
            (Some(command), Some(_)) => command_keys(command).into_iter().skip(1).collect(),
            _ => Vec::new(),
        };
        Self::Run {
            program,
            subcommand,
            also,
        }
    }
}

/// A URL's host. Machine format (a URL).
pub fn host_of(url: &str) -> Option<String> {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let host = rest.split(['/', '?', '#']).next()?;
    let host = host.rsplit('@').next()?;
    (!host.is_empty()).then(|| host.to_string())
}

/// A final message as [`AgentEvent::Reported`]: its report when the
/// whole text is one ([`crate::Report::from_text`]), and then the report's
/// summary as its text rather than the JSON.
pub(crate) fn reported_text(text: &str) -> AgentEvent {
    let report = crate::Report::from_text(text);
    let text = match &report {
        Some(report) => report.summary.clone(),
        None => text.trim().to_string(),
    };
    AgentEvent::Reported { text, report }
}

pub(crate) fn text(value: &Value, pointer: &str) -> Option<String> {
    value
        .pointer(pointer)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_command_lines_step_names_every_program_it_runs() {
        let words = |line: &str| super::StepTool::run(Some(line)).words();
        assert_eq!(words("cargo test -q"), "Running cargo");
        assert_eq!(
            words("sed -n 1p a.rs && cargo doc --no-deps"),
            "Running sed and cargo"
        );
        assert_eq!(words("git status; git diff"), "Running git");
    }

    #[test]
    fn a_multi_line_command_runs_each_line_past_a_here_document() {
        let command = "cat > tokens.py <<'EOF'\ndef tokenize(text):\n    return text.split()\nEOF\npython3 -m pytest -q 2>&1 | tail -5";
        assert_eq!(
            command_keys(command),
            vec![
                ("cat".to_string(), None),
                ("python3".to_string(), Some("pytest".to_string())),
                ("tail".to_string(), None),
            ]
        );
        assert_eq!(
            command_key("python3 -m pytest -q").1.as_deref(),
            Some("pytest")
        );
    }

    use super::*;

    #[test]
    fn every_coordination_tool_reads_in_words() {
        let server = crate::peer::COORD_MCP_SERVER_NAME;
        for tool in crate::peer::COORD_TOOL_NAMES {
            assert!(
                coordination_words(&format!("mcp__{server}__{tool}")).is_some(),
                "{tool} has no words for the run's steps"
            );
        }
    }

    #[test]
    fn a_steps_kind_comes_from_its_typed_tool() {
        use aidaemon_core::card::AgentStepKind as Kind;
        let other = |name: &str| StepTool::Other { name: name.into() }.kind();
        assert_eq!(other("mcp__aidaemon_peers__message_peer"), Kind::Coordinate);
        assert_eq!(other("aidaemon_peers.read_board"), Kind::Coordinate);
        assert_eq!(other("mcp_aidaemon_peers_delegate_cli"), Kind::HandOff);
        assert_eq!(other("mcp__synthetic__lookup"), Kind::Other);
        assert_eq!(StepTool::Edit { path: None }.kind(), Kind::Edit);
        assert_eq!(StepTool::run(Some("cargo test")).kind(), Kind::Run);
        // A shell step that only reads or searches shows as that.
        assert_eq!(StepTool::run(Some("cat src/state.rs")).kind(), Kind::Read);
        assert_eq!(
            StepTool::run(Some("grep -rn TODO src")).kind(),
            Kind::Search
        );
        assert_eq!(
            StepTool::run(Some("ls src && rg area")).kind(),
            Kind::Search
        );
        assert_eq!(StepTool::run(Some("git diff --stat")).kind(), Kind::Read);
        assert_eq!(
            StepTool::run(Some("cat a.txt && cargo test")).kind(),
            Kind::Run
        );
    }

    #[test]
    fn calls_to_the_coordination_tools_read_as_plain_words_for_every_agent() {
        let words = |name: &str| StepTool::Other { name: name.into() }.words();
        for name in [
            "mcp__aidaemon_peers__delegate_cli",
            "aidaemon_peers.delegate_cli",
            "mcp_aidaemon_peers_delegate_cli",
        ] {
            assert_eq!(words(name), "Handing work to another agent", "{name}");
        }
        assert_eq!(
            words("mcp_aidaemon_peers_read_board"),
            "Reading the agents' board"
        );
        // Another server's tool, or one the server does not serve, keeps its name.
        assert_eq!(
            words("mcp__synthetic__lookup"),
            "Using mcp__synthetic__lookup"
        );
        assert_eq!(
            words("mcp_aidaemon_peers_run_shell"),
            "Using mcp_aidaemon_peers_run_shell"
        );
    }

    #[test]
    fn a_command_keeps_only_its_program() {
        assert_eq!(program_of("cargo test -q").as_deref(), Some("cargo"));
        assert_eq!(
            program_of("TOKEN=secret /usr/bin/curl -H 'x: y' https://h").as_deref(),
            Some("curl")
        );
        assert_eq!(program_of("   "), None);
        assert_eq!(
            program_of("cd /w/synthetic && python3 -c 'print(1)'").as_deref(),
            Some("python3")
        );
        assert_eq!(
            program_of("cd /w/x; export A=1; cargo test").as_deref(),
            Some("cargo")
        );
        assert_eq!(program_of("cd /w/x").as_deref(), Some("cd"));
        assert_eq!(
            program_of("/bin/zsh -lc 'cd /w/x && pytest -q'").as_deref(),
            Some("pytest")
        );
        assert_eq!(program_of("bash script.sh").as_deref(), Some("bash"));
        assert_eq!(
            program_of("for f in a.py b.py; do python3 \"$f\"; done").as_deref(),
            Some("python3")
        );
        assert_eq!(
            program_of("if [ -f x ]; then pytest -q; fi").as_deref(),
            Some("pytest")
        );
        assert_eq!(
            program_of("while true; do sleep 1; done").as_deref(),
            Some("sleep")
        );
        assert_eq!(
            program_of("(cd /w/x && make test)").as_deref(),
            Some("make")
        );
        assert_eq!(
            StepTool::run(Some("git push origin HEAD")).words(),
            "Running git"
        );
        assert_eq!(
            command_key("cargo test -q"),
            (Some("cargo".into()), Some("test".into()))
        );
        assert_eq!(
            command_key("cargo clippy --all-features"),
            (Some("cargo".into()), Some("clippy".into()))
        );
        assert_eq!(
            command_key("npm run build"),
            (Some("npm".into()), Some("run build".into()))
        );
        assert_eq!(
            command_key("pytest -q tests/test_a.py"),
            (Some("pytest".into()), None)
        );
        // Secrets, flags, paths, and tokens are never captured as subcommands.
        assert_eq!(
            command_key("curl https://secret.example/token123"),
            (Some("curl".into()), None)
        );
        assert_eq!(
            command_key("python3 /tmp/script.py"),
            (Some("python3".into()), None)
        );
    }

    #[test]
    fn a_path_shows_its_file_name_and_a_url_its_host() {
        assert_eq!(
            StepTool::Edit {
                path: Some("/w/synthetic/src/state.rs".into())
            }
            .words(),
            "Editing state.rs"
        );
        assert_eq!(
            host_of("https://user:pw@docs.example.com/a?b").as_deref(),
            Some("docs.example.com")
        );
    }
}

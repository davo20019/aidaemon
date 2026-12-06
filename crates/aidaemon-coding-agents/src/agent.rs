//! The contract every coding agent implements, and what a launch is made of.

use std::any::Any;
use std::sync::Arc;

use async_trait::async_trait;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader};
use tokio::process::ChildStdin;

use crate::{ActionJudge, PermissionMode};

/// A coding agent the embedding agent can hand work to.
pub trait CodingAgent: Send + Sync {
    /// Its name in plain words ("Claude Code").
    fn name(&self) -> &str;

    /// The mark a client shows for it: the id of its maker's model
    /// provider ("anthropic", "openai", "gemini"), which clients draw as
    /// that provider's logo, or its own ("opencode") when it has no one
    /// maker's models. `None`: a generic agent mark.
    fn mark(&self) -> Option<&str> {
        None
    }

    /// Whether the program a launch runs (its file name: `claude`,
    /// `codex.exe`) is this agent.
    fn launches(&self, program: &str) -> bool;

    /// The modes it can run in, safest first.
    fn modes(&self) -> &[PermissionMode];

    /// Its mode when its owner chose none: checked when it can be; `None`
    /// keeps it from running delegated work until the owner picks one.
    fn default_mode(&self) -> Option<PermissionMode> {
        self.modes()
            .contains(&PermissionMode::Checked)
            .then_some(PermissionMode::Checked)
    }

    /// Why some modes are not offered, in plain words; empty when all are.
    fn note(&self) -> &str {
        ""
    }

    /// How to find and launch it on a machine that has it installed.
    fn discovery(&self) -> Option<Discovery> {
        None
    }

    /// The arguments a launch the owner stored may carry: options that
    /// change what it may do are absent. `None`: none are checked.
    fn launch_arguments(&self) -> Option<LaunchArguments> {
        None
    }

    /// Whether it can run in `mode` for a run of this shape here
    /// (`can_host`: its approval requests can be answered).
    fn can_run(&self, mode: PermissionMode, read_only: bool, can_host: bool) -> bool;

    /// Shape `launch` for `request` and say how the run goes (`Err`: it
    /// cannot run as asked, in words for the owner).
    fn prepare(&self, request: &RunRequest<'_>, launch: &mut Launch) -> Result<Plan, String>;

    /// Whose account it works with, in plain words for its owner ("your
    /// Claude Code sign-in"): its own, never the embedding agent's
    /// providers. Empty when it is not known.
    fn account(&self) -> &str {
        ""
    }

    /// The ways the owner can have it sign in besides its own saved
    /// sign-in ([`crate::SignInMethod::Own`], always offered). Empty: only
    /// its own.
    fn sign_ins(&self) -> &[crate::SignInMethod] {
        &[]
    }

    /// How it signs in when the owner has not chosen explicitly.
    /// Defaults to [`crate::SignInMethod::Own`].
    fn default_sign_in(&self) -> crate::SignInMethod {
        crate::SignInMethod::Own
    }

    /// Whether the embedding agent may hand it work on `sign_in` (its
    /// maker's terms). Defaults to allowed; work the owner drives directly
    /// is never refused by it.
    fn delegation(&self, sign_in: crate::SignInMethod) -> crate::Delegation {
        let _ = sign_in;
        crate::Delegation::Allowed
    }

    /// A word about running it on its own sign-in, when there is one to
    /// say (shown while that is the choice): its delegation note there.
    fn sign_in_note(&self) -> Option<crate::SignInNote> {
        self.delegation(crate::SignInMethod::Own).note()
    }

    /// What `sign_in` adds to its launch, for a run and for its readiness
    /// check alike (`Err`: it can't sign in that way, in words for the
    /// owner). Its own sign-in adds nothing.
    fn signed_in(&self, sign_in: &crate::SignIn) -> Result<crate::SignedIn, String> {
        match sign_in {
            crate::SignIn::Own => Ok(crate::SignedIn::default()),
            other => Err(format!(
                "{} can't sign in with {}",
                self.name(),
                other.method().as_str()
            )),
        }
    }

    /// Whether a run can be given a model ([`RunRequest::model`]): its
    /// launch or its protocol sets one. `false`: it runs on its own.
    fn takes_model(&self) -> bool {
        false
    }

    /// Whether a run can continue a session it started earlier
    /// ([`RunRequest::resume`]), keeping what it learned there. `false`:
    /// every run starts a new one.
    fn resumes(&self) -> bool {
        false
    }

    /// How to ask it which models it offers, when its readiness check does
    /// not say (an ACP session's does). `None`: it cannot be asked.
    fn model_listing(&self) -> Option<crate::ModelListing> {
        None
    }

    /// What `sign_in` adds to its launch when another agent hands it the
    /// work (not the owner's own prompts, passed through). The same as
    /// [`Self::signed_in`] unless the agent holds several sign-ins and some
    /// have terms that bar a hand-off: those it leaves out here.
    fn signed_in_delegated(&self, sign_in: &crate::SignIn) -> Result<crate::SignedIn, String> {
        self.signed_in(sign_in)
    }

    /// How to ask whether it can do work now (signed in, served by its
    /// provider), without a task. `None`: it cannot be asked.
    fn readiness_probe(&self) -> Option<crate::Probe> {
        None
    }

    /// How to ask whether its account is out of usage, and until when,
    /// after a run of it fails. `None`: it cannot be asked.
    fn usage_check(&self) -> Option<crate::UsageCheck> {
        None
    }

    /// How to read how much of each usage window its account has left,
    /// for the owner to see, on `sign_in`. `None`: it cannot be read (or
    /// that sign-in has no plan windows, as an API key's does not).
    fn usage_readout(&self, sign_in: crate::SignInMethod) -> Option<crate::UsageReadout> {
        let _ = sign_in;
        None
    }

    /// The actions its own permission check refused, from the record it
    /// writes at the end of a run (`stdout` is its whole output, as the
    /// embedding agent reads it). Empty when it keeps none.
    fn refused_actions(&self, _stdout: &str) -> Vec<String> {
        Vec::new()
    }

    /// What one output line (as the embedding agent reads it: after its
    /// host, if it has one) says the agent did ([`crate::AgentEvent`]),
    /// read from its protocol's typed fields. Empty when it says nothing,
    /// or this agent's output has no structure to read.
    fn read_events(&self, _line: &str) -> Vec<crate::AgentEvent> {
        Vec::new()
    }

    /// Its protocol reports each step it takes ([`Self::read_events`]
    /// reads them): what it is doing comes from those, never from how
    /// much it printed, even before its first step.
    fn reports_steps(&self) -> bool {
        false
    }

    /// Its final message can be held to the report schema
    /// ([`RunRequest::report`]): it ends with a [`crate::Report`].
    fn reports_in_fields(&self) -> bool {
        false
    }
}

/// A host-owned stdio MCP server explicitly injected into a coding agent run
/// (for example, a scoped peer-coordination server).
///
/// Unlike user-configured MCP servers—which confined modes strip—endpoints
/// carried here are authorized and managed by the embedding host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpEndpoint {
    /// Server identifier as seen by the coding agent (e.g. `aidaemon_peers`).
    pub name: String,
    /// Executable path or name launched by the coding agent over stdio.
    pub command: String,
    /// Arguments passed to `command`.
    pub args: Vec<String>,
    /// Environment variables passed exclusively to this MCP server process.
    pub env: Vec<(String, String)>,
}

/// One run, as the embedding agent asks for it.
#[derive(Debug, Clone, Copy)]
pub struct RunRequest<'a> {
    /// Its mode (the owner's choice for this agent).
    pub mode: PermissionMode,
    /// Whether the embedding agent enforces the mode on this run; when it
    /// does not (a run outside its checks), only the launch's basics are
    /// set.
    pub enforce: bool,
    /// The run may only read.
    pub read_only: bool,
    /// The folder it works in.
    pub working_dir: Option<&'a str>,
    /// The paths it may read and write (the working folder among them).
    pub read_paths: &'a [String],
    pub write_paths: &'a [String],
    /// Its approval requests can be answered: a judge is at hand and the
    /// process runs where its stdin can stay open.
    pub can_host: bool,
    /// Its stdin can stay open for a host (a local process), judge or not.
    pub stdin_open: bool,
    /// The model the owner chose for it (an id it knows); `None`: its own
    /// default. Only an agent that [`CodingAgent::takes_model`] uses it.
    pub model: Option<&'a str>,
    /// A level supported by the selected model; None keeps the agent default.
    pub effort: Option<&'a str>,
    /// Hold its final message to the report schema ([`crate::report`])
    /// where it can be ([`CodingAgent::reports_in_fields`]).
    pub report: bool,
    /// The agent's own id for a session an earlier run of it started (the
    /// one its [`crate::AgentEvent::Session`] reported), to continue with
    /// what it learned there; `None`: a new session. Only an agent that
    /// [`CodingAgent::resumes`] takes it.
    pub resume: Option<&'a str>,
    /// Host-owned MCP servers injected for this run (e.g. peer coordination).
    pub mcp_servers: &'a [McpEndpoint],
}

/// `Err`, in words for the owner, when `request` asks `agent` to continue
/// an earlier session and it cannot.
pub(crate) fn refuse_resume(
    agent: &(impl CodingAgent + ?Sized),
    request: &RunRequest<'_>,
) -> Result<(), String> {
    if request.resume.is_some() && !agent.resumes() {
        return Err(format!(
            "{} can't continue an earlier session: each of its runs starts a new one",
            agent.name()
        ));
    }
    Ok(())
}

/// Set `flag` (or one of its `aliases`) to `value` among the agent's own
/// arguments (`args[start..]`): any value the launch already gives it, as
/// `--flag value` or `--flag=value`, is replaced.
pub(crate) fn set_option(
    args: &mut Vec<String>,
    start: usize,
    flag: &str,
    aliases: &[&str],
    value: &str,
) {
    let named = |arg: &str| arg == flag || aliases.contains(&arg);
    let mut index = start.min(args.len());
    while index < args.len() {
        let arg = args[index].as_str();
        // `--flag=value` (a machine format: the argument's own syntax).
        let joined = arg
            .split_once('=')
            .is_some_and(|(name, _)| name.starts_with("--") && named(name));
        if named(arg) {
            let end = (index + 2).min(args.len());
            args.drain(index..end);
        } else if joined {
            args.remove(index);
        } else {
            index += 1;
        }
    }
    args.push(flag.to_string());
    args.push(value.to_string());
}

/// A launch's arguments: `args[start..]` are the agent's own; what precedes
/// them is a launcher's (`env FOO=1 codex ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launch {
    pub args: Vec<String>,
    pub start: usize,
}

/// Where the task goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptPlacement {
    /// As the last argument.
    LastArgument,
    /// The host sends it on stdin, which stays open for its answers.
    Host,
}

/// How a prepared run goes.
pub struct Plan {
    pub prompt: PromptPlacement,
    /// Variables to set, and to remove, in its environment.
    pub env: Vec<(String, String)>,
    pub env_remove: Vec<String>,
    /// Answers its approval requests, once it is running.
    pub host: Option<Box<dyn HostStarter>>,
    /// Kept until the run is over (a folder made for it, ...).
    pub keep_alive: Option<Box<dyn Any + Send>>,
    /// The agent keeps this run's session where a later run can continue
    /// it ([`RunRequest::resume`]): `false` for a run whose session is
    /// thrown away at its end, or an agent that can't continue one.
    pub keeps_session: bool,
}

impl Plan {
    /// The task as its last argument; nothing else.
    pub fn plain() -> Self {
        Self {
            prompt: PromptPlacement::LastArgument,
            env: Vec::new(),
            env_remove: Vec::new(),
            host: None,
            keep_alive: None,
            keeps_session: false,
        }
    }
}

/// Starts a run's host once its process is running: it sends `prompt` (the
/// task) on stdin as its agent reads it.
#[async_trait]
pub trait HostStarter: Send {
    async fn start(
        self: Box<Self>,
        stdin: ChildStdin,
        judge: Arc<dyn ActionJudge>,
        prompt: &str,
    ) -> Arc<dyn AgentHost>;
}

/// Answers one running agent's approval requests and reads its output.
#[async_trait]
pub trait AgentHost: Send + Sync {
    /// Handle one stdout line; returns the lines the embedding agent reads
    /// in its place (the line itself, a translation of it, or none). A
    /// request is answered in its own task, so output keeps being read
    /// while the judge decides.
    async fn on_line(&self, line: &str) -> Vec<String>;

    /// Observe one stderr line from the running agent process. Default is a
    /// no-op for hosts that read only stdout.
    fn on_stderr_line(&self, _line: &str) {}

    /// What it answered so far.
    fn answers(&self) -> HostAnswers;

    /// Whether the agent's work ended unfinished although its process may
    /// exit 0 (its turn failed, or never started).
    fn unfinished(&self) -> bool {
        false
    }

    /// Whether the agent's turn ended finished, as its protocol typed it
    /// (ACP's `end_turn`): the host closes it then, so an error exit after
    /// that is how its program shut down, not how its work went.
    fn completed(&self) -> bool {
        false
    }

    /// The error the agent's protocol answered with when it refused a
    /// request the host made (ACP: an `error` reply, such as a session it
    /// could not start), in the agent's own words: why its run failed.
    fn protocol_error(&self) -> Option<String> {
        None
    }

    /// A structured error the agent emitted out of band (for example,
    /// OpenCode's `ERROR` log line when a primary stream fails and its ACP
    /// server leaves `session/prompt` unanswered) that has persisted without
    /// any further protocol progress. When `Some`, the watcher stops the
    /// hung process and surfaces this error instead of waiting out the idle
    /// limit.
    fn stalled_error(&self) -> Option<String> {
        None
    }

    /// Whether this live host can accept mid-run notes while the agent works
    /// (for example Codex `turn/steer` or Claude Code `stream-json` user
    /// messages on stdin). `false` for agents whose protocol only takes a
    /// follow-up after the current turn ends.
    fn accepts_mid_run(&self) -> bool {
        false
    }

    /// Send a mid-run note to the running agent. `Ok(())` means the note was
    /// accepted by the running turn; `Err` explains why it could not be
    /// delivered (e.g. turn already finished or protocol does not support
    /// mid-run steering), so the caller can fall back to queuing a resumed
    /// follow-up.
    async fn send_note(&self, _note: &str) -> Result<(), String> {
        Err("this agent does not accept mid-run notes".to_string())
    }

    /// Ask the agent to stop its current turn cooperatively through its own
    /// protocol (for example ACP `session/cancel`, Codex `turn/interrupt`,
    /// or Claude Code's `interrupt` control request) before falling back to
    /// process termination. Default is a no-op for agents without a cancel
    /// message.
    async fn interrupt(&self) {}

    /// Stop the step it is running, which a safeguard refused after it
    /// began (an agent that asks nothing first runs its steps at once), and
    /// tell it why in `note`, so its run goes on without that step. `Err`
    /// when this agent's run can't go on after that (its stop ends the
    /// run): the caller stops the run instead.
    async fn refuse_running_step(&self, _note: &str) -> Result<(), String> {
        Err("this agent's run can't go on once its step is stopped".to_string())
    }

    /// Close its stdin: the agent exits.
    async fn close(&self);
}

/// What a host answered over a run, as the owner reads each action.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct HostAnswers {
    /// Actions the owner declined.
    pub declined: Vec<String>,
    /// Actions a safeguard refused, for an agent that does not report its
    /// own refusals.
    pub refused: Vec<String>,
}

/// How to find an agent and launch it by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Discovery {
    /// Its name among the embedding agent's tools.
    pub name: &'static str,
    /// The executable to look for.
    pub command: &'static str,
    /// Its default arguments.
    pub args: &'static [&'static str],
    pub description: &'static str,
}

/// The arguments a stored launch may carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchArguments {
    pub flags: &'static [&'static str],
    /// Options followed by a value.
    pub valued: &'static [&'static str],
    pub subcommands: &'static [&'static str],
}

impl LaunchArguments {
    /// The first of `args` (the agent's own) not on the list, if any.
    pub fn unlisted(&self, args: &[String]) -> Option<String> {
        let mut index = 0;
        while index < args.len() {
            let arg = args[index].as_str();
            index += 1;
            if !arg.starts_with('-') {
                if !self.subcommands.contains(&arg) {
                    return Some(arg.to_string());
                }
                continue;
            }
            let (name, inline_value) = match arg.split_once('=') {
                Some((name, _)) => (name, true),
                None => (arg, false),
            };
            if self.valued.contains(&name) {
                if !inline_value {
                    index += 1;
                }
            } else if inline_value || !self.flags.contains(&name) {
                return Some(arg.to_string());
            }
        }
        None
    }
}

/// The process's stdout, read by `host` and replaced by the lines it gives
/// back. Its stdin closes at the end.
pub fn read_through<R>(stdout: R, host: Arc<dyn AgentHost>) -> tokio::io::DuplexStream
where
    R: AsyncRead + Unpin + Send + 'static,
{
    let (mut writer, reader) = tokio::io::duplex(64 * 1024);
    tokio::spawn(async move {
        let mut lines = BufReader::new(stdout).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            for mut out in host.on_line(&line).await {
                out.push('\n');
                if writer.write_all(out.as_bytes()).await.is_err() {
                    return;
                }
            }
        }
        host.close().await;
    });
    reader
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stored_launch_may_carry_only_listed_arguments() {
        let list = LaunchArguments {
            flags: &["--json"],
            valued: &["--model"],
            subcommands: &["exec"],
        };
        let args = |values: &[&str]| values.iter().map(|v| v.to_string()).collect::<Vec<_>>();
        assert_eq!(
            list.unlisted(&args(&["exec", "--json", "--model", "m"])),
            None
        );
        assert_eq!(list.unlisted(&args(&["exec", "--model=m"])), None);
        assert_eq!(
            list.unlisted(&args(&["exec", "--full-auto"])),
            Some("--full-auto".to_string())
        );
        assert_eq!(
            list.unlisted(&args(&["exec", "--json=1"])),
            Some("--json=1".to_string())
        );
        assert_eq!(
            list.unlisted(&args(&["review"])),
            Some("review".to_string())
        );
    }

    #[test]
    fn a_chosen_option_replaces_any_the_launch_gives() {
        use super::set_option;
        let args = |list: &[&str]| list.iter().map(|a| a.to_string()).collect::<Vec<_>>();
        let mut launch = args(&[
            "env",
            "A=1",
            "codex",
            "exec",
            "-m",
            "old",
            "--model=older",
            "--json",
        ]);
        set_option(&mut launch, 3, "--model", &["-m"], "new");
        assert_eq!(
            launch,
            args(&["env", "A=1", "codex", "exec", "--json", "--model", "new"])
        );
        // A launcher's own arguments before `start` are left alone.
        let mut launch = args(&["--model", "launcher", "claude"]);
        set_option(&mut launch, 3, "--model", &[], "x");
        assert_eq!(
            launch,
            args(&["--model", "launcher", "claude", "--model", "x"])
        );
    }
}

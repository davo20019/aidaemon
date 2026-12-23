# Changelog: aidaemon SDK crates

All SDK crates (`crates/aidaemon-*`) share one version and are released together.
`aidaemon-node-protocol` and `aidaemon-node-sdk` are versioned separately.
The daemon (`aidaemon`) has its own version and changelog (`../CHANGELOG.md`) and pins these crates exactly.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). While 0.x, breaking
changes land only in a new minor version; the public-contract tier
(`aidaemon-core`, `aidaemon-sdk`, the `channel` module of `aidaemon-channels`, the
`aidaemon-memory` traits) is checked with `cargo-semver-checks`; the rest has no
stability promise.

## [Unreleased]

## [0.30.3] - 2026-12-23

### Added

- `aidaemon-core`: `Hook::continues_batch` and `Hook::skip_continuation` (both defaulted), for calls that carry on from earlier ones of their batch; `liveness` (`CallLiveness`), what a model call has shown of itself so far; `CardAction::Unlock`, `CardAction::only_a_phone_allows` and `CardAction::expires_at_ms`; `RunState::run_proposals`.
- `aidaemon-client-protocol` 1.95: unlocking the Mac for one task from the owner's phone, and setting it up. 1.94: the work's result apart from the reply's delivery.
- `aidaemon-tools` (outside the public-contract tier): `ToolCallMetadata::value` and `unconfirmed`, `ToolDispatchFacts::carries_checklist`.

### Fixed

- `aidaemon-tool-browser`: a click waits for the page it leads to; actions on a page name it on their receipts.

## [0.30.2] - 2026-12-14

### Added

- `aidaemon-client-protocol` 1.93: `list_folders` and `make_folder` commands with a `folders` result (`FolderListing`, `FolderItem`), so a client on another device can choose a folder on the daemon's computer. 1.92: `pair_headset` (a headset pairs by the code it shows). 1.91: headset devices and `start_voice`.
- `aidaemon-client-gateway`: `folders` (listing a folder, making one inside home; `make_folder` is the one rule both the gateway and the daemon use).
- `aidaemon-client-core`: `Client::list_folders`, `make_folder` and `can_browse_folders`; the VR room's model (`room`).
- `aidaemon-store-sqlite`: `prune_ended_runs`; checkpoints keep the transcript apart from the run state (`run_messages`, migration 4), writing only new messages.
- `aidaemon-core`: `canonical_json` and `text::split_ends`.
- `aidaemon-providers`: Meta Model API (`api.meta.ai`) in the catalog as `meta`.
- `aidaemon-providers`: `models::MODEL_FAMILIES`, one table of what is known about each model family (context window, vision, frontier), read by the runtime's context budgets, vision and trust tier and by computer use.
- `aidaemon-providers`: `ChatDialect` (`ToolChoices`, `ReasoningField`) says where a server's Chat Completions differ from OpenAI's; `OpenAiCompatibleBuilder::dialect` sets one for a server the catalog does not know. `catalog::entry_at` finds the entry for an address and `catalog::serves` tells whether an address is one entry's service.

### Changed

- `aidaemon-providers` (outside the public-contract tier): `CatalogEntry` has a `dialect` field and is `#[non_exhaustive]`, so later fields are not breaking; entries are only made in `CATALOG`.

## [0.30.1] - 2026-12-08

### Added

- `aidaemon-channels`: the hub can show an unanswered prompt in the owner's other private chats after a wait (approval cards and MCP elicitations); the first answer anywhere ends it and the other copies say where it was answered.
- `aidaemon-client-gateway`: counts its open client sockets so a card asked in the apps reaches the owner's chats at once when no app is connected.

### Fixed

- `aidaemon-events`: the run meter keeps time spent waiting for the owner out of the run's working minutes.

## [0.30.0] - 2026-12-07

### Changed (breaking)

- `aidaemon-channels`: `tasks::TaskRegistry` is no longer `UnwindSafe`: it now holds the turns waiting for a conversation's running turn and what runs a message left waiting (one turn at a time per conversation, whoever starts it).

### Added

- `aidaemon-mcp`: an optional stateless Streamable HTTP client (protocol 2026-07-28) with form and multiple-choice elicitation, Base64 result spill to disk, a declarative presets catalog (Google Workspace), and pacing of servers that refuse requests (`throttle`).
- `aidaemon-tools`: `ToolSemantics::requested_call_wait`, the wait a call asks for (the terminal's `timeout_s`), which the dispatcher's per-call watchdog honors.
- `aidaemon-policies`: `RUN_METER_MARKER`; a context-window stub quotes a result's own lines, never the run meter after them.
- `aidaemon-runtime-base`: `ContextWindowConfig::run_context_tokens` and `TreeBudget::extendable_to`.

## [0.29.1] - 2026-12-06

### Changed

- `aidaemon-coding-agents`: `claude::host::HostLine::Taken` carries the echoed message's text (`Taken(Option<String>)`): Claude Code echoes messages it takes between turns as one, their texts joined by newlines, and the host counts each one an echo carries. Breaking for code that matches the variant.

## [0.29.0] - 2026-12-05

### Added

- `aidaemon-coding-agents`: `AgentEvent::Said` (a progress line: Claude Code's own text, Codex's `commentary` messages, an ACP agent's message before a tool call) and `AgentEvent::Background` with `BackgroundWork` (Claude Code's open background work). Breaking: new variants of a public enum.
- `aidaemon-channels`: `turns::RunPulse` and `RunBackground` (`#[non_exhaustive]`), on `RunChange::pulse` and `ports::ChatRun::pulse`. Breaking: new public fields.
- `aidaemon-client-protocol` 1.84: `RunSummary::step_since_ms`, `between_steps`, `said` and `output_at_ms`; `RunSummary::status_line` and `QUIET_AFTER_MS`, the one wording of a running run's status.
- `aidaemon-events`: `MessageAnnotation::ConversationMessage` (a message another conversation's lead sent, recorded in its own tainted turn) and `MessageAnnotation::LeadChange`. `aidaemon-runtime-base`: `ConversationRuntime::record_conversation_message` (default no-op) and `spawn::ConversationMessageRecord`. `aidaemon-client-protocol` 1.82: `HistoryMessage::from_conversation` (`ConversationFrom`), `HistoryMessage::lead_change` (`LeadChange`) and the `history_marked` event; 1.83: `HistoryMessage::to_conversation`. `aidaemon-events`: `MessageAnnotation::ConversationMessageSent`. `aidaemon-channels`: `TurnObserver::history_marked`, `HistoryMark`, `HistoryMarkKind`. `aidaemon-runtime-base`: `ConversationRuntime::record_sent_conversation_message`. `aidaemon-client-core`: `Line::FromConversation`, `Line::LeadChange`, `Client::continue_with`.
- `aidaemon-coding-agents`: messages between conversations. `conversations::{ConversationMessage, ConversationSend, ConversationSent, ConversationDelivery}`; `PeerLauncher::message_conversation` and `await_conversation_answer` (default: refused); `message_peer` takes `conversation_id` and `in_reply_to` (`to_peer` is no longer required) and with `wait` waits for the answer; `PeerTree::post_conversation_message` / `take_conversation_messages`, shown to the lead once as `conversation_messages` (`CONVERSATION_MESSAGES_NOTE`). A tree can change lead agent, the lead before staying in it as a member: `PeerTree::continue_root_as`, `join_earlier_lead`, `can_continue`, `earlier_lead_run`, `earlier_leads`, `EarlierLead`, `EARLIER_LEAD_TITLE`, `PeerTreeSnapshot::earlier_leads`.
- `aidaemon-client-protocol` 1.74: memory triage. `ClientCommand::MergeMemory`, `DismissMemoryOverlap` and `ConfirmMemory`, answered by `MemoryMerged`, `MemoryOverlapDismissed` and `MemoryConfirmed`.
- `aidaemon-policies`: typed grant offers (`GrantOffer`, `GrantScope`, `GrantLifetime`) and `ScopedGrants`.
- `aidaemon-client-protocol` 1.75: `SessionSummary::run_agents`, the coding agents whose sessions worked in a conversation, from the daemon's kept run records.
- `aidaemon-client-protocol` 1.76: `RunOutcome::Interrupted`, a run cut off before it did anything outside (a daemon restart) that tries again by itself; not a failure and not news. Older clients read it as `Unknown`.
- `aidaemon-client-protocol` 1.77: a coding agent's thinking level. `AgentModelOption::efforts` and `default_effort` (the levels each of its models takes, as the agent lists them), `CodingAgent::effort` (the owner's choice; `None`: the model's default) and `SettingsChange::SetAgentEffort`.
- `aidaemon-client-protocol` 1.78: switching a conversation's coding agent. `send_message`'s `model` naming another agent than an existing conversation is set to hands the conversation over (the agent goes on in its own earlier session there, told what it missed, or starts one with the conversation and the earlier agent's last run), and `AgentOption::out_of_usage` marks an agent whose plan ran out: a conversation cannot be switched to it, nor a new one started with it, until it resets (the send is refused with nothing stored).
- `aidaemon-client-protocol` 1.79: `RunUsage::cached_input_tokens`, the part of a run's input tokens read back from the provider's prompt cache (`None` when the agent or an older daemon did not say).
- `aidaemon-client-protocol` 1.80: `RunSummary::step_kind` and `Event::RunStep::kind` (`RunStepKind::Wait`), `TeamWait::Conversation`; `aidaemon-core`: `card::AgentStepKind`; `aidaemon-coding-agents`: `StepTool::kind`, `PeerWait::Conversation`, `ConversationSent::label`.
- `aidaemon-client-protocol` 1.81: `RunSummary::queued`, a run lined up behind another run of its agent's session, its folder or a free slot, that has not started yet.
- `aidaemon-client-core`: `ComposerTarget::SwitchAgent`, the composer handing a conversation to another coding agent; the conversation shows as that agent's at once and goes back to its earlier one when the daemon refuses.
- `aidaemon-client-core`: `Client::workers`, who works in a Code conversation (the agent it is set to, else AIDaemon, then each other agent once).

### Changed

- `aidaemon-coding-agents`: `AgentEvent::Usage` gains `cached_input_tokens` (Claude Code's `cache_read_input_tokens`, Codex's `cached_input_tokens`); `input_tokens` still counts every input token the run's model calls read.
- **Breaking (`aidaemon-channels`, public-contract tier):** `ChatRun` and `RunChange` gain `agent_mark` (the coding agent's mark, from typed fields), so struct literals of them need it (hence 0.29.0).
- `aidaemon-client-core`: `Client::is_coding` is typed, a conversation in a project with a folder; a chat that wrote files stays a chat, and `Effect::NowCoding` is gone.

## [0.28.0] - 2026-12-03

### Added

- `aidaemon-client-protocol` 1.73: teams of coding agents (`team_updated`, `board_posted`, `get_board`, a run's team), members' typed questions to the owner.
- `aidaemon-remote`: on wasm32 the iroh endpoint uses ring plus a pure-Rust X25519MLKEM768 key exchange group, offered first.
- `aidaemon-terminal-bridge`: relay key agreement v2 (`bridge::kx`): fresh daemon key, static DH, ML-KEM-768, a key per direction and a confirmation; v1 still answered.
- `aidaemon-client-protocol` 1.72: `SettingsChange::TurnFailover` turns a failover provider off or back on, and `ConnectedProvider::off` says one is off.
- `aidaemon-runtime`: `manage_config` actions `disable_failover_provider` and `enable_failover_provider`.

### Changed

- **Breaking (`aidaemon-channels`, public-contract tier):** `RunChange` and `ChatRun` gain `team`, `seen_checks`, `tokens` and `wrote`, so struct literals of them need the new fields (hence 0.28.0).
- `aidaemon-bridge-proto` (no stability promise): protocol v2 adds ML-KEM-768 to both handshakes; `frame::Version` replaces `frame::VERSION`, and frame, sealer, opener and handshake functions take a version. `MAX_HANDSHAKE_FRAME` is 2048 (was 1024); `aidaemon-bridge` takes its handshake limit from it, so redeploy the bridge before pages speak v2.
- rustls is built with `prefer-post-quantum` in every crate that names it.
- `aidaemon-shells`: typed `ShellOutput` (data, resync, resized).

## [0.27.3] - 2026-12-02

### Added

- `aidaemon-coding-agents`: `usage_report` reads how much of each usage window an agent's account has left (`UsageWindow`), as `CodingAgent::usage_readout` says to ask (`UsageReadout::Antigravity`: `agy usage --json`; `UsageReadout::Codex`: its app server's rate limits). `AcpAgent::antigravity()` and Codex declare one for their own sign-in.
- `aidaemon-core`: `UntrustedHook::host_written`, a check for tool calls the host wrote itself from the owner's message, which the untrusted-content check does not hold.
- `aidaemon-decisions`: `TypesafeDecider::subq` for SubQ's Snap decision backend.
- `aidaemon-providers`: the SubQ chat dialect (`tool_choice` auto/none only, `reasoning_effort`), picked from the `api.subq.ai` host.
- `aidaemon-client-protocol` 1.69: a new coding-agent conversation's `worktree` and `start_from` on `send_message`, `list_branches` (`BranchInfo`), `merge_worktree`, `check_out_worktree`, and `WorktreeOf` on a changes repository. 1.70: `list_project_files` takes the conversation whose files they are. 1.71: `CodingAgent::usage` (`AgentUsageWindow`).

### Changed

- `aidaemon-core`: `NO_MODEL_LINE` names the product AIDaemon.

## [0.27.2] - 2026-11-30

### Changed

- `aidaemon-coding-agents`: `AcpAgent::antigravity()` declares `Delegation::Allowed` on its own sign-in (was `WhileWatched`, with a sign-in note), following Google's updated Antigravity terms.

## [0.27.1] - 2026-11-30

### Added
- `aidaemon-client-core`: `ssh` module (`ssh-proxy` and `ssh-config`), so a computer with only the app can reach a paired daemon by `ssh`.
- `aidaemon-remote`: serves SSH over remote access (through to the computer's `sshd`, and the daemon's own terminals-only SSH server) to paired devices that may use a terminal.

### Changed
- `aidaemon-coding-agents`: a peer report's summary holds a task's findings in full, and a long report spills to a file the result names; peer listings show idle time.
- `aidaemon-runtime-base`: a resumed coding-agent run's recorded cost is that run's own, with the session total kept as `session_cost_usd`.

## [0.27.0] - 2026-11-29

### Changed (breaking)
- `aidaemon-core`: `ProviderError::NotConfigured`, a new variant (no model connected); the enum is not `#[non_exhaustive]`, so an exhaustive `match` needs an arm.
- `aidaemon-events`: `ProviderErrorKind::NotConfigured` (terminal: never retried, failed over or deferred).
- `aidaemon-runtime-base`: `SideCallError::NoModel`, a new variant; the side-call gateway returns it before building a request.
- `aidaemon-work`: `GoalCycle::without_model` is now async.
- `aidaemon-client-protocol` 1.68: new optional fields on public structs, `Welcome.model_connected`, `Welcome.may_connect_model` and `Glance.model_connected` (struct literals need them); new variants `ErrorCode::NoModel`, `Command::ModelSetup`, `CommandResult::ModelSetup`, `Event::ModelConnectionChanged`, `Event::ModelSetupUpdated`.
- `aidaemon-client-core`: state field `model_missing`.

### Added
- `aidaemon-providers`: a `NoModel` provider.
- `aidaemon-runtime-base`: `SharedLlmRuntime::has_model` and `watch_model_connected`.
- `aidaemon-memory`: `JobsHost::has_model` (defaults to true).
- `aidaemon-work`: `scheduler::needs_model` (`NeedsModelNotices`, `clear_on_connect`).
- `aidaemon-client-gateway`: `ClientHost::model_connected` and `model_setup_step` (with defaults); `ClientGateway::{model_connected, model_connection_changed, model_setup_updated, first_run_codes, local_token_used}`; `Pairing::{raises, take_refresh, refresh_owed}`; `NO_MODEL_MESSAGE`. The `setup` router stays but the daemon no longer uses it.
- `aidaemon-client-core`: `Client::{model_connected, model_setup, model_setup_step, model_setup_busy, model_setup_error, model_setup_forbidden, needs_model, take_refused_draft, default_new_code_to_agent}`.
- `aidaemon-client-protocol`: `pairing_grants_shell` and `Enrollment::grants_shell`, whether approving a pairing lets the device open a shell.
- `aidaemon-client-protocol` 1.64: the owner's own terminals, tied to no conversation: `Command::OpenTerminal`, `Command::AttachShell`, `Command::GetTerminalOptions` and `CommandResult::TerminalOptions`, `ShellInfo::program`, `Capability::Terminals`.
- `aidaemon-shells`: `ShellRegistry::open_terminal` and `Launch` (a program typed into the terminal's login shell); `ShellInfo::program` and `ShellInfo::standalone`.
- `aidaemon-client-protocol` 1.65: the owner's terminals as text for an e-ink reader: `Scope::Terminal`, `Command::ListTerminals`, `ReadTerminal`, `TypeInTerminal` and `SetEinkTerminal`, `CommandResult::Terminals` and `TerminalScreen`, `TerminalInput`, `TerminalKey`.
- `aidaemon-client-gateway`: `Pairing::may_use_terminals_now` and `Pairing::set_eink_terminal`: a reader at Full access reads and types into the owner's terminals only once the owner allows it from a trusted device, never a shell or a conversation's; a new level takes the grant away.
- `aidaemon-client-core`: `Client::set_eink_terminal`.
- `aidaemon-shells`: `ShellRegistry::open_bridge_terminal`, `open_terminal` for the terminal bridge, which has its own switch: it opens with `[shells] enabled = false`, still within `max_shells`.
- `aidaemon-client-protocol` 1.67: `TerminalKey::ShiftTab` (back-tab, `ESC [ Z`), for a client without a keyboard of its own: a coding agent's next mode.
- `aidaemon-client-protocol` 1.68: `ShellServerMessage::Size`, a shared terminal's size in cells on its socket, so a screen of another size draws its cells scaled to fit.
- `aidaemon-client-protocol` 1.66: `Command::ClientLog` and `CommandResult::Logged`, `CLIENT_LOG_MAX_LINES` and `CLIENT_LOG_MAX_LINE`: a client's lines about itself (the e-ink page's pen input), which the gateway writes to the daemon's log under the device's id and nowhere else; any device that may observe, an e-ink reader at any level.
- `aidaemon-terminal-bridge`: the bridge's shells are terminals of `aidaemon-shells` (`BridgeHost::shell_registry`; the daemon passes its own), so Telegram `/agent` sessions are the owner's terminals in the apps too; its own PTY code and the `portable-pty` dependency are gone.
- `aidaemon-shells`: `TerminalSpec` (a terminal's folder, shell, launch and size), `Launch::env` (variables set, never typed); only running shells count toward `max_shells`, and ended terminals beyond it are dropped, oldest first; a lone 8-bit C1 control reads as its 7-bit form; the owner's terminals keep `SSH_AUTH_SOCK`, `GPG_AGENT_INFO`, `XDG_RUNTIME_DIR`, `EDITOR` and `VISUAL`.
- `aidaemon-client-gateway`: `Caller::terminals`; `get_snapshot` leaves terminals out for an app that does not declare them; unused shell tickets are pruned on every opening and capped per shell; `TerminalProgram::env`.
- `aidaemon-client-core`: `State::terminals`, `Client::open_terminal`, `attach_terminal`, `close_terminal`, `refresh_terminal_options`, `Client::terminal_options` and `NEW_TERMINAL`.
- `aidaemon-client-gateway`: `ClientHost::terminal_programs` and `ClientHost::terminal_folders`, `TerminalProgram`; terminals' events go to apps that declare `terminals`.
- `aidaemon-client-protocol` 1.59: `Command::DeleteSession` and the durable `Event::SessionDeleted`, sent when a conversation is deleted or wiped; `aidaemon-client-core` drops it (`Client::delete_session`, `Client::can_delete_sessions`).
- `aidaemon-channels`: `TurnObserver::session_erased`; `SharedCommands::erase_session`, the erase a confirmed `/wipe` makes.
- `aidaemon-client-gateway`: `ClientHost::delete_session`; logging `session_deleted` erases the conversation's events from the client log; read-only commands' replies are no longer remembered.
- `aidaemon-store-sqlite`: `SqliteClientEventLog::erase_session`; `erase_session_in_tx` also erases the conversation's client-log events.
- `aidaemon-mcp`: `ScopedEndpoint::rebind`.
- `aidaemon-coding-agents`: `PeerTree::continue_root`, `PeerTree::snapshot`, `PeerTree::restore` and `PeerTreeSnapshot`: a conversation's peer tree goes on across its exchanges and a restart.

### Changed
- `aidaemon-client-gateway`: `FileStore::rotate_key`; revoking a device rotates the file-link key.
- `aidaemon-client-core`: `Client::resign_files` takes the current time and re-reads at most once a minute; `Client::resign_project_file`.
- `aidaemon-client-protocol` 1.52: `SessionSummary::agent`, the coding agent a conversation is set to; the gateway publishes `session_updated` when it changes.
- `aidaemon-client-core`: `Client::session_agent`; the model list is read once a listed conversation names an agent.

### Removed
Public items nothing in the workspace used (a breaking change, so the next release is 0.25.0):
- `aidaemon-channels`: `ChannelHub::channel_names`, the policy's `refusal_message`, the task registry's `work_key` and `get_running_task_description`, terminal-lite's `has_active_session`.
- `aidaemon-memory`: `with_tools` on the full memory system, `rebuild_memory_projections`, `sync_fact_memory_category`, `update_episode_embedding`.
- `aidaemon-work`: the `plans::detection` module (`PlanTrigger`, `should_create_plan`), the never-run token spike scan (`token_alerts::migrate` stays), unused health-probe, trend and plan-store helpers.
- `aidaemon-skills`: `build_system_prompt` and `build_system_prompt_with_memory`; `build_system_prompt_with_memory_report` remains.
- `aidaemon-events`: the `SessionStartData`, `SessionEndData` and `UserConstraintViolationData` payloads and unused event-store getters.
- `aidaemon-runtime-core`: `StopReason`'s never-constructed `Stall`, `Budget`, `Timeout` and `Cancelled`; unused completion-contract, metrics and audio helpers.
- `aidaemon-client-core`: `Client::saving_project`.
- Smaller unused helpers in `aidaemon-tools`, `aidaemon-shells`, `aidaemon-eval`, `aidaemon-agents` and `aidaemon-channel-discord`.

## [0.24.0] - 2026-11-25

### Changed
- **Breaking:** `aidaemon-core`: `Message` gained `sender` (who typed a user message, when the application tells participants apart; `Message::with_sender`). `UntrustedHook` counts an `Outbound::Exact` string as the user's only when it appears in a message from the sender of the run's latest request; when that request carries a sender, a message without one does not count. Every SDK crate moves to 0.24.0.
- `aidaemon-tools`: `git_guard`, which runs git without the programs a repository's own config names.
- `aidaemon-client-gateway`: signed file links carry an expiry (24 h).
- `aidaemon-nodes`: unauthenticated rate limits are kept per source address (`LanPeer`).
- `aidaemon-client-core`: `Client::resign_files` reads a conversation's history again to refresh expired file links.

## [0.23.1] - 2026-11-25

No changes in the crates: released with the daemon's 0.23.1, whose 0.23.0 never shipped. Everything under 0.23.0 is in it.

## [0.23.0] - 2026-11-25

### Added
- `aidaemon-coding-agents`: typed agent events (`AgentEvent`: session, steps, plan, usage, turn end) read from Claude Code's stream-json, Codex's app server and ACP; typed reports (`Report`); peer coordination over a scoped local MCP server (`peer`), with private run files under `~/.aidaemon/run`.
- `aidaemon-mcp`: `server`, a loopback MCP server with per-run scoped endpoints whose revocation closes live connections.
- `aidaemon-client-protocol` 1.46 to 1.51: run updates (1.46), coding-agent models (1.47), socket sign-in over iroh (1.48), coding agents as a conversation's model (`ModelChoice::Agent`, 1.49), follow-ups in a run's thread (1.50), and `SessionRequest.audience` with `challenge_message_v2`, which binds a challenge signature to the daemon and endpoint (1.51). `ChannelWait.claim_code` carries a bot's one-time claim code.
- `aidaemon-channels`: `claim`, one-time claim codes for unowned bots, and `write_private_file`.

### Changed
- **Breaking:** `aidaemon-core`: `ApprovalCard` gained `run` (the helper run asking, so a client can show which coding agent waits on the owner); build it with `ApprovalCard::new` and struct update syntax. Every SDK crate moves to 0.23.0.
- **Breaking:** `aidaemon-channels`: `ChatRun` gained `started_at`, `ended_at`, `activity`, `agent`, `group`, `edited`, `continues`, `thread`, `keeps_session`, `result` and `asked`, and `ChannelContext` gained `in_run` and `agents`.
- `aidaemon-client-gateway`: device callers cannot run device-management slash commands (`ClientHost::owner_only_command`); the challenge sign-in accepts the unbound v1 message only from this computer; signed file links cover the file's size and change time; the pairing page and the daemon fingerprint (random per install, `Pairing::new` takes it) name only their own daemon.
- `aidaemon-client-core`: `DeviceKey::sign_challenge` takes the audience and endpoint; `Http::audience`; pairing and sign-in refuse plain http to another computer unless `AIDAEMON_ALLOW_PLAINTEXT_GATEWAY` is set.
- `aidaemon-providers`: no redirects, bounded SSE, the ChatGPT backend only to https chatgpt.com.
- `aidaemon-tools`, `aidaemon-policies`, `aidaemon-tool-browser`: the audit's approval, egress and path-class fixes (see the daemon's changelog).

## [0.22.1] - 2026-11-23

No changes in the crates: released with the daemon's 0.22.1, whose 0.22.0 never shipped. Everything under 0.22.0 is in it.

## [0.22.0] - 2026-11-22

### Added
- New crate `aidaemon-remote`: remote access over iroh. It serves the client gateway's own router over iroh QUIC streams (direct between devices when the network allows, an encrypted relay otherwise), with `Relays::Aidaemon` (`relay.aidaemon.ai`) as the default relay set and key lookup through `dns.aidaemon.ai`; the transport authenticates the peer's key and admits only paired devices, and the gateway's tokens still authorize every request. The daemon's `remote` feature (on by default) gates it.
- New crate `aidaemon-shells`: conversation shells, one pseudo-terminal per conversation started in its folder with a clean environment, with a replayable backlog for apps that attach later and a parsed screen the agent can read.
- `aidaemon-client-protocol` 1.41 to 1.45: `edit_queued` "now" (1.41), conversation shells (`open_shell`, `shell_updated`, `shell_closed`, `snapshot.shells`, capability `shells`; 1.42), the owner's permission level (1.43), `SystemStatus.nodes` (1.44) and `PairingOffer.web_app` (1.45). `aidaemon-client-gateway` serves them, and the iroh peer guard (`remote_router`).
- `aidaemon-nodes`: the Node Gateway's local-network listener (`NodeLanConfig`, `LanAuthority`, the daemon's own CA for it). `aidaemon-node-protocol`: `HeartbeatResponse.gateway_trust`, the local listener's CA for Nodes that report `gateway.trust`.
- `aidaemon-client-core`: iOS and Android clients. `KeychainKeyStore` (iOS) keeps a paired device's key in the keychain, readable after first unlock and never synced; `local::set_data_dir` puts the key file in an app's own data directory (Android); `local::is_paired`, `local::unpair` and `local::default_device_name`. On Android the link and its HTTP calls trust the bundled Mozilla roots (`webpki-roots`), since the platform verifier needs a Java component an nsh app does not ship.

### Changed
- **Breaking:** `aidaemon-channels`: `QueuedMessage` gained `listed_by_client` and `MidRunReading` gained `also_asks`, so every SDK crate moves to 0.22.0. Both structs are now `#[non_exhaustive]` (build `MidRunReading` with `new`/`stops`), so a later field is not a break.
- **Breaking:** `aidaemon-tools`: `StatusUpdate::ToolStart` and `ToolComplete` are `#[non_exhaustive]`; build them with `StatusUpdate::tool_start` / `tool_complete`.
- `aidaemon-client-core`: `local::device_store` returns `Arc<dyn KeyStore>` (the keychain on iOS, a file elsewhere) instead of `Arc<FileKeyStore>`. Sign-in, pairing and screen-share HTTP calls use the link's own TLS configuration.

## [0.21.0] - 2026-11-18: first release on crates.io

### Added
- `aidaemon-core`: `ModelRequest::tool_surfacing` (`ToolSurfacing`): the run's deferred tools and where each was loaded, so a provider can declare them up front and keep its prompt cache. A breaking change for code that builds `ModelRequest` without `..Default::default()`.
- `aidaemon-events`: `ChatOptions::tool_surfacing` carries it through the daemon's model calls.

### Changed
- `aidaemon-sdk`: `provider_from_env` takes the first catalog provider whose key is set (still `ANTHROPIC_API_KEY`, then `OPENAI_API_KEY` with `OPENAI_BASE_URL`, then `GEMINI_API_KEY` / `GOOGLE_API_KEY`, `OPENROUTER_API_KEY`, `XAI_API_KEY`, ...), so a key other than the first two no longer fails with `NoProvider`.
- `aidaemon-providers`: `tokio` is a plain dependency (it was only with `chatgpt-login`).


### Removed
- `aidaemon-client-gateway`: the built-in TypeScript web client (`clients/web` and the gateway's `web/` assets, `/client/v1/app/{module}`). The app's web build (`clients/app`) replaces it at `/client/v1/next/`; `/client/v1/app` redirects there when `app_dir` is set and otherwise serves a self-contained page saying the web app is not installed and how to get it.

### Added
- `aidaemon-providers`: `catalog`, every provider as one table (`CATALOG`, `CatalogEntry`: kind, address, starting models, credential with its environment variables and where to make a key, billing). `find` by id or alias, `keys_in_env`, `CatalogEntry::provider` (a provider from a key), `list_models` (the account's own models from the provider's listing; the ChatGPT subscription's known models), `preselect`, and `try_connection` (one call with no tools and a single attempt, before an application saves a connection). The daemon's `manage_config` presets and first-run setup read it.
- `aidaemon-providers`: `chatgpt_login::ChatGptCredentialManager::start_login` / `finish_on_loopback` / `finish_with_redirect`, the sign-in in two steps for an app that shows the address instead of a terminal.
- `aidaemon-client-protocol` 1.5: first-run setup (`get_setup`, `setup` with `SetupAction`, `SetupState`, the `setup_updated` event and `welcome.setup`), `assistant_message.suggestions` and the `feature_requested` event. `aidaemon-client-gateway`: `ClientHost::setup` / `setup_step`, the `setup` module (a gateway with no agent behind it whose printed code pairs the first device as the owner device) and `client_feature::FeatureRequestTool`. `aidaemon-client-core`: `State::setup`, `State::feature_requests`, `SessionView::suggestions`.
- `aidaemon-secrets`: with no usable keychain, `KeychainSecretStore` keeps a secret in its env file instead of failing, and reads it from there; `fallback_notice` says so.
- `aidaemon-client-protocol` 1.2: command `get_system` and result `system` (`SystemStatus`: version, uptime, models, token use per day and model, model call timings, scheduled goals, background jobs, queues and health checks). `aidaemon-client-gateway`: `ClientHost::system` (default `None`, answered `not_found`).
- `aidaemon-client-protocol` 1.1: capability `view_actions` and the ephemeral `view_action` event (`ViewAction`: open a session, show an approval or a task, focus a `Pane`, new session, show devices; unknown kinds read as `Unknown`). `aidaemon-client-gateway`: `views::ViewTargets` sends a view action to the one socket that declared the capability and sent the session's message, never logged or broadcast. `aidaemon-client-core`: `State::view_request`. `aidaemon-tools`: `ToolSemantics::offered_in_session`; `aidaemon-runtime`: `TurnHost::retain_offered_in_session`, applied when a turn's tools are chosen.
- New crate `aidaemon-client-core`: the client link (reconnect, resume, resend under the same `request_id`, typed connection states), the event reducer (`State`, now `Serialize`) and sign-in, moved out of `aidaemon-tui`. Sign-in is the local token or a paired device key (`signin::pair`, `signin::sign_in`, `GrantCache` renewing the 15-minute grant), with a `KeyStore` trait and a file implementation. `LinkConfig` takes the client's kind, name and version. `aidaemon-tui` now builds on it.
- New crate `aidaemon-exposure`: exposure adapters that publish a loopback gateway through a supervised tunnel. `ExposureAdapter`/`Exposure` (a per-exposure handle whose `watch()` carries `ExposureHealth`), `ExposureSupervisor` (capped backoff, origin validation, stable origins only for the Node Gateway, registered loopback `ServiceListeners` only), `validate_https_origin` (the one HTTPS-origin check, also used for `nodes.gateway.advertised_endpoints`) and `testing::FakeAdapter`. Adapters: `manual` (HTTPS `HEAD` health check), `cloudflare` (named tunnel routing only the service prefix, or a quick tunnel), `tailscale` (`serve`/`funnel` in the foreground, never `--bg`) and `command` (argv, first stdout line `{"url": ...}` within 30 s); children run with a scrubbed environment, kill-on-drop and a pid file that stops a child left by a crash or `exec` restart. `ExposureConfig` is the `[exposure.*]` table. `aidaemon-nodes`: `NodeService::with_endpoints` and `gateway_endpoints` (live origin first, at most three). `aidaemon-client-gateway`: `GatewayDeps.endpoints`; pairing links use the live origin while the fingerprint stays keyed on the configured address. `aidaemon-client-protocol`: optional `PairingOffer.public_url`. `aidaemon-core`: `EndpointSource`/`EndpointPublisher`, a service's live origin followed by its static config origins.
- `aidaemon-client-protocol`: pairing and device-session types (`OfferRequest`, `PairingOffer`, `RedeemRequest`, `Enrollment`, `PairingDecision`, `Challenge`, `SessionRequest`, `AccessGrant`, `DeviceInfo`, `Scope`, `challenge_message`); the schema drops schemars' empty `enum` alternatives so code generators accept it. `aidaemon-client-gateway`: device pairing (`Pairing`, `Principal`), scope and risk-ceiling checks, revocation that closes sockets, and the web client at `/client/v1/app`. `aidaemon-store-sqlite`: `SqliteClientEventLog` keeps pairing offers and devices.
- New crate `aidaemon-client-gateway`: the Client Gateway that serves the client protocol over WebSocket and HTTP on a host's `TurnDeps`, `ChannelHub` and a `ClientHost`; durable resume log and idempotent commands on `aidaemon-store-sqlite`'s new `SqliteClientEventLog` (feature `client-events`, tables created when the log is opened, outside the versioned migrations).
- `aidaemon-channels`: `turns::TurnObserver` and `TurnWatch` (a field of `TurnDeps` and `BotDeps`) see every turn a runner runs; `hub::ApprovalTap` (`ChannelHub::set_approval_tap`) sees every approval card and may answer it, first answer wins, and a chat card closed by an answer from elsewhere says that answer instead of "expired". `hub::ApprovalRequest` gains `expires_at_ms`.
- New crate `aidaemon-client-protocol`: the wire types of the AIdaemon Client Protocol v1 (`/client/v1`) for the owner's own apps: `ClientFrame`/`ServerFrame`, typed commands, results and events, `Approval` with typed risk and card facts, `TaskSummary`, `Snapshot`, `Glance` (watch kind, `compact` capability, `get_glance`), `ProtocolVersion` and a closed `ErrorCode` set. Its JSON Schema is checked in at `schemas/client-protocol/v1.schema.json` (`cargo run -p aidaemon-client-protocol --bin export-client-schema`), with golden fixtures for every frame.
- `aidaemon-sdk`: `AgentExt` (`agent.as_tool(..)`) is in the prelude. Docs: `ApprovalAnswer::with_message` for button channels, the `Preset::build` return type, `provider_from_env` against `provider_from_env_or`.
- `aidaemon-core`: `RedactionScope`, the set of registered secrets an agent's runs redact. `RedactionScope::process()` is the process-wide set, every agent's default and the daemon's (`register_secret`/`redact_registered` use it); `RedactionScope::isolated()` is a set of its own, for an agent or a test that must neither leak its secrets into other runs nor have theirs garble its output. `AgentBuilder::redaction_scope`, `Agent::redaction_scope`. `aidaemon-secrets`: `Secret::new_in` and `with_redaction_scope` on every store; `aidaemon-policies`: `Redactor::redaction_scope` (where a printed credential is registered); `aidaemon-tools`: `sanitize::redact_for_owner_in`/`redact_json_for_owner_in`; `aidaemon-channels`: `outbound::redact_text_in`/`redact_body_in`.

### Dependencies updated
- Latest releases throughout, including reqwest 0.13, sqlx 0.9, rand 0.10, the RustCrypto 0.11 generation (sha2, hmac, p256 0.14), tokio-tungstenite 0.30, toml 1.2, strum 0.28, dirs 7, croner 4, base64 0.23, fastembed 7 (same model and vectors), chromiumoxide 0.9, keyring 4, async-imap 0.12 and syn 3; `aidaemon-eval` and `aidaemon-skills` read YAML with serde-saphyr (YAML 1.2 scalars) instead of the deprecated serde_yaml. `rust-version` is now 1.94 (sqlx 0.9).

### Security
- `aidaemon-sdk`: `preset` without a workspace no longer runs a tool that may change things but declares no access without anyone seeing it: the approval policy asks the owner first (a `#[tool(write)] fn save(path, ..)` with no `access` could write `~/.bashrc` unchecked). With a workspace, a read-only tool that declares no paths is now refused like a writer (it could read `~/.ssh`). New `Preset::path_free_tool` marks tools that touch no files (business APIs); the tools a `Preset::memory` system gives are marked automatically; new `Preset::undeclared_reads`. An explicit `Preset::undeclared_writes(Allow)` still runs undeclared writers without asking.
- `aidaemon-policies`: `ScopeGuard::path_free_tool`, `ApprovalPolicy::ask_undeclared_writes` and `ApprovalPolicy::path_free_tool`.
- `aidaemon-tools`: the shell refuses a command when its backend cannot enforce a restriction the shell was given (`Shell::deny_read`, or an explicit `Shell::allow_network(false)`), instead of running it unrestricted on `LocalSandbox`. New `Sandbox::enforces_deny_read` and `Sandbox::enforces_network_off` (default `false`). `DockerSandbox` now covers denied paths inside the workspace. Bubblewrap and seatbelt deny reads of `HOME_SECRET_PATHS` under `$HOME` by default (`default_deny_read(..)` replaces the list; `SeatbeltSandbox` is no longer a unit struct).

### Fixed
- `aidaemon-channels`: the `ChannelRunner` wraps every channel in `outbound::RedactingChannel`, so everything it hands an adapter (messages, edits, statuses, approval prompts with their buttons and card, file names and captions, command answers) is redacted with the agent's `RedactionScope` first; a custom adapter is covered without calling `outbound::redact_*`. Built-in adapters still redact at their wire, and the conformance check `channel.send_hides_credentials` stays.
- `aidaemon-core`: a tool that declares `access` but not `effects` gets the effects its access implies (`CallEffects::from_access`: written paths as writes, plus deletes for a destructive tool; hosts as egress; commands as processes; never `complete`), instead of unknown effects. An owner's denial of such a call now binds the rest of the run: the same write by any tool is refused.
- `aidaemon-policies`: `ContextWindow` pins the user's latest message as well as the first, so a second question is never dropped behind big tool rounds.

### Removed
- `aidaemon-policies`: `ReceiptCompletionCheck` and `Requirement`. Measured live (Decision 4: a policy that shows no gain is removed before it becomes public API), it gained nothing: 34/40 with and without on the first eight scenarios, and 5/5 with and without on `completion_retry`, the scenario built for it (N=5, `claude-haiku-5-5`), at slightly more turns. It is not a safety boundary. A receipt-based check remains a few lines of `on_stop` (see `aidaemon-core/DESIGN.md`); `completion_retry` stays as a plain-kernel regression.

### Changed
- **Breaking:** a secret too short to redact (under `MIN_SECRET_CHARS`, 6) is a typed error, never a silent no-op. `aidaemon-secrets`: `Secret::new` returns `Result<Secret, SecretTooShort>` (re-exported); `Secret::unredacted` is the explicit path for a value that is not redacted, and a store hands a short stored value out that way (`is_redacted()` false, a warning naming the key). `aidaemon-policies`: `Redactor::secret` and `EgressGuard::secret` return `Result<Self, SecretTooShort>`; `Redactor::try_secret` is gone.
- Dependencies: `thiserror` 2 (was 1); `aidaemon-channel-slack` and `aidaemon-channel-discord` on `tokio-tungstenite` 0.28, the version `chromiumoxide` already uses; the `aidaemon-work` email trigger runs on tokio (no async-std); `once_cell` replaced by `std::sync::LazyLock`; `sqlx` without the `macros` feature. `aidaemon-node-sdk` drops unused `async-trait` and `serde_json`.
- `aidaemon-policies`: `ContextWindow` elides in coarse steps that keep the request prefix stable between turns (so the prompt cache keeps hitting), leaves a stub naming each elided result's tool, arguments, size and first and last lines, counts tool definitions against the budget (`compact_request`) and never sends a request over it while anything can still be elided or dropped. Default `keep_recent_turns` is now 1. On `context_trail` (Haiku, N=5): 3/5 at 141k tokens/run before, 5/5 at 32k after.
- Phase 9.2: new internal crate `aidaemon-runtime`, the home of the daemon's turn runtime. First the model layer: `llm` (the model runtime `SharedLlmRuntime` with its failover targets, the side-call gateway `llm::gateway::SideCallGateway`, `llm::side_calls`, the decision layer `llm::decide` and `llm::decisions`), `chat_bridge` (calling an SDK provider with chat-completions JSON, classified `ProviderError`s and recovery routes, stream progress), `context_budget`, and `settings` (`DecisionsConfig`, `DecisionModes`, `ContextWindowConfig`, the same TOML keys). The gateway records through any `TokenUsageStore`. Behind the `testing` feature, `llm::gateway::test_support`.
- Phase 9.2: `aidaemon-runtime::prompt`, the system prompt builder's pure parts: `core` (the cacheable core prompt, its inputs and component hashes), `fingerprint` (prefix fingerprints and the task-context tail marker) and `rules` (core operating rules, channel rules from `ChannelRulesFacts`, the context tail, the environment section, the task lead protocol, goal-context formatting); `message_content`. Prompts byte-identical.
- Phase 9.2: `aidaemon-runtime::turn` adds the request-understanding cluster: `completion_contract` (completion contracts, their inference and progress; `ConnectedContentMode` now lives here), `followup`, `project_scope` and `dialogue_state`, whose recorders run on a host through the new `aidaemon-runtime::host` traits `TurnStores` (dialogue state, event log) and `TurnWorkspace` (execution backend, project roots).
- Phase 9.2: `aidaemon-runtime::engine::tool_calls`, the pure parts of tool-call handling: the controller's scope check (`call_scope_check`), a call's canonical form (`CanonicalCall`, `canonicalize_call`, `CanonicalCallHook`, `strip_model_arguments`), gate outcomes and dispatch judgments, receipt crediting (`bind_receipt_to_contract`) and learning records; `turn::tool_dispatch` (scope checks, evidence matching and acks of a dispatched call), `turn::project_dir` and `turn::tool_summary`. `aidaemon-tools::path_class::DaemonPaths` moves from the daemon. Text unchanged.
- Phase 9.2: `aidaemon-runtime::policy` (`execution`: execution policies and risk scores; `signals`; `recall_guardrails`; `trust_tier`) and `aidaemon-runtime::turn` (`system_directives`, `tool_result_notices`, `task_outcome`). Directive and notice text unchanged.
- Phase 9.2: more of `aidaemon-runtime::turn`: `loop_utils` (tool-failure classification, outcome status and the message-list repairs), `closeout` (the ledger closeout's admissibility and stop demands), `inquiry` (evidence routing), `tool_facts` (what the turn knows about memory tools), `completion_checks` (replies built from tool output), `reply_checks` (structural checks on a final reply) and `post_task` (the learning context, stall classification and budget replies); `markers`, `message_content::is_internal_scaffolding_line`. Text unchanged.
- Phase 9.2: `aidaemon-runtime::turn` adds `execution_state` (budget tiers, step plans, the outcome ledger), `validation_state` (step and task validation, executor handoffs), `sliding_window` (one-line tool-result summaries), `turn_eviction` and `turn_render_cache`.
- Phase 9.2: `aidaemon-runtime::engine`, the boundary between a turn's kernel run and its host: `calls` (`HostCall` and the requests a run puts to its host: tool, gate, after-call, model, stop, budget, model error), `hooks` (the forwarding hooks `LedgerStop`, `BudgetGate`, `DispatchGate`, `AfterCallRecord`, `ModelRetry`, `StuckNotice`, `TextOnlyNext`, `CutoffAdjust`, the bridged `turn_tool`, tool specs and same-tool limits) and `provider` (`HostProvider` and the SDK/chat-completions message conversions).
- Phase 9.2: `aidaemon-runtime::engine` adds `recovery` (settling a run a host left unfinished), `compaction` (run compaction's cut, view and summarizer request), `stop` (reply defects, the shipped reply, closeout demand rules), `outcome` (the reply for a run without a final answer) and `budgets` (budget limits and checks); `turn::completion_checks::build_empty_response_fallback`. Text unchanged.
- Phase 9.2: `aidaemon-providers::routing`: `ProviderKind`, `ModelsConfig`, `ModelProfile`, `Tier` and `Router`, model routing next to the providers (same serde shapes). `aidaemon-tools::text` gains `truncation_notice` and `truncation_notice_with_hint`.
- Phase 9.4: the daemon's general tools move into `aidaemon-tools` (or a crate per heavy tool). First the support they share: `command_risk`, `command_effects`, `daemon_guard`, `sanitize`, `fs_utils`, `result_spill`, `background_deliverable`, `file_delivery`, `owner_answers`, `consequential`, `process_control`, and `text` (`truncate_str`, `truncate_with_note`, `contains_keyword_as_words`; `aidaemon-events::text` re-exports them). `backend` gains `SharedExecutionBackend` and `normalize_path_lexically`. `fs_utils::local_backup_path` and `backup_before_overwrite` take the backup root from the host. `aidaemon-tools` now depends on `aidaemon-policies`.
- Phase 9.4: `aidaemon-tools` gains the daemon's `web_search` (`web_search::WebSearch`, its backends and `SearchConfig`; `with_description` for a host's wording) and `http_request` (`http_request::HttpRequestTool` with auth profiles `HttpAuthProfile`/`HttpAuthType`; OAuth refresh through the new `OAuthTokens` trait), plus `backoff` and, behind the new `testing` feature, `testing::ToolCalls` and `call_facts`. Names, descriptions and schemas are unchanged (daemon goldens).
- Phase 9.4: `aidaemon-tools::local_backend::LocalBackend`, the daemon's host backend (workspace-confined unless told otherwise), and `testing::active_execution_backend`, `call_with_facts`, `call_through_kernel` and `CallWithFacts`; `text::floor_char_boundary`. `aidaemon-events::attachments`: resource handles and saved tool artifacts and observations (`tool_artifact_attachment`, `save_tool_observation_image`, `sanitize_filename`).
- New crate `aidaemon-tool-browser` (Phase 9.4): the daemon's `browser` tool behind the `chromium` feature, with `BrowserSettings` and `SessionIsolation` always available. Name, description and schema unchanged (daemon golden).
- Phase 9.4: `aidaemon-tools` gains the daemon's `system_info`, `git_info`, `git_commit`, `project_inspect` and `service_status` tools (modules of the same names). Schemas unchanged (daemon goldens).
- Phase 9.6: `aidaemon-tools::execution`, the daemon's execution backends: `build_execution_backend` over `ExecutionConfig` (same `[execution]` TOML keys, with `SshExecutionConfig` and `DockerExecutionConfig`), the SSH backend, and the persistent Docker container behind the new `docker` feature. `aidaemon-work::task_workspaces`: provisioning and preserving a task attempt's workspace (shared, isolated or a git worktree) over `TaskStore` and `WorkCoordinationStore`.
- Phase 9.6: `aidaemon-tools::checkpoints` behind the new `checkpoints` feature: local workspace checkpoints in an external shadow-Git store (`CheckpointManager`, `install_manager`, `active_manager`, `CheckpointConfig` with the same `[checkpoints]` keys), the `list_checkpoints` tool (schema unchanged, daemon golden), and the `filesystem_checkpoints` / `checkpoint_restore_runs` tables (`checkpoints::migrate`, same DDL, still run from `aidaemon-events`' migration). The manager reports its lifecycle through `CheckpointAudit`; `aidaemon-events` implements it for `EventStore` (same event types).
- New internal crate `aidaemon-skills` (Phase 9.6): skills as files (`Skill`, `SkillCache`, loading, matching and the prompt rendering, `resources::FileSystemResolver`), `promotion::SkillPromoter` over `SkillStore` with the model behind `PromotionModel`, the tools `use_skill`, `skill_resources` and `manage_skills` (`tools`, plus `tools::skill_registry`), `SkillsStore` and `InMemorySkillStore`. Prompts, the promotion prompt and tool schemas unchanged (daemon goldens). `aidaemon-tools::http_request::SharedHttpProfiles`.
- Phase 9.6: `aidaemon-work::health`, the daemon's health probes (HTTP, port, command and file probes, their store and tables with `health::store::migrate_health_probes`, trends, alerts through the new `AlertDelivery`, the `health_probe` tool with an unchanged schema, and `HealthConfig`/`HealthProbeConfig` with the same `[health]` keys); `aidaemon-work::token_alerts` (token spike alerts over `NotificationStore`, not yet run by any host; `token_alerts::migrate` holds the unchanged `token_alert_state` DDL). `aidaemon-tools::duration_format`.
- New internal crate `aidaemon-secrets` (Phase 9.6): `SecretStore` (get, set, delete by key), `KeychainSecretStore` over the OS keychain with `KeychainSettings` (service name, the variable that turns the keychain off, the env-file variables), its env-file mode `EnvSecretStore`, `MemorySecretStore` for tests, and `names`, the account names aidaemon's config uses (`provider_fallback_{idx}_api_key`, `http_auth_{profile}_{field}`, ...). Same keychain service, accounts, env variables and env-file format as the daemon used.
- Phase 9.6: `aidaemon-tools::services::oauth` behind the new `oauth` feature: the daemon's OAuth gateway (`OAuthGateway`: PKCE, authorization-code and client-credentials flows, callback handling, refresh, restore at startup), its built-in providers (`providers`), `CredentialReadiness` and `OAuthProviderConfig` (same `[oauth.providers.*]` keys). Tokens and client credentials go through an `aidaemon_secrets::SecretStore` under the same account names; `with_secret_set_command` names the host's command in a missing-credential error. `services::InMemoryOAuthStore`.
- Phase 9.6: `aidaemon-work::heartbeat`: what a host's background jobs report, `HeartbeatTelemetry` (the per-job table, same JSON fields), `JobObserver` (logs each `ServiceEvent` and fills it) and `DbHealthGate` (skips a tick while the database probe fails); `stores::HealthCheckStore`.
- Phase 9.6: `aidaemon-providers::chatgpt_login` behind the new `chatgpt-login` feature: the ChatGPT subscription login (PKCE sign-in, loopback or pasted callback, token exchange) and `ChatGptCredentialManager`, which owns the credentials in an `aidaemon_secrets::SecretStore` (same `oauth_openai_chatgpt_*` accounts) and serializes refresh-token rotation; `LoginSettings` names the host's product and login command and overrides the client id.
- New internal crate `aidaemon-nodes` (Phase 9.6): Nodes, the daemon's hardware companions: domain and protocol models, `NodeStore` and its tables (`store::migrate`, same DDL), the HTTP Gateway, pairing and turns (`NodeService`, with the turn's conversation behind `NodeConversationIngress`), signed OTA releases, speech, monitoring with owner alerts, announcements, the simulator and the Node tools (schemas unchanged). Settings are `config::NodesConfig` (same `[nodes]` keys); the Gateway instance key goes through an `aidaemon_secrets::SecretStore` (same account).
- New internal crate `aidaemon-terminal-bridge` (Phase 9.6): the terminal bridge (agent PTYs relayed end to end encrypted to `/agent` chat sessions, read-only code reviews, image uploads) and the local attach, share and start commands. `spawn_if_configured` takes `BridgeSettings`, a `BridgeHost` (runtime bots; relay handoff codes and session bindings) and the `SecretStore` for the bridge key (same account, same file fallback). Wire format, crypto and messages unchanged. `aidaemon-tools::permission_bypass`: the auto-approve flag list, `strip_permission_bypass_flags` and `normalize_terminal_agent_permission_aliases`, shared by the cli_agent tool and the bridge.
- Phase 9.0: the daemon's shared contract types and store traits moved into the crates that own them: approval vocabulary, `status::StatusUpdate`, `TerminalConfinement`, `NothingSentError` and the CLI-agent store into `aidaemon-tools`; `specialist::SpecialistKind` into `aidaemon-agents`; the message, dialogue, summary and prompt-snapshot stores into `aidaemon-events::stores`; `triggers::TriggerEvent` and the work-only composite stores into `aidaemon-work`; `registry` into `aidaemon-mcp`; internal `context` and `hub` modules into `aidaemon-channels`; `skills` into `aidaemon-memory`. Serde shapes unchanged.
- Phase 9.3: `aidaemon-work` holds the work domain's logic: `plans` (task plans, their store and the `task_plans` migration), `mandates::policy` and `mandates::history`, `reminders`, `schedule` (cron parsing and next-run times) and `goal_tokens` (goal cancellation and daily budget overrides). Tables unchanged.
- Phase 9.3: `aidaemon-work::tools::manage_mandates` (the `manage_mandates` tool, unchanged name, schema and confirmation cards) and `tools::objective_status`; `stores::MandateToolStore`. A host gives strategy skills through `StrategySkills`.
- Phase 9.3: `aidaemon-work::scheduler`, the goal cycle (due mandate reviews, scheduled goals and reminders, stuck and orphaned tasks, escalated recoveries, goal notifications) as `GoalCycle` and `GoalCycleService`, over `SchedulerStore`. The host gives its agent runtime (`TaskLeadHost`), channels (`NoticeDelivery`) and presentation (`WorkPresenter`). `goals::{tasks_satisfy_goal_completion, goal_completion_summary_indicates_not_finished, is_terminal_task_status}`; `goal_tokens::SCHEDULED_AUTONOMOUS_*`.
- Phase 9.3: `aidaemon-work::triggers` holds the trigger event bus (`event_bus`, `EventSender`, `EventReceiver`), `TriggerSettings` and, behind the new `email-trigger` feature, the IMAP `TriggerManager`.

## [0.20.0]: tagged with the daemon, not published to crates.io

### aidaemon-core (public contract)
- Hook-driven agent loop: `Agent` builder, streaming `Provider` with `Retry`, `Tool` with annotations, access manifests and timeout hints, five hook points.
- Receipts for every tool call, typed outcomes, limits, stuck detection, events and `RunStore`.
- Serializable `RunState` with interrupt/resume and crash-safe in-flight tool batches.
- `testing` feature: `ScriptedProvider` and conformance kits for tools and providers.

### aidaemon-sdk (public contract)
- One-crate bundle re-exporting the kernel, with a feature per subsystem.
- `preset(id)`: a working agent in about 15 lines (provider from env, default safeguard hooks, store, tools, any `MemorySystem`).
- `#[tool]` (feature `macros`, from `aidaemon-macros`): tools from async fns with a derived JSON schema and explicit effects.
- Typed structured output: `structured::complete_typed::<T>` and `AgentStructuredExt::run_typed`, with one repair retry.
- Examples: quickstart, custom tool, approvals, resume after a crash, sub-agent, memory swap, channel bot, SSE server, OpenTelemetry traces, coding agent, support triage.

### aidaemon-channels (public contract: `channel` module)
- `Channel` trait and `ChannelRunner` (one session per conversation, approvals as buttons); conformance kit for adapter authors.

### aidaemon-memory (public contract: traits)
- `MemoryStore` and `Embedder` traits; facts with supersession, episodes, hybrid recall, SQLite store, offline `HashEmbedder`, optional `fastembed`.

### Implementation tier (no stability promise)
- `aidaemon-providers`: Anthropic and OpenAI-compatible providers (and Google, xAI, ChatGPT), streaming.
- `aidaemon-tools`: workspace file tools, search, sandboxed shell, web fetch, checklist.
- `aidaemon-store-sqlite`: SQLite `RunStore` with journal, snapshots, upkeep helpers.
- `aidaemon-mcp`: MCP stdio client exposing server tools.
- `aidaemon-agents`: agents as tools with child budgets.
- `aidaemon-policies`: approvals, scope and egress guards, redaction, untrusted output, context window, memory injection, tracing.
- `aidaemon-eval`: YAML scenario eval kit with N-of-M pass rates.
- `aidaemon-channel-telegram`, `-slack`, `-discord`: channel adapters.

### Internal tier (published for the daemon, no stability promise)
- `aidaemon-events`, `aidaemon-work`, `aidaemon-decisions`.

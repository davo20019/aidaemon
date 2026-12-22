# Computer Use on macOS

`computer_use` lets the agent operate **native macOS apps** — it reads an app's
accessibility tree, optionally captures the window, and sends input to complete
a task, looping until done. It complements the `browser` tool (web pages) and
`terminal` (shell).

It is **macOS-only**, **off by default**, and **feature-gated**. You opt in by
building with the feature and enabling it in config.

---

## Why there's a setup step (read this first)

Grant **Accessibility** to read controls and send input. Grant **Screen
Recording** to capture images. Accessibility-only requests can run without
Screen Recording. macOS lets the user manage these grants in System Settings.

The catch that makes naive setups painful: macOS keys those grants to a program's
**code signature**. A bare binary built by `cargo` is *ad-hoc signed*, and that
signature changes on **every rebuild** — so the grant you made yesterday no
longer matches today's binary, and you're asked to re-approve endlessly. Running
as a launchd background agent makes it worse (the system won't reliably show the
grant dialog).

The mitigation is to package the daemon as a small signed **`.app` bundle** with
a fixed **bundle identifier** (`ai.aidaemon`), signed by a stable local identity
(`aidaemon-dev`). macOS keys the grant to the bundle's *designated requirement*
(identifier + signing certificate), which is the same across rebuilds — so in
principle re-signing a new build keeps the grant valid. The scripts below
automate this.

> **Honest caveat (self-signed dev setup):** with a *self-signed* identity on
> recent macOS, this is not bulletproof. The grant can still need re-approving
> after a rebuild, and has been observed to degrade at runtime into a
> "trusted-but-no-access" state — `AXIsProcessTrusted()` returns true while the
> actual accessibility/screen queries return an empty stub (you'll see a blank
> screenshot and an empty tree). When that happens, re-grant: System Settings →
> Privacy & Security → Accessibility (and Screen Recording), remove the
> `aidaemon` entry, re-add `~/Applications/aidaemon.app`, toggle it on, and
> restart the daemon. **The durable fix is a real Apple Developer ID
> certificate + notarization** (instead of the self-signed `aidaemon-dev`),
> which makes the grant stable across rebuilds and avoids the runtime
> degradation; sign releases with it for end users.

> One-time manual grant: unavoidable (Apple's rule).
> Re-granting after a rebuild: usually avoided with the signed bundle, but a
> self-signed dev identity may still require it (and a Developer ID fixes it).

---

## Quick start

```bash
# 1. Build with the feature.
cargo build --release --features computer_use-macos

# 2. Create a stable local signing identity (one-time, ~10s).
scripts/create-signing-identity.sh

# 3. Package as a signed .app bundle and install/start the launchd agent.
scripts/package-macos-app.sh --build      # --build does the release build for you

# 4. Enable the tool in config.toml:
#    [computer_use]
#    enabled = true

# 5. Grant permissions in System Settings → Privacy & Security:
#      • Accessibility    → enable "aidaemon"
#      • Screen Recording → enable "aidaemon" if using screenshots
#    Image capture requests Screen Recording when needed.

# 6. Screen Recording only applies after a restart, so refresh once more:
scripts/package-macos-app.sh
```

After a rebuild, re-run `scripts/package-macos-app.sh`. The bundle id and signing
identity don't change, so the grant usually carries over — but on a self-signed
dev setup you may need to re-grant if access degrades (see the caveat above). A
Developer ID identity removes that uncertainty.

---

## How it fits together

- **`scripts/create-signing-identity.sh`** — creates a self-signed
  `aidaemon-dev` code-signing certificate in your login keychain and trusts it.
  One time. (For distributing notarized releases, an Apple Developer ID is the
  production alternative — same idea, stronger trust.)
- **`scripts/package-macos-app.sh`** — copies the built binary into
  `~/Applications/aidaemon.app`, writes its `Info.plist` (bundle id `ai.aidaemon`),
  signs it with `aidaemon-dev` (or ad-hoc if the identity is missing), writes the
  launchd plist pointing at the binary **inside** the bundle, and (re)loads the
  agent. Idempotent — run it after every rebuild.
- **`aidaemon install-service`** — the built-in installer does the same bundle +
  sign + plist steps in one shot (handy for a Homebrew / release install). It
  also prefers the `aidaemon-dev` identity if present.
- **Keep-awake** — the launchd plist launches the binary *directly* (not wrapped
  in `caffeinate`, which would blur the code identity). The daemon instead spawns
  its own `caffeinate -i -w <pid>` at startup, so the Mac still won't idle-sleep
  while it runs.

## Configuration

```toml
[computer_use]
enabled = true
# Screenshot downscaling (smaller = cheaper/faster, larger = better click accuracy)
screenshot_max_width = 1280
screenshot_max_height = 800
screenshot_max_bytes = 2000000
# Accessibility-tree traversal limits
ax_max_depth = 12
ax_max_nodes = 500
action_timeout_secs = 10
# Budgets for a single GUI task
max_mutating_actions = 15
max_consecutive_observations = 3
max_wall_clock_secs = 600
# Exact bundle ids allowed to be inspected without a per-session prompt (empty by
# default — screenshots can expose private content).
always_allowed_apps = []
# Also send each screenshot to the chat channel (noisy; off by default).
mirror_screenshots_to_channel = false
```

## Choosing an observation

Any connected model with tool calling can use named accessibility controls.
Use the existing `browser` tool for web pages. For native apps, choose the
`observe` field on `computer_use` according to the task.

| Mode | Result |
| --- | --- |
| `auto` (default) | Include the image when the active model and vision settings accept PNG. Otherwise return structured state. |
| `tree` | Read accessibility controls without capturing the screen or requesting Screen Recording. |
| `changes` | For `get_app_state` and `batch`, compare with the exact supplied `snapshot_generation`. Fall back to a full tree for a different window, a truncated tree or more than 20 changed rows. |
| `image` | Require vision and include the screenshot. |

When enabled and available in the current chat, the desktop tool is included
in the initial tool list. This saves a discovery call on a new session and
adds about 800 estimated tokens to the initial tool list. After each mutation,
check the returned controls and read-only display text against the goal. If
the result is missing, ambiguous or still updating, inspect again. Always
follow a coordinate click with a separate visual observation.

Screenshot requests and coordinate clicks require image support. A tree
refresh cannot verify a coordinate click. The daemon passes intermediate
screenshots to the model in memory, scoped to a task and session. It saves an
explicit `screenshot` in the inbox and delivers it to chat. Mirroring also
sends intermediate images to chat. The model provider still receives images
when vision is used.

## Short input sequences

When the request itself names the keys and the app is running, send the batch
first, without `snapshot_generation`. Once the app is approved, the tool brings
it forward and reads it, then sends the input to that window. The result shows
the display text from before and after the input.

```json
{
  "action": "batch",
  "app": "Calculator",
  "observe": "tree",
  "expect": "789",
  "reply": "Calculator shows 789.",
  "actions": [{"action": "press_key", "key": "789"}]
}
```

A run of digits is one step. Each digit is still sent, and counted against
the input budget, as its own key press.

`expect` is the exact read-only text the app must show afterwards. The tool
waits up to two seconds for it and answers `[CONFIRMED]` only when the text was
not there before the input, so the agent need not inspect again. Anything else
is `[NOT CONFIRMED]`, with the state to judge by.

`reply` is the answer to give when the batch completes the request. If the tool
confirms the result, the answer is used without another model call. It is
judged by the same stop checks as any answer, so an unfinished part of the
request still sends the agent back to work. It is ignored when the result is
not confirmed, a coordinate click is still unchecked, an image was requested,
the batch was not the only call, or a new message arrived meanwhile.

The batch includes a fresh `get_app_state` after input. For tree observations,
the last display check supplies that snapshot. When an image is requested,
the tool captures it after polling and checks the resulting snapshot. Use
the confirmed value to answer directly if it settles the request. A pending
coordinate click still requires its own visual check.

When the steps depend on what the app shows, inspect it with `get_app_state`
first and pass its generation. The example below assumes the returned
generation was 42 and the app exposes its Find control as an accessibility
search field.

```json
{
  "action": "batch",
  "app": "Notes",
  "snapshot_generation": 42,
  "observe": "changes",
  "actions": [
    {"action": "press_key", "key": "Command+f"},
    {"action": "wait_for", "element_role": "AXSearchField"},
    {"action": "type_text", "text": "quarterly report"}
  ]
}
```

A batch accepts up to 8 steps, with at least two inputs, in one foreground
window. Only a bounded focus
probe can repeat. Use individual calls for clicks, submissions, other
shortcuts, or any step that depends on reading an earlier result.

| Task | Sequence | Required state |
| --- | --- | --- |
| Navigate or enter digits | Supported navigation keys and digits | Approved running app |
| Find text | `Command+f`, `wait_for` an `AXSearchField`, then `type_text` | Enabled search field |
| Replace a whole field | `replace_text` (or `Command+a`, then `type_text`) | Focused editable text control |
| Insert at the caret or replace a selection | `wait_for` the exact `AXTextField` or `AXTextArea` role, then `type_text` | Focused control with a readable selection and writable selected text |
| Fill multiple fields | Two or more `set_value` steps with distinct `element_index` and `value` | Exact current generation and complete tree |
| Scroll within a pane | Repeated `scroll` steps with `direction` on one axis | Focus inside a pane with a writable native scrollbar |

### Editing without extra model calls

Use whole-field replacement only when the request explicitly identifies the
entire focused content as the target. For example, to replace the contents
of an already focused scratch document in TextEdit, send one call.

```json
{
  "action": "batch",
  "app": "TextEdit",
  "observe": "tree",
  "reply": "The document now says Orbit 789.",
  "actions": [{"action": "replace_text", "text": "Orbit 789"}]
}
```

The tool binds the text control, then writes directly to it through
Accessibility. Neither part emits a global shortcut
or uses the clipboard. Selection editing preserves text outside the selected
range. These edits work on plain strings. Use individual actions where text
formatting matters. Each supplied string must be a single line of 1–1024
UTF-8 bytes. A whole-field edit replaces the complete previous value,
including any line breaks.

For forms, first inspect the window. Use the actual generation and indices
from that observation. For example, the following steps replace two fields.

```json
{
  "action": "batch",
  "app": "Example",
  "observe": "tree",
  "snapshot_generation": 7,
  "actions": [
    {"action": "set_value", "element_index": 2, "value": "Acme"},
    {"action": "set_value", "element_index": 5, "value": "North"}
  ]
}
```

The tool binds all fields before writing any of them. It checks each original
value before setting it, reads it back and checks every edited field again
after the refresh. Omit `expect` for edits. Confirmation comes from the fields
themselves. An already matching field needs no write. Unsupported controls,
secure fields, dialogs, changed targets and lost focus stop the sequence.

A scroll step moves roughly one visible page, clamped at either end. The
batch stays on one axis in the original pane. It requires a writable native
scrollbar and measurable content and viewport sizes. It checks the scrollbar
position after each change and never sends a mouse event.

Text edits and scrolling require an already focused window. They do not
activate a background document. The tool reserves the input budget up front.
A wait costs no input. Activation costs one when performed. If a step fails,
previous writes can persist and the budget stays charged. Inspect before
continuing and never replay the whole sequence blindly.

## Safety model

The app approval covers inspection and control. A session grant is scoped
to the bundle identifier. Consequential clicks still require a separate
one-use confirmation. A batch stays in the window identified by its current
snapshot or by the fresh observation taken before input. It
stops on an unverified target and never activates another app.
A paired owner's takeover interrupts local input. Keep the Mac unlocked
and avoid moving focus while an operation is in progress.

## Troubleshooting

- **"Accessibility permission is required" even though it's on** — the granted
  entry is for an older signature. Re-run `scripts/package-macos-app.sh` (re-signs
  with the stable identity); if you never created the identity, run
  `scripts/create-signing-identity.sh` first, then remove the stale "aidaemon"
  row in System Settings → Accessibility and let it be recreated.
- **"Screen Recording permission is required"** — grant it, then restart the
  daemon (`scripts/package-macos-app.sh` or
  `launchctl kickstart -k gui/$(id -u)/ai.aidaemon`); Screen Recording grants only
  take effect for a freshly started process.
- **"No capturable window" / "No running app matching X"** — the target app
  isn't open or isn't frontmost. Ask the agent to open/activate it first
  (`activate_app` is an explicit, approved step — `get_app_state` never steals
  focus).
- **Clicks abort with "Foreground target mismatch"** — the target app lost focus
  (you or another app grabbed it) mid-action. This is the safety guard working;
  re-issue the request without competing for the cursor.

## Measuring performance

Run the manual benchmarks on macOS in the same build profile for both versions.

```bash
cargo test -p aidaemon-runtime --features computer_use-macos --lib computer_use::benchmarks -- --ignored --nocapture --test-threads=1
```

The first benchmark times discovery of real running applications. It prints
only aggregate timings. The second runs a scripted Calculator through tool
dispatch, entering three digits between an initial and a final inspection.
Separate calls require five tool results. A batch requires three. The fake
desktop returns a tiny image and no real input is sent. Neither benchmark
includes model inference, real UI rendering or the time a user spends on
approvals. Compare median and p95 separately. The discovery test discards
one warm-up and times 21 samples. Each Calculator variant discards five
warm-ups and times 101 samples.

To diagnose a live session, debug tracing reports `discovery_us`, `ax_us`
and `image_us` separately. The action event's `duration_ms` measures local
dispatch. Use the whole task duration to judge improvements to model-driven
workflows.

### Local comparison

Measured on Apple Silicon in the debug test profile against the pre-change
implementation at `22087b0d` with the benchmark harness added. Each column
shows the median of three runs' medians in milliseconds. Concurrent builds
were running, so these numbers are indicative of this host.

| Operation | Before | After |
| --- | ---: | ---: |
| Real macOS app discovery | 930.608 | 12.357 |
| Scripted Calculator, five calls with images | 0.967 | 0.119 |
| Scripted Calculator, three calls with images | — | 0.122 |
| Scripted Calculator, five tree-only calls | — | 0.098 |
| Scripted Calculator, three tree-only calls | — | 0.118 |

Discovery found the same 19 app PIDs in a separate side-by-side check.
The scripted timings stop at the tool result, before model encoding and
delivery. Batching saves two tool results and two refreshes in this example.
The local cost of validation and yielding between inputs is visible with a
trivial fake desktop. No model-driven task speedup is inferred from these
microbenchmarks.

### Live application comparison

These measurements predate initial tool loading and the addition of display
text to mutation results. They include model calls. The timer covered a complete
`Agent::handle_message` turn through its final reply, with an independent
Accessibility check of the actual result afterward. Each app was open,
focused and approved in a fresh test session. Launch, setup, user approval
time and chat delivery were excluded.

| Workflow | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Calculator, enter 789 and verify | 49.16 s | 18.23 s | 2.70× |
| TextEdit, replace the scratch document text and verify | 38.64 s | 23.22 s | 1.66× |

The release/0.30.3 test harness compared the desktop tool from `22087b0d`
with the updated tool using the same GPT-6.2-Sol backend. Each cell is the
mean of two runs with the order reversed for the second pair. Both versions
inspected the app before and after input. The updated version also received
guidance to prefer the accessibility tree and batch consecutive digits.
All eight final turns returned the expected result. The sample is small
and specific to these tasks, model, permissions and host load.

### Agent loop with a simulated Calculator

A separate follow-up timed the same agent entry point and live model with
a scripted Calculator. Both versions received the same request to batch
the digits 7, 8, 9 and verify the display using a fresh tree observation.
The harness checked the recorded inputs and the final answer. This measures
agent latency without macOS interactions.

| Tool configuration | Turn times | Mean | Main model calls per turn |
| --- | --- | ---: | ---: |
| Deferred discovery and earlier refresh (`0137ae98`) | 17.75 s, 16.16 s | 16.96 s | 5 |
| Initial tool list and display text in the refresh | 16.52 s, 15.70 s | 16.11 s | 4 |

The order reversed for the second pair. The model still requested a separate
read after input in all four turns. The scripted integration test exercises
a three-call path, which depends on the model accepting the refreshed state.
Two pairs are too few to establish a reliable wall-time improvement.

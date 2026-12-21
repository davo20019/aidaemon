# clients/app: agent guide

The AIDaemon app: one Rust crate on Native Shell (nsh 0.10.1 from crates.io,
with the matching nsh CLI in CI and releases; `scripts/ci-nsh-pin.py` and
`scripts/ci-nsh-runtime.sh` stay ready to carry any future `[patch.crates-io]`
pin into `nsh package` and its Android Java runtime) for desktop, web,
terminal, iOS and Android. `CLAUDE.md` is a symlink to this file.
It is its own Cargo workspace; the root workspace excludes it, so the
root's `cargo test`/clippy never build it. Run its checks here.

## Build, run, test

```sh
cargo check --all-targets && cargo clippy --all-targets -- -D warnings
cargo test                 # headless, on the real engine (tests/app.rs)
cargo test --release --test perf -- --ignored --nocapture   # startup, 500-row sidebar, long conversation, CPU per streamed word
nsh run                    # desktop window against the local daemon
nsh test --target tui      # the terminal build
CC_wasm32_unknown_unknown=/opt/homebrew/opt/llvm/bin/clang \
AR_wasm32_unknown_unknown=/opt/homebrew/opt/llvm/bin/llvm-ar \
nsh package --target web   # .nsh/out/AIDaemon; needs wasm-bindgen-cli 0.2.129
./web-opt.sh               # binaryen's wasm-opt over it, where installed (releases run it)
```

The phones build the library alone (`src/main.rs` is the desktops' binary):

```sh
nsh package --target android --abi arm64-v8a   # .apk; needs ANDROID_HOME, a JDK and the NDK
nsh package --target ios-simulator --run       # needs Xcode
nsh run --target android                       # or ios: hot reload on a device or simulator
```

The app shows its own version on the System page (`link::app_version`, from
`build.rs`: `AIDAEMON_APP_VERSION`/`AIDAEMON_APP_BUILD` when packaging sets
them, else `nsh.json`); pass the same values as `--app-version`/`--build`.

A phone never runs the daemon (`link::RUNS_DAEMON` is false, `link::MOBILE`
true): it pairs from a `/pair_device` link or an opened `aidaemon-pair:`
link (`nsh.json` `schemes`; the desktop's Settings → Paired devices → Pair a
phone shows one as a QR code, `features::pairing::pair_phone`) as `ClientKind::Mobile`, keeps its key through
`aidaemon_client_core::local::device_store` (the iOS keychain; on Android a
file in the app's data directory) and offers "Pair again" when the daemon
refuses it. Android's TLS trusts the bundled Mozilla roots: its platform
verifier needs a Java component nsh's APK does not ship.

A plain `cargo check --target wasm32-unknown-unknown` needs
`RUSTFLAGS='--cfg getrandom_backend="custom"'` (nsh's web build sets it;
`src/link/random.rs` supplies the backend).

On a site of its own (the project's web app), the web build reaches the
daemon by key over iroh instead: a pairing link carrying `remote=iroh://…`
switches the page to it (`src/link/web.rs`, `js/browser.js`). The app then
addresses the daemon at `<site>/_daemon`; `remote/sw.js` (a service worker)
hands requests there to the page, and sockets there go straight to the iroh
module (`remote/`, its own wasm module and workspace, loaded only then).
`remote/build.sh [out]` builds it into the web package after
`nsh package --target web`. The demo gateway with `AIDAEMON_DEMO_REMOTE=1`
prints such a link (put the site's address before the `#`). The Claude app's
built-in browser refuses service workers: test with Playwright's Chromium.

The web build is served by the gateway from `[client_gateway] app_dir`
at `/client/v1/next/` (same origin, so sign-in needs no CORS). The demo
gateway serves it with
`AIDAEMON_APP_DIR=<path to .nsh/out/AIDaemon> cargo run -p aidaemon-client-gateway --example demo_gateway -- <port>`;
its pairing link approves itself (use `/client/v1/next/#offer=…`). With
`AIDAEMON_DEMO_SETUP=1` it starts in first-run setup with a model found
(`=none`: with none), so the setup screens can be tried with no real key.
With `AIDAEMON_DEMO_NO_MODEL=1` it runs as a new daemon with no model
(protocol 1.68): the welcome says `model_connected: false` (and
`may_connect_model: true`: its paired device may), setup is done,
`list_models` offers no providers and two ready coding agents (Claude Code,
Codex), a send that needs the model is refused with `no_model`, one to a
conversation set to a coding agent gets the usual reply, and the connect
panel's `model_setup` steps (the model found here, or any key) connect a
model at once (`model_connection_changed`), after which sends work.
`AIDAEMON_DEMO_NO_MODEL=empty` is the same with no conversations and no
projects, so the empty first screen (terminal, coding agent, chat) shows.

## Invariants

- Read the nsh guides before writing UI (nsh repo `skills/nsh`, tag
  v0.10.1): components run once, only bindings rerun; never invent an API,
  look it up in the resolved crate source.
- Features build only from `src/ui/` (tokens, motion, styled controls). No
  raw colours, radii or font sizes in `src/features/`; a missing look is a
  new variant in `src/ui/` first. `DESIGN.md` holds the standards and the
  motion inventory; update it with each screen.
- One link per platform, one protocol brain: `aidaemon-client-core`'s
  `LinkMachine` (resume, resend, ping, backoff) and `State` reducer. Desktop
  and terminal run the core's tokio link on nsh's `background` threads
  (`src/link/native.rs`); the browser drives `LinkMachine` over the page's
  WebSocket (`src/link/web.rs`, `js/browser.js`). Do not add protocol logic
  to the app.
- The browser's device key is WebCrypto, non-extractable, in IndexedDB
  `aidaemon-client` (the name the retired TypeScript client used; keep it).
  Never store a key a script can read. One exception: over iroh, the
  endpoint key the page dials with (localStorage `aidaemon.endpoint`), since
  iroh needs its bytes. It names the connection only: signing in still
  takes the device key, and the daemon ties each token to that endpoint.
  Over iroh the page holds no token: its socket's upgrade carries a
  sign-in signed with the device key for this daemon and that endpoint,
  taken once (protocol 1.48, `signin::socket_sign_in`); a refused one
  falls back to the challenge sign-in for the rest of the page's life.
- Model output renders as Markdown with HTML off (`html: false`).
- Pages are kept, not rebuilt: a hidden page still lives. A page's key
  bindings and timers go in `ui::while_shown`; fresh data is asked for
  where the store opens the page, not in the page's builder. Long lists
  are made a page at a time (`ui::Paged`).
- Nothing but drawing lives in the app. Connection state, the reducer,
  reads and their request ids, turns' activity, uploads, unread and
  stopping, coding detection, platform naming and sign-in are
  `aidaemon-client-core` (`client::Client`, `state`, `machine`, `signin`),
  so another UI toolkit reuses them unchanged. The store (`src/store/`)
  holds one `Client` in a signal (pages read it through memos, so a page
  rebuilds only when its own read changes) plus screen-only state (page,
  panes, selection, drafts, toasts, filters, this device's pins). It is
  the only writer of app state; screens call its methods. A new daemon read
  or command goes into `Client` first, with a unit test there.
- New daemon data (goals, mandates, coding receipts, the dashboard's
  status/health/usage) arrives as typed gateway protocol additions first:
  `crates/client-protocol`, the schema export and its test, golden
  fixtures, the gateway's `dispatch` arm and `ClientHost`, then the
  reducer and its fixtures. Then the screen.

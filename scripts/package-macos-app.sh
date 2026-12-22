#!/bin/bash
#
# Package the aidaemon daemon as a signed macOS .app bundle and (re)install it
# as a launchd agent. Run this once to install, and again after every rebuild
# to refresh the bundle — re-signing with the same identity keeps your
# Accessibility / Screen Recording grants intact (they are keyed to the bundle
# id, not the binary hash).
#
# Prereq: a "aidaemon-dev" signing identity (run scripts/create-signing-identity.sh
# first). If it is missing, this falls back to ad-hoc signing, which works for an
# install-once setup but loses the grant on each rebuild.
#
# Usage:
#   scripts/package-macos-app.sh                 # uses target/release if present, else target/debug
#   scripts/package-macos-app.sh --debug         # force the debug build
#   scripts/package-macos-app.sh --build         # cargo build --release --features computer_use-macos first
#   scripts/package-macos-app.sh --build --debug # fast DEBUG build (no release opt) — for local/dev
#
# AIDAEMON_EXTRA_FEATURES adds cargo features to --build, e.g.
#   AIDAEMON_EXTRA_FEATURES=slack scripts/package-macos-app.sh --build
#
# See COMPUTER_USE_MACOS.md for the full walkthrough.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$PROJECT_DIR/target}"
APP="$HOME/Applications/aidaemon.app"
LABEL="ai.aidaemon"
BUNDLE_ID="ai.aidaemon"
IDENTITY="aidaemon-dev"
LOG_DIR="$HOME/Library/Logs/aidaemon"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
VERSION="$(grep -m1 '^version' "$PROJECT_DIR/Cargo.toml" | sed -E 's/.*"([^"]+)".*/\1/')"

PROFILE=""
DO_BUILD=0
for arg in "$@"; do
  case "$arg" in
    --debug) PROFILE="debug" ;;
    --release) PROFILE="release" ;;
    --build) DO_BUILD=1 ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done

if [ "$DO_BUILD" = "1" ]; then
  BUILD_FEATURES="computer_use-macos${AIDAEMON_EXTRA_FEATURES:+,$AIDAEMON_EXTRA_FEATURES}"
  if [ "$PROFILE" = "debug" ]; then
    # Fast dev path: skip release optimization/LTO. Compiles far quicker; the
    # binary runs slower, which is fine for local iteration.
    echo "Building DEBUG (fast, local/dev) with computer_use-macos..."
    ( cd "$PROJECT_DIR" && cargo build --features "$BUILD_FEATURES" )
    PROFILE="debug"
  else
    echo "Building release with computer_use-macos..."
    ( cd "$PROJECT_DIR" && cargo build --release --features "$BUILD_FEATURES" )
    PROFILE="release"
  fi
fi

if [ -z "$PROFILE" ]; then
  if [ -x "$TARGET_DIR/release/aidaemon" ]; then PROFILE="release"; else PROFILE="debug"; fi
fi
BIN="$TARGET_DIR/$PROFILE/aidaemon"
[ -x "$BIN" ] || { echo "error: $BIN not found — build first (e.g. --build)" >&2; exit 1; }

echo "Packaging $PROFILE binary -> $APP"
mkdir -p "$APP/Contents/MacOS" "$LOG_DIR"
chmod 700 "$LOG_DIR"
touch "$LOG_DIR/stderr.log"
chmod 600 "$LOG_DIR/stderr.log"
cp "$BIN" "$APP/Contents/MacOS/aidaemon"
# Settings offers using the locked Mac only with these programs, built and
# signed with a Developer ID beforehand (macos/locked-use/build.sh).
LOCKED_USE="$PROJECT_DIR/macos/locked-use/build"
rm -rf "$APP/Contents/Resources/locked-use"
if codesign --verify --strict "$LOCKED_USE/aidaemon-unlock-guard" 2>/dev/null; then
  mkdir -p "$APP/Contents/Resources/locked-use"
  cp -R "$LOCKED_USE/" "$APP/Contents/Resources/locked-use/"
fi

# Each agent's own pointer on the screen. Without it, none is shown.
CURSORS="$APP/Contents/Resources/aidaemon-cursors"
mkdir -p "$APP/Contents/Resources"
if command -v swiftc >/dev/null; then
  if [ ! -x "$CURSORS" ] || [ "$PROJECT_DIR/macos/agent-cursors/cursors.swift" -nt "$CURSORS" ]; then
    swiftc -O -target "$(uname -m)-apple-macos13.0" "$PROJECT_DIR/macos/agent-cursors/cursors.swift" -o "$CURSORS"
  fi
else
  echo "warning: no swiftc, so agents' pointers will not be shown." >&2
fi

cat > "$APP/Contents/Info.plist" <<PLISTEOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key><string>$BUNDLE_ID</string>
    <key>CFBundleName</key><string>aidaemon</string>
    <key>CFBundleExecutable</key><string>aidaemon</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleVersion</key><string>$VERSION</string>
    <key>CFBundleShortVersionString</key><string>$VERSION</string>
    <key>LSUIElement</key><true/>
    <key>LSMinimumSystemVersion</key><string>13.0</string>
</dict>
</plist>
PLISTEOF

if security find-identity -v -p codesigning 2>/dev/null | grep -q "$IDENTITY"; then
  SIGN_AS="$IDENTITY"
  echo "Signing with stable identity '$IDENTITY' (grants survive rebuilds)."
else
  SIGN_AS="-"
  echo "warning: '$IDENTITY' identity not found — using ad-hoc signature." >&2
  echo "         Grants will reset on each rebuild. Run scripts/create-signing-identity.sh." >&2
fi
[ ! -x "$CURSORS" ] || codesign -f -s "$SIGN_AS" --identifier "$BUNDLE_ID.cursors" --timestamp=none "$CURSORS"
codesign -f -s "$SIGN_AS" --identifier "$BUNDLE_ID" --timestamp=none "$APP"
codesign --verify --deep --strict "$APP"

# launchd hands a process a minimal PATH (/usr/bin:/bin:…). Preserve every
# absolute search directory from the trusted packaging environment, then add
# portable user-local and system fallbacks. This is executable-agnostic: new
# language runtimes do not require another package-script special case.
DAEMON_PATH=""
OLD_IFS="$IFS"
IFS=:
for path_dir in ${PATH:-}; do
  case "$path_dir" in
    /*) case ":$DAEMON_PATH:" in *":$path_dir:"*) ;; *) DAEMON_PATH="${DAEMON_PATH:+$DAEMON_PATH:}$path_dir" ;; esac ;;
  esac
done
IFS="$OLD_IFS"
for path_dir in "$HOME/.local/bin" "$HOME/.cargo/bin" "$HOME/.npm-global/bin" "$HOME/.bun/bin" "$HOME/.deno/bin" "$HOME/go/bin" "$HOME/bin" /opt/homebrew/bin /opt/homebrew/sbin /usr/local/bin /usr/local/sbin /usr/bin /bin /usr/sbin /sbin; do
  case ":$DAEMON_PATH:" in *":$path_dir:"*) ;; *) DAEMON_PATH="${DAEMON_PATH:+$DAEMON_PATH:}$path_dir" ;; esac
done

# Where the daemon runs from (its config.toml, .env and database): the
# folder the installed daemon already runs from, so a build from another
# checkout (a git worktree) replaces the binary without moving the daemon to
# a folder with no config, where it would start in first-run setup.
# AIDAEMON_WORK_DIR moves it on purpose; a first install uses this checkout.
WORK_DIR="${AIDAEMON_WORK_DIR:-}"
if [[ -z "$WORK_DIR" && -f "$PLIST" ]]; then
  WORK_DIR="$(plutil -extract WorkingDirectory raw -o - "$PLIST" 2>/dev/null || true)"
fi
WORK_DIR="${WORK_DIR:-$PROJECT_DIR}"

# ProcessType Interactive: see write_launch_agent in src/daemon.rs.
cat > "$PLIST" <<PLISTEOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>$LABEL</string>
    <key>ProgramArguments</key>
    <array><string>$APP/Contents/MacOS/aidaemon</string></array>
    <key>WorkingDirectory</key><string>$WORK_DIR</string>
    <key>EnvironmentVariables</key>
    <dict><key>PATH</key><string>$DAEMON_PATH</string></dict>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>ProcessType</key><string>Interactive</string>
    <key>StandardOutPath</key><string>/dev/null</string>
    <key>StandardErrorPath</key><string>$LOG_DIR/stderr.log</string>
</dict>
</plist>
PLISTEOF

bootstrap_agent() {
  local attempt bootstrap_output
  for attempt in 1 2 3 4 5; do
    if bootstrap_output=$(launchctl bootstrap "gui/$(id -u)" "$PLIST" 2>&1); then
      if [ "$attempt" != "1" ]; then
        echo "launchd bootstrap accepted on retry $attempt."
      fi
      return 0
    fi
    if [ "$attempt" != "5" ]; then
      sleep "$attempt"
    fi
  done
  printf '%s\n' "$bootstrap_output" >&2
  echo "error: launchd did not accept $PLIST after 5 attempts" >&2
  return 1
}

# `bootout` returns before launchd finishes removing the service while the
# daemon drains; a bootstrap in that window fails with "5: Input/output error".
wait_for_unload() {
  local waited=0
  while launchctl print "gui/$(id -u)/$LABEL" >/dev/null 2>&1; do
    if [ "$waited" -ge 60 ]; then
      echo "warning: $LABEL still registered after 30s; bootstrapping anyway" >&2
      return 0
    fi
    sleep 0.5
    waited=$((waited + 1))
  done
}

reload_agent() {
  if launchctl print "gui/$(id -u)/$LABEL" >/dev/null 2>&1; then
    launchctl bootout "gui/$(id -u)/$LABEL"
    wait_for_unload
    bootstrap_agent
    echo "Reloaded existing launchd agent."
  else
    bootstrap_agent
    echo "Bootstrapped launchd agent."
  fi
}

# (Re)load the launchd agent, from a process the daemon does not stop.
# Stopping the daemon (bootout) stops the processes of its own runs: a deploy
# a coding agent it launched started (its process group, and the run's tag,
# AIDAEMON_CLI_RUN, in its environment) was stopped between bootout and
# bootstrap, and the agent stayed unloaded (live 2026-12-06). The reload runs
# in its own session without that tag, so it finishes whoever started the
# deploy; this script waits for its result and prints it.
RELOAD_LOG="$LOG_DIR/deploy-reload.log"
env -u AIDAEMON_CLI_RUN PLIST="$PLIST" LABEL="$LABEL" nohup /usr/bin/perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' \
  /bin/bash -c "$(declare -f bootstrap_agent wait_for_unload reload_agent); reload_agent" \
  >"$RELOAD_LOG" 2>&1 </dev/null &
RELOAD_PID=$!
if wait "$RELOAD_PID"; then
  cat "$RELOAD_LOG"
else
  cat "$RELOAD_LOG" >&2
  echo "error: the launchd reload failed (see $RELOAD_LOG)" >&2
  exit 1
fi

# Best-effort: re-assert the flags the local llama-server must carry (e.g.
# --mlock; see ensure-llama-flags.sh for the current set and rationale). The
# llama plist is hand-managed and not generated here, so this guards against it
# being recreated without the flag. Idempotent no-op when already present;
# never fatal to the daemon deploy.
if [[ -x "$PROJECT_DIR/scripts/ensure-llama-flags.sh" ]]; then
  "$PROJECT_DIR/scripts/ensure-llama-flags.sh" || echo "warning: ensure-llama-flags.sh failed (non-fatal)"
fi

echo
echo "Done. aidaemon.app installed and running ($VERSION, $PROFILE)."
echo "If this is your first install (or you switched signing identity), grant:"
echo "  • System Settings → Privacy & Security → Accessibility      → enable 'aidaemon'"
echo "  • System Settings → Privacy & Security → Screen Recording   → enable 'aidaemon'"
echo "then re-run this script (or restart the daemon) so Screen Recording takes effect."
echo "Full walkthrough: COMPUTER_USE_MACOS.md"

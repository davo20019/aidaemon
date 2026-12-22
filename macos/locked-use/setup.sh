#!/bin/bash
# Turns locked use on or off on this Mac. The daemon carries this text and runs
# it as root through macOS's own password window (`src/startup/unlock.rs`), so
# nothing it runs comes from a file another program could change; the programs
# it installs are checked after root has its own copy.
#
# It adds one entry to the screen unlock rule. The password screen and other
# apps' entries stay, and anything that fails turns all of it off again.
#
# Usage: setup.sh on <folder of build.sh> <user id> <phone key, hex> <its code> <Apple team id>
#        setup.sh update <folder of build.sh> <Apple team id>   (keeps the phone)
#        setup.sh off
#        setup.sh edit add|remove <plist>   (a copy of a rule; for the tests)
# The last line it prints is "ok" or "error: <why>".
set -uo pipefail
umask 022
PATH=/usr/bin:/bin:/usr/sbin:/sbin
RULE=system.login.screensaver
RIGHT=ai.aidaemon.unlock
PASSWORD=use-login-window-ui
LABEL=ai.aidaemon.unlock-guard
DIR="/Library/Application Support/AIDaemonUnlock"
HELPERS=/Library/PrivilegedHelperTools
GUARD=$HELPERS/aidaemon-unlock-guard
PLUGINS=/Library/Security/SecurityAgentPlugins
DAEMON=/Library/LaunchDaemons/$LABEL.plist
PB=/usr/libexec/PlistBuddy
DOCTYPE='<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">'

# The rule's entries, one per line.
entries() {
  local i=0 e
  while e=$($PB -c "Print :rule:$i" "$1" 2>/dev/null); do echo "$e"; i=$((i + 1)); done
}
index_of() { entries "$2" | grep -nxF -- "$1" | head -1 | cut -d: -f1; }
others() { entries "$1" | grep -vxF -- "$RIGHT"; }

edit() { # add|remove file
  local at before
  # Only the shape known to work: any one entry is enough, the password is one.
  [ "$($PB -c 'Print :class' "$2" 2>/dev/null)" = rule ] && [ "$($PB -c 'Print :k-of-n' "$2" 2>/dev/null)" = 1 ] \
    && [ -n "$(index_of "$PASSWORD" "$2")" ] || return 1
  before=$(others "$2")
  while at=$(index_of "$RIGHT" "$2"); [ -n "$at" ]; do $PB -c "Delete :rule:$((at - 1))" "$2" || return 1; done
  if [ "$1" = add ]; then
    at=$(index_of "$PASSWORD" "$2")
    $PB -c "Add :rule:$((at - 1)) string $RIGHT" "$2" || return 1
  fi
  [ "$before" = "$(others "$2")" ]
}

set_rule() { # add|remove: changes the real rule and reads it back
  security authorizationdb read "$RULE" > "$T/before" 2>/dev/null || return 1
  [ "$1" = add ] || [ -n "$(index_of "$RIGHT" "$T/before")" ] || return 0
  cp "$T/before" "$T/after" && edit "$1" "$T/after" || return 1
  if security authorizationdb write "$RULE" < "$T/after" 2>/dev/null \
    && security authorizationdb read "$RULE" > "$T/now" 2>/dev/null \
    && [ "$(entries "$T/now")" = "$(entries "$T/after")" ]; then return 0; fi
  security authorizationdb write "$RULE" < "$T/before" 2>/dev/null
  return 1
}

# Asks macOS for our entry's answer: "yes", "no", or "no answer" when it hangs,
# as it does for an add-on it cannot load.
ask_right() {
  local pid n
  security authorize -u "$RIGHT" >/dev/null 2>&1 & pid=$!
  for n in $(seq 60); do
    if ! kill -0 "$pid" 2>/dev/null; then
      if wait "$pid"; then echo yes; else echo no; fi
      return 0
    fi
    sleep 0.1
  done
  kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  echo "no answer"
}

turn_off() {
  # Never pull the add-on out from under a rule that still names it.
  set_rule remove || return 1
  security authorizationdb remove "$RIGHT" 2>/dev/null
  security authorizationdb remove "$RIGHT.test" 2>/dev/null
  launchctl bootout "system/$LABEL" 2>/dev/null
  rm -rf "$PLUGINS/AIDaemonUnlock.bundle" "$DAEMON" "$GUARD" "$HELPERS/aidaemon-cover" "$DIR" "/var/run/$LABEL.sock"
}

fail() { echo "error: $1"; exit 1; }
undo() { # Once something was changed, a failure leaves nothing of it.
  turn_off || fail "$1 It could not be undone in full: turn this off in Settings."
  fail "$1 Nothing was left on your Mac."
}

turn_on() { # folder, user id, key, code, team
  [[ "$2" =~ ^[1-9][0-9]*$ && "$3" =~ ^04[0-9a-f]{128}$ && "$4" =~ ^[0-9a-f]{4}(-[0-9a-f]{4}){3}$ && "$5" =~ ^[A-Z0-9]{10}$ ]] \
    || fail "The phone's key is not one this Mac can use."
  install "$1" "$5" "$2" "$3" "$4"
}

update() { # folder, team
  [ -f "$DIR/phone" ] || fail "This is not turned on."
  [[ "$2" =~ ^[A-Z0-9]{10}$ ]] || fail "The programs name no maker."
  install "$1" "$2"
}

install() { # folder, team, and for a new phone: user id, key, code
  local item answer= version
  security authorizationdb read "$RULE" > "$T/rule" 2>/dev/null && edit add "$T/rule" \
    || fail "This Mac's unlock settings are not ones AIDaemon knows, so it did not change them."
  mkdir "$T/new" && cp -R "$1/AIDaemonUnlock.bundle" "$1/aidaemon-unlock-guard" "$1/aidaemon-cover" "$T/new/" \
    || fail "Part of AIDaemon is missing. Install the app again."
  # Readable by all: macOS loads the add-on, and AIDaemon starts the cover, as other users.
  chown -R root:wheel "$T/new" && chmod -R u=rwX,go=rX "$T/new" || fail "The files could not be copied."
  for item in AIDaemonUnlock.bundle aidaemon-unlock-guard aidaemon-cover; do
    [ ! -L "$T/new/$item" ] && codesign --verify --strict -R="anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] and certificate leaf[subject.OU] = \"$2\"" "$T/new/$item" 2>/dev/null \
      || fail "Part of AIDaemon was changed or not signed by its maker. Install the app again."
  done

  # Checked above, so a download's mark must not keep macOS from loading it.
  xattr -cr "$T/new" 2>/dev/null
  launchctl bootout "system/$LABEL" 2>/dev/null
  mkdir -p "$HELPERS" "$PLUGINS" && rm -rf "$PLUGINS/AIDaemonUnlock.bundle" \
    && mv "$T/new/AIDaemonUnlock.bundle" "$PLUGINS/" \
    && mv -f "$T/new/aidaemon-unlock-guard" "$T/new/aidaemon-cover" "$HELPERS/" \
    || undo "The files could not be put in place."
  cat > "$DAEMON" <<P || undo "The files could not be put in place."
<?xml version="1.0" encoding="UTF-8"?>
$DOCTYPE
<plist version="1.0"><dict>
<key>Label</key><string>$LABEL</string>
<key>ProgramArguments</key><array><string>$GUARD</string><string>serve</string></array>
<key>RunAtLoad</key><true/><key>KeepAlive</key><true/>
</dict></plist>
P
  chown root:wheel "$DAEMON" && chmod 644 "$DAEMON" || undo "The files could not be put in place."
  for item in $(seq 20); do # launchd may still be ending the one before.
    launchctl bootstrap system "$DAEMON" 2>/dev/null && answer=started && break
    sleep 0.25
  done
  [ -n "$answer" ] || undo "The unlock guard could not start."
  security authorizationdb write "$RIGHT" >/dev/null 2>&1 <<P || undo "macOS did not take AIDaemon's own rule."
<?xml version="1.0" encoding="UTF-8"?>
$DOCTYPE
<plist version="1.0"><dict>
<key>class</key><string>evaluate-mechanisms</string>
<key>mechanisms</key><array><string>AIDaemonUnlock:allow,privileged</string></array>
<key>shared</key><false/><key>tries</key><integer>1</integer>
</dict></plist>
P
  if [ $# = 5 ]; then
    "$GUARD" enroll "$3" "$4" "$5" >/dev/null 2>&1 || undo "Your phone's key was not accepted."
  fi
  # An add-on that hangs here would hang the lock screen too, and one that says
  # yes with nothing approved must never get near it.
  [ "$(ask_right)" = no ] || undo "macOS could not use AIDaemon's part."
  set_rule add || undo "macOS did not keep the change."
  # Only says whether an update is ready; nothing is trusted for it.
  version=$(head -c 64 "$1/version" 2>/dev/null | tr -cd 0-9a-f)
  echo "$version" > "$DIR/version"
}

if [ "${1:-}" = edit ]; then
  [ $# = 3 ] && [[ "$2" =~ ^(add|remove)$ ]] || fail "usage: setup.sh edit add|remove <plist>"
  edit "$2" "$3"; exit
fi
[ "$(id -u)" = 0 ] || fail "This needs an administrator."
T=$(mktemp -d /private/var/root/aidaemon-unlock.XXXXXX) || fail "The files could not be copied."
trap 'rm -rf "$T"' EXIT
case "${1:-} $#" in
  "on 6") turn_on "${@:2}" ;;
  "update 3") update "${@:2}" ;;
  "off 1") turn_off || fail "The unlock settings could not be changed back. Nothing was removed." ;;
  *) fail "usage: setup.sh on <folder> <user id> <key> <code> <team> | update <folder> <team> | off" ;;
esac
echo ok

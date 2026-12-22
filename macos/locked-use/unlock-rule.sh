#!/bin/bash
# Stage 2: adds AIDaemon's entry to this Mac's screen unlock rule, or takes it
# out. Every other entry stays: the password screen, and other apps' add-ons.
# Usage: sudo ./unlock-rule.sh add|remove
#        ./unlock-rule.sh edit add|remove <plist>   (a copy; for the tests)
set -euo pipefail
RULE=system.login.screensaver
RIGHT=ai.aidaemon.unlock
PASSWORD=use-login-window-ui
DIR="/Library/Application Support/AIDaemonUnlock"
BUNDLE=/Library/Security/SecurityAgentPlugins/AIDaemonUnlock.bundle
PB=/usr/libexec/PlistBuddy
fail() { echo "$1" >&2; exit 1; }
. "$(dirname "$0")/ask-right.sh"

# The rule's entries, one per line.
entries() {
  local i=0 e
  while e=$($PB -c "Print :rule:$i" "$1" 2>/dev/null); do echo "$e"; i=$((i + 1)); done
}
index_of() { entries "$2" | grep -nxF -- "$1" | head -1 | cut -d: -f1; }
others() { entries "$1" | grep -vxF -- "$RIGHT" || true; }

edit() { # add|remove file
  local at before
  # Only the shape known to work: any one entry is enough, the password is one.
  [ "$($PB -c 'Print :class' "$2" 2>/dev/null)" = rule ] && [ "$($PB -c 'Print :k-of-n' "$2" 2>/dev/null)" = 1 ] \
    && [ -n "$(index_of "$PASSWORD" "$2")" ] || { echo "the unlock rule is not one this script knows" >&2; return 1; }
  before=$(others "$2")
  while at=$(index_of "$RIGHT" "$2"); [ -n "$at" ]; do $PB -c "Delete :rule:$((at - 1))" "$2"; done
  if [ "$1" = add ]; then
    at=$(index_of "$PASSWORD" "$2")
    $PB -c "Add :rule:$((at - 1)) string $RIGHT" "$2"
  fi
  [ "$before" = "$(others "$2")" ] || { echo "another entry would have changed" >&2; return 1; }
}

if [ "${1:-}" = edit ]; then
  [ $# = 3 ] && [[ "$2" =~ ^(add|remove)$ ]] || fail "usage: $0 edit add|remove <plist>"
  edit "$2" "$3"; exit
fi
[ $# = 1 ] && [[ "$1" =~ ^(add|remove)$ ]] || fail "usage: sudo $0 add|remove"
[ "$(id -u)" = 0 ] || fail "run with sudo"
T=$(mktemp -d /private/var/root/aidaemon-rule.XXXXXX); trap 'rm -rf "$T"' EXIT
security authorizationdb read "$RULE" > "$T/before" 2>/dev/null || fail "the unlock rule could not be read"
cp "$T/before" "$T/after"
edit "$1" "$T/after" || fail "nothing was changed"

if [ "$1" = add ]; then
  codesign --verify --strict "$BUNDLE" 2>/dev/null || fail "the add-on is not installed; run install-test.sh first"
  [ -f "$DIR/phone" ] || fail "no phone is enrolled yet"
  security authorizationdb read ai.aidaemon.unlock.test >/dev/null 2>&1 || fail "run install-test.sh first"
  # An add-on that hangs here would hang the lock screen too.
  [ "$(ask_right ai.aidaemon.unlock.test)" = no ] || fail "the add-on does not answer as it should; nothing was changed"
  # Never over an older copy: the first one is the rule without AIDaemon.
  [ -e "$DIR/unlock-rule-before.plist" ] || cp "$T/before" "$DIR/unlock-rule-before.plist"
  security authorizationdb write "$RIGHT" 2>/dev/null <<P || fail "AIDaemon's own rule could not be written; the unlock rule is unchanged"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>class</key><string>evaluate-mechanisms</string>
<key>mechanisms</key><array><string>AIDaemonUnlock:allow,privileged</string></array>
<key>shared</key><false/><key>tries</key><integer>1</integer>
</dict></plist>
P
fi

put_back() { security authorizationdb write "$RULE" < "$T/before" 2>/dev/null; fail "the change did not take; the rule was put back"; }
security authorizationdb write "$RULE" < "$T/after" 2>/dev/null || put_back
security authorizationdb read "$RULE" > "$T/now" 2>/dev/null || put_back
[ "$(entries "$T/now")" = "$(entries "$T/after")" ] || put_back
[ "$1" = add ] || security authorizationdb remove "$RIGHT" 2>/dev/null || true
echo "The unlock rule now asks, in order:"; entries "$T/now" | sed 's/^/  /'

#!/bin/bash
# Removes everything install-test.sh put in place, and nothing else.
set -uo pipefail
[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 1; }
# Never pull the add-on out from under a rule that still names it.
if security authorizationdb read system.login.screensaver 2>/dev/null | grep -q aidaemon; then
  echo "the screen unlock rule still names AIDaemon; remove that entry first" >&2; exit 1
fi
security authorizationdb remove ai.aidaemon.unlock.test 2>/dev/null
launchctl bootout system/ai.aidaemon.unlock-guard 2>/dev/null
rm -rf /Library/Security/SecurityAgentPlugins/AIDaemonUnlock.bundle
rm -f /Library/LaunchDaemons/ai.aidaemon.unlock-guard.plist /Library/PrivilegedHelperTools/aidaemon-unlock-guard /Library/PrivilegedHelperTools/aidaemon-cover /var/run/ai.aidaemon.unlock-guard.sock
rm -rf "/Library/Application Support/AIDaemonUnlock"
echo "removed"

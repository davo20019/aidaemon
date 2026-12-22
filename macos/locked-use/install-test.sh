#!/bin/bash
# Stage 1 on a real Mac: installs the add-on, the guard and the cover, and registers
# them for a TEST permission only. The screen unlock rule is never changed.
# Usage: sudo ./install-test.sh <Apple team id>
set -euo pipefail
cd "$(dirname "$0")"
[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 1; }
TEAM=${1:-}; [[ "$TEAM" =~ ^[A-Z0-9]{10}$ ]] || { echo "usage: sudo $0 <10-character Apple team id>" >&2; exit 1; }
GUARD=/Library/PrivilegedHelperTools/aidaemon-unlock-guard
# With a phone enrolled this is an update: the phone stays, and nothing plays it.
ENROLLED=no; [ ! -e "/Library/Application Support/AIDaemonUnlock/phone" ] || ENROLLED=yes
. ./phone-sim.sh
. ./ask-right.sh
RIGHT=ai.aidaemon.unlock.test
LABEL=ai.aidaemon.unlock-guard
BEFORE=$(security authorizationdb read system.login.screensaver 2>/dev/null | shasum)
# Checked after the copy, where only root can change the files.
STAGE=$(mktemp -d /private/var/root/aidaemon-unlock.XXXXXX); trap 'rm -rf "$STAGE"' EXIT
cp -R build/AIDaemonUnlock.bundle build/aidaemon-unlock-guard build/aidaemon-cover "$STAGE/"
# Readable by all: macOS loads the add-on, and AIDaemon starts the cover, as other users.
chown -R root:wheel "$STAGE"; chmod -R u=rwX,go=rX "$STAGE"/*
for item in AIDaemonUnlock.bundle aidaemon-unlock-guard aidaemon-cover; do
  codesign --verify --strict -R="anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] and certificate leaf[subject.OU] = \"$TEAM\"" "$STAGE/$item" \
    || { echo "$item is not signed with team $TEAM's Developer ID; nothing installed" >&2; exit 1; }
done
launchctl bootout "system/$LABEL" 2>/dev/null || true
mkdir -p /Library/PrivilegedHelperTools /Library/Security/SecurityAgentPlugins
rm -rf /Library/Security/SecurityAgentPlugins/AIDaemonUnlock.bundle
mv "$STAGE/AIDaemonUnlock.bundle" /Library/Security/SecurityAgentPlugins/
mv -f "$STAGE/aidaemon-unlock-guard" "$STAGE/aidaemon-cover" /Library/PrivilegedHelperTools/
cat > "/Library/LaunchDaemons/$LABEL.plist" <<P
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>$LABEL</string>
<key>ProgramArguments</key><array><string>/Library/PrivilegedHelperTools/aidaemon-unlock-guard</string><string>serve</string></array>
<key>RunAtLoad</key><true/><key>KeepAlive</key><true/>
</dict></plist>
P
chown root:wheel "/Library/LaunchDaemons/$LABEL.plist"; chmod 644 "/Library/LaunchDaemons/$LABEL.plist"
launchctl bootstrap system "/Library/LaunchDaemons/$LABEL.plist"
security authorizationdb write "$RIGHT" <<P
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>class</key><string>evaluate-mechanisms</string>
<key>mechanisms</key><array><string>AIDaemonUnlock:allow,privileged</string></array>
<key>shared</key><false/><key>tries</key><integer>1</integer>
</dict></plist>
P
[ "$BEFORE" = "$(security authorizationdb read system.login.screensaver 2>/dev/null | shasum)" ] \
  || { echo "WARNING: the screen unlock rule changed during the install (not by this script)" >&2; exit 1; }
sleep 1
FAILED=0
check() { # name, wanted
  local got; got=$(ask_right "$RIGHT")
  echo "$1 $got (want $2)"
  [ "$got" = "$2" ] || FAILED=1
}
check "without an approval:" no
if [ $ENROLLED = yes ]; then
  [ $FAILED = 0 ] || { echo "FAILED: remove it with: sudo $PWD/uninstall.sh" >&2; exit 1; }
  echo "Updated. The enrolled phone was kept, and the unlock rule is unchanged."
  exit 0
fi
# A key made here plays the phone, for this test only, in root's own folder.
trap '"$GUARD" unenroll >/dev/null; rm -rf "$STAGE"' EXIT
phone_new "$STAGE/phone"
"$GUARD" enroll "${SUDO_UID:?run with sudo}" "$(phone_key "$STAGE/phone")" "$(phone_code "$STAGE/phone")" >/dev/null
printf 'Install test' | "$GUARD" request > "$STAGE/m"
phone_sign "$STAGE/phone" "$STAGE/m" | "$GUARD" approve >/dev/null
check "with an approval:   " yes
check "approval used again:" no
[ $FAILED = 0 ] || echo "FAILED: do not go on to the unlock rule" >&2
echo "Unlock rule unchanged. Remove everything with: sudo $PWD/uninstall.sh"
exit $FAILED

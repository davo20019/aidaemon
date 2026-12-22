# Locked use (prototype)

Lets AIDaemon use the Mac after it locks, through an authorization plug-in.
Off by default (`[computer_use] locked_use`), and not part of any release.

- `plugin.c`: the add-on macOS loads. Asks the guard; anything but a timely yes is a no.
- `guard.c`: runs as root. Makes the message for one request, checks the
  phone's signature over it, and then allows one unlock within 10 seconds.
- `phone-sim.sh`: plays the phone in the tests, with a throwaway key.
- `cover.swift`: hides every display, blocks local input and locks the Mac when
  anything is not as expected. `--self-test` changes nothing; `--dry-run
  --seconds 3` covers the screen but never locks.
- `test.sh`: tests both as the current user. Needs no root and changes nothing.
- `install-test.sh`, `uninstall.sh`: stage 1, for a test permission only. The
  screen unlock rule is not changed.
- `unlock-rule.sh`: stage 2. Adds AIDaemon's entry to the screen unlock rule, or
  removes it. The password screen and other apps' entries stay. Run it only
  after a real phone approved a request.

## The phone's approval

The phone's key is a passkey of the web app (`https://app.aidaemon.ai`): it
stays in the phone's hardware and signs only after a fingerprint, face or PIN.

1. `sudo guard enroll <user id> <phone key> <code>`, once: the phone shows the
   whole command with its key's code in it, so another key put on the Mac is
   refused. Copy it from the phone, never from the Mac.
2. `guard request < text` gives the message to sign: this Mac's id, a random
   value used once, and the task and apps.
3. The phone shows what it reads in those bytes
   (`aidaemon_client_protocol::unlock`, `clients/app/src/features/unlock.rs`)
   and the passkey signs their SHA-256.
4. `guard approve < answer`: one answer per request, within 10 minutes. The
   guard itself checks the site, that the owner was checked, that the key is
   not one that syncs, and the signature.

What this does not cover: the page is trusted to show the text it signs.
Whoever can publish app.aidaemon.ai could show another text, and still needs
the owner's fingerprint at that moment. Keep that deploy key off the Mac
before the unlock rule is changed.

## The daemon

With `[computer_use] enabled` and `locked_use` on, a `computer_use` call that
finds the Mac locked asks for an unlock (`tools/computer_use/locked_use.rs`):

1. No phone enrolled: a card lets the phone make its key. The daemon keeps it
   in `~/.aidaemon/unlock-phone-key`, and the owner enrolls it in Terminal:
   `sudo /Library/PrivilegedHelperTools/aidaemon-unlock-guard enroll "$(id -u)" "$(cat ~/.aidaemon/unlock-phone-key)" <code from the phone>`
2. The card shows the owner's own words and the app. Chats can only deny it.
3. After the phone's yes the cover goes up first. Then the display wakes and
   the lock screen is submitted once with a fixed word (never a password),
   because macOS reads the unlock rule only on a submit
   (`tools/computer_use/macos/lock_screen.rs`). No cover, no submit. If the
   add-on says no, it counts as one wrong password.
4. The task may use only the apps on its cards; another one asks again. The
   Mac locks when the task ends, or when the cover sees anything unexpected.

While the Mac is unlocked, every terminal command AIDaemon starts, for any
task, runs without the screen (`tools/unlocked_screen.rs`): it cannot capture
it, open or script apps, or use AIDaemon's Accessibility grant. Files, network
and builds work; a command that uses `sandbox-exec` itself fails. No run may
start a coding agent or type in the owner's shared shell meanwhile, and a task
with a command of its own still running gets no unlock. These rules do not
hold what was already running: another conversation's coding agent or commands,
MCP servers, and programs AIDaemon did not start.

A whole run has been seen on a real Mac with two displays: the phone's yes,
the unlock behind the cover, clicks in the app, and the lock again.

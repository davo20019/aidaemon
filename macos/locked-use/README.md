# Locked use (prototype)

Lets AIDaemon use the Mac after it locks, through an authorization plug-in.
Off until the owner turns it on in Settings. "On" is what is installed on the
Mac, not a value in the config.

- `plugin.c`: the add-on macOS loads. Asks the guard; anything but a timely yes is a no.
- `guard.c`: runs as root. Makes the message for one request, checks the
  phone's signature over it, and then allows one unlock within 10 seconds.
- `phone-sim.sh`: plays the phone in the tests, with a throwaway key.
- `cover.swift`: hides every display, blocks local input and locks the Mac when
  anything is not as expected. `--self-test` changes nothing; `--dry-run
  --seconds 3` covers the screen but never locks.
- `test.sh`: tests both as the current user. Needs no root and changes nothing.
- `setup.sh`: `on` installs all of it, enrolls the phone's key and adds
  AIDaemon's entry to the screen unlock rule; `off` removes all of it. The
  password screen and other apps' entries stay. `update` puts newer programs in
  place and keeps the phone's key; Settings offers it when `build/version` (a
  hash of the sources) is not the installed one. When a step of `on` or
  `update` fails after something was changed, it does `off`. The daemon carries the text of this script and runs it through
  the macOS administrator password window (`src/startup/unlock.rs`).

`build.sh` with `SIGN_AS` set to a Developer ID builds the programs;
`scripts/package-macos-dmg.sh` puts them in the app. macOS loads them only
signed, so an install without them does not show the setting.

## Turning it on

In Settings on the phone: "Use this Mac while it's locked".

1. The phone makes its key, after a fingerprint, face or PIN, and shows its code.
2. The Mac shows the macOS password window, naming the same code. The owner
   compares the two and types the password there. AIDaemon never sees it.

A daemon already taken over at that moment could show another window or name
another key: compare the codes. Off is the same switch and the same window.
After a new version of these programs, turn it off and on again.

## The phone's approval

The phone's key is a passkey of the web app (`https://app.aidaemon.ai`): it
stays in the phone's hardware and signs only after a fingerprint, face or PIN.

1. `guard enroll <user id> <phone key> <code>`, once, by `setup.sh`: a key that
   does not match the code is refused.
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

With `[computer_use] enabled` and this turned on, a `computer_use` call that
finds the Mac locked asks for an unlock (`tools/computer_use/locked_use.rs`):

1. Its app, arguments and task are checked first: a call that could not run
   anyway is answered with what is wrong with it, and the phone is not asked.
2. The card shows the owner's own words and the app. Chats can only deny it.
   Meanwhile the lock screen is woken, for 20 seconds, so that a yes does not
   wait for the displays to settle.
3. After the phone's yes the cover goes up first, waking a dark display. Then
   the lock screen is submitted once with a fixed word (never a password),
   because macOS reads the unlock rule only on a submit
   (`tools/computer_use/macos/lock_screen.rs`). No cover, no submit. If the
   add-on says no, it counts as one wrong password.
4. The task may use only the apps on its cards; another one asks again. The
   Mac locks when the task ends, after two minutes with nothing done, or when the cover sees anything unexpected.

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

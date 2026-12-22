# Locked use (prototype)

Lets AIDaemon use the Mac after it locks, through an authorization plug-in.
Not part of any release, and not connected to the daemon yet.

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

## The phone's approval

The phone's key is a passkey of the web app (`https://app.aidaemon.ai`): it
stays in the phone's hardware and signs only after a fingerprint, face or PIN.

1. `sudo guard enroll <user id> <phone key>`, once: the owner types the code
   the phone shows for its key.
2. `guard request < text` gives the message to sign: this Mac's id, a random
   value used once, and the task and apps.
3. The phone shows what it reads in those bytes
   (`aidaemon_client_protocol::unlock`, `clients/app/src/features/unlock.rs`)
   and the passkey signs their SHA-256.
4. `guard approve < answer`: one answer per request, within 2 minutes. The
   guard itself checks the site, that the owner was checked, that the key is
   not one that syncs, and the signature.

What this does not cover: the page is trusted to show the text it signs.
Whoever can publish app.aidaemon.ai could show another text, and still needs
the owner's fingerprint at that moment. Keep that deploy key off the Mac
before the unlock rule is changed.

Not built yet: the daemon carrying the cards and answers (the gateway refuses
`answer_unlock`), and `computer_use` asking for an unlock. The unlock rule
stays untouched until they are.

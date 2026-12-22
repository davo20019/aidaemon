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

1. `sudo guard enroll <user id> <phone key>`, once: the owner types the code
   the phone shows for its key.
2. `guard request < text` gives the message to sign: this Mac's id, a random
   value used once, and the task and apps.
3. The phone reads the message (`aidaemon_client_protocol::unlock`), shows
   what is in it and signs it (ECDSA P-256, SHA-256, DER).
4. `guard approve < signature`: one answer per request, within 2 minutes.

Not built yet: the phone's key and screen, and the daemon carrying the
messages between them. The unlock rule stays untouched until they are.

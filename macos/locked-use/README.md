# Locked use (prototype)

Lets AIDaemon use the Mac after it locks, through an authorization plug-in.
Not part of any release, and not connected to the daemon yet.

- `plugin.c`: the add-on macOS loads. Asks the guard; anything but a timely yes is a no.
- `guard.c`: runs as root, holds one single-use approval for 10 seconds.
- `cover.swift`: hides every display, blocks local input and locks the Mac when
  anything is not as expected. `--self-test` changes nothing; `--dry-run
  --seconds 3` covers the screen but never locks.
- `test.sh`: tests both as the current user. Needs no root and changes nothing.
- `install-test.sh`, `uninstall.sh`: stage 1, for a test permission only. The
  screen unlock rule is not changed.

`guard grant` (root only) stands in for the phone's signed approval, which must
replace it before the unlock rule is ever touched.

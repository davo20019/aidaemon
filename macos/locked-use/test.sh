#!/bin/bash
# Tests the add-on and guard as the current user, on a private socket.
# Touches no system file and no authorization rule.
set -uo pipefail
cd "$(dirname "$0")"
T=$(mktemp -d /tmp/lu.XXXXXX); PIDS=(); FAILED=0
trap 'for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done; rm -rf "$T"' EXIT
D=(-Wall -Wextra -Werror "-DLOCKED_USE_SOCKET=\"$T/s\"" "-DLOCKED_USE_GUARD_UID=$(id -u)" -DGRANT_MS=700)
clang "${D[@]}" -bundle -framework Security plugin.c -o "$T/plugin" || exit 1
clang -Wall -Wextra -Werror -DLOCKED_USE_SOCKET="\"$T/s\"" -DLOCKED_USE_GUARD_UID=4242 -bundle -framework Security plugin.c -o "$T/plugin_other_uid" || exit 1
clang "${D[@]}" guard.c -o "$T/guard" || exit 1
clang -Wall -Wextra -Werror "-DLOCKED_USE_SOCKET=\"$T/n\"" guard.c -o "$T/guard_root" || exit 1
clang -Wall host_test.c -framework Security -o "$T/host" || exit 1
check() { # name, wanted answer, most ms, plugin, mechanism
  read -r got ms < <("$T/host" "$T/${4:-plugin}" "${5:-allow}")
  if [ "$got" = "$2" ] && [ "$ms" -le "$3" ]; then echo "ok   $1 ($got, ${ms} ms)"; else echo "FAIL $1: $got, ${ms} ms"; FAILED=1; fi
}
start() { "$T/guard" serve & PIDS+=($!); GUARD=$!; for _ in $(seq 50); do [ -S "$T/s" ] && "$T/guard" revoke >/dev/null 2>&1 && return; sleep 0.05; done; }
check "no guard running" deny 200
start
check "no approval" deny 200
"$T/guard" grant >/dev/null; check "an approval" allow 200
check "the same approval again" deny 200
"$T/guard" grant >/dev/null; sleep 1; check "an expired approval" deny 200
"$T/guard" grant >/dev/null; "$T/guard" revoke >/dev/null; check "a revoked approval" deny 200
"$T/guard" grant >/dev/null; check "another mechanism name" deny 200 plugin other
check "that approval is still there" allow 200
"$T/guard" grant >/dev/null; check "a guard that is not the expected user" deny 200 plugin_other_uid
"$T/guard" revoke >/dev/null
/usr/bin/nc -U "$T/s" < <(sleep 3) >/dev/null & PIDS+=($!); sleep 0.1; "$T/guard" grant >/dev/null
check "a silent caller beside it" allow 600
"$T/guard" grant >/dev/null; kill -STOP "$GUARD"; check "a hung guard" deny 2300; kill -CONT "$GUARD"
"$T/guard" revoke >/dev/null; "$T/guard" grant >/dev/null; kill -9 "$GUARD"; wait "$GUARD" 2>/dev/null; start
check "a guard restarted with an approval waiting" deny 200
if "$T/guard_root" serve 2>/dev/null; then echo "FAIL the guard ran without root"; FAILED=1; else echo "ok   the guard refuses to run without root"; fi
exit $FAILED

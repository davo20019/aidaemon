#!/bin/bash
# Tests the add-on and guard as the current user, on a private socket.
# Touches no system file and no authorization rule.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
. ./phone-sim.sh
T=$(mktemp -d /tmp/lu.XXXXXX); PIDS=(); FAILED=0
trap 'for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done; rm -rf "$T"' EXIT
D=(-Wall -Wextra -Werror "-DLOCKED_USE_SOCKET=\"$T/s\"" "-DLOCKED_USE_GUARD_UID=$(id -u)" -DGRANT_MS=700 -DREQUEST_MS=1500 "-DLOCKED_USE_DIR=\"$T/d\"")
clang "${D[@]}" -bundle -framework Security plugin.c -o "$T/plugin" || exit 1
clang -Wall -Wextra -Werror -DLOCKED_USE_SOCKET="\"$T/s\"" -DLOCKED_USE_GUARD_UID=4242 -bundle -framework Security plugin.c -o "$T/plugin_other_uid" || exit 1
G=(-framework Security -framework CoreFoundation)
clang "${D[@]}" "${G[@]}" guard.c -o "$T/guard" || exit 1
clang -Wall -Wextra -Werror "-DLOCKED_USE_SOCKET=\"$T/n\"" "${G[@]}" guard.c -o "$T/guard_root" || exit 1
clang -Wall host_test.c -framework Security -o "$T/host" || exit 1
check() { # name, wanted answer, most ms, plugin, mechanism
  read -r got ms < <("$T/host" "$T/${4:-plugin}" "${5:-allow}")
  if [ "$got" = "$2" ] && [ "$ms" -le "$3" ]; then echo "ok   $1 ($got, ${ms} ms)"; else echo "FAIL $1: $got, ${ms} ms"; FAILED=1; fi
}
start() { "$T/guard" serve & PIDS+=($!); GUARD=$!; for _ in $(seq 50); do [ -S "$T/s" ] && "$T/guard" revoke >/dev/null 2>&1 && return; sleep 0.05; done; }
is() { # name, yes|no, command...
  local name=$1 want=$2 got=no; shift 2
  "$@" >/dev/null 2>&1 && got=yes
  if [ $got = "$want" ]; then echo "ok   $name ($got)"; else echo "FAIL $name: $got"; FAILED=1; fi
}
request() { printf '%s' "${1:-$TEXT}" | "$T/guard" request > "$T/m" 2>/dev/null; }
approve() { "$T/guard" approve < "$1"; }
sign() { phone_sign "$T/${1:-phone}" "$T/m" "${@:2}" > "$T/sig"; }
grant() { request && sign && approve "$T/sig" >/dev/null; }
enroll() { "$T/guard" enroll "$(id -u)" "$(phone_key "$T/$1")" "$(phone_code "$T/$2")"; }
flip() { # copies m to m2 with one bit of the byte at $1 changed
  python3 -I -c 'import sys; b=bytearray(open(sys.argv[1],"rb").read()); b[int(sys.argv[3])]^=1; open(sys.argv[2],"wb").write(b)' "$T/m" "$T/m2" "$1"
}
TEXT='{"task":"Add 239 and 139 in Calculator","apps":["Calculator"]}'
phone_new "$T/phone"; phone_new "$T/other"

check "no guard running" deny 200
start
is "a request with no phone enrolled" no request
is "enrolling a key whose code is another's" no enroll phone other
is "enrolling a key with no code" no "$T/guard" enroll "$(id -u)" "$(phone_key "$T/phone")"
is "enrolling a key with an empty code" no "$T/guard" enroll "$(id -u)" "$(phone_key "$T/phone")" ""
is "still no phone enrolled" no request
is "enrolling the phone" yes enroll phone phone
is "a key that is not on the curve" no "$T/guard" enroll "$(id -u)" "04$(printf '0%.0s' $(seq 128))" 0000-0000-0000-0000
check "no approval" deny 200
request; check "a request nobody answered" deny 200
is "a request" yes request
is "it carries the text it was made with" yes grep -qaF "$TEXT" "$T/m"
sign; is "the phone's signature" yes approve "$T/sig"
check "an approval" allow 200
check "the same approval again" deny 200
is "the same signature again" no approve "$T/sig"
request; is "a signature for an earlier request" no approve "$T/sig"
request; sign other; is "another key's signature" no approve "$T/sig"
check "after another key's signature" deny 200
request; sign other; approve "$T/sig" >/dev/null 2>&1; sign; is "a second answer to one request" no approve "$T/sig"
for at in 0 20 40 80; do
  request; flip $at; phone_sign "$T/phone" "$T/m2" > "$T/sig"
  is "a signature over a message changed at byte $at" no approve "$T/sig"
done
bent() { # name, yes|no, phone_sign's flags, site, origin, type, rest
  request; sign phone "${@:3}"; is "$1" "$2" approve "$T/sig"
}
bent "a passkey answer bent in no way" yes 05 app.aidaemon.ai https://app.aidaemon.ai webauthn.get
bent "with nothing after the site, as some phones write it" yes 05 app.aidaemon.ai https://app.aidaemon.ai webauthn.get ""
bent "no fingerprint checked" no 01
bent "nobody there" no 04
bent "a key that may sync" no 0d
bent "a passkey of another site" no 05 evil.example
bent "asked by another site" no 05 app.aidaemon.ai https://evil.example
bent "asked by a longer site name" no 05 app.aidaemon.ai https://app.aidaemon.ai.evil.example
bent "asked over plain http" no 05 app.aidaemon.ai http://app.aidaemon.ai
bent "making a passkey instead of using one" no 05 app.aidaemon.ai https://app.aidaemon.ai webauthn.create
bent "asked from inside another site's page" no 05 app.aidaemon.ai https://app.aidaemon.ai webauthn.get ',"crossOrigin":true'
for n in 0 1 2 30 38 39 40 100; do request; phone_sign "$T/phone" "$T/m" | head -c $n > "$T/sig"; is "an answer cut to $n bytes" no approve "$T/sig"; done
request; sign; printf '\377\377' | dd of="$T/sig" conv=notrunc 2>/dev/null; is "an answer that lies about its lengths" no approve "$T/sig"
request; phone_sign "$T/phone" "$T/m" | tail -c 71 > "$T/sig"; is "a bare signature" no approve "$T/sig"
request; head -c 40 /dev/urandom > "$T/sig"; is "random bytes as a signature" no approve "$T/sig"
request; head -c 3000 /dev/zero > "$T/sig"; is "an oversized signature" no approve "$T/sig"
is "an oversized request" no request "$(printf 'x%.0s' $(seq 2049))"
is "an empty request" no eval '"$T/guard" request < /dev/null'
request; sign; sleep 1.7; is "a signature that came too late" no approve "$T/sig"
grant; sleep 1; check "an expired approval" deny 200
grant; "$T/guard" revoke >/dev/null; check "a revoked approval" deny 200
grant; request; check "an approval with a newer request" deny 200
grant; check "another mechanism name" deny 200 plugin other
check "that approval is still there" allow 200
grant; check "a guard that is not the expected user" deny 200 plugin_other_uid
"$T/guard" revoke >/dev/null
/usr/bin/nc -U "$T/s" < <(sleep 3) >/dev/null & PIDS+=($!)
grant; check "a silent caller beside it" allow 600
grant; kill -STOP "$GUARD"; check "a hung guard" deny 2300; kill -CONT "$GUARD"
"$T/guard" revoke >/dev/null; grant; kill -9 "$GUARD"; wait "$GUARD" 2>/dev/null; start
check "a guard restarted with an approval waiting" deny 200
grant; chmod 644 "$T/d/phone"; check "an enrollment others can read" deny 200; chmod 600 "$T/d/phone"
request; sign; enroll other other >/dev/null; is "the old phone after another was enrolled" no approve "$T/sig"
request; sign other; is "the new phone" yes approve "$T/sig"
"$T/guard" unenroll >/dev/null; check "an approval after the phone was removed" deny 200
is "granting without a phone" no "$T/guard" grant
if "$T/guard_root" serve 2>/dev/null; then echo "FAIL the guard ran without root"; FAILED=1; else echo "ok   the guard refuses to run without root"; fi
# The unlock rule's editor, on copies: other entries and the password stay.
R="$T/rule"
rule() { # entries…
  { printf '<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict><key>class</key><string>rule</string><key>k-of-n</key><integer>%s</integer><key>rule</key><array>' "${K:-1}"
    printf '<string>%s</string>' "$@"; printf '</array></dict></plist>'; } > "$R"
}
asks() { plutil -extract rule json -o - "$R" | tr -d '[]"'; }
same() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: $2, want $3"; FAILED=1; fi; }
rule other.addon use-login-window-ui
./unlock-rule.sh edit add "$R"; same "the rule with ours added" "$(asks)" other.addon,ai.aidaemon.unlock,use-login-window-ui
./unlock-rule.sh edit add "$R"; same "the rule with ours added twice" "$(asks)" other.addon,ai.aidaemon.unlock,use-login-window-ui
./unlock-rule.sh edit remove "$R"; same "the rule with ours removed" "$(asks)" other.addon,use-login-window-ui
rule use-login-window-ui; ./unlock-rule.sh edit add "$R"; same "the rule of a new Mac" "$(asks)" ai.aidaemon.unlock,use-login-window-ui
rule other.addon; if ./unlock-rule.sh edit add "$R" 2>/dev/null; then echo "FAIL a rule without the password was changed"; FAILED=1; else same "a rule without the password" "$(asks)" other.addon; fi
K=2 rule other.addon use-login-window-ui; if ./unlock-rule.sh edit add "$R" 2>/dev/null; then echo "FAIL a rule that needs two entries was changed"; FAILED=1; else same "a rule that needs two entries" "$(asks)" other.addon,use-login-window-ui; fi
exit $FAILED

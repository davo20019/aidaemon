# shellcheck shell=bash
# Sourced by the tests: a stand-in for the phone. Its key is made here, used
# once and thrown away. The signing is OpenSSL's, not the guard's own code.
phone_new() { /usr/bin/openssl ecparam -name prime256v1 -genkey -noout -out "$1" 2>/dev/null; }
phone_key() { /usr/bin/openssl ec -in "$1" -pubout -outform DER 2>/dev/null | tail -c 65 | xxd -p | tr -d '\n'; }
phone_code() { phone_key "$1" | xxd -r -p | /usr/bin/openssl dgst -sha256 -binary | head -c 8 | xxd -p | sed 's/..../&-/g; s/-$//'; }
# A passkey's answer to a message: key, message file, then what a test bends:
# flags (hex), site, origin, type, what follows the origin.
phone_sign() {
  local d challenge; d=$(mktemp -d "${TMPDIR:-/tmp}/phone.XXXXXX")
  challenge=$(/usr/bin/openssl dgst -sha256 -binary "$2" | base64 | tr '+/' '-_' | tr -d '=\n')
  { printf '%s' "${4:-app.aidaemon.ai}" | /usr/bin/openssl dgst -sha256 -binary; printf '%s00000000' "${3:-05}" | xxd -r -p; } > "$d/auth"
  printf '{"type":"%s","challenge":"%s","origin":"%s"%s}' "${6:-webauthn.get}" "$challenge" "${5:-https://app.aidaemon.ai}" "${7-,\"crossOrigin\":false}" > "$d/client"
  { cat "$d/auth"; /usr/bin/openssl dgst -sha256 -binary "$d/client"; } > "$d/signed"
  for part in auth client; do printf '%04x' "$(stat -f %z "$d/$part")" | xxd -r -p; cat "$d/$part"; done
  /usr/bin/openssl dgst -sha256 -sign "$1" "$d/signed"
  rm -rf "$d"
}

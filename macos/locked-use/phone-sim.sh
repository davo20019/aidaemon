# Sourced by the tests: a stand-in for the phone. Its key is made here, used
# once and thrown away. The signing is OpenSSL's, not the guard's own code.
phone_new() { /usr/bin/openssl ecparam -name prime256v1 -genkey -noout -out "$1" 2>/dev/null; }
phone_key() { /usr/bin/openssl ec -in "$1" -pubout -outform DER 2>/dev/null | tail -c 65 | xxd -p | tr -d '\n'; }
phone_code() { phone_key "$1" | xxd -r -p | /usr/bin/openssl dgst -sha256 -binary | head -c 8 | xxd -p | sed 's/..../&-/g; s/-$//'; }
phone_sign() { /usr/bin/openssl dgst -sha256 -sign "$1" "$2"; } # key, message file

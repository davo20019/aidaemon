// One question over a local socket: may the screen unlock now?
#pragma once
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <string.h>
#include <unistd.h>

// Fixed at build time: nothing at run time can point the add-on at another
// guard. The tests build their own copies with their own paths.
#ifndef LOCKED_USE_SOCKET
#define LOCKED_USE_SOCKET "/var/run/ai.aidaemon.unlock-guard.sock"
#endif
#ifndef LOCKED_USE_GUARD_UID
#define LOCKED_USE_GUARD_UID 0
#endif
#define LOCKED_USE_ANSWER_MS 2000

// Ask one byte; answer one byte, yes or no. A request and an approval carry a
// body after the byte: its length (2 bytes, big-endian), then the body. A yes
// to a request carries one the same way: the message for the phone to sign.
enum { MSG_CONSUME = 'C', MSG_REQUEST = 'Q', MSG_APPROVE = 'A', MSG_REVOKE = 'R', MSG_YES = 'Y', MSG_NO = 'N' };

// The signed message: the prefix with its NUL, this Mac's id, a random value
// used once, the length of the text (2 bytes, big-endian), and the text the
// phone shows. `aidaemon_client_protocol::unlock` reads the same bytes.
// An approval's body is a passkey's answer (WebAuthn) to that message's
// SHA-256: the authenticator data, the client data, each after its length (2
// bytes, big-endian), then the signature in DER.
#define UNLOCK_PREFIX "aidaemon-unlock-v1"
enum { MAC_ID_LEN = 16, NONCE_LEN = 32, TEXT_MAX = 2048, PROOF_MAX = 2048, KEY_LEN = 65,
       TEXT_AT = sizeof UNLOCK_PREFIX + MAC_ID_LEN + NONCE_LEN + 2, MESSAGE_MAX = TEXT_AT + TEXT_MAX };

static inline int locked_use_address(struct sockaddr_un *a) {
    memset(a, 0, sizeof *a);
    a->sun_family = AF_UNIX;
    return strlcpy(a->sun_path, LOCKED_USE_SOCKET, sizeof a->sun_path) < sizeof a->sun_path ? 0 : -1;
}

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

enum { MSG_CONSUME = 'C', MSG_GRANT = 'G', MSG_REVOKE = 'R', MSG_YES = 'Y', MSG_NO = 'N' };

static inline int locked_use_address(struct sockaddr_un *a) {
    memset(a, 0, sizeof *a);
    a->sun_family = AF_UNIX;
    return strlcpy(a->sun_path, LOCKED_USE_SOCKET, sizeof a->sun_path) < sizeof a->sun_path ? 0 : -1;
}

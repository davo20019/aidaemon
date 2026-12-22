// The guard: the one process that can say yes. It holds at most one
// approval, in memory, for GRANT_MS, and hands it out once. Only root may
// put one in; only the authorization host (root or _securityagent) may take
// it. Prototype: `guard grant` stands in for the phone's signed approval.
#include "protocol.h"
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>

#ifndef GRANT_MS
#define GRANT_MS 10000
#endif
#ifndef LOCKED_USE_ASKER_UID
#define LOCKED_USE_ASKER_UID 92 // _securityagent
#endif

static long now_ms(void) { return (long)(clock_gettime_nsec_np(CLOCK_MONOTONIC) / 1000000); }

static int serve(void) {
    struct sockaddr_un a;
    if (geteuid() != LOCKED_USE_GUARD_UID || locked_use_address(&a)) {
        fputs("the guard must run as root\n", stderr);
        return 1;
    }
    signal(SIGPIPE, SIG_IGN);
    unlink(a.sun_path);
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    // Anyone may connect; what a caller may do follows from its uid below.
    if (s < 0 || bind(s, (struct sockaddr *)&a, sizeof a) || chmod(a.sun_path, 0666) || listen(s, 8)) {
        perror("guard");
        return 1;
    }
    long granted_until = 0; // 0: no approval waiting
    for (;;) {
        int c = accept(s, NULL, NULL);
        if (c < 0) { if (errno == EINTR || errno == ECONNABORTED) continue; perror("accept"); return 1; }
        // A caller that connects and says nothing must not hold the others up.
        struct timeval limit = { .tv_usec = 250000 };
        setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof limit);
        uid_t uid; gid_t gid;
        char ask = 0, answer = MSG_NO;
        if (!getpeereid(c, &uid, &gid) && read(c, &ask, 1) == 1) {
            int root = uid == LOCKED_USE_GUARD_UID;
            if (ask == MSG_GRANT && root) { granted_until = now_ms() + GRANT_MS; answer = MSG_YES; }
            else if (ask == MSG_REVOKE && root) { granted_until = 0; answer = MSG_YES; }
            else if (ask == MSG_CONSUME && (root || uid == LOCKED_USE_ASKER_UID)) {
                if (granted_until && now_ms() < granted_until) answer = MSG_YES;
                granted_until = 0;
            }
            write(c, &answer, 1);
        }
        close(c);
    }
}

static int ask_guard(char ask) {
    struct sockaddr_un a;
    char answer = MSG_NO;
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0 || locked_use_address(&a) || connect(s, (struct sockaddr *)&a, sizeof a)) { perror("guard"); return 1; }
    if (write(s, &ask, 1) != 1 || read(s, &answer, 1) != 1 || answer != MSG_YES) { fputs("refused\n", stderr); return 1; }
    puts("ok");
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "serve")) return serve();
    if (argc == 2 && !strcmp(argv[1], "grant")) return ask_guard(MSG_GRANT);
    if (argc == 2 && !strcmp(argv[1], "revoke")) return ask_guard(MSG_REVOKE);
    fputs("usage: guard serve|grant|revoke\n", stderr);
    return 2;
}

// The unlock add-on, loaded by macOS's authorization host. It decides
// nothing: it asks the guard whether an approval is waiting. Anything but a
// timely yes from a guard running as root is a no, and the password screen,
// a separate entry of the rule, goes on as if this were not here.
#include "protocol.h"
#include <Security/AuthorizationPlugin.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdlib.h>
#include <time.h>

typedef struct { const AuthorizationCallbacks *callbacks; } Plugin;
typedef struct { Plugin *plugin; AuthorizationEngineRef engine; int known; } Mechanism;

static long now_ms(void) {
    return (long)(clock_gettime_nsec_np(CLOCK_MONOTONIC) / 1000000);
}

static int wait_for(int fd, short events, long deadline) {
    for (;;) {
        long left = deadline - now_ms();
        if (left <= 0) return -1;
        struct pollfd p = { .fd = fd, .events = events };
        int n = poll(&p, 1, (int)left);
        if (n > 0) return (p.revents & (events | POLLHUP)) ? 0 : -1;
        if (n == 0 || errno != EINTR) return -1;
    }
}

static int guard_says_yes(void) {
    long deadline = now_ms() + LOCKED_USE_ANSWER_MS;
    struct sockaddr_un a;
    if (locked_use_address(&a)) return 0;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0), yes = 0, on = 1;
    if (fd < 0) return 0;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
    fcntl(fd, F_SETFD, FD_CLOEXEC);
    fcntl(fd, F_SETFL, O_NONBLOCK);
    uid_t uid; gid_t gid;
    char ask = MSG_CONSUME, answer = MSG_NO;
    if (connect(fd, (struct sockaddr *)&a, sizeof a) && errno != EINPROGRESS) goto out;
    if (wait_for(fd, POLLOUT, deadline)) goto out;
    if (getpeereid(fd, &uid, &gid) || uid != LOCKED_USE_GUARD_UID) goto out;
    if (write(fd, &ask, 1) != 1 || wait_for(fd, POLLIN, deadline)) goto out;
    yes = read(fd, &answer, 1) == 1 && answer == MSG_YES;
out:
    close(fd);
    return yes;
}

static OSStatus mechanism_create(AuthorizationPluginRef p, AuthorizationEngineRef engine,
                                 AuthorizationMechanismId id, AuthorizationMechanismRef *out) {
    Mechanism *m = calloc(1, sizeof *m);
    if (!m) return errAuthorizationInternal;
    m->plugin = p;
    m->engine = engine;
    m->known = strcmp(id, "allow") == 0;
    *out = m;
    return errAuthorizationSuccess;
}
static OSStatus mechanism_invoke(AuthorizationMechanismRef ref) {
    Mechanism *m = ref;
    return m->plugin->callbacks->SetResult(
        m->engine, m->known && guard_says_yes() ? kAuthorizationResultAllow : kAuthorizationResultDeny);
}
static OSStatus mechanism_deactivate(AuthorizationMechanismRef ref) {
    Mechanism *m = ref;
    return m->plugin->callbacks->DidDeactivate(m->engine);
}
static OSStatus mechanism_destroy(AuthorizationMechanismRef ref) { free(ref); return errAuthorizationSuccess; }
static OSStatus plugin_destroy(AuthorizationPluginRef ref) { free(ref); return errAuthorizationSuccess; }

static const AuthorizationPluginInterface interface = {
    kAuthorizationPluginInterfaceVersion, plugin_destroy, mechanism_create,
    mechanism_invoke, mechanism_deactivate, mechanism_destroy,
};

__attribute__((visibility("default")))
OSStatus AuthorizationPluginCreate(const AuthorizationCallbacks *callbacks, AuthorizationPluginRef *out,
                                   const AuthorizationPluginInterface **out_interface) {
    Plugin *p = calloc(1, sizeof *p);
    if (!p) return errAuthorizationInternal;
    p->callbacks = callbacks;
    *out = p;
    *out_interface = &interface;
    return errAuthorizationSuccess;
}

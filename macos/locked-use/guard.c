// The guard: the one process that can say yes. An unlock is allowed once,
// for GRANT_MS, after the owner's phone signed the message the guard made for
// that one request. No command grants one: a program running as the owner can
// ask, and can carry the phone's answer here, but cannot make one. Everything
// waiting is in memory only, so a restart forgets it.
//
// Root enrolls the phone's public key (`guard enroll`). The owner types the
// code shown on the phone, so a command that slips another key in is caught.
#include "protocol.h"
#include <Security/Security.h>
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>

#ifndef GRANT_MS
#define GRANT_MS 10000
#endif
#ifndef REQUEST_MS
#define REQUEST_MS 120000 // how long the phone has to answer
#endif
#ifndef LOCKED_USE_ASKER_UID
#define LOCKED_USE_ASKER_UID 92 // _securityagent
#endif
#ifndef LOCKED_USE_DIR
#define LOCKED_USE_DIR "/Library/Application Support/AIDaemonUnlock"
#endif
// The one site whose passkeys count: a passkey signs which site asked.
#ifndef UNLOCK_SITE
#define UNLOCK_SITE "app.aidaemon.ai"
#define UNLOCK_ORIGIN "https://" UNLOCK_SITE
#endif
#define ENROLLMENT LOCKED_USE_DIR "/phone"
#define CALLER_MS 250 // a caller's whole question; one that stalls holds nobody up

typedef struct {
    unsigned char mac_id[MAC_ID_LEN], key[KEY_LEN], owner[4]; // owner: uid, big-endian
} Enrollment;

static long now_ms(void) { return (long)(clock_gettime_nsec_np(CLOCK_MONOTONIC) / 1000000); }

// Moves exactly `n` bytes, or fails by `deadline`.
static int move_all(int fd, void *buf, size_t n, int writing, long deadline) {
    for (size_t done = 0; done < n;) {
        long left = deadline - now_ms();
        struct pollfd p = { .fd = fd, .events = writing ? POLLOUT : POLLIN };
        if (left <= 0) return -1;
        int ready = poll(&p, 1, (int)left);
        if (ready < 0 && errno == EINTR) continue;
        if (ready <= 0) return -1;
        ssize_t k = writing ? write(fd, (char *)buf + done, n - done) : read(fd, (char *)buf + done, n - done);
        if (k < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        if (k <= 0) return -1;
        done += (size_t)k;
    }
    return 0;
}
static int read_body(int fd, unsigned char *buf, size_t max, size_t *n, long deadline) {
    unsigned char len[2];
    if (move_all(fd, len, 2, 0, deadline)) return -1;
    *n = (size_t)len[0] << 8 | len[1];
    return *n == 0 || *n > max ? -1 : move_all(fd, buf, *n, 0, deadline);
}
static int write_body(int fd, unsigned char *buf, size_t n, long deadline) {
    unsigned char len[2] = { (unsigned char)(n >> 8), (unsigned char)n };
    return move_all(fd, len, 2, 1, deadline) || move_all(fd, buf, n, 1, deadline) ? -1 : 0;
}

// The enrolled phone, from a file only the guard's user could have written.
static int load_enrollment(Enrollment *e) {
    struct stat st;
    char extra;
    int fd = open(ENROLLMENT, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return -1;
    int ok = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == LOCKED_USE_GUARD_UID && !(st.st_mode & 077)
        && read(fd, e, sizeof *e) == sizeof *e && read(fd, &extra, 1) == 0;
    close(fd);
    return ok ? 0 : -1;
}
static uid_t owner_of(const Enrollment *e) {
    return (uid_t)e->owner[0] << 24 | (uid_t)e->owner[1] << 16 | (uid_t)e->owner[2] << 8 | e->owner[3];
}

static SecKeyRef public_key(const unsigned char *bytes) {
    CFDataRef data = CFDataCreate(NULL, bytes, KEY_LEN);
    const void *names[] = { kSecAttrKeyType, kSecAttrKeyClass };
    const void *values[] = { kSecAttrKeyTypeECSECPrimeRandom, kSecAttrKeyClassPublic };
    CFDictionaryRef how = CFDictionaryCreate(NULL, names, values, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    SecKeyRef key = data && how ? SecKeyCreateWithData(data, how, NULL) : NULL;
    if (data) CFRelease(data);
    if (how) CFRelease(how);
    return key;
}
// An ECDSA P-256 signature over SHA-256, in DER, as passkeys make them.
static int key_signed(const Enrollment *e, const unsigned char *signed_bytes, size_t n, const unsigned char *signature, size_t signature_n) {
    SecKeyRef key = public_key(e->key);
    CFDataRef m = CFDataCreate(NULL, signed_bytes, (CFIndex)n), s = CFDataCreate(NULL, signature, (CFIndex)signature_n);
    int ok = key && m && s && SecKeyVerifySignature(key, kSecKeyAlgorithmECDSASignatureMessageX962SHA256, m, s, NULL);
    if (key) CFRelease(key);
    if (m) CFRelease(m);
    if (s) CFRelease(s);
    return ok;
}
// Takes a part and its length off the front of what is left.
static const unsigned char *take_part(const unsigned char **at, size_t *left, size_t *n) {
    if (*left < 2) return NULL;
    *n = (size_t)(*at)[0] << 8 | (*at)[1];
    if (*left - 2 < *n) return NULL;
    const unsigned char *part = *at + 2;
    *at = part + *n; *left -= 2 + *n;
    return part;
}
// Whether the client data is a passkey answer to this very message, asked by
// our site. Browsers must write it starting with exactly these members in
// this order (WebAuthn, "limited verification algorithm"), so bytes are
// compared and no JSON is parsed as root.
static int answers_message(const unsigned char *client, size_t n, const unsigned char *message, size_t message_n) {
    static const char digits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    static const char cross[] = "\"crossOrigin\":true";
    unsigned char h[CC_SHA256_DIGEST_LENGTH + 1] = {0}; // a zero byte pads the last group
    char challenge[45], want[256];
    CC_SHA256(message, (CC_LONG)message_n, h);
    for (int i = 0, o = 0; i < 33; i += 3) {
        unsigned v = (unsigned)h[i] << 16 | (unsigned)h[i + 1] << 8 | h[i + 2];
        for (int shift = 18; shift >= 0; shift -= 6) challenge[o++] = digits[v >> shift & 63];
    }
    challenge[43] = 0; // 32 bytes are 43 digits; the 44th is padding
    int k = snprintf(want, sizeof want, "{\"type\":\"webauthn.get\",\"challenge\":\"%s\",\"origin\":\"" UNLOCK_ORIGIN "\"", challenge);
    if (k < 0 || (size_t)k >= sizeof want || n <= (size_t)k || memcmp(client, want, (size_t)k)) return 0;
    return (client[k] == ',' || client[k] == '}') && !memmem(client, n, cross, sizeof cross - 1);
}
static int phone_approved(const Enrollment *e, const unsigned char *message, size_t message_n, const unsigned char *proof, size_t n) {
    enum { PRESENT = 0x01, VERIFIED = 0x04, MAY_SYNC = 0x08, FLAGS_AT = 32, LEAST = 37 };
    size_t auth_n, client_n;
    const unsigned char *auth = take_part(&proof, &n, &auth_n), *client = auth ? take_part(&proof, &n, &client_n) : NULL;
    unsigned char site[CC_SHA256_DIGEST_LENGTH], signed_bytes[PROOF_MAX + CC_SHA256_DIGEST_LENGTH];
    if (!client || auth_n < LEAST || n == 0) return 0;
    CC_SHA256(UNLOCK_SITE, sizeof UNLOCK_SITE - 1, site);
    if (memcmp(auth, site, sizeof site)) return 0;
    // The fingerprint, face or phone PIN was checked for this signature, and
    // the key is not one that syncs: a copy of it could be on this Mac.
    if ((auth[FLAGS_AT] & (PRESENT | VERIFIED | MAY_SYNC)) != (PRESENT | VERIFIED)) return 0;
    if (!answers_message(client, client_n, message, message_n)) return 0;
    memcpy(signed_bytes, auth, auth_n);
    CC_SHA256(client, (CC_LONG)client_n, signed_bytes + auth_n);
    return key_signed(e, signed_bytes, auth_n + CC_SHA256_DIGEST_LENGTH, proof, n);
}

// What waits, at most one request and one grant, for one enrollment.
static struct {
    Enrollment phone;
    unsigned char message[MESSAGE_MAX];
    size_t message_n;    // 0: no request waits
    long answer_by;
    long granted_until;  // 0: no approval waits
} waiting;
static void forget(void) { memset(&waiting, 0, sizeof waiting); }

static void make_request(const Enrollment *phone, const unsigned char *text, size_t n) {
    forget();
    unsigned char *at = waiting.message;
    waiting.phone = *phone;
    memcpy(at, UNLOCK_PREFIX, sizeof UNLOCK_PREFIX); at += sizeof UNLOCK_PREFIX;
    memcpy(at, phone->mac_id, MAC_ID_LEN); at += MAC_ID_LEN;
    arc4random_buf(at, NONCE_LEN); at += NONCE_LEN;
    *at++ = (unsigned char)(n >> 8); *at++ = (unsigned char)n;
    memcpy(at, text, n);
    waiting.message_n = TEXT_AT + n;
    waiting.answer_by = now_ms() + REQUEST_MS;
}

static void answer_caller(int c) {
    long deadline = now_ms() + CALLER_MS;
    uid_t uid; gid_t gid;
    char ask = 0, yes = MSG_YES, no = MSG_NO;
    unsigned char body[TEXT_MAX > PROOF_MAX ? TEXT_MAX : PROOF_MAX];
    size_t n = 0;
    Enrollment phone;
    if (getpeereid(c, &uid, &gid) || move_all(c, &ask, 1, 0, deadline)) return;
    int enrolled = !load_enrollment(&phone);
    // Another phone, or none: whatever waits was for the old one.
    if (!enrolled || memcmp(&phone, &waiting.phone, sizeof phone)) forget();
    int root = uid == LOCKED_USE_GUARD_UID, owner = root || (enrolled && uid == owner_of(&phone)), ok = 0;
    if (ask == MSG_CONSUME && (root || uid == LOCKED_USE_ASKER_UID)) {
        ok = waiting.granted_until && now_ms() < waiting.granted_until;
        forget();
    } else if (ask == MSG_REVOKE && owner) {
        forget();
        ok = 1;
    } else if (ask == MSG_REQUEST && enrolled && owner && !read_body(c, body, TEXT_MAX, &n, deadline)) {
        make_request(&phone, body, n);
        if (!move_all(c, &yes, 1, 1, deadline)) write_body(c, waiting.message, waiting.message_n, deadline);
        return;
    } else if (ask == MSG_APPROVE && enrolled && owner && !read_body(c, body, PROOF_MAX, &n, deadline)) {
        // The signature is the authority; who carries it here is not.
        ok = waiting.message_n && now_ms() < waiting.answer_by
            && phone_approved(&phone, waiting.message, waiting.message_n, body, n);
        // One answer per request, right or wrong.
        forget();
        if (ok) { waiting.phone = phone; waiting.granted_until = now_ms() + GRANT_MS; }
    }
    move_all(c, ok ? &yes : &no, 1, 1, deadline);
}

static int serve(void) {
    struct sockaddr_un a;
    if (geteuid() != LOCKED_USE_GUARD_UID || locked_use_address(&a)) {
        fputs("the guard must run as root\n", stderr);
        return 1;
    }
    signal(SIGPIPE, SIG_IGN);
    unlink(a.sun_path);
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    // Anyone may connect; what a caller may do follows from its uid.
    if (s < 0 || bind(s, (struct sockaddr *)&a, sizeof a) || chmod(a.sun_path, 0666) || listen(s, 8)) {
        perror("guard");
        return 1;
    }
    for (;;) {
        int c = accept(s, NULL, NULL);
        if (c < 0) { if (errno == EINTR || errno == ECONNABORTED) continue; perror("accept"); return 1; }
        fcntl(c, F_SETFL, O_NONBLOCK);
        answer_caller(c);
        close(c);
    }
}

// The code both sides show for a key: 64 bits of its hash, too
// many to search for another key with the same one.
static void key_code(const unsigned char *key, char out[20]) {
    unsigned char h[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(key, KEY_LEN, h);
    snprintf(out, 20, "%02x%02x-%02x%02x-%02x%02x-%02x%02x", h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
}

static int enroll(const char *uid_text, const char *hex) {
    Enrollment e;
    char *end, code[20], typed[64];
    unsigned long uid = strtoul(uid_text, &end, 10);
    if (geteuid() != LOCKED_USE_GUARD_UID) { fputs("run with sudo\n", stderr); return 1; }
    if (*end || end == uid_text || uid == 0 || uid > INT32_MAX) { fputs("not a user id\n", stderr); return 2; }
    if (strlen(hex) != 2 * KEY_LEN || strspn(hex, "0123456789abcdefABCDEF") != 2 * KEY_LEN) { fputs("not a phone key\n", stderr); return 2; }
    for (int i = 0; i < KEY_LEN; i++) sscanf(hex + 2 * i, "%2hhx", &e.key[i]);
    SecKeyRef key = public_key(e.key);
    if (!key) { fputs("not a phone key\n", stderr); return 2; }
    CFRelease(key);
    for (int i = 0; i < 4; i++) e.owner[i] = (unsigned char)(uid >> (24 - 8 * i));
    arc4random_buf(e.mac_id, MAC_ID_LEN);
    key_code(e.key, code);
    fputs("Type the code your phone shows: ", stdout); fflush(stdout);
    if (!fgets(typed, sizeof typed, stdin)) return 1;
    typed[strcspn(typed, "\r\n")] = 0;
    if (strcasecmp(typed, code)) { fputs("\nThat is not this key's code. Nothing was changed.\n", stderr); return 1; }
    if (mkdir(LOCKED_USE_DIR, 0755) && errno != EEXIST) { perror(LOCKED_USE_DIR); return 1; }
    unlink(ENROLLMENT ".new");
    int fd = open(ENROLLMENT ".new", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0 || write(fd, &e, sizeof e) != sizeof e || fsync(fd) || close(fd) || rename(ENROLLMENT ".new", ENROLLMENT)) {
        perror("enroll");
        return 1;
    }
    puts("\nThis phone can now approve unlocks.");
    return 0;
}
static int unenroll(void) {
    if (unlink(ENROLLMENT) && errno != ENOENT) { perror("unenroll"); return 1; }
    puts("no phone can approve unlocks now");
    return 0;
}

// Asks the running guard. A body comes from stdin; a reply's goes to stdout.
static int ask_guard(char ask) {
    struct sockaddr_un a;
    uid_t uid; gid_t gid;
    char answer = MSG_NO;
    unsigned char body[MESSAGE_MAX + 1];
    size_t n = 0;
    signal(SIGPIPE, SIG_IGN);
    int has_body = ask == MSG_REQUEST || ask == MSG_APPROVE;
    if (has_body) n = fread(body, 1, sizeof body, stdin);
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    long deadline = now_ms() + LOCKED_USE_ANSWER_MS;
    if (s < 0 || locked_use_address(&a) || connect(s, (struct sockaddr *)&a, sizeof a)) { perror("guard"); return 1; }
    if (getpeereid(s, &uid, &gid) || uid != LOCKED_USE_GUARD_UID
        || move_all(s, &ask, 1, 1, deadline) || (has_body && write_body(s, body, n, deadline))
        || move_all(s, &answer, 1, 0, deadline) || answer != MSG_YES) { fputs("refused\n", stderr); return 1; }
    if (ask == MSG_REQUEST) {
        if (read_body(s, body, MESSAGE_MAX, &n, deadline)) { fputs("refused\n", stderr); return 1; }
        return fwrite(body, 1, n, stdout) == n && !fflush(stdout) ? 0 : 1;
    }
    puts("ok");
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "serve")) return serve();
    if (argc == 4 && !strcmp(argv[1], "enroll")) return enroll(argv[2], argv[3]);
    if (argc == 2 && !strcmp(argv[1], "unenroll")) return unenroll();
    if (argc == 2 && !strcmp(argv[1], "request")) return ask_guard(MSG_REQUEST);
    if (argc == 2 && !strcmp(argv[1], "approve")) return ask_guard(MSG_APPROVE);
    if (argc == 2 && !strcmp(argv[1], "revoke")) return ask_guard(MSG_REVOKE);
    fputs("usage: guard serve | enroll <user id> <phone key, hex> | unenroll | request < text | approve < passkey answer | revoke\n", stderr);
    return 2;
}

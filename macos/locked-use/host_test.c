// Loads the add-on as the authorization host does and prints its answer and
// how long it took.
#include <Security/AuthorizationPlugin.h>
#include <dlfcn.h>
#include <stdio.h>
#include <time.h>
static AuthorizationResult result = 99;
static OSStatus set_result(AuthorizationEngineRef e, AuthorizationResult r) { (void)e; result = r; return 0; }
static OSStatus did_deactivate(AuthorizationEngineRef e) { (void)e; return 0; }
int main(int argc, char **argv) {
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (argc < 3 || !lib) { fprintf(stderr, "%s\n", dlerror()); return 2; }
    OSStatus (*create)(const AuthorizationCallbacks *, AuthorizationPluginRef *, const AuthorizationPluginInterface **) =
        dlsym(lib, "AuthorizationPluginCreate");
    AuthorizationCallbacks callbacks = { .version = kAuthorizationCallbacksVersion, .SetResult = set_result, .DidDeactivate = did_deactivate };
    AuthorizationPluginRef plugin; const AuthorizationPluginInterface *api; AuthorizationMechanismRef m;
    if (!create || create(&callbacks, &plugin, &api) || api->MechanismCreate(plugin, (AuthorizationEngineRef)&result, argv[2], &m)) return 2;
    unsigned long long start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    api->MechanismInvoke(m);
    printf("%s %llu\n", result == kAuthorizationResultAllow ? "allow" : result == kAuthorizationResultDeny ? "deny" : "none",
           (clock_gettime_nsec_np(CLOCK_MONOTONIC) - start) / 1000000);
    api->MechanismDeactivate(m); api->MechanismDestroy(m); api->PluginDestroy(plugin);
    return 0;
}

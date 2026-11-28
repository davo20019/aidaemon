#!/usr/bin/env bash
# Assemble deploy/eink-probe/dist with the static probe files and the real
# aidaemon_app_remote WASM bundle (for testing whether an e-ink browser can
# load and instantiate iroh-in-WASM directly).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"

rm -rf "$here/dist"
mkdir -p "$here/dist/remote"

cp "$here/public/index.html" \
   "$here/public/probe.css" \
   "$here/public/probe.js" \
   "$here/public/wasm-loader.mjs" \
   "$here/public/probe-data.json" \
   "$here/public/sample.pdf" \
   "$here/public/_headers" \
   "$here/dist/"
cp -R "$here/public/mock" "$here/dist/mock"

# Prefer the already-built remote module from deploy/web/dist/remote if present;
# otherwise build it from clients/app/remote.
remote_src="$root/deploy/web/dist/remote"
if [ ! -f "$remote_src/aidaemon_app_remote_bg.wasm" ] || [ ! -f "$remote_src/aidaemon_app_remote.js" ]; then
  "$root/clients/app/remote/build.sh" "$here/dist"
else
  cp "$remote_src/aidaemon_app_remote.js" "$remote_src/aidaemon_app_remote_bg.wasm" "$here/dist/remote/"
fi

echo "built $here/dist"
ls -lh "$here/dist" "$here/dist/remote"

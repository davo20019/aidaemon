#!/usr/bin/env bash
# Build the VR room for vr.aidaemon.ai into deploy/vr/dist (clients/vr's
# build.sh, with the app's iroh module and service worker). Needs what that
# build needs. Then deploy: cd deploy/vr && npx wrangler deploy
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
rm -rf "$here/dist"
(cd "$here/../../clients/vr" && npm ci --no-audit --no-fund --silent && ./build.sh "$here/dist")
# Workers compress on their own.
find "$here/dist" \( -name '*.br' -o -name '*.gz' \) -delete
echo "built $here/dist"

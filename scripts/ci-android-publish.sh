#!/usr/bin/env bash
# Upload a built App Bundle to Google Play's internal testing track. Used by
# ci-android-package.sh (android-beta.yml) and by release.yml, which builds
# the app while the desktop downloads build and publishes it only once the
# GitHub release exists.
#
# Usage: scripts/ci-android-publish.sh <aidaemon-android.aab>
# Needs (environment): PLAY_SERVICE_ACCOUNT_JSON; without it, prints why and
# publishes nothing. The package name comes from clients/app/nsh.json.
set -euo pipefail

aab="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
root="$(git rev-parse --show-toplevel)"

if [ -z "${PLAY_SERVICE_ACCOUNT_JSON:-}" ]; then
  echo "No PLAY_SERVICE_ACCOUNT_JSON: not published to Google Play"
  exit 0
fi
creds="$RUNNER_TEMP/play.json"
trap 'rm -f "$creds"' EXIT
printf '%s' "$PLAY_SERVICE_ACCOUNT_JSON" > "$creds"
cd "$root/clients/app"
nsh publish android "$aab" --credentials "$creds"
echo "Published $(basename "$aab") to Google Play internal testing"

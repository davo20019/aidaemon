#!/usr/bin/env bash
# Checks the public-contract crates against their latest crates.io release,
# the same check CI's "Semver (public contract)" job runs (it calls this
# script). Run it before choosing a release's version: a breaking change in
# any of these crates needs a minor bump (0.x), not a patch.
set -euo pipefail
cd "$(dirname "$0")/.."

# A published crate depends on the empty crates.io workspace-hack, so compare
# it as published: without the workspace's unified features (with them,
# tokio's extra features change auto traits such as UnwindSafe on types that
# hold its channels). Put the hakari file and the lockfile back afterwards.
saved="$(mktemp -d)"
cp workspace-hack/Cargo.toml Cargo.lock "$saved/"
trap 'cp "$saved/Cargo.toml" workspace-hack/Cargo.toml; cp "$saved/Cargo.lock" Cargo.lock; rm -rf "$saved"' EXIT
cargo hakari disable

# aidaemon-channels and aidaemon-memory are in the tier by their `channel`
# module and traits; the check covers the whole crate.
for crate in aidaemon-core aidaemon-sdk aidaemon-channels aidaemon-memory; do
  status="$(curl -s -o /dev/null -w '%{http_code}' \
    -A 'aidaemon-ci (https://github.com/davo20019/aidaemon)' \
    "https://crates.io/api/v1/crates/$crate")"
  if [ "$status" = "404" ]; then
    echo "$crate is not on crates.io yet; no semver baseline, skipping."
    continue
  elif [ "$status" != "200" ]; then
    echo "error: crates.io lookup for $crate returned HTTP $status" >&2
    exit 1
  fi
  # The published 0.21.0 baselines ask for fastembed "7" without its `onig`
  # feature, which 7.8 needs (tokenizers will not build otherwise), so every
  # feature that pulls fastembed in is left out of both sides. Drop this once
  # a release with fastembed 7.8 is the baseline.
  features="$(cargo metadata --no-deps --format-version 1 | jq -r --arg crate "$crate" \
    '.packages[] | select(.name == $crate) | .features | keys[]
     | select(. != "fastembed" and . != "runtime" and . != "full")' | paste -sd, -)"
  args=(--only-explicit-features)
  if [ -n "$features" ]; then args+=(--features "$features"); fi
  cargo semver-checks check-release -p "$crate" "${args[@]}"
done

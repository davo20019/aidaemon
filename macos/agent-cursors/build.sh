#!/bin/bash
# Builds the program that draws each agent's pointer, for both kinds of Mac.
# Usage: build.sh <output file>
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)/cursors.swift"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
for a in arm64 x86_64; do swiftc -O -target "$a-apple-macos13.0" "$src" -o "$work/$a"; done
lipo -create "$work/arm64" "$work/x86_64" -output "$1"

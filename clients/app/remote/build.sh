#!/usr/bin/env bash
# Build the web app's iroh module into <out>/remote/ and its service worker
# into <out>/sw.js, beside the page that loads them on demand (default <out>:
# the app's web package, .nsh/out/AIDaemon).
# Needs the wasm32 target, Homebrew's LLVM (ring's C) and wasm-bindgen-cli
# at the version Cargo.toml pins.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/../.nsh/out/AIDaemon}"
llvm="$(brew --prefix llvm 2>/dev/null || echo /usr)"
export CC_wasm32_unknown_unknown="${CC_wasm32_unknown_unknown:-$llvm/bin/clang}"
export AR_wasm32_unknown_unknown="${AR_wasm32_unknown_unknown:-$llvm/bin/llvm-ar}"
export RUSTFLAGS='--cfg getrandom_backend="wasm_js"'
cd "$here"
cargo build --release --target wasm32-unknown-unknown --lib
mkdir -p "$out/remote"
wasm-bindgen --target web --no-typescript --out-dir "$out/remote" \
  target/wasm32-unknown-unknown/release/aidaemon_app_remote.wasm
# Binaryen's optimizer, where installed (`brew install binaryen`, or
# apt's `binaryen`): a further pass over what LLVM left.
if command -v wasm-opt >/dev/null; then
  wasm-opt -Os --enable-bulk-memory --enable-nontrapping-float-to-int \
    "$out/remote/aidaemon_app_remote_bg.wasm" -o "$out/remote/aidaemon_app_remote_bg.wasm"
fi
# The service worker sits at the page's level: its scope is the app.
cp sw.js "$out/sw.js"
echo "iroh module: $out/remote, service worker: $out/sw.js"

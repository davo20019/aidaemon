#!/usr/bin/env bash
# Build the VR room's site into <out> (default dist/): the Rust room as a
# wasm module (pkg/), the page bundled with three.js, the app's own browser
# module (js/browser.js: device key, pairing link, iroh carriage) beside it,
# and the app's iroh module and service worker (clients/app/remote), which
# reach the daemon by key from a site of its own.
# Needs the wasm32 target, Homebrew's LLVM (ring's C), wasm-bindgen-cli at
# the version Cargo.toml pins, and `npm install` here.
# SKIP_REMOTE=1 leaves the iroh module out (a page served by a gateway
# itself needs none).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/dist}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
llvm="$(brew --prefix llvm 2>/dev/null || echo /usr)"
export CC_wasm32_unknown_unknown="${CC_wasm32_unknown_unknown:-$llvm/bin/clang}"
export AR_wasm32_unknown_unknown="${AR_wasm32_unknown_unknown:-$llvm/bin/llvm-ar}"
cd "$here"
RUSTFLAGS='--cfg getrandom_backend="wasm_js"' \
  cargo build --release --target wasm32-unknown-unknown --lib
rm -rf "$out/pkg"
wasm-bindgen --target web --no-typescript --out-dir "$out/pkg" \
  target/wasm32-unknown-unknown/release/aidaemon_vr.wasm
if command -v wasm-opt >/dev/null; then
  wasm-opt -Os --enable-bulk-memory --enable-nontrapping-float-to-int \
    "$out/pkg/aidaemon_vr_bg.wasm" -o "$out/pkg/aidaemon_vr_bg.wasm"
fi
npx esbuild web/main.js --bundle --format=esm --target=es2022 --minify \
  --external:./pkg/aidaemon_vr.js --outfile="$out/main.js" --log-level=warning
cp web/index.html web/icon.svg web/_headers web/mic-worklet.js "$out/"
rm -rf "$out/assets"
cp -R web/assets "$out/assets"
# The app's browser module, shared as is (pkg/ imports it as ../browser.js).
cp ../app/js/browser.js "$out/browser.js"
if [ "${SKIP_REMOTE:-}" != 1 ]; then
  ../app/remote/build.sh "$out"
fi
echo "VR room: $out"

#!/usr/bin/env bash
# Binaryen's optimizer over the web package's main module, a pass nsh does
# not run (`remote/build.sh` does the same for the iroh module), then the
# package's precompressed copies of it again. Where wasm-opt is missing or
# the pass fails, the package stays as nsh wrote it.
# Usage: web-opt.sh [out] (default: .nsh/out/AIDaemon beside this script).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/.nsh/out/AIDaemon}"
if ! command -v wasm-opt >/dev/null; then
  echo "web-opt: no wasm-opt (binaryen), the package is left as it is"
  exit 0
fi
for wasm in "$out"/nsh.*.wasm; do
  [ -f "$wasm" ] || continue
  # The features rustc's wasm32 target enables.
  if wasm-opt -Os \
    --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
    --enable-mutable-globals --enable-reference-types --enable-multivalue \
    "$wasm" -o "$wasm.opt"; then
    before=$(wc -c <"$wasm")
    mv "$wasm.opt" "$wasm"
    echo "web-opt: $(basename "$wasm") $before -> $(wc -c <"$wasm") bytes"
  else
    rm -f "$wasm.opt"
    echo "web-opt: wasm-opt failed on $(basename "$wasm"), left as it is"
    continue
  fi
  # A stale precompressed copy would be served in its place: written
  # again, or removed where there is no compressor.
  if [ -f "$wasm.gz" ]; then
    gzip -9 -n -c "$wasm" >"$wasm.gz"
  fi
  if [ -f "$wasm.br" ]; then
    if command -v brotli >/dev/null; then
      brotli -q 11 -f -o "$wasm.br" "$wasm"
    else
      rm -f "$wasm.br"
    fi
  fi
done

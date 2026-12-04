#!/usr/bin/env bash
# Build the web app for app.aidaemon.ai into deploy/web/dist: the app's web
# package (nsh), its iroh module and service worker, and the header rules.
# Needs what clients/app's web build needs (nsh, wasm-bindgen-cli, Homebrew
# LLVM; binaryen's wasm-opt where installed). Then deploy: cd deploy/web && npx wrangler deploy
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
app="$here/../../clients/app"
llvm="$(brew --prefix llvm 2>/dev/null || echo /usr)"
export CC_wasm32_unknown_unknown="${CC_wasm32_unknown_unknown:-$llvm/bin/clang}"
export AR_wasm32_unknown_unknown="${AR_wasm32_unknown_unknown:-$llvm/bin/llvm-ar}"
(cd "$app" && nsh package --target web)
"$app/web-opt.sh"
# A page loaded before this release (an open tab, or the service worker's
# copy) still asks for the files its build named: the content-named files of
# the last two builds stay served beside this one's (they never change, so
# keeping them is safe), until a third release has gone out.
kept="$here/kept"
rm -rf "$here/dist"
cp -R "$app/.nsh/out/AIDaemon" "$here/dist"
python3 - "$here/dist" "$kept" <<'PY'
import os, re, shutil, sys, time
dist, kept = sys.argv[1:3]
# nsh names files by a 10-hex digest of their content (machine format).
named = re.compile(r"\.[0-9a-f]{10}(\.|$)")
files, lists = os.path.join(kept, "files"), os.path.join(kept, "builds")
os.makedirs(files, exist_ok=True)
os.makedirs(lists, exist_ok=True)
copy = lambda src, dst: (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, dst)
# This build's own content-named files (dist holds only them yet).
mine = sorted(n for n in os.listdir(dist) if named.search(n))
for name in mine:
    if not os.path.exists(os.path.join(files, name)):
        copy(os.path.join(dist, name), os.path.join(files, name))
with open(os.path.join(lists, f"{time.time_ns()}.list"), "w") as f:
    f.write("\n".join(mine))
# Keep this build's list and the two before it; drop files none names.
for old in sorted(os.listdir(lists))[:-3]:
    os.remove(os.path.join(lists, old))
wanted = set()
for b in os.listdir(lists):
    wanted.update(open(os.path.join(lists, b)).read().split())
for name in os.listdir(files):
    if name not in wanted:
        path = os.path.join(files, name)
        (shutil.rmtree if os.path.isdir(path) else os.remove)(path)
# The two builds before this one stay served beside it.
for name in os.listdir(files):
    if not os.path.exists(os.path.join(dist, name)):
        copy(os.path.join(files, name), os.path.join(dist, name))
PY
# Workers compress on their own; the precompressed copies are not needed.
find "$here/dist" \( -name '*.br' -o -name '*.gz' \) -delete
"$app/remote/build.sh" "$here/dist"
# The iroh module again under a name its content picks (remote/v/<hash>/),
# kept by browsers without asking again (_headers); the page names it
# (js/browser.js reads the meta). remote/ keeps its own copy for a page
# loaded before this release.
version="$(cat "$here/dist/remote/aidaemon_app_remote.js" "$here/dist/remote/aidaemon_app_remote_bg.wasm" | shasum -a 256 | cut -c1-16)"
mkdir -p "$here/dist/remote/v/$version"
cp "$here/dist/remote/aidaemon_app_remote.js" "$here/dist/remote/aidaemon_app_remote_bg.wasm" "$here/dist/remote/v/$version/"
module="remote/v/$version/aidaemon_app_remote.js"
# The module's wasm downloads with the app's own, not after its script has
# run (wasm-bindgen's init fetches it same-origin, which `crossorigin` matches).
wasm="remote/v/$version/aidaemon_app_remote_bg.wasm"
tag="<meta name=\"aidaemon-remote\" content=\"$module\"><link rel=\"modulepreload\" href=\"$module\"><link rel=\"preload\" href=\"$wasm\" as=\"fetch\" type=\"application/wasm\" crossorigin>"
python3 - "$here/dist/index.html" "$tag" <<'PY'
import sys
path, tag = sys.argv[1], sys.argv[2]
page = open(path).read()
assert page.count("</head>") == 1, "index.html has no single </head>"
open(path, "w").write(page.replace("</head>", tag + "</head>"))
PY
cp "$here/_headers" "$here/dist/_headers"
# An e-ink reader's QR code opens https://<site>/pair-eink#n=…: the same app
# page there, its relative files resolved from the site root.
mkdir -p "$here/dist/pair-eink"
python3 - "$here/dist/index.html" "$here/dist/pair-eink/index.html" <<'PY'
import sys
page = open(sys.argv[1]).read()
assert page.count("<head>") == 1, "index.html has no single <head>"
open(sys.argv[2], "w").write(page.replace("<head>", '<head><base href="/">', 1))
PY
# nsh names every file but the page and the manifest by a digest of its
# content (nsh.<digest>.wasm, browser.<digest>/, …), so browsers keep them
# without asking again: otherwise each launch revalidates the 12 MB engine
# and every module with the host before the app starts. Listed by name, as a
# catch-all rule would add its Cache-Control to the no-cache ones above.
for entry in "$here/dist"/*; do
  name="$(basename "$entry")"
  case "$name" in
    index.html | manifest.webmanifest | sw.js | _headers | remote | pair-eink) continue ;;
  esac
  if [ -d "$entry" ]; then rule="/$name/*"; else rule="/$name"; fi
  printf '%s\n  Cache-Control: public, max-age=31536000, immutable\n' "$rule" >>"$here/dist/_headers"
done
# nsh builds the app's describe program from a workspace of its own in the
# app's target dir, so Cargo keeps a second copy of most dependencies, and an
# older copy stays whenever that workspace changes. Units no build has read
# for a day go (scripts/prune-target.py; Cargo never removes them itself).
python3 "$here/../../scripts/prune-target.py" --target "${CARGO_TARGET_DIR:-$app/target}" --days 1 \
    || echo "build.sh: could not prune the app's target dir" >&2
echo "built $here/dist"

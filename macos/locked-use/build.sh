#!/bin/bash
# Builds the add-on, the guard and the cover into build/. Installs nothing.
# SIGN_AS="Developer ID Application: …" signs them for a real Mac.
set -euo pipefail
umask 022
cd "$(dirname "$0")"
FLAGS=(-Wall -Wextra -Werror -O2 -fvisibility=hidden -arch arm64 -arch x86_64 -mmacosx-version-min=13.0)
B=build/AIDaemonUnlock.bundle/Contents
rm -rf build; mkdir -p "$B/MacOS"
clang "${FLAGS[@]}" -bundle -framework Security plugin.c -o "$B/MacOS/AIDaemonUnlock"
clang "${FLAGS[@]}" -framework Security -framework CoreFoundation guard.c -o build/aidaemon-unlock-guard
for a in arm64 x86_64; do swiftc -O -warnings-as-errors -target $a-apple-macos13.0 cover.swift -o build/cover-$a; done
lipo -create build/cover-arm64 build/cover-x86_64 -output build/aidaemon-cover; rm build/cover-arm64 build/cover-x86_64
cat > "$B/Info.plist" <<P
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>ai.aidaemon.unlock</string>
<key>CFBundleExecutable</key><string>AIDaemonUnlock</string>
<key>CFBundleName</key><string>AIDaemonUnlock</string>
<key>CFBundlePackageType</key><string>BNDL</string>
<key>CFBundleShortVersionString</key><string>0.1</string>
<key>CFBundleVersion</key><string>1</string>
</dict></plist>
P
if [ -n "${SIGN_AS:-}" ]; then
  codesign -f -o runtime --timestamp -s "$SIGN_AS" build/aidaemon-unlock-guard build/aidaemon-cover build/AIDaemonUnlock.bundle
fi
# What these programs were made from. An install keeps it, so AIDaemon can tell
# an older one, whoever signed it and when.
cat plugin.c guard.c protocol.h cover.swift build.sh setup.sh | shasum -a 256 | cut -c1-64 > build/version
echo "built"

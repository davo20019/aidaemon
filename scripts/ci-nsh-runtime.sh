#!/usr/bin/env bash
# Build nsh's Android runtime (classes.dex, the Java half) from the commit
# clients/app/Cargo.toml pins nsh's crates to, and point `nsh package` at it
# with NSH_RUNTIME.
#
# The released nsh CLI's prebuilt runtime (`nsh component add android`) is
# Java built from that release; the app's libnsh.so is built from the
# pinned Rust. The two talk over JNI by name, so a pair from different
# commits crashes at launch (ExceptionInInitializerError in NshView).
# `nsh package` takes classes.dex (and the list of ABIs, lib/<abi>) from
# $NSH_RUNTIME/android/release and builds libnsh.so itself.
#
# iOS and web need nothing like this: a Rust app's iOS runner and web
# runtime (nsh.js included) are built from the pinned crates.
#
#   scripts/ci-nsh-runtime.sh [ABI...]   # default: arm64-v8a armeabi-v7a,
#                                        # what `nsh package` takes with no --abi
#
# Needs ANDROID_HOME (or ANDROID_SDK_ROOT), an NDK (ANDROID_NDK_HOME, else
# ANDROID_NDK_LATEST_HOME, else the SDK's newest), a JDK and the Rust targets
# of the ABIs. Checks the nsh commit out in $NSH_RUNTIME_SRC (default
# <repo>/.nsh-src; its target/ is what CI caches). Prints
# NSH_RUNTIME=<dir> on stdout (its only output there; the build's goes to
# stderr) and, in GitHub Actions, adds it to $GITHUB_ENV. With no pin in
# Cargo.toml it prints nothing (the CLI's own runtime matches).
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
pin=$(python3 "$root/scripts/ci-nsh-pin.py" --print)
if [ -z "$pin" ]; then
  echo "ci-nsh-runtime: clients/app/Cargo.toml pins no nsh revision; the CLI's runtime matches" >&2
  exit 0
fi
read -r git rev <<<"$pin"

abis=("$@")
[ ${#abis[@]} -gt 0 ] || abis=(arm64-v8a armeabi-v7a)

src="${NSH_RUNTIME_SRC:-$root/.nsh-src}"
mkdir -p "$src"
# init + fetch rather than clone: a restored cache may have put target/ there.
if [ "$(git -C "$src" rev-parse -q --verify HEAD 2>/dev/null)" != "$rev" ]; then
  git -C "$src" init -q
  git -C "$src" fetch -q --depth 1 "$git" "$rev"
  git -C "$src" checkout -q --force FETCH_HEAD
fi

export ANDROID_HOME="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
[ -n "$ANDROID_HOME" ] || { echo "ci-nsh-runtime: set ANDROID_HOME" >&2; exit 1; }
if [ -z "${ANDROID_NDK_HOME:-}" ] && [ -n "${ANDROID_NDK_LATEST_HOME:-}" ]; then
  export ANDROID_NDK_HOME="$ANDROID_NDK_LATEST_HOME"
fi

# The SDK platform nsh compiles its Java against (xtask's COMPILE_SDK).
sdk=$(sed -n 's/.*const COMPILE_SDK: u32 = \([0-9]*\);.*/\1/p' "$src/crates/xtask/src/android.rs")
[ -n "$sdk" ] || { echo "ci-nsh-runtime: no COMPILE_SDK in nsh's xtask" >&2; exit 1; }
if [ ! -f "$ANDROID_HOME/platforms/android-$sdk/android.jar" ]; then
  sdkmanager="$ANDROID_HOME/cmdline-tools/latest/bin/sdkmanager"
  [ -x "$sdkmanager" ] || sdkmanager=sdkmanager
  "$sdkmanager" --install "platforms;android-$sdk" >&2
fi

# The app's toolchain (rust-toolchain.toml), which has the Android targets,
# rather than nsh's own `stable` with its list of targets.
toolchain=$(sed -n 's/^channel = "\(.*\)"/\1/p' "$root/rust-toolchain.toml")
abi_args=()
for abi in "${abis[@]}"; do abi_args+=(--abi "$abi"); done
# xtask finds its output under the checkout's own target/.
(cd "$src" && env -u CARGO_TARGET_DIR RUSTUP_TOOLCHAIN="$toolchain" \
  cargo xtask android --release "${abi_args[@]}") >&2

runtime="$src/target"
test -f "$runtime/android/release/classes.dex"
echo "ci-nsh-runtime: nsh $rev's Android runtime (${abis[*]})" >&2
echo "NSH_RUNTIME=$runtime"
if [ -n "${GITHUB_ENV:-}" ]; then
  echo "NSH_RUNTIME=$runtime" >> "$GITHUB_ENV"
fi

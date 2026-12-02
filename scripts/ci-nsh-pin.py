#!/usr/bin/env python3
"""Carry the app's nsh pin into `nsh package`'s own workspace.

When clients/app/Cargo.toml pins nsh's crates to a Git revision with
`[patch.crates-io]` (until a crates.io release has the fixes it needs),
`nsh package` builds through a workspace it generates (clients/app/.nsh/rust),
whose root manifest has no such table, so the pin would not reach the web,
Android and iOS builds. Cargo also reads `[patch]` from `.cargo/config.toml`
in the directory it runs in and its parents: this writes
clients/app/.cargo/config.toml with the same revision for every nsh crate a
generated workspace can use (the hosts and the web platform as well), and
CI runs `nsh package` from clients/app.

An existing hand-written clients/app/.cargo/config.toml (a developer's local
patch to a checkout by path) is left alone. With no pin in Cargo.toml it
removes any stale file this script previously wrote and otherwise does nothing.
`--print` writes nothing and prints the pin as `<git url> <rev>` (nothing
without one), for scripts/ci-nsh-runtime.sh.

    scripts/ci-nsh-pin.py [--print]
"""

import os
import sys
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, "clients", "app")

# nsh's library crates a generated workspace may depend on, beyond those the
# app's own lockfile uses (nsh-cli's `NSH_CRATES`, `OWN_NSHM` and its hosts).
GENERATED = [
    "nsh-bundler",
    "nsh-ios-app",
    "nsh-ios-host",
    "nsh-linux-app",
    "nsh-linux-host",
    "nsh-macos-app",
    "nsh-macos-host",
    "nsh-platform-web",
    "nsh-windows-app",
    "nsh-windows-host",
]


def pin():
    """Cargo.toml's `[patch.crates-io]` and its nsh crates' one (git, rev),
    or None when it pins none."""
    with open(os.path.join(APP, "Cargo.toml"), "rb") as f:
        manifest = tomllib.load(f)
    patches = manifest.get("patch", {}).get("crates-io", {})
    pins = {
        (spec.get("git"), spec.get("rev"))
        for name, spec in patches.items()
        if name.startswith("nsh-") and "git" in spec
    }
    if not pins:
        return patches, None
    if len(pins) != 1 or None in next(iter(pins)):
        sys.exit(f"ci-nsh-pin: nsh crates pinned to more than one place or without a rev: {pins}")
    return patches, next(iter(pins))


GENERATED_HEADER = (
    "# Written by scripts/ci-nsh-pin.py from clients/app/Cargo.toml's [patch.crates-io]."
)


def main():
    patches, found = pin()
    if sys.argv[1:] == ["--print"]:
        if found:
            print(*found)
        return
    config = os.path.join(APP, ".cargo", "config.toml")
    if not found:
        if os.path.exists(config):
            with open(config) as f:
                first_line = f.readline().strip()
            if first_line == GENERATED_HEADER:
                os.remove(config)
                print(f"ci-nsh-pin: removed stale generated {config} (no nsh pin in Cargo.toml)")
                return
        print("ci-nsh-pin: clients/app/Cargo.toml pins no nsh revision")
        return
    git, rev = found
    if os.path.exists(config):
        print(f"ci-nsh-pin: {config} exists; leaving it as it is")
        return
    names = sorted({n for n in patches if n.startswith("nsh-")} | set(GENERATED))
    width = max(map(len, names))
    lines = [
        GENERATED_HEADER,
        "[patch.crates-io]",
        *(f'{n.ljust(width)} = {{ git = "{git}", rev = "{rev}" }}' for n in names),
    ]
    os.makedirs(os.path.dirname(config), exist_ok=True)
    with open(config, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"ci-nsh-pin: nsh {git} at {rev} for `nsh package` ({len(names)} crates)")


if __name__ == "__main__":
    main()

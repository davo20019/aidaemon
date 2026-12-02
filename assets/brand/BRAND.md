# AIDaemon — The Peek

A quiet background spirit with rounded kitten ears peeking over its teal
cradle. Canonical spelling: **AIDaemon**. Use the mark for navigation, the outlined
wordmark for identity, and the smiling mitten mascot for welcoming and explanatory
moments. Keep the rounded kitten ears short, soft-tipped and head-colored—never sharp devil horns
or neon glow.

## Build

Generated from the private `aidaemon-brand` repository (`brand/build_brand.py`),
then copied into `aidaemon/assets/brand/` by `scripts/sync-to-aidaemon.sh`.
Do not edit the copies in `aidaemon` by hand.

Dependencies: Python 3, Pillow, CairoSVG, fontTools with WOFF2 support, macOS
`iconutil`. Input font: `clients/app/assets/fonts/Inter-600SemiBold.woff2` in the aidaemon repo
(Inter Semibold; retain the repository's Inter OFL license when distributing it).
Every file, the hero PNGs included, is generated from the vector geometry.
The script writes only here. `validation.json` records output checks and hashes.

## Color and typography

| Role | Dark | Light |
|---|---|---|
| Background | #0f1012 | #f7f7f5 |
| Surface | #1a1b1f | #ffffff |
| Head / ink | #eceef1 | #16171a |
| Cradle | #45d2bf | #0b7a6e |
| Dark border | #2a2c31 | — |

Inter Semibold, −0.015 em tracking with font GPOS kerning (`a–e` adds 0.01 em).
Uppercase **AID** (`AIDaemon`) keeps native Inter sans geometry unambiguous
without extra serifs. All distributed logo lettering is SVG paths. Horizontal mark
painted height = 1.35× cap height, optically lowered 4 units.
Stacked mark width is 39% of the wordmark width. Preview platform marks occupy
62% of the tile, or 66% of Android/PWA safe-circle diameter; the preview guide
is not embedded in production icons. macOS preview uses the 824/1024 tile.
Keep at least one eye-pair width (0.25 of mark width) clear around standalone
marks and half a cap height around lockups. Preserve aspect ratio. No effects,
recoloring outside tokens, or text substituted for the outlined wordmark.

Use micro at 16px; use currentColor/pull at 22px; standard mark at 32px and up.
Minimum sizes: mark 16px; horizontal lockup 80px wide.
Use mascot at 256px and up. Color mascot art uses warm ivory #f3f1ea,
#dedad0 cel shading, and explicit #16171a eyes/smile; the logo mark retains
system ink (#eceef1 dark / #16171a light). Color mitten contact shadows use
#31b2a0 dark / #085e55 light, with no cutout moat. The mark uses transparent
eye/channel cutouts; the 16px channel is 1px, hugging a rounded head. Mono files
remain one color, including the mascot's separated mittens. Static favicon tiles
provide high contrast between glyph and tile; the tile itself need not contrast
with every browser theme. Adaptive SVG uses the browser color-scheme preference.
Android foreground and monochrome fit the 66/108 safe circle; maskable PWA fits
80%. iOS, Android backgrounds and touch icons are opaque, unmasked squares.
macOS alone uses an inset rounded tile. Do not use a macOS tile as an iOS master.

## Terminal

Unicode: `╰•‿•╯` — compact: `╰••╯` — ASCII fallback: `(o_o)`

```text
  █▄▄▄▄█
█▄▀▄██▄▀▄█   AIDaemon
 ▀██████▀    your computer, from anywhere
```

Color terminals may tint the cradle columns (`█▄` / `▄█` on line 2 and `▀██████▀`
on line 3) with `#45d2bf` teal while keeping the head in foreground ink; every
character uses a single foreground color and degrades cleanly under `NO_COLOR`.
No emoji dependency.

## Repository integration checklist (not applied by this build)

- [ ] Track this directory and its source artwork in Git.
- [ ] In `clients/app/nsh.json`, configure all six platform icon entries using
  the platform map supported by the pinned nsh revision: macOS master PNG,
  Windows master PNG, Linux master PNG, iOS opaque master PNG, web opaque
  master PNG, Android foreground/background/monochrome layer PNGs. Paths must
  be relative to that configuration file; verify the pinned nsh schema.
- [ ] Replace `scripts/package-macos-dmg.sh`'s untracked legacy art input with
  `assets/brand/macos/AIDaemon.icns`; ensure clean-checkout packaging includes it.
- [ ] Add Windows resource embedding in the app build pipeline using
  `assets/brand/windows/AIDaemon.ico` (cargo build alone does not apply nsh icons).
- [ ] Replace the 22px mark in `clients/app/src/ui/pull.rs:225` using the
  currentColor path geometry; retain reduced-motion behavior and animation cleanup.
- [ ] Package `web/` icons with the web release and link SVG/ICO, apple-touch-icon
  and `site.webmanifest`; merge purpose=any/maskable entries into nsh's manifest.
- [ ] Rebuild existing `.br` and `.gz` files after any web packaging postprocess.
- [ ] Add `.ico` and `.webmanifest` MIME mappings in the gateway asset server;
  verify `/client/v1/next/` relative paths and existing no-cache behavior.
- [ ] Install Linux sizes into hicolor size directories and SVG into scalable/apps.
- [ ] Use opaque masters for store uploads; use transparent mascot PNGs for docs.
- [ ] Verify real 16px browser tabs, Retina app icons, and 1-bit Kindle display.

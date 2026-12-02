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
`iconutil`. Input fonts: `fonts/Figtree[wght].ttf` (wordmark, from google/fonts,
OFL) and, from the aidaemon repo, Inter and JetBrains Mono for the review sheets.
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

Wordmark: Figtree 600 with ss02 (capital I with serifs), −0.015 em tracking with
the font's GPOS kerning (`a–e` adds 0.01 em). In plain sans faces capital I and
lowercase l are one stroke, so AIDaemon would read AlDaemon; the serifed I fixes
it. All distributed logo lettering is SVG paths. Horizontal mark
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

## Type system

From the fonts research (aidaemon-brand `reports/AIDaemon font system.md`,
2026-12-02): one job per face, all SIL OFL 1.1 with no Reserved Font Name.

| Job | Face | Notes |
|---|---|---|
| Wordmark, brand headings, social images | Figtree 600–700 | ss02 serifed I; 28 px and up only |
| Website body (aidaemon.ai, docs, blog) | Inter, opsz 14 | cv05 tailed l, cv08 serifed I; tabular numbers in tables |
| App UI text (desktop, web app, Kindle) | Inter | bundled; Kindle one weight heavier |
| Mobile app body text | System (SF Pro, Roboto) | follows the user's text size |
| Code, terminal, TUI | JetBrains Mono | ligatures off |

Websites self-host the kit in `fonts/web/` (`web_fonts.py`): latin and latin-ext
files per family, metric-matched fallbacks, about 64 KB on a first visit.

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

## Where it is used

- `clients/app/nsh.json` `icon`: `masters/` (macOS inset tile, Windows and Linux
  rounded tile, iOS and web opaque square, Android adaptive layers); nsh
  generates every platform size and the web favicon and manifest from them.
- `scripts/package-macos-dmg.sh`: `macos/AIDaemon.icns`.
- `clients/app/src/ui/pull.rs`: the 16px micro mark, head and cradle as two
  currentColor layers.
- `README.md`: `svg/logo-horizontal-{dark,light}.svg`.
- `deploy/relay/index.html`: `svg/favicon.svg` as a data URI (its CSP allows
  only data: images).
- Websites (aidaemon.ai, docs, blog, terminal): `web/`, `svg/`, and the
  og-image from the brand repo's `social/`.

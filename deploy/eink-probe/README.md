# E-Ink Browser Capability Probe

A tiny, vendor-neutral diagnostic page to test what a constrained e-ink browser
(Kindle Scribe, Boox, Kobo, reMarkable, etc.) actually supports over HTTPS before
choosing between a pure-static WASM-over-relay client and a zero-WASM bridged client.

## What it tests

1. **Secure Context & Viewport** (`window.isSecureContext`, user agent, screen dimensions)
2. **WebCrypto ECDSA P-256** (non-extractable key generation, signing, verification)
3. **IndexedDB Persistence** (storing and reusing a non-extractable `CryptoKeyPair` across reloads and device sleep)
4. **`localStorage` Persistence**
5. **Service Workers & `fetch` / `AbortController`**
6. **Raw `WebSocket` (`wss://relay.aidaemon.ai`)**
7. **Real `aidaemon_app_remote_bg.wasm` (iroh-in-WASM)** — button-triggered so an OOM/WASM crash never hides earlier test results
8. **PDF Download / Open** — tiny valid synthetic PDF link
9. **ECDH P-256, HKDF-SHA-256, AES-GCM** — the bridge's end-to-end encryption
10. **Typing** — multi-line box, one-line box and a dropdown (on-screen keyboard)
11. **Pen drawing** — coalesced pointer events, "fast ink", pad sizes, timing
12. **Drawing to PNG + blob: image** — the handwriting upload path under a strict CSP
13. **Binary WebSocket frames** — 1 KB round trip through the Worker's `/echo`
14. **BigInt** — whether a PAKE could be written in the page

The clickable e-ink page mockup (sample data only) is at `/mock/`.

## Build & Deploy (Cloudflare Workers)

The Worker (`src/worker.js`) serves `dist/` and one WebSocket echo at
`/echo` (64 KiB per message, 20 messages per connection).

```sh
./build.sh
npx wrangler deploy
```

You can also serve `dist/` from any HTTPS static host (WebCrypto requires a secure
context, so plain LAN `http://` will report `isSecureContext: false`).

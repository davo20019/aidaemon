// The browser's half of the app's link: the page's WebSocket, and the
// device key as the TypeScript web client keeps it (WebCrypto P-256,
// non-extractable, in IndexedDB "aidaemon-client"; the device id in
// localStorage), so a browser paired with either client is paired with both.

const DB = "aidaemon-client";
const DEVICE_KEY = "aidaemon.device";
// The app on a site of its own (not served by the daemon) reaches the daemon
// by key over iroh: its address (`iroh://…`), and the endpoint key this
// browser dials with (32 random bytes, hex). iroh needs that key's bytes,
// so it is kept apart from the device key, which cannot be read.
const REMOTE_KEY = "aidaemon.remote";
const ENDPOINT_KEY = "aidaemon.endpoint";
let pending = null;

// One connection to the key store for the page's life (each open is a
// connection the browser keeps until it is closed), opened again only if
// the browser closes it.
let database = null;

function openDatabase() {
  if (!database) {
    database = new Promise((resolve, reject) => {
      const open = indexedDB.open(DB, 1);
      open.onupgradeneeded = () => open.result.createObjectStore("keys");
      open.onerror = () => reject(open.error);
      open.onsuccess = () => {
        const db = open.result;
        db.onclose = () => (database = null);
        db.onversionchange = () => {
          db.close();
          database = null;
        };
        resolve(db);
      };
    }).catch((error) => {
      database = null;
      throw error;
    });
  }
  return database;
}

async function idb(mode, run) {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const request = run(db.transaction("keys", mode).objectStore("keys"));
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function b64url(buffer) {
  let text = "";
  for (const byte of new Uint8Array(buffer)) text += String.fromCharCode(byte);
  return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export function origin() {
  return location.origin;
}

/** The paired device's id, or "" when this browser is not paired. */
export async function deviceId() {
  try {
    // No id, not paired: the key store is not opened for it (the pairing
    // screen asks every second).
    const id = localStorage.getItem(DEVICE_KEY);
    if (!id) return "";
    const key = await idb("readonly", (s) => s.get("device"));
    return key ? id : "";
  } catch {
    return "";
  }
}

/** A new key for a pairing, kept until the pairing is approved. */
export async function newKey() {
  pending = await crypto.subtle.generateKey({ name: "ECDSA", namedCurve: "P-256" }, false, ["sign", "verify"]);
  return b64url(await crypto.subtle.exportKey("raw", pending.publicKey));
}

/** The pairing was approved: keep the key and the id. */
export async function keepKey(id) {
  if (!pending) throw new Error("no key waiting");
  await idb("readwrite", (s) => s.put(pending, "device"));
  localStorage.setItem(DEVICE_KEY, id);
  pending = null;
}

export async function forget() {
  await idb("readwrite", (s) => s.delete("device"));
  localStorage.removeItem(DEVICE_KEY);
  localStorage.removeItem(REMOTE_KEY);
}

/** The signature (r || s, base64url) of `message`. */
export async function sign(message) {
  const key = await idb("readonly", (s) => s.get("device"));
  if (!key) throw new Error("this browser is not paired");
  const signature = await crypto.subtle.sign(
    { name: "ECDSA", hash: "SHA-256" },
    key.privateKey,
    new TextEncoder().encode(message),
  );
  return b64url(signature);
}

/**
 * The pairing offer in the link that opened this page: offer, code, fp, and
 * the daemon's iroh address when the link names one (`remote`).
 */
export function pairingLink() {
  // A link naming a daemon this browser is not paired with waits for the
  // owner's word (unconfirmedRemote): until then it offers nothing.
  if (unconfirmedRemote()) return ["", "", "", ""];
  const hash = new URLSearchParams(location.hash.slice(1));
  return [hash.get("offer") ?? "", hash.get("code") ?? "", hash.get("fp") ?? "", hash.get("remote") ?? ""];
}

/**
 * On a phone (Android, iOS), the link that opens this pairing offer in the
 * AIDaemon app (`aidaemon-pair:`, the form the app reads), or "" when the
 * page holds no offer, is no phone's, or the owner chose the browser
 * (`web=1`, which the app link's fallback adds). Rebuilt from the offer's
 * own parameters, as the gateway's pairing page does, so nothing else
 * reaches the app. The user agent is read only to pick the link's form
 * (a machine format, as the pairing page reads it).
 */
export function appHandoff() {
  const hash = new URLSearchParams(location.hash.slice(1));
  const [offer, code, fp, remote] = pairingLink();
  if (!offer || !code || hash.get("web") === "1") return "";
  const ua = navigator.userAgent;
  const android = /Android/i.test(ua);
  const ios = /iPhone|iPad|iPod/i.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);
  if (!android && !ios) return "";
  const query =
    "gateway=" + encodeURIComponent(location.origin) +
    "&offer=" + encodeURIComponent(offer) +
    "&code=" + encodeURIComponent(code) +
    (fp ? "&fp=" + encodeURIComponent(fp) : "") +
    (remote ? "&remote=" + encodeURIComponent(remote) : "");
  if (ios) return "aidaemon-pair:?" + query;
  // Without the app, Chrome comes back here and pairs this browser.
  const fallback = location.href + "&web=1";
  return (
    "intent:?" + query + "#Intent;scheme=aidaemon-pair;package=ai.aidaemon.app;" +
    "S.browser_fallback_url=" + encodeURIComponent(fallback) + ";end"
  );
}

/** Opens `url` (an app link from appHandoff) in place of this page. */
export function openApp(url) {
  location.href = url;
}

/** The `iroh://` address a link in this page's address names, or "". */
function offeredRemote() {
  const offered = new URLSearchParams(location.hash.slice(1)).get("remote") ?? "";
  return offered.startsWith("iroh://") ? offered : "";
}

/**
 * The daemon's endpoint key in an `iroh://<key>@<relay>` address (machine
 * format: the scheme's own authority part), lowercased; "" when none.
 */
export function irohKey(url) {
  const found = /^iroh:\/\/([^@/?#]+)/.exec(url ?? "");
  return found ? found[1].toLowerCase() : "";
}

function hasDevice() {
  try {
    return !!localStorage.getItem(DEVICE_KEY);
  } catch {
    return false;
  }
}

/**
 * The daemon's iroh address for this page: the one this browser was paired
 * over, else "" (the daemon served this page). A link's address counts only
 * when it names that same daemon, or when this browser has no daemon and no
 * key yet (a first pairing). Any other link's daemon is unconfirmedRemote()
 * until the owner agrees to switch (switchRemote): a link alone never moves
 * a paired browser to another daemon.
 */
export function remoteAddress() {
  const offered = offeredRemote();
  const kept = remoteGateway();
  if (offered && (kept ? irohKey(kept) === irohKey(offered) : !hasDevice())) return offered;
  return kept;
}

/** A link's daemon this browser is not paired with, waiting for the owner; or "". */
export function unconfirmedRemote() {
  const offered = offeredRemote();
  return offered && remoteAddress() !== offered ? offered : "";
}

/**
 * The owner chose the link's daemon: forget this browser's pairing (its key
 * belongs to the other daemon), keep the new address and start afresh, the
 * link's offer (if any) then pairing as a first visit would.
 */
export async function switchRemote(url) {
  if (!irohKey(url)) throw new Error("not an iroh address");
  await forget();
  localStorage.setItem(REMOTE_KEY, url);
  location.reload();
}

/** The daemon's iroh address this browser was paired over, or "". */
export function remoteGateway() {
  try {
    return localStorage.getItem(REMOTE_KEY) ?? "";
  } catch {
    return "";
  }
}

export function keepRemoteGateway(url) {
  localStorage.setItem(REMOTE_KEY, url);
}

/** This browser's endpoint key (hex), made on first use. */
export function endpointSecret() {
  let hex = "";
  try {
    hex = localStorage.getItem(ENDPOINT_KEY) ?? "";
  } catch {}
  if (!/^[0-9a-f]{64}$/.test(hex)) {
    const bytes = crypto.getRandomValues(new Uint8Array(32));
    hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    try {
      localStorage.setItem(ENDPOINT_KEY, hex);
    } catch {}
  }
  return hex;
}

// A pairing link opened in a tab that already shows the app changes only
// the fragment, which loads nothing: start the page afresh so the link and
// its pairing run from the offer, as a first visit would.
window.addEventListener("hashchange", () => {
  if (new URLSearchParams(location.hash.slice(1)).get("offer")) location.reload();
});

export function forgetPairingLink() {
  history.replaceState(null, "", location.pathname + location.search);
}

// The app on a site of its own reaches the daemon over iroh: the app
// addresses it at daemonBase() as it would a daemon serving the page, the
// service worker (sw.js) hands each request there to this page, and this
// page sends it through the iroh module (remote/), loaded only then.
let remoteDaemon = null;

function daemon() {
  remoteDaemon ??= (async () => {
    const module = await import(new URL(remoteModule(), document.baseURI).href);
    await module.default();
    return new module.Daemon(remoteAddress(), endpointSecret());
  })();
  remoteDaemon.catch(() => (remoteDaemon = null));
  return remoteDaemon;
}

/**
 * The iroh module's script: the one the page names (a site that gives the
 * module's files versioned names, deploy/web/build.sh), else remote/'s own.
 */
function remoteModule() {
  return document.querySelector('meta[name="aidaemon-remote"]')?.content || "remote/aidaemon_app_remote.js";
}

// A page that already knows its daemon's address (paired before, or opened
// from a pairing link) starts reaching it now: the service worker, the iroh
// module and the connection come up while the app itself downloads and
// starts, instead of after its first request. This script runs before the
// app's code does. Failures here are only early: the app's own requests
// try again and report them.
if (remoteAddress().startsWith("iroh://")) {
  remoteReady().catch(() => {});
  daemon()
    .then((d) => d.dial())
    .catch(() => {});
}

/** Where the app addresses the daemon over iroh (no trailing slash). */
export function daemonBase() {
  return new URL("_daemon", document.baseURI).href;
}

/** Resolves once the service worker carries requests to daemonBase(). */
export async function remoteReady() {
  if (!("serviceWorker" in navigator)) throw new Error("this browser has no service workers");
  await navigator.serviceWorker.register(new URL("sw.js", document.baseURI).href);
  await navigator.serviceWorker.ready;
  if (!navigator.serviceWorker.controller) {
    await new Promise((resolve) =>
      navigator.serviceWorker.addEventListener("controllerchange", resolve, { once: true }),
    );
  }
}

// The service worker's requests: answered over iroh. Its message format is
// sw.js's own.
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.addEventListener("message", async (event) => {
    if (event.data?.type !== "aidaemon-fetch") return;
    const [port] = event.ports;
    const { method, path, headers, body } = event.data;
    try {
      const reply = await (await daemon()).fetch(method, path, headers, body);
      const bytes = reply.body;
      port.postMessage({ status: reply.status, headers: reply.headers, body: bytes }, [bytes.buffer]);
    } catch (error) {
      port.postMessage({ error: String(error?.message ?? error) });
    }
  });
  navigator.serviceWorker.startMessages();
}

/**
 * Start the iroh connection over (remote/'s Daemon.reset): after a drop, or
 * a wake while still dialing, a fresh relay link beats waiting on one the
 * network change or a sleep left dead. Nothing to do before the module loads.
 */
export async function resetRemote() {
  if (remoteDaemon) await (await remoteDaemon).reset();
}

/** The endpoint key (hex) this browser dials its daemon with over iroh. */
export async function remoteEndpoint() {
  return (await daemon()).endpoint();
}

/** A WebSocket's part the app's sockets use, over iroh. */
class RemoteSocket {
  constructor(path, token, signIn) {
    this.readyState = 0;
    this.binaryType = "arraybuffer";
    // A token, or a sign-in the daemon takes in the upgrade instead
    // (protocol 1.48; the header name is the protocol crate's
    // SOCKET_SIGN_IN_HEADER).
    const headers = token
      ? ["authorization", `Bearer ${token}`]
      : signIn
        ? ["x-aidaemon-sign-in", signIn]
        : [];
    daemon()
      .then((d) => {
        if (this.readyState === 3) return;
        this.inner = d.socket(path, headers, (kind, data) => this.heard(kind, data));
      })
      .catch((error) => this.heard("close", String(error?.message ?? error)));
  }
  heard(kind, data) {
    if (this.readyState === 3) return;
    if (kind === "open") {
      this.readyState = 1;
      this.onopen?.();
    } else if (kind === "text") {
      this.onmessage?.({ data });
    } else if (kind === "binary") {
      this.onmessage?.({ data: data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) });
    } else {
      this.readyState = 3;
      // 4401: the daemon refused the token (the upgrade's 401).
      this.onclose?.({ code: kind === "refused" ? 4401 : 1006, reason: data || "" });
    }
  }
  send(data) {
    if (this.readyState !== 1) return;
    if (typeof data === "string") this.inner.send(data);
    else this.inner.sendBytes(new Uint8Array(data));
  }
  close() {
    this.readyState = 3;
    this.inner?.close();
  }
}

/** A WebSocket to `url`, over iroh when it is under daemonBase(). */
function openSocket(url, token, signIn = "") {
  const base = daemonBase().replace(/^http/, "ws");
  if (remoteAddress() && url.startsWith(base)) return new RemoteSocket(url.slice(base.length), token, signIn);
  return new WebSocket(url);
}

/**
 * A socket to `url`; `event(kind, text)` hears "open", "message", "close"
 * and "refused". Over iroh the upgrade carries `token`, or else `signIn`
 * (the daemon signs the device in from it); the page's own socket sends
 * its token in its hello.
 */
/**
 * Call `wake` when the page is shown again or the network comes back: a
 * phone freezes a background page, and its socket may have died meanwhile.
 */
/** Whether the owner can see this page now. */
// An iPhone, iPad or Mac (an iPad says it is a Mac).
export function appleDevice() {
  return /Macintosh|iPhone|iPad|iPod/.test(navigator.userAgent);
}

export function pageVisible() {
  return document.visibilityState === "visible";
}

export function onWake(wake) {
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") wake();
  });
  window.addEventListener("pageshow", (e) => {
    if (e.persisted) wake();
  });
  window.addEventListener("online", () => wake());
  window.addEventListener("focus", () => wake());
}

export class Socket {
  constructor(url, token, signIn, event) {
    this.ws = openSocket(url, token, signIn);
    this.ws.onopen = () => event("open", "");
    this.ws.onmessage = (m) => event("message", typeof m.data === "string" ? m.data : "");
    this.ws.onclose = (c) => event(c.code === 4401 ? "refused" : "close", c.reason || `closed (${c.code})`);
    this.ws.onerror = () => {};
  }
  send(text) {
    if (this.ws.readyState === WebSocket.OPEN) this.ws.send(text);
  }
  close() {
    this.ws.close();
  }
}

/**
 * A live view driven by a mouse and keyboard: the page's keys go to the
 * agent's browser while `event(down, code, key, mods)` says it took them
 * (the owner is in control). Keys the browser keeps never arrive here.
 */
export class KeyCapture {
  constructor(event) {
    this.handler = (e) => {
      if (e.isComposing) return;
      const mods = [];
      if (e.shiftKey) mods.push("shift");
      if (e.ctrlKey) mods.push("ctrl");
      if (e.altKey) mods.push("alt");
      if (e.metaKey) mods.push("meta");
      if (event(e.type === "keydown", e.code || "", e.key || "", mods.join(","))) {
        e.preventDefault();
        e.stopPropagation();
      }
    };
    window.addEventListener("keydown", this.handler, true);
    window.addEventListener("keyup", this.handler, true);
  }
  stop() {
    window.removeEventListener("keydown", this.handler, true);
    window.removeEventListener("keyup", this.handler, true);
  }
}

/**
 * A live view's frame socket (protocol 1.30): sends the ticket first, hands
 * each binary frame to `frame(seq, w, h, url)` as a blob URL and acks it,
 * and passes the other headers on to `event` as JSON. A blob URL keeps the
 * picture's bytes as they came: no base64 here, and none for the app to
 * decode. Nothing typed is kept here.
 */
export class MediaSocket {
  constructor(url, ticket, event, frame) {
    // The latest frames' blob URLs: an older one is let go once the
    // picture showing it is surely loaded.
    this.urls = [];
    this.ws = openSocket(url, "");
    this.ws.binaryType = "arraybuffer";
    this.ws.onopen = () => this.ws.send(JSON.stringify({ type: "auth", ticket }));
    this.ws.onmessage = (m) => {
      if (typeof m.data === "string") return;
      const bytes = new Uint8Array(m.data);
      if (bytes.length < 4) return;
      const length = new DataView(m.data).getUint32(0);
      let header;
      try {
        header = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + length)));
      } catch {
        return;
      }
      if (header.type === "frame") {
        const type = header.codec === "png" ? "image/png" : "image/jpeg";
        // Acked first: whatever happens drawing it, the next frame comes.
        this.send(JSON.stringify({ type: "ack", seq: header.seq }));
        const shown = URL.createObjectURL(new Blob([bytes.subarray(4 + length)], { type }));
        this.urls.push(shown);
        while (this.urls.length > 3) URL.revokeObjectURL(this.urls.shift());
        frame(header.seq, header.w, header.h, shown);
      } else {
        event("header", JSON.stringify(header));
      }
    };
    this.ws.onclose = (c) => {
      this.release();
      event("close", c.reason || "the live view closed");
    };
    this.ws.onerror = () => {};
  }
  send(text) {
    if (this.ws.readyState === WebSocket.OPEN) this.ws.send(text);
  }
  close() {
    this.ws.close();
    this.release();
  }
  /** Lets every frame's blob URL go: the view is closing. */
  release() {
    for (const url of this.urls) URL.revokeObjectURL(url);
    this.urls = [];
  }
}

/**
 * A conversation shell's socket (protocol 1.42): JSON text both ways. The
 * ticket goes first; a close comes back as a `closed` message.
 */
export class ShellSocket {
  constructor(url, ticket, event) {
    this.ws = openSocket(url, "");
    this.ws.onopen = () => this.ws.send(JSON.stringify({ type: "auth", ticket }));
    this.ws.onmessage = (m) => {
      if (typeof m.data === "string") event(m.data);
    };
    this.ws.onclose = (c) =>
      event(JSON.stringify({ type: "closed", reason: c.reason || "the shell's connection dropped" }));
    this.ws.onerror = () => {};
  }
  send(text) {
    if (this.ws.readyState === WebSocket.OPEN) this.ws.send(text);
  }
  close() {
    this.ws.onclose = null;
    this.ws.close();
  }
}

/**
 * Take a picture with the device's camera (a phone's browser opens it for a
 * file input with `capture`): its JPEG bytes, scaled to fit `maxDimension`
 * and upright, or null when nothing was taken.
 */
export function takePicture(maxDimension) {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = "image/*";
    input.capture = "environment";
    input.style.display = "none";
    let answered = false;
    const answer = async (file) => {
      if (answered) return;
      answered = true;
      input.remove();
      if (!file) return resolve(null);
      try {
        const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
        const scale = Math.min(1, maxDimension / Math.max(bitmap.width, bitmap.height));
        const canvas = document.createElement("canvas");
        canvas.width = Math.max(1, Math.round(bitmap.width * scale));
        canvas.height = Math.max(1, Math.round(bitmap.height * scale));
        canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
        bitmap.close();
        const blob = await new Promise((done) => canvas.toBlob(done, "image/jpeg", 0.9));
        resolve(blob ? new Uint8Array(await blob.arrayBuffer()) : null);
      } catch {
        resolve(null);
      }
    };
    input.addEventListener("change", () => answer(input.files?.[0]));
    input.addEventListener("cancel", () => answer(null));
    document.body.append(input);
    input.click();
  });
}

/**
 * Save a file the page can reach (same origin) under `name`: the browser's
 * own download, without leaving the page.
 */
export function downloadUrl(url, name) {
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.style.display = "none";
  document.body.append(link);
  link.click();
  link.remove();
}

// Pictures fetched ahead for the share sheet: a browser shares only during
// the tap, so the file must be ready when it comes.
const sharing = new Map();

/** Whether the browser has a share sheet. */
export function canShare() {
  return typeof navigator.share === "function";
}

/** Fetch a picture ahead for `shareFile` (kept for the page's life, at most a few). */
export function prefetchShare(url) {
  if (!canShare() || sharing.has(url)) return;
  if (sharing.size > 8) sharing.delete(sharing.keys().next().value);
  sharing.set(
    url,
    fetch(url)
      .then((r) => (r.ok ? r.blob() : null))
      .catch(() => null),
  );
}

/**
 * Share a picture as a file through the system's share sheet; where files
 * cannot be shared, save it instead (its link is private to the daemon).
 */
export async function shareFile(url, name) {
  prefetchShare(url);
  const blob = await sharing.get(url);
  if (blob) {
    const file = new File([blob], name, { type: blob.type });
    if (navigator.canShare?.({ files: [file] })) {
      try {
        await navigator.share({ files: [file], title: name });
      } catch {
        // Cancelled, or the sheet refused: nothing to do.
      }
      return;
    }
  }
  downloadUrl(url, name);
}

/**
 * The picture at `url` with `strokes` drawn over it (JSON: strokes of
 * [x, y] from 0 to 1), as JPEG bytes no larger than `maxDimension`; null
 * when the picture cannot be read.
 */
export async function markUp(url, strokes, width, color, maxDimension) {
  try {
    const response = await fetch(url);
    if (!response.ok) return null;
    const bitmap = await createImageBitmap(await response.blob(), {
      imageOrientation: "from-image",
    });
    const scale = Math.min(1, maxDimension / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    const pen = canvas.getContext("2d");
    pen.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    pen.strokeStyle = color;
    pen.lineWidth = Math.max(2, width * Math.max(canvas.width, canvas.height));
    pen.lineCap = "round";
    pen.lineJoin = "round";
    for (const stroke of JSON.parse(strokes)) {
      if (!stroke.length) continue;
      pen.beginPath();
      pen.moveTo(stroke[0][0] * canvas.width, stroke[0][1] * canvas.height);
      if (stroke.length === 1) pen.lineTo(stroke[0][0] * canvas.width + 0.01, stroke[0][1] * canvas.height);
      for (const [x, y] of stroke.slice(1)) pen.lineTo(x * canvas.width, y * canvas.height);
      pen.stroke();
    }
    const blob = await new Promise((done) => canvas.toBlob(done, "image/jpeg", 0.9));
    return blob ? new Uint8Array(await blob.arrayBuffer()) : null;
  } catch {
    return null;
  }
}

/** Whether the page can recognize speech (the Web Speech API). */
export function dictationAvailable() {
  return typeof (window.SpeechRecognition || window.webkitSpeechRecognition) === "function";
}

/**
 * Dictation on the page's Web Speech API, reported as NSH's recognizer
 * reports it: `event(kind, text)` hears "start", "result" (the whole
 * transcript so far), "final" (the last one) and once "end" (the API's
 * error name, or ""). After `abort` nothing more is reported.
 */
export class Dictation {
  constructor(lang, interim, event) {
    let ended = false;
    this.send = (kind, text) => {
      if (ended) return;
      if (kind === "end") ended = true;
      event(kind, text);
    };
    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!Recognition) {
      setTimeout(() => this.send("end", "unavailable"));
      return;
    }
    const r = new Recognition();
    this.r = r;
    r.continuous = true;
    r.interimResults = interim;
    if (lang) r.lang = lang;
    let error = "";
    let text = "";
    r.onstart = () => this.send("start", "");
    r.onresult = (e) => {
      let heard = "";
      for (const result of e.results) heard += result[0].transcript;
      text = heard.replace(/\s+/g, " ").trim();
      this.send("result", text);
    };
    r.onerror = (e) => {
      error = e.error || "failed";
    };
    r.onend = () => {
      if (text) this.send("final", text);
      this.send("end", error);
    };
    try {
      r.start();
    } catch {
      setTimeout(() => this.send("end", "failed"));
    }
  }
  stop() {
    this.r?.stop();
  }
  abort() {
    // The app dropped the session: it hears nothing more.
    this.send("end", "aborted");
    this.r?.abort();
  }
}

/** Whether the page can speak text (the Web Speech API's synthesis). */
export function speechAvailable() {
  return typeof window.speechSynthesis === "object" &&
    typeof window.SpeechSynthesisUtterance === "function";
}

/**
 * Text read aloud with the page's voice. `ended()` is called once, when the
 * last piece was spoken, it failed, or `stop` cut it short. Long text goes
 * in pieces of whole sentences: some browsers stop a long utterance
 * partway (Chrome after about fifteen seconds).
 */
export class Speaker {
  constructor(text, lang, ended) {
    let done = false;
    this.finish = () => {
      if (done) return;
      done = true;
      ended();
    };
    const synth = window.speechSynthesis;
    if (!synth || typeof window.SpeechSynthesisUtterance !== "function") {
      setTimeout(this.finish);
      return;
    }
    // One reading at a time on the page.
    synth.cancel();
    const pieces = [];
    for (const paragraph of text.split(/\n+/)) {
      let piece = "";
      for (const sentence of paragraph.match(/[^.!?]+[.!?]*\s*/g) || []) {
        if (piece && (piece + sentence).length > 200) {
          pieces.push(piece);
          piece = "";
        }
        piece += sentence;
      }
      if (piece.trim()) pieces.push(piece);
    }
    if (!pieces.length) {
      setTimeout(this.finish);
      return;
    }
    pieces.forEach((piece, n) => {
      const u = new SpeechSynthesisUtterance(piece);
      if (lang) u.lang = lang;
      if (n === pieces.length - 1) u.onend = this.finish;
      u.onerror = this.finish;
      synth.speak(u);
    });
  }
  stop() {
    window.speechSynthesis?.cancel();
    this.finish();
  }
}

/** Pull past the end: the scroll view marked `data-testid=testId`, already
 * at its bottom, dragged further up by a finger. `onPull(distance, released)`
 * hears how far (half the finger's travel, as a rubber band) as it moves,
 * then once more when the finger lifts. The page has no bounce there, so
 * the touch is taken from the browser only while it pulls. */
export function watchEndPull(testId, onPull) {
  let start = null;
  const atEnd = (el) => el.scrollTop + el.clientHeight >= el.scrollHeight - 1;
  document.addEventListener("touchstart", (e) => {
    const el = e.touches.length === 1 && e.target instanceof Element
      ? e.target.closest(`[data-testid="${testId}"]`)
      : null;
    start = el && atEnd(el) ? { el, y: e.touches[0].clientY, pull: 0 } : null;
  }, { passive: true, capture: true });
  document.addEventListener("touchmove", (e) => {
    if (!start || e.touches.length !== 1) return;
    const up = start.y - e.touches[0].clientY;
    if (up <= 0 || !atEnd(start.el)) {
      // Back down: the scroll is the browser's again.
      if (start.pull > 0) onPull(0, false);
      start = up <= 0 ? { ...start, y: e.touches[0].clientY, pull: 0 } : null;
      return;
    }
    // Once the browser scrolls, the gesture is its own.
    if (!e.cancelable) {
      if (start.pull > 0) onPull(0, true);
      start = null;
      return;
    }
    e.preventDefault();
    start.pull = up * 0.5;
    onPull(start.pull, false);
  }, { passive: false, capture: true });
  const end = () => {
    if (start?.pull > 0) onPull(start.pull, true);
    start = null;
  };
  document.addEventListener("touchend", end, { capture: true });
  document.addEventListener("touchcancel", end, { capture: true });
}

// A tap that focuses an input from its handler (the terminal's: tapping it
// focuses its keyboard input, an input no finger reaches, which a
// `pointer-events: none` marks) loses the focus again on a phone: after the
// touch the browser sends a compatibility mousedown, whose default moves the
// focus to what was tapped, and the keyboard closes as it opens. While that
// input has the focus, a tap's mousedown keeps it: on the terminal, or on
// the key bar under it. A tap on another text field still takes the focus.
{
  let touched = 0;
  document.addEventListener("touchend", () => { touched = performance.now(); }, { capture: true, passive: true });
  document.addEventListener("mousedown", (e) => {
    if (performance.now() - touched > 1000) return;
    const focused = document.activeElement;
    const typing = focused instanceof HTMLInputElement || focused instanceof HTMLTextAreaElement;
    if (!typing || getComputedStyle(focused).pointerEvents !== "none") return;
    const field = e.target instanceof Element && e.target.closest("input, textarea, [contenteditable]");
    if (!field) e.preventDefault();
  }, { capture: true });
}

// That input is a terminal's keys, not a form field. Chrome on Android
// otherwise offers saved passwords, cards and addresses in a strip over the
// keyboard, and the keyboard offers its suggestions: picking one deletes
// and rewrites letters the terminal had sent already (and, when the
// keyboard loses track of where it is, rewrites the wrong ones), so the
// program got doubled words and letters each followed by a space. As a
// password field (it is never seen: its text is transparent) the keyboard
// sends each key as it is typed and offers nothing, as Termux's does.
// Marked when it first takes the focus, the keyboard is asked again (blur
// and focus, in one task, so it stays up).
document.addEventListener("focusin", (e) => {
  const input = e.target;
  if (!(input instanceof HTMLInputElement) || input.dataset.terminalKeys) return;
  if (getComputedStyle(input).pointerEvents !== "none") return;
  input.dataset.terminalKeys = "1";
  input.setAttribute("autocomplete", "off");
  if (/Android/i.test(navigator.userAgent)) input.type = "password";
  input.blur();
  input.focus({ preventScroll: true });
}, { capture: true });

// The key that approves unlocking the Mac (locked use): a passkey the phone
// keeps in its own hardware and uses only after a fingerprint, face or PIN.
// The Mac's guard takes the app's own site only, whatever this page says.
const UNLOCK_KEY = "aidaemon.unlock";
const UNLOCK_SITES = ["app.aidaemon.ai", "localhost"];
/** Authenticator data: the flags' place, and the flag of a key that may sync. */
const FLAGS_AT = 32;
const MAY_SYNC = 0x08;

function bytes(base64url) {
  const text = atob(base64url.replace(/-/g, "+").replace(/_/g, "/"));
  return Uint8Array.from(text, (c) => c.charCodeAt(0));
}

/** Whether this browser can keep such a key. */
export async function unlockSupported() {
  if (!UNLOCK_SITES.includes(location.hostname) || !window.PublicKeyCredential) return false;
  return PublicKeyCredential.isUserVerifyingPlatformAuthenticatorAvailable().catch(() => false);
}

/** Make the key (a new one each time): [public key, the code for it]. */
export async function makeUnlockKey() {
  const made = await navigator.credentials.create({
    publicKey: {
      rp: { id: location.hostname, name: "AIDaemon" },
      user: {
        id: crypto.getRandomValues(new Uint8Array(16)),
        name: "Unlock the Mac",
        displayName: "Unlock the Mac",
      },
      challenge: crypto.getRandomValues(new Uint8Array(32)),
      pubKeyCredParams: [{ type: "public-key", alg: -7 }],
      // Not discoverable: such a key stays on the phone instead of going to
      // a password manager that syncs it.
      authenticatorSelection: {
        authenticatorAttachment: "platform",
        residentKey: "discouraged",
        userVerification: "required",
      },
      attestation: "none",
    },
  });
  if (new Uint8Array(made.response.getAuthenticatorData())[FLAGS_AT] & MAY_SYNC) {
    throw new Error("This phone would copy the key to your other devices, so it can't approve unlocks.");
  }
  // The key's envelope (SPKI) ends with the point itself.
  const point = new Uint8Array(made.response.getPublicKey()).slice(-65);
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", point));
  const hex = Array.from(hash.slice(0, 8), (b) => b.toString(16).padStart(2, "0")).join("");
  localStorage.setItem(UNLOCK_KEY, b64url(made.rawId));
  return [b64url(point), hex.match(/.{4}/g).join("-")];
}

/** Whether this browser made a key before. */
export function hasUnlockKey() {
  try {
    return !!localStorage.getItem(UNLOCK_KEY);
  } catch {
    return false;
  }
}

/** The passkey's answer to `message`: [authenticator data, client data, signature]. */
export async function signUnlock(message) {
  const id = localStorage.getItem(UNLOCK_KEY);
  if (!id) throw new Error("This phone has no key for unlocking the Mac.");
  const answer = await navigator.credentials.get({
    publicKey: {
      rpId: location.hostname,
      challenge: await crypto.subtle.digest("SHA-256", bytes(message)),
      allowCredentials: [{ type: "public-key", id: bytes(id), transports: ["internal"] }],
      userVerification: "required",
    },
  });
  const { authenticatorData, clientDataJSON, signature } = answer.response;
  return [b64url(authenticatorData), b64url(clientDataJSON), b64url(signature)];
}

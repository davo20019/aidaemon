// Pairing by the code this headset shows, as a TV pairs: the page makes a
// code (a 4-character nameplate, an 8-character secret it never sends),
// shows it, and waits on the mailbox under the nameplate. The owner types
// the code in the AIDaemon app; the daemon leaves this headset's pairing
// link there, sealed with the code (AES-256-GCM under PBKDF2-SHA256 of the
// secret: `aidaemon_client_gateway::headset_code`). Opened, the link pairs
// this headset as a link opened here would.

const ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";
const SALT = "aidaemon-headset-pair-v1:";
const ROUNDS = 100_000;
// A code lasts this long on screen before a new one replaces it.
const CODE_LIFE_MS = 10 * 60_000;
const POLL_MS = 1500;

/** Twelve random Crockford Base32 characters. */
export function newCode() {
  const bytes = crypto.getRandomValues(new Uint8Array(12));
  return Array.from(bytes, (b) => ALPHABET[b & 31]).join("");
}

/** The code as shown: three groups of four. */
export function grouped(code) {
  return `${code.slice(0, 4)} ${code.slice(4, 8)} ${code.slice(8, 12)}`;
}

/** Whether this page is the gateway's own (it reaches its daemon here). */
export function servedByGateway() {
  return location.pathname.startsWith("/client/v1/");
}

/** Where the sealed link for `nameplate` waits. */
export function mailbox(nameplate) {
  return servedByGateway()
    ? `${location.origin}/client/v1/headset-pair/${nameplate}`
    : `${location.origin}/api/pair/${nameplate}`;
}

function unbase64url(text) {
  const b64 = text.replace(/-/g, "+").replace(/_/g, "/");
  const raw = atob(b64 + "=".repeat((4 - (b64.length % 4)) % 4));
  return Uint8Array.from(raw, (c) => c.charCodeAt(0));
}

async function keyFor(code) {
  const enc = new TextEncoder();
  const secret = await crypto.subtle.importKey("raw", enc.encode(code.slice(4)), "PBKDF2", false, ["deriveKey"]);
  return crypto.subtle.deriveKey(
    { name: "PBKDF2", hash: "SHA-256", salt: enc.encode(SALT + code.slice(0, 4)), iterations: ROUNDS },
    secret,
    { name: "AES-GCM", length: 256 },
    false,
    ["decrypt"],
  );
}

/** Open one sealed box with `key`; null if it was not sealed for this code. */
async function open(key, nameplate, sealed) {
  try {
    const bytes = unbase64url(sealed.trim());
    const plain = await crypto.subtle.decrypt(
      { name: "AES-GCM", iv: bytes.slice(0, 12), additionalData: new TextEncoder().encode(nameplate) },
      key,
      bytes.slice(12),
    );
    return JSON.parse(new TextDecoder().decode(plain));
  } catch {
    return null;
  }
}

/**
 * Shows a code through `show(grouped)` and waits for its link; `found(link)`
 * gets `{offer, code, fp, remote}` once the owner has typed the code.
 */
export class CodePairing {
  constructor({ show, found }) {
    this.show = show;
    this.found = found;
    this.timer = null;
    this.code = null;
  }

  async renew() {
    this.code = newCode();
    this.until = Date.now() + CODE_LIFE_MS;
    this.key = await keyFor(this.code);
    this.show(grouped(this.code));
  }

  async start() {
    if (this.timer) return;
    await this.renew();
    const tick = async () => {
      if (!this.timer) return;
      try {
        if (Date.now() > this.until) await this.renew();
        const nameplate = this.code.slice(0, 4);
        const response = await fetch(mailbox(nameplate), { cache: "no-store" });
        if (response.ok) {
          // One sealed box a line: a mailbox anyone may write to can hold
          // others' too, and only ours opens.
          for (const line of (await response.text()).split("\n").filter(Boolean)) {
            const link = await open(this.key, nameplate, line);
            if (link?.offer && link?.code) {
              this.stop();
              this.found(link);
              return;
            }
          }
        }
      } catch {}
      if (this.timer) this.timer = setTimeout(tick, POLL_MS);
    };
    this.timer = setTimeout(tick, 0);
  }

  stop() {
    clearTimeout(this.timer);
    this.timer = null;
  }
}

/**
 * The link as this page's own pairing link: the fragment a link opened here
 * carries, marked to pair at once (the owner already said so by typing the
 * code). A page the gateway serves reaches its daemon here, so it keeps no
 * peer-to-peer address.
 */
export function linkFragment(link) {
  const params = new URLSearchParams({ offer: link.offer, code: link.code, fp: link.fp ?? "" });
  if (link.remote && !servedByGateway()) params.set("remote", link.remote);
  params.set("pair", "now");
  return "#" + params.toString();
}

/** Whether this page's link came from a typed code (pair at once). */
export function pairsNow() {
  return new URLSearchParams(location.hash.slice(1)).get("pair") === "now";
}

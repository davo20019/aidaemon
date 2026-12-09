// vr.aidaemon.ai: the VR room's static files, and the mailboxes a headset
// pairing by code waits on (`/api/pair/<nameplate>`). The daemon leaves a
// headset its pairing link there, sealed with the code the headset shows
// (aidaemon_client_gateway::headset_code); this Worker never sees the code
// and cannot open a box. A box lives a few minutes. Anyone may write one
// (only the right code opens it, so the headset tries each), at most four
// a nameplate, and anyone may read them.

const NAMEPLATE = /^\/api\/pair\/([0-9A-HJKMNP-TV-Z]{4})$/;
const SEALED = /^[A-Za-z0-9_-]{40,4096}$/;
const TTL_MS = 3 * 60_000;
const MAX_BOXES = 4;
const NO_STORE = { "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff" };

export default {
  async fetch(request, env) {
    const found = NAMEPLATE.exec(new URL(request.url).pathname);
    if (!found) return env.ASSETS.fetch(request);
    if (request.method !== "GET" && request.method !== "POST") {
      return new Response(null, { status: 405, headers: { ...NO_STORE, Allow: "GET, POST" } });
    }
    if (Number(request.headers.get("content-length") ?? 0) > 4096) {
      return new Response(null, { status: 413, headers: NO_STORE });
    }
    const box = env.MAILBOX.get(env.MAILBOX.idFromName(found[1]));
    return box.fetch(request);
  },
};

/** One nameplate's mailbox. */
export class Mailbox {
  constructor(state) {
    this.storage = state.storage;
  }

  async fetch(request) {
    const now = Date.now();
    const boxes = ((await this.storage.get("boxes")) ?? []).filter((b) => b.until > now);
    if (request.method === "POST") {
      const sealed = (await request.text()).trim();
      if (!SEALED.test(sealed)) return new Response(null, { status: 400, headers: NO_STORE });
      if (boxes.length >= MAX_BOXES) return new Response(null, { status: 429, headers: NO_STORE });
      boxes.push({ sealed, until: now + TTL_MS });
      await this.storage.put("boxes", boxes);
      await this.storage.setAlarm(now + TTL_MS + 1000);
      return new Response(null, { status: 204, headers: NO_STORE });
    }
    if (!boxes.length) return new Response(null, { status: 404, headers: NO_STORE });
    return new Response(boxes.map((b) => b.sealed).join("\n"), {
      headers: { ...NO_STORE, "Content-Type": "text/plain; charset=utf-8" },
    });
  }

  async alarm() {
    await this.storage.deleteAll();
  }
}

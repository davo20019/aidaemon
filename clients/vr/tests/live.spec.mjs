// Live: the VR room on a site of its own, paired as a headset with a real
// daemon over iroh, talking with the real voice model the daemon mints a
// credential for. The microphone plays a recorded question over and over (VR_LIVE_WAV, a
// 16-bit PCM WAV); the test approves its own pairing with the daemon's local
// token. Nothing is handed to an agent: it asks about the room only.
//
//   VR_LIVE=1 VR_LIVE_GATEWAY=http://127.0.0.1:<port> \
//   VR_LIVE_TOKEN_FILE=<the local client token file> VR_LIVE_WAV=<wav> \
//   npx playwright test tests/live.spec.mjs
//
// Needs the full build (./build.sh dist-site). The test's device is
// revoked at the end.

import { test, expect } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { staticSite } from "./static.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const { VR_LIVE, VR_LIVE_GATEWAY: gateway, VR_LIVE_TOKEN_FILE: tokenFile, VR_LIVE_WAV: wav } = process.env;
test.skip(!VR_LIVE, "live: VR_LIVE=1 with a daemon, its token and a recording");
test.use({
  bypassCSP: false,
  launchOptions: {
    args: [
      "--use-gl=angle",
      "--use-angle=swiftshader",
      "--enable-unsafe-swiftshader",
      "--use-fake-ui-for-media-stream",
      "--use-fake-device-for-media-stream",
      `--use-file-for-fake-audio-capture=${wav}`,
      "--autoplay-policy=no-user-gesture-required",
    ],
  },
});

async function owner(method, url, body) {
  const token = fs.readFileSync(tokenFile, "utf8").trim();
  const res = await fetch(`${gateway}${url}`, {
    method,
    headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${method} ${url}: ${res.status}`);
  return res.json();
}

test("talks with the real voice model about the real room", async ({ page }) => {
  test.setTimeout(240_000);
  const site = await staticSite(path.resolve(here, "../dist-site"));
  let deviceId = null;
  try {
    const offer = await owner("POST", "/client/v1/pairing/offers", {});
    // The daemon's peer-to-peer address, from its own link (a URL).
    const remote = /[#&?]remote=([^&]+)/.exec(offer.link)?.[1];
    expect(remote, "the daemon has remote access on").toBeTruthy();
    const link = `${site.url}#offer=${offer.offer_id}&code=${offer.code}&fp=${offer.fingerprint}&remote=${remote}`;
    page.on("pageerror", (e) => console.log("pageerror:", e.message));
    await page.goto(link);
    await page.locator("#pair").click();
    // Approve this test's own headset, as the owner would.
    for (let i = 0; i < 60; i++) {
      const e = await owner("GET", `/client/v1/pairing/offers/${offer.offer_id}`);
      if (e.state === "pending") {
        expect(e.device_kind).toBe("headset");
        expect([...e.scopes].sort()).toEqual(["approve", "chat", "observe"]);
        const settled = await owner("POST", `/client/v1/pairing/offers/${offer.offer_id}/decision`, { approve: true });
        deviceId = settled.device_id;
        break;
      }
      await page.waitForTimeout(1000);
    }
    expect(deviceId).toBeTruthy();
    await expect(page.locator("#status")).toHaveAttribute("data-state", "online", { timeout: 90_000 });
    await page.waitForFunction(() => window.aidaemonRoom.data.rooms.length > 0, null, { timeout: 30_000 });
    expect(await page.evaluate(() => window.aidaemonRoom.room.voice_offered())).toBe(true);

    // Hold to talk while the recording plays, then let go.
    const captions = [];
    await page.exposeFunction("__caption", (who, text) => captions.push([who, text]));
    await page.evaluate(() => {
      const voice = window.aidaemonRoom.voice;
      const show = voice.onCaption;
      voice.onCaption = (text, who) => { window.__caption(who, text); show(text, who); };
    });
    await page.mouse.move(5, 5);
    await page.keyboard.down("Space");
    await page.waitForTimeout(5000);
    await page.keyboard.up("Space");

    // The model heard the question, looked at the room, and answered aloud.
    await expect.poll(() => page.evaluate(() => window.aidaemonRoom.voice.log.some((l) => l.tool === "room_state")), { timeout: 60_000 }).toBe(true);
    await expect.poll(() => captions.some(([who]) => who === "voice"), { timeout: 60_000 }).toBe(true);
    // The whole answer: until its captions stop growing.
    for (let seen = -1; seen !== captions.length; ) {
      seen = captions.length;
      await page.waitForTimeout(2500);
    }
    const log = await page.evaluate(() => window.aidaemonRoom.voice.log.map((l) => l.tool ?? l));
    const heard = captions.filter(([who]) => who === "you").map(([, t]) => t).pop();
    const said = captions.filter(([who]) => who === "voice").map(([, t]) => t).pop();
    console.log("live voice:", JSON.stringify({ heard, said, log }));
    // It handed nothing on: asking about the room is not a request.
    expect(log).not.toContain("send_to");
  } finally {
    if (deviceId) await owner("POST", `/client/v1/devices/${deviceId}/revoke`, {}).catch((e) => console.log("revoke:", e.message));
    await site.close();
  }
});

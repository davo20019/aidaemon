// Live: the hosted VR room pairs with a real daemon by the code it shows.
// The page on the site (VR_LIVE_SITE, default https://vr.aidaemon.ai) has
// no link; the test types its code as the owner's app would
// (`pair_headset`, with the daemon's local token); the daemon leaves the
// sealed link in the site's mailbox, and the page pairs over iroh. The
// test's device is revoked at the end.
//
//   VR_LIVE=1 VR_LIVE_GATEWAY=http://127.0.0.1:<port> \
//   VR_LIVE_TOKEN_FILE=<the local client token file> \
//   npx playwright test tests/live-code.spec.mjs

import { test, expect } from "@playwright/test";
import fs from "node:fs";

const { VR_LIVE, VR_LIVE_GATEWAY: gateway, VR_LIVE_TOKEN_FILE: tokenFile } = process.env;
const site = process.env.VR_LIVE_SITE ?? "https://vr.aidaemon.ai";
test.skip(!VR_LIVE, "live: VR_LIVE=1 with a daemon and its token");

async function owner(method, url, body) {
  const token = fs.readFileSync(tokenFile, "utf8").trim();
  const res = await fetch(`${gateway}${url}`, {
    method,
    headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  return res.json();
}

test("the hosted room pairs with a real daemon by the code it shows", async ({ page }) => {
  test.setTimeout(240_000);
  const before = new Set((await owner("GET", "/client/v1/devices")).map((d) => d.device_id));
  let added = [];
  try {
    page.on("pageerror", (e) => console.log("pageerror:", e.message));
    await page.goto(site);
    const shown = page.locator("#pair-code");
    await expect(shown).toHaveText(/^\S{4} \S{4} \S{4}$/, { timeout: 60_000 });
    const typed = await shown.textContent();
    const answer = await owner("POST", "/client/v1/commands", {
      type: "command",
      // Fresh each run: the gateway answers a repeated id with its first answer.
      request_id: `live-code-${Date.now()}`,
      command: { type: "pair_headset", code: typed },
    });
    console.log("answer:", JSON.stringify(answer.result ?? answer.error));
    expect(answer).toMatchObject({ type: "ack", result: { type: "headset_paired" } });
    await expect(page.locator("#status")).toHaveAttribute("data-state", "online", { timeout: 90_000 });
    await page.waitForFunction(() => window.aidaemonRoom.data.rooms.length > 0, null, { timeout: 30_000 });
    const rooms = await page.evaluate(() => window.aidaemonRoom.data.rooms.length);
    // The baked deck came with the site.
    await page.waitForFunction(() => window.aidaemonRoom.world.baked, null, { timeout: 30_000 });
    added = (await owner("GET", "/client/v1/devices")).filter((d) => !before.has(d.device_id));
    expect(added.map((d) => d.kind ?? "headset")).toHaveLength(1);
    expect([...added[0].scopes].sort()).toEqual(["approve", "chat", "observe"]);
    console.log("live code pairing:", JSON.stringify({ rooms, scopes: added[0].scopes }));
  } finally {
    if (!added.length) added = (await owner("GET", "/client/v1/devices")).filter((d) => !before.has(d.device_id));
    for (const d of added) await owner("POST", `/client/v1/devices/${d.device_id}/revoke`, {}).catch((e) => console.log("revoke:", e.message));
  }
});

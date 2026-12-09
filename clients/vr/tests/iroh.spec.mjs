// The VR room on a site of its own, as at vr.aidaemon.ai: it reaches the
// daemon by key over iroh through the project's relays, under the site's
// own content policy. Needs the network and the full build
// (./build.sh dist-site); run with VR_IROH=1.

import { test, expect } from "@playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { demoGateway } from "./demo.mjs";
import { staticSite } from "./static.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
test.skip(!process.env.VR_IROH, "needs the network: VR_IROH=1");
test.use({ bypassCSP: false });

test("pairs and runs over iroh from a site of its own", async ({ page }) => {
  const site = await staticSite(path.resolve(here, "../dist-site"));
  const demo = await demoGateway({ AIDAEMON_DEMO_REMOTE: "1", AIDAEMON_DEMO_VR_APP: site.url.replace(/\/$/, "") }, /^web app over iroh: <site>\/(\S+)/m);
  try {
    page.on("pageerror", (e) => console.log("pageerror:", e.message));
    page.on("console", (m) => m.type() === "error" && console.log("console:", m.text().slice(0, 200)));
    await page.goto(site.url + demo.link);
    await page.locator("#pair").click();
    await expect(page.locator("#status")).toHaveAttribute("data-state", "online", { timeout: 90_000 });
    await page.waitForFunction(() => window.aidaemonRoom.data.rooms.length >= 8, null, { timeout: 30_000 });
    await page.evaluate(() => window.aidaemonRoom.room.act(JSON.stringify({ kind: "send", room: "app:busy-1", text: "Hello from the headset" })));
    await expect.poll(() => page.evaluate(() => window.aidaemonRoom.happened.some((h) => h.kind === "replied" && h.room === "app:busy-1")), { timeout: 30_000 }).toBe(true);
  } finally {
    demo.close();
    await site.close();
  }
});

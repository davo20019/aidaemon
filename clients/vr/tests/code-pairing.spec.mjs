// Pairing as a TV pairs: a headset with no link shows a code, the owner
// types it in the app they already use (here: the owner's command, as the
// app sends it), and the headset is paired with nothing opened in it.

import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";
import { demoGateway } from "./demo.mjs";

test("a headset pairs by the code it shows, typed in the app", async ({ page }) => {
  const demo = await demoGateway();
  try {
    page.on("pageerror", (e) => console.log("pageerror:", e.message));
    await page.goto(`http://127.0.0.1:${demo.port}/client/v1/next/`);
    const code = page.locator("#pair-code");
    await expect(code).toHaveText(/^[0-9A-HJKMNP-TV-Z]{4} [0-9A-HJKMNP-TV-Z]{4} [0-9A-HJKMNP-TV-Z]{4}$/, { timeout: 30_000 });
    await expect(page.locator("#pair")).toBeHidden();
    await expect(page.locator("#pair-words")).toContainText("Pair a headset by its code");
    const token = readFileSync(await demo.tokenFile(), "utf8").trim();
    const command = (request_id, typed) =>
      fetch(`http://127.0.0.1:${demo.port}/client/v1/commands`, {
        method: "POST",
        headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
        body: JSON.stringify({ type: "command", request_id, command: { type: "pair_headset", code: typed } }),
      }).then((r) => r.json());
    // Not a code: refused at once.
    const refused = await command("t-0", "1234");
    expect(refused.type).toBe("error");
    // Typed as an owner might: lower case, dashes.
    const typed = (await code.textContent()).toLowerCase().replace(/ /g, "-");
    const answer = await command("t-1", typed);
    expect(answer).toMatchObject({ type: "ack", result: { type: "headset_paired" } });
    await expect(page.locator("#status")).toHaveAttribute("data-state", "online", { timeout: 30_000 });
    await page.waitForFunction(() => window.aidaemonRoom.data.rooms.length >= 8);
    // Its link is gone from the address; the code with it.
    expect(await page.evaluate(() => location.hash)).toBe("");
    await expect(page.locator("#pairing")).toBeHidden();
  } finally {
    demo.close();
  }
});

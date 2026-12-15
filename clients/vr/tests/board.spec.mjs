// The whiteboard and the space: no agent ever inside another (or the
// owner); a drawing made with a fingertip goes to an agent, to the voice
// and into a conversation of its own; an idea said starts one.

import { test, expect } from "@playwright/test";
import { buildSync } from "esbuild";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { demoGateway } from "./demo.mjs";
import { fakeVoice } from "./fake-voice.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
let voice;
let demo;

test.beforeEach(async () => {
  voice = await fakeVoice();
  demo = await demoGateway({ AIDAEMON_DEMO_VOICE_ENDPOINT: voice.endpoint });
});

test.afterEach(async () => {
  demo?.close();
  await voice?.close();
});

async function paired(page) {
  page.on("pageerror", (e) => console.log("pageerror:", e.message));
  await page.goto(demo.link);
  await page.locator("#pair").click();
  await expect(page.locator("#status")).toHaveAttribute("data-state", "online", { timeout: 30_000 });
  await page.waitForFunction(() => window.aidaemonRoom.data.rooms.length >= 8);
  if (process.env.CI) {
    await page.evaluate(() => {
      const r = window.aidaemonRoom.renderer;
      r.setPixelRatio(0.5);
      r.xr.setFramebufferScaleFactor(0.25);
    });
  }
}

async function headset(page) {
  const iwer = buildSync({
    entryPoints: [path.join(here, "../node_modules/iwer/lib/index.js")],
    bundle: true,
    format: "iife",
    globalName: "IWER",
    write: false,
  }).outputFiles[0].text;
  await page.addInitScript({ content: `${iwer}
    window.__xr = new IWER.XRDevice(IWER.metaQuest3);
    window.__xr.installRuntime({ forceInstall: true });
    window.__xr.primaryInputMode = "hand";` });
}

async function enter(page) {
  await page.locator("#enter").click();
  await page.waitForFunction(() => window.aidaemonRoom.renderer.xr.isPresenting, null, { timeout: 20_000 });
  await page.evaluate(() => {
    const d = window.__xr;
    d.position.set(0, 1.65, 0);
    d.hands.left.position.set(-0.3, 0.9, 0);
    d.hands.right.position.set(0.3, 0.9, 0);
  });
  await page.waitForTimeout(1500);
}

/** The least air between any two pods of the room brought close, and between one and the owner. */
const air = (page) => page.evaluate(() => {
  const r = window.aidaemonRoom;
  const eye = new r.THREE.Vector3().setFromMatrixPosition(r.camera.matrixWorld);
  const pods = [...r.room3d.rooms.get(r.focused).agents.values()].map((a) => a.group.getWorldPosition(new r.THREE.Vector3()));
  let pair = Infinity;
  let owner = Infinity;
  for (const [i, a] of pods.entries()) {
    owner = Math.min(owner, Math.hypot(a.x - eye.x, a.z - eye.z));
    for (const b of pods.slice(i + 1)) pair = Math.min(pair, Math.hypot(a.x - b.x, a.z - b.z));
  }
  return { count: pods.length, pair, owner };
});

test("agents keep clear of each other and of the owner, at rest and when one is called over", async ({ page }) => {
  await paired(page);
  await page.evaluate(() => window.aidaemonRoom.select({ kind: "room", room: "app:team" }));
  await expect.poll(async () => (await air(page)).count, { timeout: 20_000 }).toBeGreaterThan(2);
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.room3d.rooms.get("app:team").focus), { timeout: 20_000 }).toBeGreaterThan(0.995);
  await expect.poll(async () => (await air(page)).pair, { timeout: 10_000 }).toBeGreaterThan(0.9);
  expect((await air(page)).owner).toBeGreaterThan(1);
  // One comes over: it stops an arm's length off, in nobody's place.
  await page.evaluate(() => {
    const a = window.aidaemonRoom.data.rooms.find((r) => r.id === "app:team").agents.find((x) => !x.lead);
    window.aidaemonRoom.select({ kind: "agent", room: "app:team", agent: a.id });
  });
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.room3d.visitor?.phase ?? null), { timeout: 40_000 }).toBe("here");
  await page.waitForTimeout(1000);
  const now = await air(page);
  expect(now.pair).toBeGreaterThan(0.84);
  expect(now.owner).toBeGreaterThan(0.84);
});

test("in an emulated Quest, a fingertip draws on the whiteboard and its picture goes to the agent asked", async ({ page }) => {
  await headset(page);
  await paired(page);
  await enter(page);
  await page.evaluate(() => window.aidaemonRoom.select({ kind: "room", room: "app:busy-1" }));
  await page.evaluate(() => window.aidaemonRoom.select({ kind: "dock", does: "board", point: { x: 0, y: 1, z: 0 } }));
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.board.shown.value), { timeout: 15_000 }).toBeGreaterThan(0.99);

  // The finger comes to the glass, draws a line across it and leaves.
  const drawn = await page.evaluate(async () => {
    const r = window.aidaemonRoom;
    const hand = window.__xr.hands.right;
const frame = () => new Promise((f) => setTimeout(f, 60));
    // Which of the two hands is the right one: the one that moves with it.
    hand.position.set(0.3, 1.2, -0.1);
    for (let i = 0; i < 10; i++) await frame();
    const was = r.hands.map((h) => h.handSpace.joints["index-finger-tip"].getWorldPosition(new r.THREE.Vector3()));
    hand.position.set(0.3, 1.3, -0.1);
    for (let i = 0; i < 10; i++) await frame();
    const k = r.hands.findIndex((h, i) => h.handSpace.joints["index-finger-tip"].getWorldPosition(new r.THREE.Vector3()).distanceTo(was[i]) > 0.05);
    const joint = r.hands[k].handSpace.joints["index-finger-tip"];
    // Put the fingertip at a place of the glass, `off` metres before it.
    const to = async (x, y, off) => {
      for (let i = 0; i < 3; i++) {
        const want = r.board.glass.localToWorld(new r.THREE.Vector3(x, y, off));
        const at = joint.getWorldPosition(new r.THREE.Vector3());
        hand.position.set(hand.position.x + want.x - at.x, hand.position.y + want.y - at.y, hand.position.z + want.z - at.z);
        await frame();
      }
    };
    await to(-0.2, 0.1, 0.08);
    const points = () => ({ targets: r.hands[k].target, at: r.hands[k].atBoard });
    const before = points();
    for (let i = 0; i <= 8; i++) await to(-0.2 + i * 0.05, 0.1 - 0.02 * i, 0.0);
    const live = r.board.live.size;
    await to(0.2, -0.06, 0.09);
    for (let i = 0; i < 5; i++) await frame();
    return { before, live, after: r.board.live.size, strokes: r.board.ink.now().strokes.map((s) => ({ n: s.points.length / 2, from: s.points.slice(0, 2), to: s.points.slice(-2) })) };
  });
  // Near the glass the hand points at nothing behind it.
  expect(drawn.before).toEqual({ targets: null, at: true });
  expect(drawn.live).toBe(1);
  expect(drawn.after).toBe(0);
  expect(drawn.strokes).toHaveLength(1);
  expect(drawn.strokes[0].from[0]).toBeCloseTo(-0.2, 1);
  expect(drawn.strokes[0].to[0]).toBeGreaterThan(0.12);
  expect(drawn.strokes[0].n).toBeGreaterThan(5);

  // Asked about it: its picture is uploaded and goes with the words; the
  // answer is pinned on the glass.
  await page.evaluate(() => window.aidaemonRoom.select({ kind: "board", part: "tool", tool: "send", point: { x: 0, y: 1, z: 0 } }));
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.board.ink.now().notes.length), { timeout: 30_000 }).toBe(1);
  // It is kept, and wiped, and the wipe undone.
  const press = (tool) => page.evaluate((tool) => window.aidaemonRoom.select({ kind: "board", part: "tool", tool, point: { x: 0, y: 1, z: 0 } }), tool);
  await press("wipe");
  expect(await page.evaluate(() => window.aidaemonRoom.board.ink.empty)).toBe(true);
  await press("undo");
  expect(await page.evaluate(() => window.aidaemonRoom.board.ink.now().strokes.length)).toBe(1);
  expect(JSON.parse(await page.evaluate(() => localStorage.getItem("aidaemon.vr.board"))).length).toBeGreaterThan(0);
  await press("close");
  expect(await page.evaluate(() => window.aidaemonRoom.board.isOpen)).toBe(false);
});

test("at the whiteboard the voice hears the owner freely, sees the drawing, answers them itself and pins an idea", async ({ page }) => {
  await paired(page);
  await page.keyboard.press("b");
  await page.evaluate(() => {
    const b = window.aidaemonRoom.board;
    b.begin("mouse", -0.1, 0);
    b.move("mouse", 0.1, 0.1);
    b.end("mouse");
  });
  voice.script.ownerTurns.push({ said: "What is missing here?", call: { name: "pin_note", args: { text: "A cache in front" } }, reply: "Where does it fail over?" });
  // The stand-in microphone beeps, then falls quiet: words and a pause.
  await page.evaluate(() => window.aidaemonRoom.select({ kind: "board", part: "tool", tool: "talk", point: { x: 0, y: 1, z: 0 } }));
  await expect.poll(() => page.evaluate(() => document.body.dataset.listening)).toBe("free");
  await page.evaluate(() => {
    // Words for as long as it takes to hear them, then silence.
    const v = window.aidaemonRoom.voice;
    const real = v.listenFor.bind(v);
    const t0 = performance.now();
    v.listenFor = (rms, data, ms) => real(performance.now() - t0 < 2500 ? 0.2 : 0.0, data, ms);
    v.floor = 0.005;
  });
  await expect.poll(() => voice.seen.toolResponses.find((r) => r.name === "pin_note")?.response, { timeout: 30_000 }).toEqual({ ok: true });
  expect(voice.seen.pictures).toBeGreaterThan(0);
  // Heard: the owner's audio reached the voice (the turn above answered
  // it). How many chunks it came in follows the audio worklet: CI's
  // headless one sends 5 whether the words last 2.5 s or 4 s.
  expect(voice.seen.audioChunks).toBeGreaterThan(0);
  expect(await page.evaluate(() => window.aidaemonRoom.board.ink.now().notes.map((n) => n.text))).toEqual(["A cache in front"]);
  // Its answer is said, and the words went to no agent.
  await expect.poll(() => page.locator("#caption").innerText(), { timeout: 20_000 }).toContain("Where does it fail over?");
  expect(await page.evaluate(() => window.aidaemonRoom.voice.log.filter((l) => l.passed_on_unasked?.ok).length)).toBe(0);
  // Put away, it hears no more.
  await page.keyboard.press("b");
  expect(await page.evaluate(() => window.aidaemonRoom.voice.free)).toBe(null);
});

test("an idea said starts a conversation, which comes close, and any conversation opens from the panel", async ({ page }) => {
  await paired(page);
  const before = await page.evaluate(() => window.aidaemonRoom.data.rooms.map((r) => r.id));
  voice.script.ownerTurns.push({ said: "Build a synthetic garden planner", reply: "Whom is it for?" });
  await page.evaluate(() => {
    const v = window.aidaemonRoom.voice;
    const real = v.listenFor.bind(v);
    let t0 = null;
    v.listenFor = (rms, data, ms) => { t0 ??= performance.now(); real(performance.now() - t0 < 2500 ? 0.2 : 0.0, data, ms); };
    v.floor = 0.005;
  });
  await page.keyboard.press("n");
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.focused), { timeout: 30_000 }).not.toBe(null);
  const started = await page.evaluate(() => window.aidaemonRoom.focused);
  expect(before).not.toContain(started);
  expect(await page.evaluate(() => window.aidaemonRoom.voice.free)).toBe(null);
  // The voice's own answer to an idea is never said.
  expect(await page.locator("#caption").innerText()).not.toContain("Whom is it for");

  // The panel: every conversation, and the one brought close to read.
  await page.evaluate(() => window.aidaemonRoom.togglePanel());
  const pageOf = (tab) => page.evaluate((tab) => { window.aidaemonRoom.panel.show(tab); return window.aidaemonRoom.panel.page; }, tab);
  const said = await pageOf("conversation");
  expect(said.sections[0].rows.some((r) => r.title === "You" && r.detail === "Build a synthetic garden planner" && r.whole)).toBe(true);
  const all = await pageOf("conversations");
  const other = all.sections[0].rows.find((r) => r.id === "app:busy-2");
  await page.evaluate((intent) => window.aidaemonRoom.room.panel_act(JSON.stringify(intent)), other.actions[0].intent);
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.focused), { timeout: 15_000 }).toBe("app:busy-2");
});

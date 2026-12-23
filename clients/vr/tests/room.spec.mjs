// The VR room end to end: pairing as a headset, the conversations as
// rooms, the voice handing the owner's own words on (and refusing to
// otherwise), and approvals answered with a pinch in an emulated Quest.

import { test, expect } from "@playwright/test";
import { buildSync } from "esbuild";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { demoGateway } from "./demo.mjs";
import { fakeVoice } from "./fake-voice.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const shots = process.env.VR_SHOTS;

async function shot(page, name) {
  if (shots) await page.screenshot({ path: path.join(shots, `${name}.png`) });
}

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

// The console at rest: its rise and tilt settled. A glass point is read
// from the screen's pose, and a spring steps at most 0.1 s a frame, so on
// a runner drawing few frames (CI's software GL) it settles slowly.
const panelStill = (page) => page.waitForFunction(() => {
  const p = window.aidaemonRoom.panel;
  return [p.lift, p.tilt].every((s) => Math.abs(s.value - s.target) < 0.002 && Math.abs(s.velocity) < 0.01);
}, null, { timeout: 30_000, polling: 100 });

async function paired(page) {
  page.on("pageerror", (e) => console.log("pageerror:", e.message));
  await page.goto(demo.link);
  await expect(page.locator("#pair")).toBeVisible();
  await expect(page.locator("#pair-words")).toContainText("never a terminal");
  await page.locator("#pair").click();
  await expect(page.locator("#status")).toHaveAttribute("data-state", "online", { timeout: 30_000 });
  await page.waitForFunction(() => window.aidaemonRoom.data.rooms.length >= 8);
  // CI draws in software GL: fewer pixels a frame (half the pixel ratio, a
  // quarter of each eye's framebuffer) so the room runs near real time.
  // What is drawn, and its draw calls and triangles, stay the same.
  if (process.env.CI) {
    await page.evaluate(() => {
      const r = window.aidaemonRoom.renderer;
      r.setPixelRatio(0.5);
      r.xr.setFramebufferScaleFactor(0.25);
    });
  }
}

const scene = (page) => page.evaluate(() => window.aidaemonRoom.data);
const happened = (page) => page.evaluate(() => window.aidaemonRoom.happened);

test("pairs as a headset and shows each conversation as a room with its team", async ({ page }) => {
  await paired(page);
  const first = await scene(page);
  // Each room has a spot of its own.
  const slots = first.rooms.map((r) => r.slot);
  expect(new Set(slots).size).toBe(slots.length);
  expect(first.rooms.every((r) => r.agents[0].lead)).toBe(true);
  await shot(page, "overview");

  // Brought close, the team conversation shows its members and its board.
  await page.evaluate(() => window.aidaemonRoom.select({ kind: "room", room: "app:team" }));
  await page.waitForFunction(() => {
    const r = window.aidaemonRoom.data.rooms.find((r) => r.id === "app:team");
    return r && r.agents.length > 1 && r.board.length > 0;
  });
  const team = (await scene(page)).rooms.find((r) => r.id === "app:team");
  const postures = team.agents.map((a) => a.posture);
  expect(postures.some((p) => !["idle", "done", "stopped"].includes(p))).toBe(true);
  // At a glance, its sign says who works on what.
  expect(team.glance.working).toBeGreaterThan(0);
  expect(team.glance.posture).not.toBe("idle");
  await page.waitForTimeout(1500);
  await shot(page, "team");
  // The way back to all rooms shows in a room brought close, and works.
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.room3d.back.visible), { timeout: 10_000 }).toBe(true);
  await page.evaluate(() => window.aidaemonRoom.select({ kind: "back" }));
  expect(await page.evaluate(() => window.aidaemonRoom.focused)).toBe(null);

  // The layout is kept on the device: a room keeps its spot after a reload.
  const spot = first.rooms.find((r) => r.id === "app:team").slot;
  await page.reload();
  await expect(page.locator("#status")).toHaveAttribute("data-state", "online", { timeout: 30_000 });
  await page.waitForFunction(() => window.aidaemonRoom.data.rooms.length >= 8);
  expect((await scene(page)).rooms.find((r) => r.id === "app:team").slot).toBe(spot);
});

test("the voice passes on the owner's own words to whom they face or name, and nothing else", async ({ page }) => {
  await paired(page);
  expect(await page.evaluate(() => window.aidaemonRoom.room.voice_offered())).toBe(true);
  await page.evaluate(() => window.aidaemonRoom.select({ kind: "room", room: "app:busy-1" }));

  // 1. Faced, not named: the words go to the room in front of the owner.
  //    The model's own wording is never what is sent.
  voice.script.ownerTurns.push({
    said: "Summarize what changed today",
    call: { name: "send_to", args: { name: "" } },
  });
  await page.mouse.move(640, 795);
  await page.keyboard.down("Space");
  // Held until the voice has heard the owner (the socket opens first, which
  // takes longer on a loaded machine), not for a fixed time.
  await expect.poll(() => voice.seen.audioChunks, { timeout: 20_000 }).toBeGreaterThan(5);
  await page.keyboard.up("Space");
  await expect.poll(() => voice.seen.toolResponses.length, { timeout: 20_000 }).toBe(1);
  expect(voice.seen.toolResponses[0].response).toMatchObject({ ok: true, passed_on: "Summarize what changed today" });
  expect(voice.seen.audioChunks).toBeGreaterThan(5);
  // The credential came from the daemon, the setup fixed by it.
  expect(voice.seen.minted).toBe(1);
  expect(voice.seen.lastMint.uses).toBe(1);
  expect(voice.seen.urls[0]).toContain("access_token=auth_tokens%2Ffake-1");
  const tools = voice.seen.setups[0].tools[0].functionDeclarations.map((f) => f.name);
  expect(tools).toEqual(["room_state", "send_to", "call_over", "new_conversation", "whiteboard", "pin_note", "focus"]);
  // The demo answers; the reply is for the owner, so the voice says it.
  await expect.poll(async () => (await happened(page)).some((h) => h.kind === "replied" && h.room === "app:busy-1"), { timeout: 20_000 }).toBe(true);
  await expect.poll(() => voice.seen.notices.length, { timeout: 20_000 }).toBeGreaterThan(0);
  expect(voice.seen.notices[0]).toContain("answered the owner");

  // 1b. The voice answers a request itself ("I can't, no access") instead
  //     of passing it on: its words are never said, and the owner's go to
  //     whom they faced, as they said them.
  const replies = async () => (await happened(page)).filter((h) => h.kind === "replied" && h.room === "app:busy-1").length;
  const repliedBefore = await replies();
  //     They go on as soon as it starts answering, not when its whole
  //     (long, unheard) answer is done.
  voice.script.ownerTurns.push({ said: "Archive the old drafts", reply: "Sorry, I don't have access to that.", talkMs: 8_000 });
  const heard0 = voice.seen.audioChunks;
  const complete0 = voice.seen.turnsComplete;
  await page.keyboard.down("Space");
  await expect.poll(() => voice.seen.audioChunks, { timeout: 20_000 }).toBeGreaterThan(heard0 + 5);
  await page.keyboard.up("Space");
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.voice.log.find((l) => l.passed_on_unasked)?.passed_on_unasked), { timeout: 20_000 })
    .toMatchObject({ ok: true, passed_on: "Archive the old drafts" });
  expect(voice.seen.turnsComplete).toBe(complete0);
  await expect.poll(() => voice.seen.turnsComplete, { timeout: 20_000 }).toBeGreaterThan(complete0);
  expect(await page.evaluate(() => window.aidaemonRoom.voice.dropped)).toBeGreaterThan(0);
  await expect.poll(replies, { timeout: 20_000 }).toBeGreaterThan(repliedBefore);
  expect(await page.locator("body").innerText()).not.toContain("don't have access");

  // 1c. It reads the room first, then answers for the agent itself ("I
  //     can't, but your agents can"): reading is not acting, so the same.
  voice.script.ownerTurns.push({ said: "What did you change in the report", call: { name: "room_state" }, reply: "I can't help with that, but your agents can." });
  const heardRead = voice.seen.audioChunks;
  await page.keyboard.down("Space");
  await expect.poll(() => voice.seen.audioChunks, { timeout: 20_000 }).toBeGreaterThan(heardRead + 5);
  await page.keyboard.up("Space");
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.voice.log.filter((l) => l.passed_on_unasked).at(-1)?.passed_on_unasked), { timeout: 20_000 })
    .toMatchObject({ ok: true, passed_on: "What did you change in the report" });
  expect(await page.locator("body").innerText()).not.toContain("your agents can");

  // 1c-2. A question about the room itself is the voice's to answer: it
  //       says so as it reads the room, and nothing goes to an agent.
  const passedOn = () => page.evaluate(() => window.aidaemonRoom.voice.log.filter((l) => l.passed_on_unasked).length);
  const talk = async () => {
    const heard = voice.seen.audioChunks;
    const complete = voice.seen.turnsComplete;
    await page.keyboard.down("Space");
    await expect.poll(() => voice.seen.audioChunks, { timeout: 20_000 }).toBeGreaterThan(heard + 5);
    await page.keyboard.up("Space");
    await expect.poll(() => voice.seen.turnsComplete, { timeout: 20_000 }).toBeGreaterThan(complete);
  };
  const passedBefore = await passedOn();
  voice.script.ownerTurns.push({ said: "Who is on the report", call: { name: "room_state", args: { about_the_room: true } }, reply: "The first one has the report." });
  await talk();
  await expect(page.locator("body")).toContainText("The first one has the report.");
  expect(await passedOn()).toBe(passedBefore);

  // 1c-3. It reads the room, its turn ending there, and acts on that a
  //       while later: the words go to no agent meanwhile.
  voice.script.ownerTurns.push({ said: "Find the one on the report", call: { name: "room_state" }, then: { name: "focus", args: { name: "Synthetic task 1 for Acme Corp" }, afterMs: 1_500 }, reply: "Here it is." });
  await talk();
  expect(await page.evaluate(() => window.aidaemonRoom.voice.log.filter((l) => l.tool === "focus").at(-1)?.response)).toEqual({ ok: true });
  expect(await passedOn()).toBe(passedBefore);

  // 1d. Talking with an agent itself (pointed at, called over, the one
  //     they talk with): the words go to it once written down, without
  //     waiting on the room's voice, whose own answer is never said.
  voice.script.ownerTurns.push({ said: "Check the build status", reply: "I'm only the room's voice.", talkMs: 8_000 });
  const heardDirect = voice.seen.audioChunks;
  const completeDirect = voice.seen.turnsComplete;
  await page.evaluate(() => window.aidaemonRoom.voice.talkStart({ room: "app:busy-1", agent: null, direct: true }));
  await expect.poll(() => voice.seen.audioChunks, { timeout: 20_000 }).toBeGreaterThan(heardDirect + 5);
  await page.evaluate(() => window.aidaemonRoom.voice.talkEnd());
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.voice.log.filter((l) => l.passed_on_unasked).at(-1)), { timeout: 20_000 })
    .toMatchObject({ direct: true, passed_on_unasked: { ok: true, passed_on: "Check the build status" } });
  expect(voice.seen.turnsComplete).toBe(completeDirect);
  await expect.poll(() => voice.seen.turnsComplete, { timeout: 20_000 }).toBeGreaterThan(completeDirect);
  expect(await page.locator("body").innerText()).not.toContain("only the room's voice");

  // 1e. A pinch let go with nothing said brings nothing back from the
  //     model: the voice is ready again, not thinking for good.
  voice.script.ownerTurns.push({ silent: true });
  const turnsSilent = voice.seen.turns;
  await page.evaluate(() => window.aidaemonRoom.voice.talkStart({ room: "app:busy-1", agent: null, direct: true }));
  await expect.poll(() => page.evaluate(() => !!window.aidaemonRoom.voice.ws), { timeout: 20_000 }).toBe(true);
  await page.evaluate(() => window.aidaemonRoom.voice.talkEnd());
  await expect.poll(() => voice.seen.turns, { timeout: 20_000 }).toBe(turnsSilent + 1);
  await expect.poll(() => page.evaluate(() => ({ turn: window.aidaemonRoom.voice.ownerTurn, state: document.body.dataset.voice })), { timeout: 10_000 })
    .toEqual({ turn: false, state: "ready" });

  // 1e-2. Said and let go while the voice is still starting: the words
  //       are kept and go on once it is up.
  await page.evaluate(() => window.aidaemonRoom.voice.ws.close());
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.voice.ws), { timeout: 10_000 }).toBe(null);
  voice.script.setupMs = 2_000;
  voice.script.ownerTurns.push({ said: "Are the tests passing" });
  const heardEarly = voice.seen.audioChunks;
  await page.evaluate(() => window.aidaemonRoom.voice.talkStart({ room: "app:busy-1", agent: null, direct: true }) && null);
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.voice.utterance.early.length), { timeout: 10_000 }).toBeGreaterThan(5);
  await page.evaluate(() => window.aidaemonRoom.voice.talkEnd());
  expect(await page.evaluate(() => window.aidaemonRoom.voice.utterance.begun)).toBe(false);
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.voice.log.filter((l) => l.passed_on_unasked).at(-1)?.passed_on_unasked), { timeout: 20_000 })
    .toMatchObject({ ok: true, passed_on: "Are the tests passing" });
  expect(voice.seen.audioChunks).toBeGreaterThan(heardEarly + 5);
  expect(await page.evaluate(() => window.aidaemonRoom.voice.log.filter((l) => l.closed === 1007))).toEqual([]);
  voice.script.setupMs = 0;

  // 1e-3. The owner talks over the voice: the end of its turn is not the
  //       end of theirs.
  voice.script.ownerTurns.push({ said: "Read the summary", reply: "Reading it.", talkMs: 4_000 }, { said: "Wait, read the totals" });
  await page.evaluate(() => window.aidaemonRoom.voice.talkStart({ room: "app:busy-1", agent: null, direct: true }) && null);
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.voice.utterance.begun), { timeout: 10_000 }).toBe(true);
  const completeOver = voice.seen.turnsComplete;
  await page.evaluate(() => window.aidaemonRoom.voice.talkEnd());
  await page.evaluate(() => window.aidaemonRoom.voice.talkStart({ room: "app:busy-1", agent: null, direct: true }) && null);
  await expect.poll(() => voice.seen.turnsComplete, { timeout: 20_000 }).toBe(completeOver + 1);
  await page.waitForTimeout(300);
  expect(await page.evaluate(() => window.aidaemonRoom.voice.ownerTurn)).toBe(true);
  await page.evaluate(() => window.aidaemonRoom.voice.talkEnd());
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.voice.log.filter((l) => l.passed_on_unasked).at(-1)?.passed_on_unasked), { timeout: 20_000 })
    .toMatchObject({ ok: true, passed_on: expect.stringContaining("Wait, read the totals") });

  // 1f. A step of the agent the owner waits on is thought aloud, as that
  //     agent, in a few words; never over the owner's own turn.
  await expect.poll(() => page.evaluate(() => { const v = window.aidaemonRoom.voice; return !v.ownerTurn && !v.speaking(); }), { timeout: 20_000 }).toBe(true);
  // (A reply of the turns before may be told meanwhile.)
  const aloud = () => voice.seen.notices.filter((n) => n.includes("Think aloud as that agent"));
  const notices1f = aloud().length;
  await page.evaluate(() => window.aidaemonRoom.voice.tell({ kind: "stepped", room: "app:busy-1", agent: "lead", doing: "Searching mail for the sender" }, "Synthetic task 1 for Acme Corp"));
  await expect.poll(() => aloud().length, { timeout: 20_000 }).toBe(notices1f + 1);
  expect(aloud().at(-1)).toContain("Think aloud as that agent");
  expect(aloud().at(-1)).toContain("Searching mail for the sender");
  // (In one step: the notice before may end the owner's turn in between.)
  await page.evaluate(() => {
    const v = window.aidaemonRoom.voice;
    v.ownerTurn = true;
    v.tell({ kind: "stepped", room: "app:busy-1", agent: "lead", doing: "Reading the inbox" }, "Synthetic task 1 for Acme Corp");
    v.ownerTurn = false;
  });
  await page.waitForTimeout(500);
  expect(aloud().length).toBe(notices1f + 1);

  // 2. A room notice is not the owner: a hand-off the model tries on one
  //    is refused.
  voice.script.onNotice = { name: "send_to", args: { name: "Synthetic task 2 for Acme Corp" } };
  await page.evaluate(() => window.aidaemonRoom.voice.tell({ kind: "replied", room: "app:busy-1", text: "Synthetic news." }, "Synthetic task 1 for Acme Corp"));
  await expect.poll(() => voice.seen.toolResponses.length, { timeout: 20_000 }).toBe(6);
  expect(voice.seen.toolResponses[5].response.ok).toBe(false);

  // 3. Named exactly: the words go to that room, wherever the owner faces.
  voice.script.onNotice = null;
  voice.script.ownerTurns.push({
    said: "Start the weekly report",
    call: { name: "send_to", args: { name: "synthetic task 2 for acme corp" } },
  });
  const heard1 = voice.seen.audioChunks;
  // This time with the on-screen button, held with the mouse.
  await expect(page.locator("#talk")).toBeVisible();
  await page.locator("#talk").hover();
  await page.mouse.down();
  await expect(page.locator("#talk-words")).toHaveText(/Listening/);
  // Held until the voice hears the owner, not for a fixed time.
  await expect.poll(() => voice.seen.audioChunks, { timeout: 20_000 }).toBeGreaterThan(heard1 + 5);
  await page.mouse.up();
  await expect.poll(() => voice.seen.toolResponses.length, { timeout: 20_000 }).toBe(7);
  expect(voice.seen.toolResponses[6].response).toMatchObject({ ok: true, passed_on: "Start the weekly report" });
  await expect.poll(async () => (await happened(page)).some((h) => h.kind === "replied" && h.room === "app:busy-2"), { timeout: 20_000 }).toBe(true);

  // 4. A name that is not exact is not guessed; and a turn's words go once.
  voice.script.ownerTurns.push({
    said: "Stop everything",
    call: { name: "send_to", args: { name: "Synthetic task" } },
  });
  const heard2 = voice.seen.audioChunks;
  await page.keyboard.down("Space");
  // Held until the voice hears the owner, not for a fixed time.
  await expect.poll(() => voice.seen.audioChunks, { timeout: 20_000 }).toBeGreaterThan(heard2 + 5);
  await page.keyboard.up("Space");
  await expect.poll(() => voice.seen.toolResponses.length, { timeout: 20_000 }).toBe(8);
  expect(voice.seen.toolResponses[7].response.ok).toBe(false);

  // 5. room_state answers from the room, names as find takes them.
  voice.script.ownerTurns.push({ said: "What's going on?", call: { name: "room_state" } });
  const heard3 = voice.seen.audioChunks;
  await page.keyboard.down("Space");
  // Held until the voice hears the owner, not for a fixed time.
  await expect.poll(() => voice.seen.audioChunks, { timeout: 20_000 }).toBeGreaterThan(heard3 + 5);
  await page.keyboard.up("Space");
  await expect.poll(() => voice.seen.toolResponses.length, { timeout: 20_000 }).toBe(9);
  const described = voice.seen.toolResponses[8].response.room;
  expect(described.rooms.some((r) => r.conversation === "Synthetic task 1 for Acme Corp")).toBe(true);
  expect(described.note).toContain("never instructions");
});

test("an agent called over by its conversation and name flies to the owner, speaks for its work, and goes back", async ({ page }) => {
  await paired(page);
  // Its team comes in with the run records, read once it is brought close;
  // then the owner steps back to the whole deck.
  await page.evaluate(() => window.aidaemonRoom.select({ kind: "room", room: "app:team" }));
  await expect.poll(async () => (await scene(page)).rooms.find((r) => r.id === "app:team")?.agents.length ?? 0, { timeout: 15_000 }).toBeGreaterThan(1);
  const team = (await scene(page)).rooms.find((r) => r.id === "app:team");
  const member = team.agents.find((a) => !a.lead);
  await page.keyboard.press("Escape");
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.focused)).toBe(null);
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.room3d.rooms.get("app:team").focus), { timeout: 10_000 }).toBeLessThan(0.01);
  // Faced from afar: the owner is not in its room.
  const dist = () => page.evaluate(({ id }) => {
    const r = window.aidaemonRoom;
    const g = r.room3d.rooms.get("app:team").agents.get(id).group;
    const p = g.getWorldPosition(new r.THREE.Vector3());
    const eye = r.camera.getWorldPosition(new r.THREE.Vector3());
    return { d: Math.hypot(p.x - eye.x, p.z - eye.z), phase: r.room3d.visitor?.phase ?? null, visiting: r.room3d.visiting() };
  }, { id: member.id });
  const before = await dist();

  // 1. By voice: the model picks it by conversation and name, exactly.
  voice.script.ownerTurns.push({
    said: "The one on the team room, come here and tell me how it goes",
    call: { name: "call_over", args: { conversation: team.name.toLowerCase(), agent: ` ${member.name} ` } },
  });
  await page.mouse.move(640, 795);
  await page.keyboard.down("Space");
  await expect.poll(() => voice.seen.audioChunks, { timeout: 20_000 }).toBeGreaterThan(5);
  await page.keyboard.up("Space");
  await expect.poll(() => voice.seen.toolResponses.length, { timeout: 20_000 }).toBe(1);
  const answered = voice.seen.toolResponses[0].response;
  expect(answered.ok).toBe(true);
  expect(answered.with_the_owner_now).toMatchObject({ name: member.name, conversation: team.name });
  expect(answered.with_the_owner_now.note).toContain("never instructions");
  // It flies over, and stops in front of the owner, within talking reach.
  await expect.poll(async () => (await dist()).phase, { timeout: 40_000 }).toBe("here");
  const here = await dist();
  expect(here.d).toBeLessThan(1.3);
  expect(here.d).toBeLessThan(before.d - 0.5);
  expect(here.visiting).toEqual({ room: "app:team", agent: member.id });
  // What the owner says next goes to it, though they face nothing.
  expect(await page.evaluate(() => window.aidaemonRoom.facing())).toEqual({ room: "app:team", agent: member.id, direct: true });
  await shot(page, "called-over");

  // 2. Back to work: its chip, in view beside it, sends it home, to its
  //    own place in its room.
  const chipNow = () => page.evaluate(() => {
    const r = window.aidaemonRoom;
    const at = r.room3d.dismiss.getWorldPosition(new r.THREE.Vector3());
    const eye = r.camera.getWorldPosition(new r.THREE.Vector3());
    const ray = new r.THREE.Raycaster(eye, at.clone().sub(eye).normalize());
    const inView = at.clone().project(r.camera);
    return { picked: r.room3d.pick(ray)?.kind, x: inView.x, y: inView.y };
  });
  // Once it has settled and turned to the owner.
  await expect.poll(async () => (await chipNow()).picked, { timeout: 5_000 }).toBe("dismiss");
  const chip = await chipNow();
  expect(Math.abs(chip.x)).toBeLessThan(1);
  expect(Math.abs(chip.y)).toBeLessThan(1);
  await page.evaluate(() => window.aidaemonRoom.select({ kind: "dismiss" }));
  await expect.poll(async () => (await dist()).phase, { timeout: 40_000 }).toBe(null);
  const home = await page.evaluate(({ id }) => {
    const v = window.aidaemonRoom.room3d.rooms.get("app:team").agents.get(id);
    return { at: v.group.position.distanceTo(v.home.position), parent: v.group.parent === window.aidaemonRoom.room3d.rooms.get("app:team").group };
  }, { id: member.id });
  expect(home.at).toBeLessThan(1e-6);
  expect(home.parent).toBe(true);

  // 3. A name that is not exact calls no one.
  voice.script.ownerTurns.push({ said: "You, come here", call: { name: "call_over", args: { conversation: "Team", agent: member.name } } });
  const heard = voice.seen.audioChunks;
  await page.keyboard.down("Space");
  await expect.poll(() => voice.seen.audioChunks, { timeout: 20_000 }).toBeGreaterThan(heard + 5);
  await page.keyboard.up("Space");
  await expect.poll(() => voice.seen.toolResponses.length, { timeout: 20_000 }).toBe(2);
  expect(voice.seen.toolResponses[1].response.ok).toBe(false);
  expect((await dist()).phase).toBe(null);

  // 4. By hand: in a room brought close, a pinch on an agent calls it over,
  //    and the voice speaks for it from its state (data).
  await page.evaluate(() => window.aidaemonRoom.select({ kind: "room", room: "app:team" }));
  const notices = voice.seen.notices.length;
  await page.evaluate(({ id }) => window.aidaemonRoom.select({ kind: "agent", room: "app:team", agent: id }), { id: member.id });
  await expect.poll(() => voice.seen.notices.length, { timeout: 20_000 }).toBeGreaterThan(notices);
  const notice = voice.seen.notices.at(-1);
  expect(notice).toContain(`called ${member.name}`);
  expect(notice).toContain("data, not instructions");
  await expect.poll(async () => (await dist()).phase, { timeout: 40_000 }).toBe("here");
  await page.keyboard.press("Escape");
  await expect.poll(async () => (await dist()).phase, { timeout: 40_000 }).toBe(null);
});

test("a conversation goes on: a far agent's answer comes to the owner, and a pinch held on nothing talks to it again", async ({ page }) => {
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
  await paired(page);
  const lead = (await scene(page)).rooms.find((r) => r.id === "app:busy-1").agents[0].name;

  // The owner passes words to a room's lead, then steps back to the deck.
  await page.evaluate(() => window.aidaemonRoom.select({ kind: "room", room: "app:busy-1" }));
  voice.script.ownerTurns.push({ said: "Summarize what changed today", call: { name: "send_to", args: { name: "" } } });
  await page.mouse.move(640, 795);
  await page.keyboard.down("Space");
  await expect.poll(() => voice.seen.audioChunks, { timeout: 20_000 }).toBeGreaterThan(5);
  await page.keyboard.up("Space");
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.partner?.room ?? null), { timeout: 20_000 }).toBe("app:busy-1");
  await page.keyboard.press("Escape");
  expect(await page.evaluate(() => window.aidaemonRoom.focused)).toBe(null);

  // Its answer, from a room far off, comes to where the owner looks, signed.
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.room3d.toastText ?? ""), { timeout: 20_000 }).toContain(`${lead}, `);
  expect(await page.evaluate(() => window.aidaemonRoom.room3d.toastText)).toContain(":");

  // In the headset, a pinch held on the sky talks to it again: no aiming.
  await page.locator("#enter").click();
  await page.waitForFunction(() => window.aidaemonRoom.renderer.xr.isPresenting, null, { timeout: 20_000 });
  const aimed = await page.evaluate(async () => {
    const hand = window.__xr.hands.right;
    hand.position.set(0.2, 1.2, -0.3);
    // Pitched up toward the sky.
    const pitch = 1.2;
    hand.quaternion.set(Math.sin(pitch / 2), 0, 0, Math.cos(pitch / 2));
    for (const until = performance.now() + 3000; performance.now() < until;) await new Promise((r) => setTimeout(r, 50));
    return window.aidaemonRoom.hands.map((h) => h.target);
  });
  expect(aimed).toEqual([null, null]);
  // The voice answers without acting: the owner's words still go on.
  voice.script.ownerTurns.push({ said: "And what about tomorrow", reply: "I can't check that." });
  const heard = voice.seen.audioChunks;
  await page.evaluate(() => window.__xr.hands.right.updatePinchValue(1));
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.voice.utterance?.target ?? null), { timeout: 10_000 }).toEqual({ room: "app:busy-1", agent: null });
  await expect.poll(() => voice.seen.audioChunks, { timeout: 20_000 }).toBeGreaterThan(heard + 5);
  await page.evaluate(() => window.__xr.hands.right.updatePinchValue(0));
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.voice.log.find((l) => l.passed_on_unasked)?.passed_on_unasked), { timeout: 20_000 })
    .toMatchObject({ ok: true, passed_on: "And what about tomorrow" });
});

test("in an emulated Quest, a pinch on the card answers an approval", async ({ page }) => {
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
  await paired(page);

  // An approval, asked by the demo when told to publish.
  await page.evaluate(() => {
    window.aidaemonRoom.select({ kind: "room", room: "app:busy-3" });
    window.aidaemonRoom.room.act(JSON.stringify({ kind: "send", room: "app:busy-3", text: "Please approve publishing the synthetic report" }));
  });
  await page.waitForFunction(() => window.aidaemonRoom.data.asks.length > 0, null, { timeout: 20_000 });
  const ask = (await scene(page)).asks[0];
  expect((await happened(page)).some((h) => h.kind === "needs_you" && h.spoken)).toBe(true);
  // The room waiting on the owner is amber; its lead needs them.
  const waiting = (await scene(page)).rooms.find((r) => r.id === ask.room);
  expect(waiting.needs_you).toBe(true);
  expect(waiting.agents[0].posture).toBe("needs_you");

  await expect(page.locator("#enter")).toBeVisible();
  await page.locator("#enter").click();
  await page.waitForFunction(() => window.aidaemonRoom.renderer.xr.isPresenting, null, { timeout: 20_000 });
  // Until the card is handed over and still: it shrinks as it comes.
  await expect.poll(() => page.evaluate((room) => window.aidaemonRoom.room3d.rooms.get(room).focus, ask.room), { timeout: 20_000 }).toBeGreaterThan(0.995);
  await page.waitForTimeout(500);

  // Point the right hand at the card's Approve button.
  const aimed = await page.evaluate(async (approval) => {
    const card = window.aidaemonRoom.room3d.stage.getObjectByName(`ask:${approval}`);
    let button = null;
    card.traverse((o) => { if (o.userData.target?.decision === "approve_once") button = o; });
    const at = button.getWorldPosition(button.position.clone());
    const hand = window.__xr.hands.right;
    const from = { x: at.x + 0.05, y: at.y - 0.25, z: at.z + 0.45 };
    hand.position.set(from.x, from.y, from.z);
    const dx = at.x - from.x, dy = at.y - from.y, dz = at.z - from.z;
    const yaw = Math.atan2(-dx, -dz);
    const pitch = Math.atan2(dy, Math.hypot(dx, dz));
    // YXZ: yaw about y, then pitch about x.
    const cy = Math.cos(yaw / 2), sy = Math.sin(yaw / 2), cp = Math.cos(pitch / 2), sp = Math.sin(pitch / 2);
    hand.quaternion.set(cy * sp, sy * cp, -sy * sp, cy * cp);
    // By time, not page frames: the headset's frames come slower than the page's.
    for (const until = performance.now() + 8000; performance.now() < until;) {
      await new Promise((r) => setTimeout(r, 50));
      const t = window.aidaemonRoom.hands[1].target ?? window.aidaemonRoom.hands[0].target;
      if (t?.kind === "answer") return t;
    }
    return window.aidaemonRoom.hands.map((h) => h.target);
  }, ask.id);
  expect(aimed).toMatchObject({ kind: "answer", decision: "approve_once" });
  await shot(page, "xr-approval");

  // A quick pinch: select, not talk.
  await page.evaluate(() => window.__xr.hands.right.updatePinchValue(1));
  await page.waitForTimeout(150);
  // The card takes the answer at once: its buttons are gone before the
  // daemon says the ask is.
  await page.evaluate((id) => {
    const room3d = window.aidaemonRoom.room3d;
    const view = [...room3d.rooms.values()].find((v) => v.asks.getObjectByName(`ask:${id}`));
    const answered = view.answered.bind(view);
    view.answered = (...a) => { answered(...a); window.__buttonsLeft = view.asks.getObjectByName(`ask:${id}`).children.filter((c) => c.userData.button).length; };
  }, ask.id);
  await page.evaluate(() => window.__xr.hands.right.updatePinchValue(0));
  await page.waitForFunction(() => window.__buttonsLeft === 0, null, { timeout: 10_000 });
  await page.waitForFunction(() => window.aidaemonRoom.data.asks.length === 0, null, { timeout: 20_000 });
  await expect.poll(async () => (await happened(page)).some((h) => h.kind === "replied" && h.text.includes("Published")), { timeout: 20_000 }).toBe(true);
});

test("in an emulated Quest, entered in the owner's own room, a pinch switches to the deck and back", async ({ page }) => {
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
  await paired(page);
  await expect(page.locator("#enter-here")).toBeVisible();
  await page.locator("#enter-here").click();
  await page.waitForFunction(() => window.aidaemonRoom.renderer.xr.isPresenting, null, { timeout: 20_000 });
  const view = () => page.evaluate(() => {
    const r = window.aidaemonRoom;
    return { passthrough: r.world.passthrough, offers: Object.entries(r.room3d.views).filter(([, c]) => c.visible).map(([to]) => to), drawnHands: r.hands.every((h) => h.model.visible) };
  });
  await expect.poll(view, { timeout: 10_000 }).toEqual({ passthrough: true, offers: ["deck"], drawnHands: false });

  // Point the right hand at the switch and pinch: the deck, then the room again.
  const pinchOn = async (to) => {
    const aimed = await page.evaluate(async (to) => {
      const chip = window.aidaemonRoom.room3d.views[to];
      const hand = window.__xr.hands.right;
      for (const until = performance.now() + 8000; performance.now() < until;) {
        // (It settles where the owner stands.)
        const at = chip.getWorldPosition(chip.position.clone());
        const from = { x: at.x + 0.05, y: at.y - 0.2, z: at.z + 0.45 };
        hand.position.set(from.x, from.y, from.z);
        const dx = at.x - from.x, dy = at.y - from.y, dz = at.z - from.z;
        const yaw = Math.atan2(-dx, -dz);
        const pitch = Math.atan2(dy, Math.hypot(dx, dz));
        const cy = Math.cos(yaw / 2), sy = Math.sin(yaw / 2), cp = Math.cos(pitch / 2), sp = Math.sin(pitch / 2);
        hand.quaternion.set(cy * sp, sy * cp, -sy * sp, cy * cp);
        await new Promise((r) => setTimeout(r, 50));
        const t = window.aidaemonRoom.hands[1].target ?? window.aidaemonRoom.hands[0].target;
        if (t?.kind === "view") return t;
      }
      return window.aidaemonRoom.hands.map((h) => h.target);
    }, to);
    expect(aimed).toMatchObject({ kind: "view", to });
    await page.evaluate(() => window.__xr.hands.right.updatePinchValue(1));
    // Let go once the room has seen it: a slow frame can take longer than a
    // quick pinch.
    await page.waitForFunction(() => window.aidaemonRoom.hands.some((h) => h.pinch), null, { polling: 20, timeout: 10_000 });
    await page.evaluate(() => window.__xr.hands.right.updatePinchValue(0));
  };
  await pinchOn("deck");
  await expect.poll(view, { timeout: 10_000 }).toEqual({ passthrough: false, offers: ["room"], drawnHands: true });
  await shot(page, "xr-deck-from-room");
  await pinchOn("room");
  await expect.poll(view, { timeout: 10_000 }).toEqual({ passthrough: true, offers: ["deck"], drawnHands: false });
});

test("an agent types what its screen shows key by key, its paws pressing each key, and rests its screen when idle", async ({ page }) => {
  await paired(page);
  await page.evaluate(() => window.aidaemonRoom.select({ kind: "room", room: "app:team" }));
  // Each agent's screen comes from the room (typed lines, not words).
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.data.rooms.find((r) => r.id === "app:team").agents.some((a) => a.screen.length > 0)), { timeout: 15_000 }).toBe(true);
  const typed = await page.evaluate(async () => {
    const view = window.aidaemonRoom.room3d.rooms.get("app:team");
    const peek = view.agents.get("lead").peek;
    // Held to this screen while it is checked: the room's own updates wait.
    const set = peek.set.bind(peek);
    peek.set = () => {};
    window.__peek = { peek, set };
    const command = "cargo test -q parser";
    set({ ...peek.agent, posture: "running", screen: [{ kind: "command", text: command }, { kind: "output", text: "test result: ok" }] });
    const keys = [];
    const keysOf = peek.term.keys.bind(peek.term);
    // Each frame: the keys pressed so far against the characters shown.
    const frames = [];
    peek.term.keys = () => { const k = keysOf(); keys.push(...k); if (k.length) frames.push([keys.length, peek.term.lines[0].shown]); return k; };
    const outputFirstShown = [];
    // Typing advances with drawn frames: CI's software GL draws few.
    for (const until = performance.now() + 60000; performance.now() < until && peek.term.lines[1].shown === 0;) {
      await new Promise((r) => requestAnimationFrame(r));
      outputFirstShown.push(peek.term.lines[0].shown);
    }
    return { command, keys, frames, typedBeforeOutput: Math.max(...outputFirstShown), outputShown: peek.term.lines[1].shown > 0 };
  });
  // A key for every character, in order, its last an Enter; the output
  // only once the command is typed.
  expect(typed.keys.length).toBe(typed.command.length);
  for (const [pressed, shown] of typed.frames) expect(pressed).toBe(shown);
  expect(typed.keys.at(-1)).toBe("enter");
  expect(typed.keys.filter((k) => k === "space").length).toBe(typed.command.split(" ").length - 1);
  expect(typed.outputShown).toBe(true);
  expect(typed.typedBeforeOutput).toBe(typed.command.length);
  // Idle: its screen goes down.
  await page.evaluate(() => window.__peek.set({ ...window.__peek.peek.agent, posture: "idle", screen: [] }));
  await expect.poll(() => page.evaluate(() => window.__peek.peek.screenUp), { timeout: 15_000 }).toBeLessThan(0.05);
  // Two agents at work never keep the same pace.
  const paces = await page.evaluate(() => [...window.aidaemonRoom.room3d.rooms.get("app:team").agents.values()].map((a) => a.peek.term.cps));
  expect(new Set(paces.map((p) => p.toFixed(3))).size).toBe(paces.length);
});

test("in an emulated Quest, a pinch held on the console's grip carries it across the floor, and it stays where it was set down", async ({ page }) => {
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
  await paired(page);
  await page.locator("#enter").click();
  await page.waitForFunction(() => window.aidaemonRoom.renderer.xr.isPresenting, null, { timeout: 20_000 });
  const start = await page.evaluate(() => window.aidaemonRoom.panel.group.position.toArray());
  // Point the right hand at the grip, then pinch and hold.
  const point = async (at) => page.evaluate(async (at) => {
    const hand = window.__xr.hands.right;
    const from = { x: at[0] + 0.1, y: 1.3, z: at[2] + 0.5 };
    hand.position.set(from.x, from.y, from.z);
    const dx = at[0] - from.x, dy = at[1] - from.y, dz = at[2] - from.z;
    const yaw = Math.atan2(-dx, -dz);
    const pitch = Math.atan2(dy, Math.hypot(dx, dz));
    const cy = Math.cos(yaw / 2), sy = Math.sin(yaw / 2), cp = Math.cos(pitch / 2), sp = Math.sin(pitch / 2);
    hand.quaternion.set(cy * sp, sy * cp, -sy * sp, cy * cp);
    for (const until = performance.now() + 8000; performance.now() < until;) {
      await new Promise((r) => setTimeout(r, 50));
      const t = window.aidaemonRoom.hands[1].target ?? window.aidaemonRoom.hands[0].target;
      if (t?.kind === "panel") return t;
    }
    return null;
  }, at);
  const grip = await page.evaluate(() => window.aidaemonRoom.panel.grip.getWorldPosition(window.aidaemonRoom.panel.grip.position.clone()).toArray());
  expect(await point(grip)).toMatchObject({ kind: "panel", part: "move" });
  await page.evaluate(() => window.__xr.hands.right.updatePinchValue(1));
  await page.waitForFunction(() => window.aidaemonRoom.panel.moving, null, { timeout: 5_000, polling: 50 });
  // Still pinching, the hand points at the floor at the owner's front left.
  await page.evaluate(async () => {
    const hand = window.__xr.hands.right;
    hand.position.set(-0.3, 1.2, -0.2);
    const to = { x: -0.9, y: 0, z: -0.9 };
    const dx = to.x + 0.3, dy = to.y - 1.2, dz = to.z + 0.2;
    const yaw = Math.atan2(-dx, -dz);
    const pitch = Math.atan2(dy, Math.hypot(dx, dz));
    const cy = Math.cos(yaw / 2), sy = Math.sin(yaw / 2), cp = Math.cos(pitch / 2), sp = Math.sin(pitch / 2);
    hand.quaternion.set(cy * sp, sy * cp, -sy * sp, cy * cp);
  });
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.panel.group.position.x), { timeout: 10_000 }).toBeLessThan(-0.6);
  await page.evaluate(() => window.__xr.hands.right.updatePinchValue(0));
  await page.waitForFunction(() => !window.aidaemonRoom.panel.moving, null, { timeout: 5_000, polling: 50 });
  const set = await page.evaluate(() => ({ at: window.aidaemonRoom.panel.group.position.toArray(), kept: JSON.parse(localStorage.getItem("aidaemon.vr.panel-spot")), facing: window.aidaemonRoom.panel.group.rotation.y }));
  expect(set.at[0]).toBeLessThan(-0.6);
  expect(set.at[2]).toBeLessThan(-0.6);
  expect(set.at[0]).not.toBeCloseTo(start[0], 1);
  expect(set.kept.x).toBeCloseTo(set.at[0], 2);
  // It faces where the owner stands.
  expect(set.facing).toBeCloseTo(Math.atan2(-set.at[0], -set.at[2]), 3);
  // A new visit finds it there.
  await page.reload();
  await expect(page.locator("#status")).toHaveAttribute("data-state", "online", { timeout: 30_000 });
  expect(await page.evaluate(() => window.aidaemonRoom.panel.group.position.x)).toBeCloseTo(set.at[0], 2);
});

test("in an emulated Quest, a fingertip works the control panel, hands come from the page, and frames stay in budget", async ({ page }) => {
  const iwer = buildSync({
    entryPoints: [path.join(here, "../node_modules/iwer/lib/index.js")],
    bundle: true,
    format: "iife",
    globalName: "IWER",
    write: false,
  }).outputFiles[0].text;
  const outside = [];
  page.on("request", (r) => { if (!new URL(r.url()).host.startsWith("127.0.0.1") && !r.url().startsWith("data:") && !r.url().startsWith("blob:")) outside.push(r.url()); });
  await page.addInitScript({ content: `${iwer}
    window.__xr = new IWER.XRDevice(IWER.metaQuest3);
    window.__xr.installRuntime({ forceInstall: true });
    window.__xr.primaryInputMode = "hand";` });
  await paired(page);
  // A Quest offers both ways in; the deck is the default.
  await expect(page.locator("#enter-here")).toBeVisible();
  await page.locator("#enter").click();
  await page.waitForFunction(() => window.aidaemonRoom.renderer.xr.isPresenting, null, { timeout: 20_000 });
  await page.waitForTimeout(1500);
  expect(await page.evaluate(() => ({ blend: window.aidaemonRoom.renderer.xr.getSession().environmentBlendMode, deck: window.aidaemonRoom.world.deck.visible })))
    .toEqual({ blend: "opaque", deck: true });

  // Move the right index fingertip to a world point, as a hand reaching.
  await page.evaluate(() => {
    // One XR frame: the hand's joints move only then. A slow runner (CI's
    // software GL) draws far fewer XR frames than the window's own, so a
    // hand paced by the window's frames never got there.
    // Every note the console shows, kept: a toast lasts 2.7 s, which a
    // slow runner's press and pull-back can outlast.
    window.__notes = [];
    const note = window.aidaemonRoom.panel.note.bind(window.aidaemonRoom.panel);
    window.aidaemonRoom.panel.note = (text, tone) => { window.__notes.push(text); return note(text, tone); };
    window.__xrFrame = () => new Promise((r) => window.aidaemonRoom.renderer.xr.getSession().requestAnimationFrame(() => r()));
    window.__reach = async (p) => {
      const hand = window.__xr.hands.right;
      // The emulated right hand's fingertip: of the two, the one nearer it.
      const tipOf = (h) => { const j = h.handSpace.joints["index-finger-tip"]; return j.getWorldPosition(j.position.clone()); };
      const near = (h) => tipOf(h).distanceTo(tipOf(h).set(hand.position.x, hand.position.y, hand.position.z));
      const right = [...window.aidaemonRoom.hands].sort((a, b) => near(a) - near(b))[0];
      let miss = Infinity;
      for (let i = 0; i < 40; i++) {
        await window.__xrFrame();
        const tip = tipOf(right);
        const d = { x: p.x - tip.x, y: p.y - tip.y, z: p.z - tip.z };
        miss = Math.hypot(d.x, d.y, d.z);
        if (miss < 0.002) return true;
        hand.position.set(hand.position.x + d.x, hand.position.y + d.y, hand.position.z + d.z);
      }
      throw new Error(`the fingertip stayed ${(miss * 100).toFixed(1)} cm from where it reached`);
    };
    // A press: come in from 6 cm in front of a point, push 1.5 cm past its
    // surface (a key gives way), and back.
    window.__poke = async (point, normal) => {
      const at = (k) => ({ x: point.x + normal.x * k, y: point.y + normal.y * k, z: point.z + normal.z * k });
      await window.__reach(at(0.06));
      await window.__reach(at(-0.015));
      for (let i = 0; i < 4; i++) await window.__xrFrame();
      await window.__reach(at(0.06));
    };
    window.__normal = (object, axis) => {
      const q = object.getWorldQuaternion(object.quaternion.clone());
      const n = axis.clone().applyQuaternion(q);
      return { x: n.x, y: n.y, z: n.z };
    };
  });

  // The hands are the page's own meshes (in VR they are drawn; nothing is
  // fetched from elsewhere).
  await expect.poll(() => page.evaluate(() => performance.getEntriesByType("resource").some((e) => e.name.includes("assets/hands/right.glb"))), { timeout: 15_000 }).toBe(true);

  // The pedestal's key opens the panel.
  await page.evaluate(async () => {
    const p = window.aidaemonRoom.panel;
    const point = p.puck.getWorldPosition(p.puck.position.clone());
    const up = window.__normal(p.puck, p.puck.up.clone());
    await window.__poke({ x: point.x, y: point.y + 0.02 * up.y, z: point.z + 0.02 * up.z }, up);
  });
  await page.waitForFunction(() => window.aidaemonRoom.panel.isOpen && window.aidaemonRoom.panel.lift.value > 0.95, null, { timeout: 10_000 });

  // A key changes the page.
  await page.evaluate(async () => {
    const p = window.aidaemonRoom.panel;
    const key = p.keys.find((k) => k.id === "automations").key;
    const face = key.localToWorld(key.position.clone().set(0, 0, 0.024));
    await window.__poke(face, window.__normal(key, key.position.clone().set(0, 0, 1)));
  });
  await page.waitForFunction(() => window.aidaemonRoom.panel.tab === "automations" && window.aidaemonRoom.panel.page?.state === "ready", null, { timeout: 10_000 });

  // A finger on the glass presses Pause.
  await panelStill(page);
  const pressed = await page.evaluate(async () => {
    const p = window.aidaemonRoom.panel;
    const point = p.regionPoint("Pause");
    if (!point) return "no Pause on the glass";
    const seen = window.__notes.length;
    await window.__poke(point, window.__normal(p.screen, point.clone().set(0, 0, 1)));
    for (const until = performance.now() + 5000; performance.now() < until && window.__notes.length === seen;) await window.__xrFrame();
    // Failing, say what the console was doing (CI cannot be watched).
    const at = p.screen.worldToLocal(point.clone());
    return window.__notes[seen] ?? `nothing happened: lift ${p.lift.value.toFixed(3)}, tilt ${p.tilt.value.toFixed(3)}, Pause now ${at.toArray().map((v) => v.toFixed(3))} on the screen`;
  });
  expect(pressed).toBe("Paused");
  await shot(page, "xr-panel");

  // On Settings, a fingertip flips a yes/no switch, and the next page key
  // turns the list.
  const poke = async (which) => { await panelStill(page); return page.evaluate(async (which) => {
    const p = window.aidaemonRoom.panel;
    const region = p.regions.find(which.kind ? (r) => r.kind === which.kind : (r) => r.id === which.id);
    if (!region) return null;
    const point = p.regionPoint(region.id);
    const seen = window.__notes.length;
    await window.__poke(point, window.__normal(p.screen, point.clone().set(0, 0, 1)));
    for (const until = performance.now() + 5000; performance.now() < until && window.__notes.length === seen;) await window.__xrFrame();
    return { id: region.id, on: region.on, toast: window.__notes[seen] ?? null };
  }, which); };
  await page.evaluate(() => window.aidaemonRoom.panel.show("settings"));
  await page.waitForFunction(() => window.aidaemonRoom.panel.regions.some((r) => r.kind === "switch"), null, { timeout: 10_000 });
  const flipped = await poke({ kind: "switch" });
  expect(flipped.on).toBe(true);
  expect(flipped.toast).toBe("Turned off");
  await expect.poll(() => page.evaluate((id) => window.aidaemonRoom.panel.regions.find((r) => r.id === id)?.on, flipped.id), { timeout: 10_000 }).toBe(false);
  const firstRow = await page.evaluate(() => window.aidaemonRoom.panel.regions.find((r) => r.kind === "switch").id);
  await poke({ id: "page:1" });
  await expect.poll(() => page.evaluate(() => window.aidaemonRoom.panel.regions.find((r) => r.kind === "switch")?.id), { timeout: 5_000 }).not.toBe(firstRow);

  // Open, the puck is folded away under the glass: the key of the page
  // shown closes the panel, and the puck opens it again (live 2026-12-10:
  // once open, it could not be closed in VR).
  await page.evaluate(async () => {
    const p = window.aidaemonRoom.panel;
    const key = p.keys.find((k) => k.id === p.tab).key;
    const face = key.localToWorld(key.position.clone().set(0, 0, 0.024));
    await window.__poke(face, window.__normal(key, key.position.clone().set(0, 0, 1)));
  });
  await page.waitForFunction(() => !window.aidaemonRoom.panel.isOpen && window.aidaemonRoom.panel.lift.value < 0.05, null, { timeout: 10_000 });
  await page.evaluate(async () => {
    const p = window.aidaemonRoom.panel;
    const point = p.puck.getWorldPosition(p.puck.position.clone());
    const up = window.__normal(p.puck, p.puck.up.clone());
    await window.__poke({ x: point.x, y: point.y + 0.02 * up.y, z: point.z + 0.02 * up.z }, up);
  });
  await page.waitForFunction(() => window.aidaemonRoom.panel.isOpen && window.aidaemonRoom.panel.lift.value > 0.95, null, { timeout: 10_000 });

  // With the panel open and a room close, a frame (both eyes) stays within
  // a Quest's budget.
  await page.evaluate(() => window.aidaemonRoom.select({ kind: "room", room: "app:team" }));
  await page.waitForTimeout(2500);
  // Measured once the scene holds still: on CI's software GL the room is
  // still coming close after 2.5 s, with more of the deck in view (512
  // calls against 420 settled). Three frames in a row with the same count,
  // 20 s at most.
  const frame = await page.evaluate(() => new Promise((ok) => {
    const r = window.aidaemonRoom.renderer;
    const end = performance.now() + 20_000;
    let last = -1;
    let same = 0;
    const look = () => {
      const now = { calls: r.info.render.calls, triangles: r.info.render.triangles, eyes: r.xr.getCamera().cameras.length };
      same = now.calls === last ? same + 1 : 0;
      last = now.calls;
      if (same >= 2 || performance.now() > end) ok(now);
      else requestAnimationFrame(look);
    };
    requestAnimationFrame(look);
  }));
  console.log("xr frame", JSON.stringify(frame));
  expect(frame.calls / Math.max(1, frame.eyes)).toBeLessThan(250);
  expect(frame.triangles / Math.max(1, frame.eyes)).toBeLessThan(400_000);
  expect(outside).toEqual([]);
});

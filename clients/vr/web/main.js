// The VR room's page: the Rust room (link, reducer, model) drawn with
// three.js, entered with WebXR (passthrough where the headset has it),
// pointed at with hands (a pinch selects; a held pinch on an agent talks to
// it) or, on a computer, a mouse (click; hold Space to talk).

import * as THREE from "three";
import init, * as room from "./pkg/aidaemon_vr.js";
import { XRHandModelFactory } from "three/addons/webxr/XRHandModelFactory.js";
import { Board } from "./board3d.js";
import { Panel } from "./panel3d.js";
import { Room3D } from "./room3d.js";
import { Spring, sound } from "./ui.js";
import { Voice } from "./voice.js";
import { World, setupRenderer } from "./world.js";
import { CodePairing, linkFragment, pairsNow } from "./pairing.js";

const LAYOUT_KEY = "aidaemon.vr.layout";
const ANCHOR_KEY = "aidaemon.vr.anchor";
const HOLD_MS = 350;

const $ = (id) => document.getElementById(id);
const statusEl = $("status");
const captionEl = $("caption");

// The scene.
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
setupRenderer(renderer);
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.xr.enabled = true;
renderer.xr.setReferenceSpaceType("local-floor");
document.body.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1d1b19);
const world = new World(renderer, scene);
const camera = new THREE.PerspectiveCamera(60, innerWidth / innerHeight, 0.05, 60);
camera.position.set(0, 1.6, 0.4);
let yaw = 0;
let pitch = -0.38;
const room3d = new Room3D(scene, world);
const panel = new Panel(room3d.stage, room, { say: (text) => say(text, "room", 3) });
// The whiteboard: what its tools ask of the room.
const board = new Board(room3d.stage, {
  onTool: (tool) => {
    if (tool === "close") showBoard(false);
    if (tool === "talk") talkAtBoard();
    if (tool === "send") sendBoard();
  },
});
// On a computer the view turns to what it is asked to look at (the panel
// when it opens), as a head would.
const look = { yaw: new Spring(0, { speed: 6 }), pitch: new Spring(0, { speed: 6 }), active: false };
function lookAt(point) {
  if (renderer.xr.isPresenting) return;
  const d = point.clone().sub(camera.position);
  look.yaw.set(yaw).to(Math.atan2(-d.x, -d.z));
  look.pitch.set(pitch).to(Math.atan2(d.y, Math.hypot(d.x, d.z)));
  look.active = true;
}
function togglePanel() {
  // One thing within arm's reach at a time.
  if (!panel.isOpen) showBoard(false);
  if (panel.isOpen) {
    panel.close();
    if (!renderer.xr.isPresenting) lookAt(new THREE.Vector3(0, 1.0, -2.2));
  } else {
    panel.open();
    lookAt(room3d.stage.localToWorld(new THREE.Vector3(0.62, 1.22, -0.42)));
  }
}

addEventListener("resize", () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

// What is said shows where it is said: over the agent who says it (or
// who is spoken to), else as a note where the owner looks. The page's own
// caption line repeats it on a computer.
let caption = { text: "", until: 0 };
function say(text, who, seconds = 6, about = null) {
  const prefix = who === "you" ? "You: " : "";
  caption = { text: prefix + text, until: performance.now() + seconds * 1000 };
  captionEl.textContent = caption.text;
  const target = about ?? (who === "you" ? voice?.addressed() ?? leadOf(focused) : who === "voice" ? voice?.speaking() ?? voice?.from ?? leadOf(focused) : null);
  if (!room3d.say(target, text, who, seconds)) room3d.toast(prefix + text, seconds);
}

/** Who hears the owner: the agent they face or named, else the voice. */
function hearer(who) {
  if (!who) return "the room's voice";
  const r = data.rooms.find((x) => x.id === who.room);
  const a = r?.agents.find((x) => x.id === (who.agent ?? "lead"));
  return a ? `${a.name}, ${clipWords(r.name, 28)}` : "the room's voice";
}

function clipWords(text, n) {
  return text.length > n ? text.slice(0, n - 1) + "…" : text;
}

/** Whether `who` ({room, agent}) is close enough to read: its room brought close, or called over. */
function near(who) {
  if (!who) return false;
  if (who.room === focused) return true;
  const v = room3d.visiting();
  return !!v && v.room === who.room && v.agent === (who.agent ?? "lead");
}

function leadOf(id) {
  return id ? { room: id, agent: "lead" } : null;
}

/** The whiteboard in front of the owner, or put away. */
function showBoard(open) {
  if (open === board.isOpen) return;
  if (!open) {
    board.close();
    if (voice.free && !voice.free.idea) voice.listen(null);
    if (!renderer.xr.isPresenting) lookAt(new THREE.Vector3(0, 1.0, -2.2));
    return;
  }
  panel.close();
  const eye = room3d.stage.worldToLocal(eyeNow());
  // Toward the council when a room is close, so it is behind the glass;
  // else the way the owner faces.
  const ahead = focused ? new THREE.Vector3(0, 0, -1) : room3d._forward ?? new THREE.Vector3(0, 0, -1);
  const xr = renderer.xr.isPresenting;
  board.open(eye, ahead, xr ? 0.55 : 0.85);
  if (!xr) lookAt(board.group.getWorldPosition(new THREE.Vector3()));
}

/** Talk at the board: the voice listens freely until it is pressed again. */
function talkAtBoard() {
  if (voice.free) voice.listen(null);
  else if (!voiceBlocked()) voice.listen({ target: () => facing() });
}

/** A new idea, said: its words start a conversation. */
function newIdea() {
  if (voice.free) { voice.listen(null); return; }
  if (voiceBlocked()) return;
  voice.listen({ idea: true });
  say("Say your idea: it starts a conversation.", "room", 5);
}

// The drawing as the daemon keeps it, by the state of the board it shows;
// and the state each room was last sent.
let drawn = null;
const drawnFor = new Map();
/** The drawing for a message to `to` ({room}, or null: a new conversation): none if it has it already. */
async function drawingFor(to) {
  const version = board.ink.version;
  if (!board.isOpen || board.ink.empty || (to && drawnFor.get(to.room) === version)) return [];
  try {
    if (drawn?.version !== version) drawn = { version, file: room.attach("whiteboard.jpg", "image/jpeg", board.picture()) };
    const file = JSON.parse(await drawn.file);
    if (to) drawnFor.set(to.room, version);
    return [file];
  } catch (error) {
    drawn = null;
    say(`The drawing did not go: ${error?.message ?? error}`, "room", 5);
    return [];
  }
}

/** The board to the agents: the room brought close, else a conversation of its own. */
async function sendBoard() {
  if (board.ink.empty) { say("Draw something first.", "room", 3); return; }
  const to = leadOf(focused);
  if (to) drawnFor.delete(to.room);
  const files = await drawingFor(to);
  if (!files.length) return;
  const text = "Here is my whiteboard. What do you think? Build on it, and give me your best ideas in a few short points.";
  const acted = act(to ? { kind: "send", room: to.room, agent: null, text, files } : { kind: "start", text, files });
  if (!acted) return;
  if (to) {
    asked.add(to.room);
    talkingWith(to);
    room3d.handTo(to, board.group.getWorldPosition(new THREE.Vector3()));
  }
  say(to ? `Your board went to ${roomName(to.room)}.` : "Your board starts a conversation.", "room", 4);
}
// Rooms asked about the board: what they answer is pinned on it.
const asked = new Set();

let data = { rooms: [], asks: [] };
const happened = [];
let focused = null;

let partner = null; // {room, agent, until}: see talkingWith
function setFocus(id) {
  // Another room brought close: the owner turns to it.
  if (id && partner && partner.room !== id) partner = null;
  focused = id;
  room3d.setFocus(id);
  room.focus(id ?? undefined);
}

/** Where the owner's eyes are now, world space. */
function eyeNow() {
  const cam = renderer.xr.isPresenting ? renderer.xr.getCamera() : camera;
  return new THREE.Vector3().setFromMatrixPosition(cam.matrixWorld);
}

/** Call an agent over by hand, and have the voice speak for it. */
function callOver(target) {
  if (!room3d.callOver(target, eyeNow())) return;
  let status = null;
  try { status = JSON.parse(room.agent_status(target.room, target.agent ?? undefined) ?? "null"); } catch {}
  if (status) voice.introduce(target, status);
}

function roomName(id) {
  return data.rooms.find((r) => r.id === id)?.name ?? "a conversation";
}

// What the owner faces or points at: the target a word goes to.
let hovered = null;
// Whom the owner is talking with: the agent they last passed words to, or
// that last answered them, for a while after. Talking again with no one
// pointed at goes on with it, as a conversation does.
const PARTNER_MS = 120_000;
function talkingWith(who) {
  partner = who ? { room: who.room, agent: who.agent === "lead" ? null : who.agent ?? null, until: performance.now() + PARTNER_MS } : null;
}
// `direct`: an agent the owner talks with itself (pointed at or called
// over), whom their words go to as soon as they are written down, not after
// the room's voice has heard them out. Going on with the one they talk with
// is not: they may name another, which only the voice can hear.
function facing() {
  const t = hovered;
  if (t?.kind === "agent") return { room: t.room, agent: t.agent === "lead" ? null : t.agent, direct: true };
  if (t?.kind === "room") return { room: t.room, agent: null };
  // An agent called over is whom the owner talks with.
  const visitor = room3d.visiting();
  if (visitor) return { room: visitor.room, agent: visitor.agent === "lead" ? null : visitor.agent, direct: true };
  // At the whiteboard with no one pointed at: they think out loud with the
  // room's voice, which passes on what is for an agent.
  if (board.isOpen) return null;
  if (partner && performance.now() < partner.until && data.rooms.some((r) => r.id === partner.room)) {
    return { room: partner.room, agent: partner.agent };
  }
  if (focused) return { room: focused, agent: null };
  return null;
}

function act(intent) {
  try {
    return JSON.parse(room.act(JSON.stringify(intent)));
  } catch (error) {
    say(String(error?.message ?? error), "room");
    return null;
  }
}

/** A pinch or click landed on `target`. */
function select(target) {
  if (!target) {
    // A pinch at nothing steps back; at the whiteboard it is a slip of a
    // hand that draws.
    if (focused && !board.isOpen) setFocus(null);
    return;
  }
  if (target.kind === "board") {
    if (target.part === "tool") board.press(target.tool, target.point);
    return;
  }
  if (target.kind === "dock") {
    sound.press(target.point);
    if (target.does === "board") showBoard(true);
    if (target.does === "idea") newIdea();
    if (target.does === "stop" && focused && act({ kind: "stop", room: focused })) say(`Stopping ${roomName(focused)}.`, "room", 3);
    return;
  }
  if (target.kind === "panel") {
    const opening = target.part === "toggle" && !panel.isOpen;
    panel.press(target);
    if (opening) lookAt(room3d.stage.localToWorld(new THREE.Vector3(0.62, 1.22, -0.42)));
    return;
  }
  if (target.kind === "back") {
    setFocus(null);
    return;
  }
  if (target.kind === "view") {
    showView(target.to);
    return;
  }
  if (target.kind === "dismiss") {
    room3d.sendBack();
    return;
  }
  // An agent of the room brought close: it comes over to the owner, and
  // the voice tells where its work stands.
  const visitor = room3d.visiting();
  if (target.kind === "agent" && visitor && visitor.room === target.room && visitor.agent === target.agent) return;
  if (target.kind === "agent" && target.room === focused) {
    callOver({ room: target.room, agent: target.agent === "lead" ? null : target.agent });
    return;
  }
  if (target.kind === "answer") {
    // Approving takes the owner's hands, never the voice.
    if (act({ kind: "approve", approval: target.approval, decision: target.decision })) {
      room3d.rooms.get(target.room)?.answered(target.approval, target.decision);
      say(target.decision === "deny" ? "Denied." : "Approved.", "room", 3);
    }
    return;
  }
  if (target.room && target.room !== focused) setFocus(target.room);
}

// The voice.
const voice = new Voice({
  room,
  where: (t) => {
    const p = room3d.where(t.room, t.agent ?? "lead");
    return p && { x: p.x, y: p.y, z: p.z };
  },
  listener: () => {
    const cam = renderer.xr.isPresenting ? renderer.xr.getCamera() : camera;
    const position = new THREE.Vector3().setFromMatrixPosition(cam.matrixWorld);
    const q = new THREE.Quaternion().setFromRotationMatrix(cam.matrixWorld);
    return {
      position,
      forward: new THREE.Vector3(0, 0, -1).applyQuaternion(q),
      up: new THREE.Vector3(0, 1, 0).applyQuaternion(q),
    };
  },
  onCaption: (text, who) => say(text, who),
  onState: (state) => {
    document.body.dataset.voice = state;
    $("talk-words").textContent = state === "listening" ? "Listening… let go to send" : state === "thinking" ? "Passing it on…" : state === "starting" ? "Starting the voice…" : "Hold to talk";
  },
  onFocus: (id) => setFocus(id),
  onCallOver: (target) => room3d.callOver(target, eyeNow()),
  board: {
    seen: () => (board.isOpen && !board.ink.empty ? { version: board.version, picture: () => board.glimpse() } : null),
    files: (to) => drawingFor(to),
    to: () => (board.isOpen ? leadOf(focused) : null),
    open: (open) => showBoard(open),
    pin: (text) => {
      showBoard(true);
      return board.pin(text, "Voice", "voice");
    },
  },
  onListening: (how) => {
    document.body.dataset.listening = how ? (how.idea ? "idea" : "free") : "";
  },
  onSent: (acted) => {
    // The owner's words go to the agent as a card from them.
    const from = voice.from;
    const head = renderer.xr.isPresenting ? renderer.xr.getCamera() : camera;
    const chest = new THREE.Vector3(0, -0.35, -0.25).applyMatrix4(head.matrixWorld);
    if (from) { room3d.handTo(from, chest); talkingWith(from); }
    if (from && board.isOpen) asked.add(from.room);
    // Its first step may be said 3 s on.
    if (from) waitingOn = { room: from.room, aloudAt: performance.now() - THINK_ALOUD_MS + 3_000 };
    say(acted.kind === "started" ? `A new conversation: “${acted.text}”` : `Passed on: “${acted.text}”`, "room", 4);
  },
});

// The room the owner waits on: their words went to it and it has not
// answered yet. While it works, its steps are said aloud, a few words at
// most every THINK_ALOUD_MS, so the wait is not silent.
let waitingOn = null;
const THINK_ALOUD_MS = 8_000;
function thinkAloud(h) {
  if (!waitingOn || waitingOn.room !== h.room) return;
  const now = performance.now();
  if (now - waitingOn.aloudAt < THINK_ALOUD_MS) return;
  waitingOn.aloudAt = now;
  tell(h);
}

// Spoken news, one at a time.
let telling = Promise.resolve();
function tell(h) {
  telling = telling.then(() => voice.tell(h, roomName(h.room))).catch(() => {});
}

function status(json) {
  const s = JSON.parse(json);
  statusEl.dataset.state = s.state;
  $("talk").hidden = s.state !== "online";
  statusEl.textContent =
    s.state === "online" ? "Connected" :
    s.state === "needs_pairing" ? "Not paired" :
    s.state === "connecting" ? "Connecting…" : `Offline${s.reason ? ": " + s.reason : ""}`;
  const pairing = s.state === "needs_pairing";
  const linked = pairing && room.pairing_offered();
  $("pairing").hidden = !pairing;
  $("pair").hidden = !linked || pairsNow();
  // No link: this headset shows a code for the owner to type.
  if (pairing && !linked) codePairing.start();
  else codePairing.stop();
  $("pair-code").hidden = !pairing || linked;
  if (linked) {
    $("pair-note").textContent = "";
    $("pair-words").textContent = "This link pairs this headset with your AIDaemon. It can watch, talk with your agents and answer approvals; never a terminal or a screen.";
    // The owner typed this headset's code: that was their word.
    if (pairsNow() && !pairingStarted) startPairing();
  }
}

// Pairing by code: the code on screen, its link once the owner typed it.
const codePairing = new CodePairing({
  show: (code) => { $("pair-code").textContent = code; },
  found: (link) => {
    $("pair-words").textContent = "Pairing…";
    $("pair-code").hidden = true;
    location.hash = linkFragment(link);
    // The fragment's offer starts the page afresh (browser.js); in case not:
    setTimeout(() => location.reload(), 400);
  },
});

function deviceName() {
  const ua = navigator.userAgent;
  // The user agent names the headset (a machine format).
  const quest = /Quest\s*\d*/i.exec(ua);
  return quest ? `Meta ${quest[0]}` : "VR headset";
}

let pairingStarted = false;
async function startPairing() {
  pairingStarted = true;
  $("pair").disabled = true;
  $("pair-words").textContent = pairsNow() ? "Pairing…" : "Approve this headset in AIDaemon on a device you already use.";
  try {
    await room.pair(deviceName());
  } catch (error) {
    $("pair-words").textContent = String(error?.message ?? error);
    $("pair").disabled = false;
    $("pair").hidden = false;
    pairingStarted = false;
  }
}
$("pair").addEventListener("click", startPairing);

/**
 * Where `r` (a world ray) meets the stage's floor, in the stage's own
 * space; pointed above the floor, as far along it as the console goes.
 */
function onFloor(r) {
  const stage = room3d.stage;
  const o = stage.worldToLocal(r.origin.clone());
  const d = stage.worldToLocal(r.origin.clone().add(r.direction)).sub(o).normalize();
  if (d.y < -0.05) return o.add(d.multiplyScalar(-o.y / d.y));
  return o.add(new THREE.Vector3(d.x, 0, d.z).normalize().multiplyScalar(2.4));
}

// A mouse: look by dragging, point by hovering, click to select; drag the
// console's grip to move it.
const pointer = new THREE.Vector2();
const ray = new THREE.Raycaster();
let drag = null;
renderer.domElement.addEventListener("pointerdown", (e) => {
  look.active = false;
  if (hovered?.kind === "panel" && hovered.part === "move") {
    drag = { moving: true };
    panel.setMoving(true);
    return;
  }
  drag = { x: e.clientX, y: e.clientY, yaw, pitch, moved: false };
  // On the whiteboard's glass it draws (over an agent behind it too); its
  // grip carries it.
  if (hovered?.kind === "board" && hovered.part === "move") {
    drag.board = "grip";
    drag.away = hovered.point.distanceTo(camera.position);
    board.carrying = true;
  } else if (hovered?.glass || (hovered?.kind === "board" && hovered.part === "glass")) {
    ray.setFromCamera(pointer, camera);
    const at = board.under(ray.ray);
    if (at && board.begin("mouse", at.x, at.y)) drag.board = "glass";
  }
});
addEventListener("pointermove", (e) => {
  pointer.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  if (drag?.board) {
    ray.setFromCamera(pointer, camera);
    if (Math.abs(e.clientX - drag.x) + Math.abs(e.clientY - drag.y) > 4) drag.moved = true;
    const at = board.under(ray.ray);
    if (drag.board === "grip") board.carry(ray.ray.at(drag.away, new THREE.Vector3()), room3d.stage.worldToLocal(eyeNow()));
    else if (at && board.on(at.x, at.y)) board.move("mouse", at.x, at.y);
  } else if (drag?.moving) {
    ray.setFromCamera(pointer, camera);
    panel.moveTo(onFloor(ray.ray));
  } else if (drag) {
    const dx = e.clientX - drag.x;
    const dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
    yaw = drag.yaw - dx * 0.004;
    pitch = Math.max(-1.2, Math.min(0.8, drag.pitch - dy * 0.004));
  }
});
addEventListener("pointerup", () => {
  if (drag?.moving) panel.setMoving(false);
  else if (drag?.board === "grip") board.carrying = false;
  else if (drag?.board && !drag.moved && hovered?.glass) {
    // A click on an agent behind the glass.
    board.drop("mouse");
    select(hovered);
  } else if (drag?.board) board.end("mouse");
  else if (drag && !drag.moved) {
    ray.setFromCamera(pointer, camera);
    select(room3d.pick(ray));
  }
  drag = null;
});
addEventListener("keydown", (e) => {
  if (e.code === "Space" && !e.repeat && !voiceBlocked()) {
    e.preventDefault();
    voice.talkStart(facing());
  }
  if (e.code === "Escape") {
    if (panel.isOpen) togglePanel();
    else if (board.isOpen) showBoard(false);
    else if (room3d.visiting()) room3d.sendBack();
    else setFocus(null);
  }
  if (e.code === "KeyC" && !e.repeat && !e.metaKey && !e.ctrlKey) togglePanel();
});
addEventListener("keydown", (e) => {
  if (e.code === "KeyB" && !e.repeat && !e.metaKey && !e.ctrlKey) showBoard(!board.isOpen);
  if (e.code === "KeyN" && !e.repeat && !e.metaKey && !e.ctrlKey) newIdea();
  if (e.code === "KeyZ" && (e.metaKey || e.ctrlKey) && board.isOpen) board.press("undo", board.group.position);
});
$("board-button").addEventListener("click", () => showBoard(!board.isOpen));
$("panel-button").addEventListener("click", () => togglePanel());
addEventListener("keyup", (e) => {
  if (e.code === "Space") voice.talkEnd();
});
// Hold to talk with a mouse or a finger: pressed, the room listens to whom
// the owner faces; let go, it passes the words on.
const talk = $("talk");
talk.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  if (voiceBlocked()) return;
  talk.setPointerCapture(e.pointerId);
  voice.talkStart(facing());
});
for (const end of ["pointerup", "pointercancel", "lostpointercapture"]) talk.addEventListener(end, () => { if (voice.talking) voice.talkEnd(); });
talk.addEventListener("contextmenu", (e) => e.preventDefault());
function voiceBlocked() {
  if (voice.available()) return false;
  say("No voice model is set up on your AIDaemon ([voice] in its config).", "room", 4);
  return true;
}

// Hands (or controllers): a ray from each, a pinch selects, a held pinch
// on an agent or a room talks to it.
// The hand meshes ship with the page (no outside fetch at run time).
const handModels = new XRHandModelFactory().setPath(new URL("assets/hands/", document.baseURI).href);
const cursorGeo = new THREE.SphereGeometry(0.008, 12, 8);
const hands = [0, 1].map((i) => {
  const controller = renderer.xr.getController(i);
  const line = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, -1)]),
    new THREE.LineBasicMaterial({ color: 0xf3f1ea, transparent: true, opacity: 0.35 }),
  );
  line.scale.z = 3;
  controller.add(line);
  scene.add(controller);
  // Where the ray lands: a small light dot.
  const cursor = new THREE.Mesh(cursorGeo, new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false }));
  cursor.visible = false;
  scene.add(cursor);
  // The owner's hands, drawn when they cannot see their own (no passthrough).
  const handSpace = renderer.xr.getHand(i);
  const model = handModels.createHandModel(handSpace, "mesh");
  handSpace.add(model);
  scene.add(handSpace);
  const hand = { controller, line, cursor, handSpace, model, target: null, pinch: null, pressed: null, panelTouch: {}, touching: null, boardTouch: {}, atBoard: false };
  controller.addEventListener("selectstart", () => {
    const target = hand.target;
    // A pinch close to the whiteboard draws on it; a controller has no
    // fingertip, so it draws with its ray, where no agent is behind.
    if (hand.atBoard && !hand.boardTouch.over) {
      hand.pinch = { drawing: true };
      hand.boardTouch.pinches = true;
      return;
    }
    if (target?.kind === "board" && target.part === "move") {
      hand.pinch = { carrying: true, away: target.point.distanceTo(ray.setFromXRController(controller).ray.origin) };
      board.carrying = true;
      return;
    }
    if (target?.kind === "board" && target.part === "glass" && !hasFingers(hand)) {
      const at = board.under(ray.setFromXRController(controller).ray);
      if (at && board.begin(hand, at.x, at.y)) { hand.pinch = { drawing: true, ray: true }; return; }
    }
    // A pinch on the console's grip carries it while held.
    if (target?.kind === "panel" && target.part === "move") {
      hand.pinch = { at: performance.now(), target, moving: true };
      panel.setMoving(true);
      return;
    }
    hand.pinch = { at: performance.now(), target, talking: false };
    hand.pinch.timer = setTimeout(() => {
      // Held on an agent or a room: to it. Held on nothing (the sky, the
      // floor): to whom the owner is with (an agent called over, the one
      // they talk with, the room brought close), else to the room's voice.
      // Held on a control (a card, a key) it stays a press.
      const glass = target?.kind === "board" && target.part === "glass";
      if (hand.pinch && (!target || glass || target.kind === "agent" || target.kind === "room") && !voiceBlocked()) {
        hand.pinch.talking = true;
        voice.talkStart(!target || glass ? facing()
          : target.kind === "agent"
            ? { room: target.room, agent: target.agent === "lead" ? null : target.agent, direct: true }
            : { room: target.room, agent: null });
      }
    }, HOLD_MS);
  });
  controller.addEventListener("selectend", () => {
    const pinch = hand.pinch;
    hand.pinch = null;
    if (!pinch) return;
    if (pinch.drawing) {
      hand.boardTouch.pinches = false;
      if (pinch.ray) board.end(hand);
      return;
    }
    if (pinch.carrying) {
      board.carrying = false;
      return;
    }
    if (pinch.moving) {
      panel.setMoving(false);
      return;
    }
    clearTimeout(pinch.timer);
    if (pinch.talking) voice.talkEnd();
    else select(pinch.target);
  });
  return hand;
});

// A fingertip pressing a card's button presses it, as a real one: it
// gives way and clicks.
const tip = new THREE.Vector3();
const thumb = new THREE.Vector3();
function hasFingers(hand) {
  return !!hand.handSpace.joints?.["index-finger-tip"]?.visible;
}
function poke(hand) {
  if (!hasFingers(hand)) {
    hand.pressed = null;
    hand.atBoard = false;
    board.let(hand.boardTouch, hand);
    return;
  }
  hand.handSpace.joints["index-finger-tip"].getWorldPosition(tip);
  // At the whiteboard: it draws (pinching, between finger and thumb).
  const pinches = !!hand.boardTouch.pinches;
  const at = pinches ? tip.clone().lerp(hand.handSpace.joints["thumb-tip"].getWorldPosition(thumb), 0.5) : tip;
  hand.atBoard = board.poke(at, hand.boardTouch, hand, pinches);
  if (hand.atBoard) { hand.pressed = null; hand.touching = null; return; }
  // The panel's glass and keys first: a fingertip near them hovers.
  hand.touching = panel.poke(tip, hand.panelTouch);
  let touching = null;
  for (const b of room3d.buttons()) {
    const local = b.object.worldToLocal(tip.clone());
    if (Math.abs(local.x) < b.w && Math.abs(local.y) < b.h && local.z < 0.03 && local.z > -0.04) { touching = b; break; }
  }
  if (touching && !hand.pressed) {
    hand.pressed = touching.target;
    sound.press(tip);
    select({ ...touching.target, point: tip.clone() });
  } else if (!touching) hand.pressed = null;
}


// The stage, anchored once where the owner first stood, facing where they
// faced; rooms are placed relative to it (a site may keep few anchors).
let anchor = null;
let anchoring = false;
async function anchorStage(frame, space) {
  const session = frame.session;
  if (anchoring || anchor || !frame.createAnchor) return;
  anchoring = true;
  try {
    const kept = localStorage.getItem(ANCHOR_KEY);
    if (kept && session.restorePersistentAnchor) {
      try {
        anchor = await session.restorePersistentAnchor(kept);
        return;
      } catch {
        localStorage.removeItem(ANCHOR_KEY);
      }
    }
    const viewer = frame.getViewerPose(space);
    if (!viewer) return;
    const p = viewer.transform.position;
    const q = new THREE.Quaternion(viewer.transform.orientation.x, viewer.transform.orientation.y, viewer.transform.orientation.z, viewer.transform.orientation.w);
    const facingYaw = new THREE.Euler().setFromQuaternion(q, "YXZ").y;
    const level = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, facingYaw, 0));
    anchor = await frame.createAnchor(
      new XRRigidTransform({ x: p.x, y: 0, z: p.z }, { x: level.x, y: level.y, z: level.z, w: level.w }),
      space,
    );
    if (anchor?.requestPersistentHandle) {
      localStorage.setItem(ANCHOR_KEY, await anchor.requestPersistentHandle());
    }
  } catch {
    anchor = null;
  } finally {
    anchoring = false;
  }
}

// Two ways in: the command deck (the room's own world, the default) and,
// on a headset with passthrough, the owner's own room behind the agents.
const enter = $("enter");
const enterHere = $("enter-here");
const supports = (mode) => navigator.xr ? navigator.xr.isSessionSupported(mode).catch(() => false) : Promise.resolve(false);
async function begin(mode) {
  // Anchors keep the room where it was set down in the owner's own room;
  // the deck needs none, and asked of an immersive-vr session, the Quest
  // browser ends it at its first frame.
  const session = await navigator.xr.requestSession(mode, {
    requiredFeatures: ["local-floor"],
    optionalFeatures: mode === "immersive-ar" ? ["hand-tracking", "anchors"] : ["hand-tracking"],
  });
  showView(mode === "immersive-ar" ? "room" : null);
  anchor = null;
  session.addEventListener("end", () => { showView(null); anchor = null; room3d.stage.matrixAutoUpdate = true; });
  await renderer.xr.setSession(session);
}
/**
 * What surrounds the owner: "room" (their own, seen through the headset),
 * "deck" (the deck, in a session that could show their room) or null (the
 * deck, with no switch: a session that cannot see the room, or none).
 */
function showView(view) {
  world.setPassthrough(view === "room");
  // Their own hands show in their room; on the deck they are drawn.
  for (const hand of hands) hand.model.visible = view !== "room";
  room3d.setViewSwitch(view);
}
Promise.all([supports("immersive-vr"), supports("immersive-ar")]).then(([vr, ar]) => {
  if (!vr && !ar) return;
  enter.hidden = false;
  enter.addEventListener("click", () => begin(vr ? "immersive-vr" : "immersive-ar"));
  if (vr && ar) {
    enterHere.hidden = false;
    enterHere.addEventListener("click", () => begin("immersive-ar"));
  }
});

// For the page's browser tests (tests/): what it holds, read only.
window.aidaemonRoom = { THREE, room, room3d, get partner() { return partner; }, world, scene, panel, board, showBoard, togglePanel, voice, happened, select, facing, hands, renderer, camera, lookAt, get data() { return data; }, get focused() { return focused; } };

// The wasm is up.
let started = false;
// A conversation to bring close once it is here.
let opening = null;
let last = null;
let lastHover = null;
renderer.setAnimationLoop((time, frame) => {
  const dt = last === null ? 0 : Math.min(0.1, (time - last) / 1000);
  last = time;
  const t = time / 1000;
  const xr = renderer.xr.isPresenting;
  if (!xr) {
    if (look.active) {
      yaw = look.yaw.step(dt);
      pitch = look.pitch.step(dt);
      if (look.yaw.settled && look.pitch.settled) look.active = false;
    }
    camera.rotation.set(pitch, yaw, 0, "YXZ");
    ray.setFromCamera(pointer, camera);
    hovered = drag ? hovered : room3d.pick(ray);
  } else if (frame) {
    const space = renderer.xr.getReferenceSpace();
    anchorStage(frame, space);
    const pose = anchor && frame.trackedAnchors?.has(anchor) ? frame.getPose(anchor.anchorSpace, space) : null;
    if (pose) {
      room3d.stage.matrixAutoUpdate = false;
      room3d.stage.matrix.fromArray(pose.transform.matrix);
      room3d.stage.matrixWorldNeedsUpdate = true;
    }
    // A hand pointing at something beats where the head faces.
    hovered = null;
    for (const hand of hands) {
      ray.setFromXRController(hand.controller);
      // Carrying the console: it follows where the hand points on the floor.
      if (hand.pinch?.moving) panel.moveTo(onFloor(ray.ray));
      if (hand.pinch?.carrying) board.carry(ray.ray.at(hand.pinch.away, new THREE.Vector3()), room3d.stage.worldToLocal(eyeNow()));
      if (hand.pinch?.ray) {
        const at = board.under(ray.ray);
        if (at && board.on(at.x, at.y)) board.move(hand, at.x, at.y);
      }
      // A hand at the whiteboard draws: it points at nothing.
      const hit = hand.atBoard ? null : room3d.pick(ray);
      hand.line.visible = !hand.atBoard;
      hand.target = hit;
      hand.line.material.opacity = hit ? 0.7 : 0.3;
      hand.line.scale.z = hit ? Math.max(0.05, hit.point.distanceTo(ray.ray.origin)) : 3;
      hand.cursor.visible = !!hit;
      if (hit) hand.cursor.position.copy(hit.point);
      poke(hand);
      hovered ??= hand.touching ?? hit;
    }
    if (!hovered) {
      const head = renderer.xr.getCamera();
      ray.set(new THREE.Vector3().setFromMatrixPosition(head.matrixWorld), new THREE.Vector3(0, 0, -1).applyQuaternion(head.quaternion));
      hovered = room3d.pick(ray);
    }
  }
  renderer.domElement.style.cursor = hovered ? "pointer" : "default";
  panel.hover(hovered);
  // A soft tick as the pointer comes onto something new in the room.
  const hoverKey = hovered && hovered.kind !== "panel" ? `${hovered.kind}:${hovered.room}:${hovered.agent ?? hovered.decision ?? ""}` : null;
  if (hoverKey && hoverKey !== lastHover) sound.hover(hovered.point);
  lastHover = hoverKey;
  // The agents follow the conversation: whom the owner looks at, talks
  // to and waits on, who speaks, how loud.
  const gazed = hovered?.kind === "agent" ? { room: hovered.room, agent: hovered.agent }
    : hovered?.kind === "room" ? { room: hovered.room, agent: "lead" } : null;
  const addressed = voice.addressed() ?? leadOf(focused);
  room3d.setAttention({
    board: board.isOpen,
    pen: board.tip(),
    gazed,
    listening: voice.talking ? addressed : null,
    awaiting: document.body.dataset.voice === "thinking" ? addressed : null,
    speaking: voice.speaking(),
    voice: voice.outputLevel(),
    mouth: voice.mouth(),
    mic: voice.micLevel,
    hovered,
    pressed: hands.find((h) => h.pressed)?.pressed ?? null,
  });
  // The owner talking: who hears them and their words, low in their view.
  const voiceState = document.body.dataset.voice;
  room3d.listening(voice.talking || voiceState === "thinking" ? {
    phase: voice.talking ? "listening" : "thinking",
    to: hearer(addressed),
    words: voice.utterance?.transcript?.trim() ?? "",
    level: voice.micLevel,
  } : null);
  if (caption.text && performance.now() > caption.until) {
    caption.text = "";
    captionEl.textContent = "";
  }
  voice.place();
  const listens = document.body.dataset.listening;
  room3d.setDock({
    board: "Whiteboard",
    idea: started && voice.available() ? (listens === "idea" ? "Listening…" : "New idea") : null,
    stop: focused && data.rooms.find((x) => x.id === focused)?.live ? "Stop the work" : null,
    on: listens === "idea" ? "idea" : null,
  });
  if (board.isOpen) {
    board.setTool("talk", voice.available() ? (listens ? "Listening…" : "Talk") : null, !!listens);
    board.setTool("send", focused ? `Ask ${clipWords(roomName(focused), 18)}` : "Ask the agents");
  }
  room3d.fixtures = panel.isOpen ? [{ x: panel.group.position.x, z: panel.group.position.z, r: 0.3 }] : [];
  const eyes = xr ? renderer.xr.getCamera() : camera;
  room3d.update(t, dt, eyes);
  panel.update(t, dt);
  board.update(t, dt, hovered, hands.map((h) => h.boardTouch.over).filter(Boolean));
  world.update(t);
  sound.listen(eyes);
  renderer.render(scene, camera);
});

await init();
started = true;
room.start(
  (json) => {
    data = JSON.parse(json);
    room3d.set(data);
    if (focused && !data.rooms.some((r) => r.id === focused)) setFocus(null);
    // A conversation just started or opened: here now, it comes close.
    if (opening && data.rooms.some((r) => r.id === opening)) {
      const id = opening;
      opening = null;
      setFocus(id);
    }
    try { localStorage.setItem(LAYOUT_KEY, room.layout()); } catch {}
  },
  (json) => {
    const list = JSON.parse(json);
    happened.push(...list);
    room3d.happen(list);
    for (const h of list) {
      if (h.kind === "notice") say(h.text, "room", 5);
      if (h.kind === "opened") {
        if (data.rooms.some((r) => r.id === h.room)) setFocus(h.room);
        else opening = h.room;
        // One started at the whiteboard is asked about it.
        if (board.isOpen) asked.add(h.room);
      }
      if (h.spoken) tell(h);
      if (h.kind === "stepped") thinkAloud(h);
      if (h.kind === "replied") {
        if (waitingOn?.room === h.room) waitingOn = null;
        const from = { room: h.room, agent: h.agent ?? "lead" };
        if (asked.has(h.room) && board.isOpen) board.pin(h.text, clipWords(roomName(h.room), 24), "agent");
        say(h.text, "voice", 12, from);
        // From a room far off, its words come to the owner too, signed.
        if (!near(from)) room3d.toast(`${hearer({ room: h.room, agent: h.agent ?? null })}: ${clipWords(h.text, 220)}`, 12);
        // An answer to the owner's own words: the conversation goes on.
        if (partner && partner.room === h.room) talkingWith(from);
      }
      if (h.kind === "needs_you") say(`I need your OK: ${h.summary}`, "voice", 12, { room: h.room, agent: h.agent ?? "lead" });
    }
  },
  status,
  localStorage.getItem(LAYOUT_KEY) ?? "",
);

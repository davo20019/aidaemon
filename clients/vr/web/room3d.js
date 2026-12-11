// The room in three.js. Each conversation is a small hover platform around
// the owner, its agents (each a Peek) on it; brought close, its agents fly
// to a council: life size, side by side on a crescent deck in front of the
// owner, a little below their eyes, its board of sticky notes over them.
// Where each one goes is space.js's, so none is ever inside another (or
// the owner). What happens between agents is shown between them: they turn
// to each other and one says it, as a paper card, a sticky note or a
// report passes over; a paper plane flies between rooms; light runs from
// the one waited on to the one waiting. Approvals are a card the agent holds out with
// two real buttons. What is said appears in bubbles over whoever says it.
// Drawing only: what the room holds comes from the Rust model
// (aidaemon_client_core::room) as JSON.

import * as THREE from "three";
import { Peek } from "./peek.js";
import { CLEAR, GAP, OWNER_R, PLATFORM_R, POD_R, apart, aside, council, platform, seat } from "./space.js";
import { surfaces } from "./world.js";
import { C, Spring, canvasTexture, chip, roundRect, setType, sound, wrapText } from "./ui.js";

// Amber is for "needs you" alone.
const AMBER = 0xffb547;
const TEAL = 0x45d2bf;

// Overview: two tiers of small platforms around the owner, the back one
// higher and between the front one's, as in an amphitheatre; the rooms
// wait farther out at their sides while one is close.
const FRONT = { spread: 0.86, y: 0.95 };
const BACK = { spread: 0.72, y: 1.45 };
const FRONT_SLOTS = 8;
const ASIDE_R = 3.4;
const POD_SCALE = 0.19;
const PLINTH_R = PLATFORM_R;
// The council floats with its agents' heads a little below the owner's eyes.
const BELOW_EYES = 0.82;
// A crescent deck's half width, under the council's pods.
const DECK_HALF = 0.5;
// The least of the owner's front it takes, for one agent alone.
const rad35 = THREE.MathUtils.degToRad(35);

const WORDS = {
  idle: "idle", thinking: "thinking", reading: "reading", searching: "searching",
  writing: "writing", running: "running", delegating: "handing out work", waiting: "waiting",
  queued: "queued", needs_you: "needs you", done: "done", failed: "failed", stopped: "stopped",
};

/** A chip of text (the design system's), in this file's older terms. */
function card(text, { height = 0.05, color = C.ink, bg = C.surface, bold = false, role = null, radius = 0.5, tail = null, maxWidth = 0.8 } = {}) {
  return chip([{ text, role: role ?? (bold ? "heading" : "label"), color }], { height, bg, radius, tail: tail ? "bottom" : null, maxWidth, shadow: !!bg });
}

/** A tone of an agent's state, as the room's colours say it. */
function postureColor(posture) {
  if (posture === "needs_you") return C.amber;
  if (posture === "failed") return C.red;
  if (["idle", "waiting", "queued", "stopped"].includes(posture)) return C.ink2;
  return C.teal;
}

function dispose(object) {
  object.traverse((o) => {
    if (o.userData.shared) return;
    o.geometry?.dispose();
    const m = o.material;
    if (m && !o.userData.sharedMaterial) (Array.isArray(m) ? m : [m]).forEach((mm) => { mm.map?.dispose(); mm.dispose(); });
  });
}

// Text in the room keeps at least the size it has this far away (in
// metres): farther, it grows, so a line stays about 1.4° tall.
const READ_AT = 1.5;
const _at = new THREE.Vector3();
function readable(object, eye, base = 1, widest = Infinity) {
  object.getWorldPosition(_at);
  const parent = object.parent ? object.parent.getWorldScale(_scale).x : 1;
  // As large as reads, but no wider than its place (`widest`, metres).
  const most = Number.isFinite(widest) && object.userData.width ? Math.max(0.6, widest / object.userData.width) : Infinity;
  const size = Math.min(Math.max(1, _at.distanceTo(eye) / READ_AT), most);
  object.scale.setScalar(base * size / Math.max(parent, 1e-3));
}
function widthOf(mesh) {
  mesh.geometry.computeBoundingBox();
  return mesh.geometry.boundingBox.max.x - mesh.geometry.boundingBox.min.x;
}
const _scale = new THREE.Vector3();

function clip(text, n) {
  text = String(text ?? "");
  return text.length > n ? text.slice(0, n - 1) + "…" : text;
}


/** Face `object` toward the camera, around its own parent's frame. */
function billboard(object, camera) {
  const parentQ = object.parent.getWorldQuaternion(new THREE.Quaternion()).invert();
  object.quaternion.copy(camera.quaternion).premultiply(parentQ);
}

const sharedGeo = {};
function geo(name, make) {
  if (!sharedGeo[name]) sharedGeo[name] = make();
  return sharedGeo[name];
}

/** A shared mesh (geometry and material never disposed with a room). */
function solid(geometry, material, Kind = THREE.Mesh) {
  const mesh = new Kind(geometry, material);
  mesh.userData.shared = true;
  mesh.userData.sharedMaterial = true;
  return mesh;
}

/** One agent: a Peek, its name when it matters, a bubble when it talks. */
class AgentView {
  constructor(room, agent) {
    this.room = room;
    this.id = agent.id;
    this.peek = new Peek(agent);
    this.group = this.peek.root;
    this.group.name = `agent:${room}:${agent.id}`;
    // What a hand or the eyes land on: the whole figure.
    const hit = new THREE.Mesh(
      geo("agentHit", () => new THREE.CylinderGeometry(0.32, 0.32, 0.8, 12).translate(0, 0.4, 0)),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    hit.userData.target = { kind: "agent", room, agent: agent.id };
    hit.userData.shared = true;
    this.group.add(hit);
    this.tagline = new THREE.Group();
    this.tagline.position.y = 0.78;
    this.group.add(this.tagline);
    this.bubble = null;
    this.bubbleUntil = 0;
    this.tagShown = new Spring(0, { speed: 10 });
    this.pop = new Spring(0, { speed: 15, bounce: 0.45 });
    this.set(agent);
  }

  set(agent) {
    this.agent = agent;
    this.peek.set(agent);
    const key = `${agent.name}|${agent.posture}|${agent.doing}|${agent.lead}`;
    if (key !== this.key) {
      this.key = key;
      this.tagline.children.slice().forEach((c) => { this.tagline.remove(c); dispose(c); });
      const words = agent.doing ? `${WORDS[agent.posture]} · ${clip(agent.doing, 44)}` : WORDS[agent.posture];
      const tag = chip([
        { text: agent.name, role: "title", color: C.ink },
        { text: words, role: "caption", color: postureColor(agent.posture), lines: 2 },
      ], { height: 0.05, bg: C.surface + "e8", radius: 0.32, maxWidth: 0.62 });
      tag.material.opacity = this.tagShown?.value ?? 0;
      this.tagline.userData.width = widthOf(tag);
      this.tagline.add(tag);
    }
  }

  /** What it says (or what is said to it), over its head for a while. */
  say(text, who, seconds, to = null) {
    if (this.bubble) { this.group.remove(this.bubble); dispose(this.bubble); this.bubble = null; }
    if (!text) return;
    const you = who === "you";
    // To another agent, on graphite, headed by whom it is for; to the
    // owner, on warm ivory; the owner's own words in teal.
    const among = who === "agent";
    const blocks = [{ text, role: among ? "label" : "body", color: you ? "#062b26" : among ? C.ink : C.ivoryInk, lines: among ? 3 : 5 }];
    if (among && to) blocks.unshift({ text: `to ${to}`, role: "caption", color: C.teal, lines: 1 });
    this.bubble = chip(blocks, {
      height: among ? 0.036 : 0.046,
      bg: you ? C.teal : among ? C.surface + "f2" : C.ivory,
      tail: "bottom",
      radius: among ? 0.28 : 0.42,
      maxWidth: 0.72,
    });
    this.bubble.userData.width = widthOf(this.bubble);
    this.bubble.position.y = 1.0;
    this.group.add(this.bubble);
    this.bubbleUntil = performance.now() + seconds * 1000;
    // It pops in, a little past its size and back.
    this.pop.set(0.4).to(1);
  }

  update(ctx, camera, showTag) {
    this.peek.update(ctx);
    const shown = this.tagShown.to(showTag && !this.bubble ? 1 : 0).step(ctx.dt);
    this.tagline.visible = shown > 0.01;
    if (this.tagline.visible) {
      billboard(this.tagline, camera);
      readable(this.tagline, ctx.eye, 1, GAP * 0.96);
      for (const c of this.tagline.children) c.material.opacity = shown;
      this.tagline.position.y = 0.84 + (1 - shown) * 0.03;
    }
    if (this.bubble) {
      // It fades in its last moments, then goes.
      const left = this.bubbleUntil - performance.now();
      if (left < -60) this.say(null);
      else {
        billboard(this.bubble, camera);
        this.bubble.position.y = 1.0 + (this.bubbleRaise ?? 0);
        readable(this.bubble, ctx.eye, Math.max(0.01, this.pop.step(ctx.dt)), GAP * 1.6);
        this.bubble.material.opacity = Math.min(1, Math.max(0, left / 400));
      }
    }
  }

  chest() {
    return this.peek.hands();
  }

  dispose() {
    this.peek.dispose();
    dispose(this.group);
  }
}

// The lights along a thread between two agents.
const BEADS = 14;

const RISK = { low: "Low risk", medium: "Medium risk", high: "High risk", critical: "Critical" };

/** How long an answered card waits for the daemon before it asks again. */
const ANSWER_MS = 10_000;

/** An approval card's printed face: who asks, and what, in the room's type. */
function askFace(ask, who, where) {
  const c = document.createElement("canvas");
  c.width = 1040;
  c.height = 360;
  const g = c.getContext("2d");
  g.textBaseline = "alphabetic";
  setType(g, "overline", "#a86c00", 1.7);
  g.fillText("NEEDS YOUR OK", 24, 52);
  setType(g, "title", C.ivoryInk, 1.25);
  const lines = wrapText(g, ask.summary, 990, 3);
  lines.forEach((line, i) => g.fillText(line, 24, 116 + i * 54));
  setType(g, "label", "#5a5f69", 1.3);
  const risk = RISK[ask.risk] ?? "";
  g.fillText([who && where ? `${who} in ${clip(where, 34)}` : who, risk].filter(Boolean).join("  ·  "), 24, 116 + lines.length * 54 + 26);
  return canvasTexture(c);
}

/** Sticky-note colours for the board. */
const NOTES = ["#fff1a6", "#c9f2d9", "#cfe7ff", "#ffd6e2", "#e6dcff"];

function stickyNote(text, color, author) {
  const c = document.createElement("canvas");
  c.width = c.height = 384;
  const g = c.getContext("2d");
  g.fillStyle = color;
  g.fillRect(0, 0, 384, 384);
  // The paper's fold shading at the top.
  const fold = g.createLinearGradient(0, 0, 0, 60);
  fold.addColorStop(0, "rgba(0,0,0,0.10)");
  fold.addColorStop(1, "rgba(0,0,0,0)");
  g.fillStyle = fold;
  g.fillRect(0, 0, 384, 60);
  setType(g, "overline", "#3a3d44", 1.6);
  g.fillText(clip(author, 24).toUpperCase(), 24, 52);
  setType(g, "heading", "#1d1f24", 1.6);
  wrapText(g, text, 384 - 48, 5).forEach((line, i) => g.fillText(line, 24, 112 + i * 54));
  return canvasTexture(c);
}

const _seat = new THREE.Vector3();
const _one = new THREE.Vector3();
const _bead = new THREE.Matrix4();

/** A conversation's platform: its floor, agents, board and asks. */
class RoomView {
  constructor(room, world) {
    this.id = room.id;
    this.world = world;
    const s = surfaces();
    this.group = new THREE.Group();
    this.group.name = `room:${room.id}`;
    // A hover platform: dark plated glass-metal with an edge of light.
    this.top = new THREE.Mesh(geo("plinth", () => new THREE.CylinderGeometry(PLINTH_R, PLINTH_R * 0.94, 0.08, 72).translate(0, -0.04, 0)), s.platform);
    this.top.userData.shared = true;
    this.top.userData.sharedMaterial = true;
    this.top.receiveShadow = true;
    this.top.userData.target = { kind: "room", room: room.id };
    const rim = solid(geo("rim", () => new THREE.TorusGeometry(PLINTH_R, 0.014, 8, 96).rotateX(-Math.PI / 2)), s.lightRing);
    // The state inlay: teal while it works, amber when it needs the owner.
    this.inlayMaterial = new THREE.MeshBasicMaterial({ color: TEAL, transparent: true, opacity: 0, toneMapped: false });
    const inlay = new THREE.Mesh(geo("inlay", () => new THREE.RingGeometry(PLINTH_R - 0.09, PLINTH_R - 0.05, 96).rotateX(-Math.PI / 2).translate(0, 0.002, 0)), this.inlayMaterial);
    inlay.userData.shared = true;
    // The platform, while it is small; the council's crescent, once close.
    this.disc = new THREE.Group();
    this.disc.add(this.top, rim, inlay);
    this.crescent = new THREE.Group();
    this.crescent.visible = false;
    this.group.add(this.disc, this.crescent);

    // The board: a hologram floating at the back, framed in light, wide
    // and at eye height: from where the owner stands, about 4 m off, its
    // notes read at a glance (a line about 1.2° tall).
    this.board = new THREE.Group();
    this.board.position.set(0, 0, -1.32);
    const panel = solid(geo("panel", () => new THREE.BoxGeometry(2.3, 0.78, 0.012).translate(0, 1.46, 0)), s.holo);
    const frame = solid(geo("panelFrame", () => {
      const e = new THREE.EdgesGeometry(new THREE.BoxGeometry(2.32, 0.8, 0.014));
      return e.translate(0, 1.46, 0);
    }), s.lightRing, THREE.LineSegments);
    this.board.add(frame);
    this.notes = new THREE.Group();
    this.notes.position.set(0, 1.46, 0.012);
    this.board.add(panel, this.notes);
    this.group.add(this.board);

    this.agents = new Map();
    this.links = new THREE.Group();
    this.asks = new THREE.Group();
    this.group.add(this.links, this.asks);
    this.place = new THREE.Vector3();
    this.yaw = 0;
    // Each agent's seat, kept while it is here (space.js).
    this.seats = new Map();
    // Where the owner stood, and their eyes, when it was brought close.
    this.stood = { x: 0, z: 0, eye: 1.6 };
    this.threads = [];
    this.focus = 0;
    this.focusTarget = 0;
    // While another room is close, this one steps aside (out of its way).
    this.away = 0;
    this.awayTarget = 0;
    this.greet = false;
    // Looked at from afar: it lifts a little and its inlay lights.
    this.hoverLift = new Spring(0, { speed: 12, bounce: 0.3 });

    // Its stand and its name live on the stage (they do not grow with it).
    this.stand = new THREE.Group();
    // It floats on a column of light from an emitter on the deck.
    const stem = solid(geo("stem", () => new THREE.CylinderGeometry(0.03, 0.1, 1, 32, 1, true).translate(0, 0.5, 0)), s.beam);
    const base = solid(geo("base", () => new THREE.CylinderGeometry(0.12, 0.14, 0.02, 40).translate(0, 0.01, 0)), s.blackSteel);
    const emitter = solid(geo("emitter", () => new THREE.TorusGeometry(0.12, 0.008, 6, 40).rotateX(-Math.PI / 2).translate(0, 0.021, 0)), s.lightRing);
    this.stand.add(emitter);
    base.receiveShadow = true;
    const floorShadow = new THREE.Mesh(
      geo("standShadow", () => new THREE.PlaneGeometry(0.5, 0.5).rotateX(-Math.PI / 2).translate(0, 0.002, 0)),
      this.peekShadowMaterial(),
    );
    floorShadow.userData.shared = true;
    floorShadow.userData.sharedMaterial = true;
    this.stem = stem;
    this.stand.add(stem, base, floorShadow);
    this.title = new THREE.Group();
    this.beacon = null;
    this.set(room, []);
  }

  peekShadowMaterial() {
    // The same soft blob the agents stand on.
    return (RoomView.blobMaterial ??= new THREE.MeshBasicMaterial({
      color: 0x000000, transparent: true, opacity: 0.35, depthWrite: false,
      alphaMap: (() => {
        const c = document.createElement("canvas");
        c.width = c.height = 64;
        const g = c.getContext("2d");
        const r = g.createRadialGradient(32, 32, 2, 32, 32, 31);
        r.addColorStop(0, "#fff");
        r.addColorStop(1, "#000");
        g.fillStyle = r;
        g.fillRect(0, 0, 64, 64);
        return new THREE.CanvasTexture(c);
      })(),
    }));
  }

  set(room, asks) {
    this.room = room;
    // Its sign: the name, and the room at a glance under it.
    const g = room.glance;
    const glance = g.posture === "idle" ? "" : [
      WORDS[g.posture],
      g.doing ? clip(g.doing, 38) : "",
      g.working > 1 ? `${g.working} at work` : "",
    ].filter(Boolean).join(" · ");
    const signKey = `${room.name}|${room.needs_you}|${glance}|${g.posture}`;
    if (signKey !== this.signKey) {
      this.signKey = signKey;
      this.title.children.filter((c) => c !== this.beacon).forEach((c) => { this.title.remove(c); dispose(c); });
      const lines = [{ text: clip(room.name, 40), role: "heading", color: room.needs_you ? C.amberInk : C.ink, lines: 2 }];
      if (glance) lines.push({ text: glance, role: "caption", color: room.needs_you ? C.amberInk : postureColor(g.posture), lines: 1 });
      const sign = chip(lines, {
        height: 0.034,
        bg: room.needs_you ? C.amber : C.surface + "e8",
        radius: glance ? 0.32 : 0.5,
        maxWidth: 0.5,
      });
      sign.userData.target = { kind: "room", room: room.id };
      this.title.add(sign);
      // The beacon floats over the sign, however tall it is.
      sign.geometry.computeBoundingBox();
      this.signTop = sign.geometry.boundingBox.max.y;
    }
    this.needs = room.needs_you;
    this.live = room.live;

    // Agents: each in its seat, which it keeps while it is here.
    const seen = new Set();
    for (const agent of room.agents) {
      seen.add(agent.id);
      let view = this.agents.get(agent.id);
      if (!view) {
        view = new AgentView(room.id, agent);
        this.agents.set(agent.id, view);
        this.group.add(view.group);
      } else view.set(agent);
    }
    const lead = room.agents.find((a) => a.lead)?.id;
    const count = seat(this.seats, room.agents.map((a) => a.id), lead);
    if (count !== this.count) {
      this.count = count;
      this.small = platform(count);
      this.council = council(count);
      this.layCrescent();
    }
    for (const [id, view] of this.agents) {
      if (!seen.has(id)) continue;
      const at = this.seats.get(id);
      view.small = this.small.seats[at];
      view.near = this.council.seats[at];
      // Its place now, in the room's own space; a visiting agent comes
      // back to it (Room3D.callOver).
      view.home ??= { position: new THREE.Vector3(view.small.x, 0, view.small.z), yaw: 0, scale: this.small.scale };
    }
    for (const [id, view] of this.agents) {
      if (!seen.has(id)) { this.group.remove(view.group); view.dispose(); this.agents.delete(id); }
    }

    // Waiting: light running from the one waited on to the one who waits.
    const waits = room.agents.filter((a) => a.waits_on && this.agents.has(a.waits_on)).map((a) => [a.waits_on, a.id]);
    if (JSON.stringify(waits) !== this.waitKey) {
      this.waitKey = JSON.stringify(waits);
      this.links.children.slice().forEach((c) => { this.links.remove(c); c.dispose(); });
      this.threads = waits.map(([from, to]) => {
        const beads = new THREE.InstancedMesh(geo("bead", () => new THREE.SphereGeometry(0.011, 8, 6)), surfaces().lightRing, BEADS);
        beads.userData.shared = true;
        beads.userData.sharedMaterial = true;
        beads.frustumCulled = false;
        beads.raycast = () => {};
        this.links.add(beads);
        return { from, to, beads };
      });
    }

    // The board: its latest posts as sticky notes.
    const boardKey = JSON.stringify(room.board);
    if (boardKey !== this.boardKey) {
      this.boardKey = boardKey;
      this.notes.children.slice().forEach((c) => { this.notes.remove(c); dispose(c); });
      const names = Object.fromEntries(room.agents.map((a) => [a.id, a.name]));
      room.board.slice(-3).forEach((n, i) => {
        const author = `${names[n.from] ?? n.from}${n.to ? " → " + (names[n.to] ?? n.to) : ""}`;
        const note = new THREE.Mesh(
          geo("note", () => new THREE.PlaneGeometry(0.66, 0.66)),
          new THREE.MeshStandardMaterial({ map: stickyNote(n.text, NOTES[i % NOTES.length], author), roughness: 0.9 }),
        );
        note.userData.shared = true;
        note.position.set((i - (Math.min(room.board.length, 3) - 1) / 2) * 0.74, 0.015 * Math.sin(i * 2.3), 0);
        note.rotation.z = 0.05 * Math.sin(i * 1.7 + 1);
        this.notes.add(note);
      });
    }

    // Approvals: a card the agent that asked holds out, with two buttons.
    const askKey = JSON.stringify(asks.map((a) => [a.id, a.summary, a.options, a.agent]));
    if (askKey !== this.askKey) {
      this.askKey = askKey;
      this.asks.children.slice().forEach((c) => { this.asks.remove(c); dispose(c); });
      asks.forEach((ask, i) => this.asks.add(this.askCard(ask, i)));
    }
    if (asks.length && !this.beacon) {
      this.beacon = chip([{ text: "!", role: "title", color: C.amberInk }], { height: 0.05, bg: C.amber, radius: 0.5, pad: 0.4 });
      this.title.add(this.beacon);
    } else if (!asks.length && this.beacon) {
      this.title.remove(this.beacon);
      dispose(this.beacon);
      this.beacon = null;
    }
  }

  askCard(ask, i) {
    const s = surfaces();
    const holder = this.agents.get(ask.agent) ?? this.agents.get("lead");
    const cardGroup = new THREE.Group();
    cardGroup.name = `ask:${ask.id}`;
    // Held out at chest height, below its face, tipped up to the owner;
    // when the room comes close it is handed over, to arm's reach.
    cardGroup.rotation.x = -0.5;
    cardGroup.userData.holder = holder?.id;
    cardGroup.userData.order = i;
    // The card: white acrylic, an amber band, the question in ink.
    const slab = new THREE.Mesh(
      geo("askSlab", () => new THREE.BoxGeometry(0.56, 0.36, 0.012)),
      new THREE.MeshPhysicalMaterial({ color: 0xfbfaf7, roughness: 0.3, clearcoat: 0.8, clearcoatRoughness: 0.1 }),
    );
    slab.userData.shared = true;
    slab.castShadow = true;
    const band = new THREE.Mesh(
      geo("askBand", () => new THREE.BoxGeometry(0.56, 0.016, 0.013).translate(0, 0.172, 0.001)),
      new THREE.MeshStandardMaterial({ color: AMBER, roughness: 0.5, emissive: AMBER, emissiveIntensity: 0.25 }),
    );
    band.userData.shared = true;
    const face = new THREE.Mesh(
      new THREE.PlaneGeometry(0.52, 0.18),
      new THREE.MeshBasicMaterial({ map: askFace(ask, holder?.agent.name ?? "An agent", this.room?.name), transparent: true, toneMapped: false }),
    );
    face.position.set(0, 0.062, 0.0068);
    cardGroup.add(slab, band, face);
    // It comes in with a small spring.
    cardGroup.userData.pop = new Spring(0.6, { speed: 12, bounce: 0.35 }).to(1);
    if (!ask.choices) {
      const answers = ask.options.filter((o) => o === "approve_once" || o === "deny");
      answers.forEach((decision, k) => {
        const approve = decision !== "deny";
        const button = new THREE.Group();
        const cap = new THREE.Mesh(
          geo("button", () => new THREE.BoxGeometry(0.2, 0.075, 0.028).translate(0, 0, 0.014)),
          new THREE.MeshPhysicalMaterial({ color: approve ? C.teal : 0x2a2d33, roughness: 0.38, clearcoat: 0.7 }),
        );
        cap.userData.shared = true;
        cap.castShadow = true;
        const text = card(approve ? "Approve" : "Deny", { height: 0.03, bold: true, bg: null, color: approve ? "#062b26" : C.ink });
        text.position.z = 0.029;
        button.add(cap, text);
        button.position.set((k - (answers.length - 1) / 2) * 0.24, -0.1, 0.006);
        button.userData.target = { kind: "answer", approval: ask.id, decision, room: this.id };
        button.userData.button = true;
        cardGroup.add(button);
      });
    } else {
      const note = card("Answer it in the app", { height: 0.026, bg: null, color: "#5a5f69" });
      note.position.set(0, -0.1, 0.008);
      cardGroup.add(note);
    }
    // A steel clip at the top, as a real clipboard.
    const clipBar = solid(geo("clip", () => new THREE.BoxGeometry(0.12, 0.03, 0.02).translate(0, 0.185, 0.01)), s.steel);
    cardGroup.add(clipBar);
    return cardGroup;
  }

  /**
   * The owner answered a card: it says so at once, in place of its
   * buttons. They come back if the daemon never takes the answer.
   */
  answered(approval, decision) {
    const held = this.asks.getObjectByName(`ask:${approval}`);
    if (!held || held.userData.answered) return;
    held.userData.answered = true;
    const buttons = held.children.filter((c) => c.userData.button);
    const note = card(decision === "deny" ? "Denying…" : "Approving…", { height: 0.034, bold: true, bg: null, color: "#5a5f69" });
    note.position.set(0, -0.1, 0.008);
    held.remove(...buttons);
    held.add(note);
    setTimeout(() => {
      if (held.parent !== this.asks) {
        buttons.forEach(dispose);
        return;
      }
      held.userData.answered = false;
      held.remove(note);
      dispose(note);
      held.add(...buttons);
    }, ANSWER_MS);
  }

  agentChest(id) {
    return (this.agents.get(id) ?? this.agents.get("lead"))?.chest();
  }

  agentHead(id) {
    return (this.agents.get(id) ?? this.agents.get("lead"))?.peek.headTop();
  }

  center() {
    return this.group.localToWorld(new THREE.Vector3(0, 0.3, -this.council.radius));
  }

  /** The crescent deck under the council: its plating and its edge of light. */
  layCrescent() {
    const s = surfaces();
    for (const c of this.crescent.children.slice()) { this.crescent.remove(c); c.geometry.dispose(); }
    const { radius, reach } = this.council;
    const inner = radius - DECK_HALF;
    const outer = radius + DECK_HALF;
    // Past the last pod on each side, whole.
    const half = Math.max(rad35, reach + Math.asin(Math.min(1, (POD_R + 0.12) / inner)));
    const start = Math.PI / 2 - half;
    const flat = (g) => g.rotateX(-Math.PI / 2);
    const deck = solid(flat(new THREE.RingGeometry(inner, outer, 72, 1, start, 2 * half)), s.platform);
    deck.receiveShadow = true;
    deck.userData.target = { kind: "room", room: this.id };
    const arc = (r) => solid(flat(new THREE.TorusGeometry(r, 0.011, 6, 96, 2 * half).rotateZ(start)), s.lightRing);
    const edge = new THREE.Mesh(flat(new THREE.RingGeometry(inner + 0.05, inner + 0.08, 72, 1, start, 2 * half)).translate(0, 0.002, 0), this.inlayMaterial);
    edge.userData.sharedMaterial = true;
    edge.userData.shared = true;
    this.crescent.add(deck, arc(inner), arc(outer), edge);
  }

  /** Brought close by an owner at `eye` (in the stage's space). */
  bring(eye) {
    const near = Math.hypot(eye.x, eye.z) < 2 ? eye : { x: 0, z: 0 };
    this.stood = { x: near.x, z: near.z, eye: THREE.MathUtils.clamp(eye.y, 0.9, 2) };
  }

  /** One agent says `text` to another: they turn to each other as it does. */
  converse(from, to, text, seconds = 6) {
    const a = this.agents.get(from);
    const b = this.agents.get(to);
    if (!a || !b || a === b) return;
    const until = performance.now() + seconds * 1000;
    a.talk = { with: b, until };
    b.talk = { with: a, until };
    // Never over words for the owner.
    if (!a.bubble || a.bubbleAmong) {
      a.say(clip(text, 110), "agent", seconds, b.agent.name);
      a.bubbleAmong = true;
    }
  }

  update(t, dt, camera, attend, world) {
    this.focus += (this.focusTarget - this.focus) * Math.min(1, dt * 3.2);
    const f = this.focus < 0.001 ? 0 : this.focus > 0.999 ? 1 : this.focus;
    // Ease: it lifts off its stand, comes over and settles on the floor.
    const e = f * f * (3 - 2 * f);
    this.away += (this.awayTarget - this.away) * Math.min(1, dt * 2.6);
    const w = this.away * this.away * (3 - 2 * this.away);
    const tier = this.room.slot < FRONT_SLOTS ? FRONT : BACK;
    const home = new THREE.Vector3(this.place.x * tier.spread, tier.y, this.place.z * tier.spread);
    // Aside: the same order around the owner, but at their sides and back,
    // clear of the council in front and of each other (Room3D sets where).
    const turned = this.asideAngle ?? Math.atan2(home.x, -home.z);
    const table = home.lerp(new THREE.Vector3(Math.sin(turned) * ASIDE_R, 1.1, -Math.cos(turned) * ASIDE_R), w);
    const high = THREE.MathUtils.clamp(this.stood.eye - BELOW_EYES, 0.06, 1.1);
    const near = new THREE.Vector3(this.stood.x, high, this.stood.z);
    this.group.position.lerpVectors(table, near, e);
    this.group.position.y += Math.sin(e * Math.PI) * 0.25;
    const pointed = attend.hovered && (attend.hovered.kind === "room" || attend.hovered.kind === "agent") && attend.hovered.room === this.id;
    const lift = this.hoverLift.to(pointed && e < 0.5 ? 1 : 0).step(dt);
    this.group.position.y += lift * 0.035 * (1 - e);
    this.group.scale.setScalar(POD_SCALE + (1 - POD_SCALE) * e);
    // Turned to the owner, wherever it waits.
    const facing = THREE.MathUtils.lerp(this.yaw, -turned, w);
    this.group.rotation.y = facing * (1 - e);
    this.disc.visible = e < 0.5;
    this.crescent.visible = e >= 0.5;
    this.crescent.scale.setScalar(0.6 + 0.4 * e);
    this.stem.scale.y = table.y - 0.012;
    this.stand.position.copy(table).setY(0);
    this.stand.visible = e < 0.98;
    this.stand.scale.set(1, Math.max(0.001, 1 - e), 1);
    // Its sign: over the platform; in the council, the name plate at the
    // crescent's inner edge, under the lead.
    const plate = new THREE.Vector3(0, -0.08, -(this.council.radius - DECK_HALF - 0.02)).add(near);
    this.title.position.copy(table).add(new THREE.Vector3(0, 0.46, 0)).lerp(plate, e);
    billboard(this.title, camera);
    readable(this.title, new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld));
    if (this.beacon) {
      this.beacon.position.set(0.0, (this.signTop ?? 0.02) + 0.05 + 0.01 * Math.sin(t * 4), 0);
    }
    const near1 = e > 0.5;
    // Over the council, where a glance up reads it; nothing on it, no pane.
    this.board.visible = e > 0.3 && this.notes.children.length > 0 && !attend.board;
    this.board.position.set(0, this.stood.eye + 0.92 - high - 1.46, -(this.council.radius + 1.1));
    this.inlayMaterial.color.setHex(this.needs ? AMBER : TEAL);
    this.inlayMaterial.opacity = Math.max(lift * 0.8, this.needs ? 0.7 + 0.25 * Math.sin(t * 4) : this.live ? 0.35 + 0.15 * Math.sin(t * 2) : 0);

    const eye = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
    const greet = this.greet;
    this.greet = false;
    this.seatAgents(e, dt, eye);
    this.stagger();
    for (const view of this.agents.values()) {
      // One called over is near, whatever its room.
      const near = near1 || !!view.visit;
      view.peek.setDetail(near);
      view.peek.setShadows(near);
      const id = view.id;
      const of = (who) => who && who.room === this.id && (who.agent ?? "lead") === id;
      let attention = null;
      if (of(attend.speaking)) attention = "speaking";
      else if (of(attend.listening)) attention = "listening";
      else if (of(attend.awaiting)) attention = "awaiting";
      else if (of(attend.gazed)) attention = "gazed";
      const agent = view.agent;
      if (!view.bubble) view.bubbleAmong = false;
      const talk = view.talk && performance.now() < view.talk.until ? view.talk.with : null;
      const other = talk ?? (agent.waits_on ? this.agents.get(agent.waits_on) : agent.posture === "delegating" ? [...this.agents.values()].find((v) => v !== view) : null);
      view.update({
        t, dt, eye, attention,
        voice: attend.voice, mic: attend.mic, mouth: attend.mouth,
        focused: near,
        // The owner draws: the council watches the pen.
        lookAt: other ? other.peek.headTop() : near ? attend.pen ?? null : null,
        talking: !!talk || (near && !!attend.pen),
        greet: greet && agent.lead,
      }, camera, near && (attention === "gazed" || attention === null || attention === "listening"));
    }
    const flat = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.getWorldQuaternion(new THREE.Quaternion())).setY(0);
    if (flat.lengthSq() < 1e-6) flat.set(0, 0, -1);
    flat.normalize();
    for (const c of this.asks.children) {
      // Handed over: within reach, below the owner's eyes, smaller than
      // it is held, so the agent who asks stays in view over it.
      const reach = eye.clone().addScaledVector(flat, attend.board ? 0.4 : 0.6).add(new THREE.Vector3(0, -0.44 + c.userData.order * 0.24, 0));
      const holder = this.agents.get(c.userData.holder) ?? this.agents.get("lead");
      const at = holder?.home.position ?? new THREE.Vector3();
      const want = new THREE.Vector3(at.x, 0.9 + c.userData.order * 0.4, at.z + 0.75).lerp(this.group.worldToLocal(reach.clone()), e);
      c.scale.setScalar((c.userData.pop ? c.userData.pop.step(dt) : 1) * (1 - 0.3 * e));
      if (c.userData.placed) c.position.lerp(want, 1 - Math.exp(-6 * dt));
      else { c.position.copy(want); c.userData.placed = true; }
      const held = new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.5, 0, 0));
      c.lookAt(eye);
      c.quaternion.slerpQuaternions(held, c.quaternion.clone(), e);
      for (const b of c.children) {
        if (!b.userData.button) continue;
        const pressed = attend.pressed && attend.pressed.approval === b.userData.target.approval && attend.pressed.decision === b.userData.target.decision;
        const hovered = attend.hovered && attend.hovered.kind === "answer" && attend.hovered.approval === b.userData.target.approval && attend.hovered.decision === b.userData.target.decision;
        b.position.z = THREE.MathUtils.lerp(b.position.z, pressed ? -0.012 : hovered ? 0.004 : 0.006, 0.4);
        b.scale.setScalar(THREE.MathUtils.lerp(b.scale.x, hovered ? 1.06 : 1, 0.3));
      }
    }
    this.runThreads(t, near1);
    if (near1 && world) world.aim(this.center());
  }

  /**
   * Each agent where it belongs: its seat on the platform, or in the
   * council, and once there, clear of the owner, of one called over and of
   * each other, gliding (an agent that takes another seat flies to it).
   */
  seatAgents(e, dt, eye) {
    const bodies = [];
    if (e > 0.5) {
      const owner = this.group.worldToLocal(eye.clone());
      bodies.push({ x: owner.x, z: owner.z, r: OWNER_R, still: true });
      for (const at of this.keepClear ?? []) {
        const p = this.group.worldToLocal(at.clone());
        bodies.push({ x: p.x, z: p.z, r: POD_R + CLEAR / 2, still: true });
      }
    }
    for (const [, view] of this.agents) {
      const { small, near } = view;
      const body = {
        x: THREE.MathUtils.lerp(small.x, near.x, e),
        z: THREE.MathUtils.lerp(small.z, near.z, e),
        r: POD_R + CLEAR / 2 - 0.005,
      };
      view.body = body;
      if (e > 0.5 && !view.visit) bodies.push(body);
    }
    apart(bodies);
    const ease = 1 - Math.exp(-7 * dt);
    for (const view of this.agents.values()) {
      const home = view.home;
      const g = view.group;
      const to = _seat.set(view.body.x, 0, view.body.z);
      // On its way between the platform and the council it keeps up with
      // the room; a change of seat glides.
      if (view.seated) home.position.lerp(to, e > 0.02 && e < 0.98 ? 1 : ease);
      else home.position.copy(to);
      view.seated = true;
      home.yaw = THREE.MathUtils.lerp(view.small.yaw, view.near.yaw, e);
      home.scale = THREE.MathUtils.lerp(this.small.scale, 1, e);
      if (view.visit) continue;
      g.position.copy(home.position);
      g.rotation.set(0, home.yaw, 0);
      g.scale.setScalar(home.scale);
    }
  }

  /** Two bubbles side by side: every other one higher, so both read. */
  stagger() {
    let raised = true;
    for (const view of [...this.agents.values()].sort((a, b) => a.home.position.x - b.home.position.x)) {
      raised = view.bubble ? !raised : true;
      view.bubbleRaise = view.bubble && raised ? 0.34 : 0;
    }
  }

  runThreads(t, shown) {
    for (const { from, to, beads } of this.threads) {
      const a = this.agents.get(from);
      const b = this.agents.get(to);
      beads.visible = shown && !!a && !!b && !a.visit && !b.visit;
      if (!beads.visible) continue;
      // From hull to hull, arching in front of the pods.
      const p = a.group.position.clone().multiplyScalar(1 - 0.5 / this.council.radius).setY(0.32);
      const q = b.group.position.clone().multiplyScalar(1 - 0.5 / this.council.radius).setY(0.32);
      const mid = p.clone().lerp(q, 0.5).multiplyScalar(0.94).setY(0.42);
      const at = new THREE.Vector3();
      for (let i = 0; i < BEADS; i++) {
        const k = (i / BEADS + t * 0.12) % 1;
        at.copy(p).multiplyScalar((1 - k) * (1 - k)).addScaledVector(mid, 2 * k * (1 - k)).addScaledVector(q, k * k);
        _bead.makeScale(1, 1, 1).scale(_one.setScalar(Math.max(0.05, Math.sin(k * Math.PI)))).setPosition(at);
        beads.setMatrixAt(i, _bead);
      }
      beads.instanceMatrix.needsUpdate = true;
    }
  }

  dispose() { dispose(this.group); dispose(this.stand); dispose(this.title); }
}

/** A thing passed from one place to another: a card, a note, a plane. */
class Flyer {
  constructor(parent, from, to, { kind, text, color, height = 0.25, seconds = 1.4 }) {
    this.parent = parent;
    this.from = from.clone();
    this.to = to.clone();
    this.mid = from.clone().lerp(to, 0.5);
    this.mid.y += height + from.distanceTo(to) * 0.22;
    this.mesh = new THREE.Group();
    const s = surfaces();
    let thing;
    if (kind === "plane") {
      // A folded paper plane.
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute([
        0, 0, 0.16, -0.09, 0.0, -0.1, 0, -0.02, -0.08,
        0, 0, 0.16, 0, -0.02, -0.08, 0.09, 0.0, -0.1,
        0, 0, 0.16, 0, -0.02, -0.08, 0, -0.045, -0.1,
      ], 3));
      g.computeVertexNormals();
      thing = new THREE.Mesh(g, s.paper);
      thing.userData.sharedMaterial = true;
      this.plane = true;
    } else if (kind === "note") {
      thing = new THREE.Mesh(
        new THREE.PlaneGeometry(0.12, 0.12),
        new THREE.MeshStandardMaterial({ color: color ?? 0xfff1a6, roughness: 0.9, side: THREE.DoubleSide }),
      );
    } else {
      // A paper card, a manila folder for work, a white one for a report.
      thing = new THREE.Mesh(
        new THREE.BoxGeometry(0.15, 0.1, 0.004),
        new THREE.MeshStandardMaterial({ color: color ?? 0xe3c88f, roughness: 0.85 }),
      );
    }
    thing.castShadow = true;
    this.mesh.add(thing);
    if (text) {
      const words = card(clip(text, 44), { height: 0.026, bg: C.surface + "dd", role: "caption" });
      words.position.y = 0.09;
      this.words = words;
      this.mesh.add(words);
    }
    this.mesh.scale.setScalar(Math.max(0.35, Math.min(1, from.distanceTo(to) / 2)));
    parent.add(this.mesh);
    this.t = 0;
    this.seconds = seconds;
    this.spin = (Math.random() - 0.5) * 2;
  }

  update(dt, camera) {
    this.t += dt / this.seconds;
    const s = Math.min(1, this.t);
    const k = s * s * (3 - 2 * s);
    const a = this.from.clone().lerp(this.mid, k);
    const b = this.mid.clone().lerp(this.to, k);
    const at = a.lerp(b, k);
    if (this.plane) {
      const ahead = this.mesh.position.clone();
      this.mesh.position.copy(at);
      if (ahead.distanceToSquared(at) > 1e-8) this.mesh.lookAt(at.clone().add(at.clone().sub(ahead)));
    } else {
      this.mesh.position.copy(at);
      this.mesh.quaternion.copy(camera.quaternion);
      this.mesh.rotateZ(this.spin * (1 - k) * 0.6);
    }
    if (this.words) {
      if (this.plane) billboard(this.words, camera);
      this.words.material.opacity = Math.min(1, (1.15 - this.t) * 3);
    }
    return this.t < 1.1;
  }

  dispose() { this.parent.remove(this.mesh); dispose(this.mesh); }
}

export class Room3D {
  constructor(scene, world) {
    this.world = world;
    this.stage = new THREE.Group();
    this.stage.name = "stage";
    scene.add(this.stage);
    this.rooms = new Map();
    // In a room brought close, the way back to all of them, within reach.
    this.back = chip([{ text: "‹  All rooms", role: "label", color: C.ink }], { height: 0.034, bg: C.surface + "f0", radius: 0.5, border: C.teal });
    this.back.userData.target = { kind: "back" };
    this.back.visible = false;
    this.backShown = new Spring(0, { speed: 10 });
    this.stage.add(this.back);
    // Entered in the owner's own room (passthrough), a switch to the deck
    // and back: always within reach, low at their left.
    this.views = {};
    for (const [to, text] of [["deck", "Enter the deck"], ["room", "See your room"]]) {
      const c = chip([{ text, role: "label", color: C.ink }], { height: 0.03, bg: C.surface + "f0", radius: 0.5, border: C.line });
      c.userData.target = { kind: "view", to };
      c.visible = false;
      this.views[to] = c;
      this.stage.add(c);
    }
    // What the owner may reach for at any time, one under another low at
    // their left: the way back, the whiteboard, a new idea, stopping.
    this.dock = new Map([["back", this.back]]);
    this.dockAt = null;
    this.setDock({});
    this.viewMode = null;
    // An agent called over: it flies to the owner, talks, and goes back.
    this.visitor = null;
    this.dismiss = chip([{ text: "Back to work  ›", role: "label", color: C.ink }], { height: 0.03, bg: C.surface + "f0", radius: 0.5, border: C.teal });
    this.dismiss.userData.target = { kind: "dismiss" };
    this.dismiss.visible = false;
    this.stage.add(this.dismiss);
    this.flyers = [];
    this.focused = null;
    this.data = { rooms: [], asks: [] };
    this.attend = {};
    // A note to the owner that floats where they look (status, errors).
    this.toastGroup = new THREE.Group();
    scene.add(this.toastGroup);
    this.toastMesh = null;
    this.toastUntil = 0;
    // While the owner talks: who hears them, how loud, their words.
    this.listenGroup = new THREE.Group();
    this.listenGroup.visible = false;
    this.listenLevel = new THREE.Mesh(new THREE.PlaneGeometry(1, 0.006), new THREE.MeshBasicMaterial({ color: C.teal, transparent: true, depthWrite: false, toneMapped: false }));
    this.listenLevel.renderOrder = 41;
    this.listenGroup.add(this.listenLevel);
    scene.add(this.listenGroup);
    this.listenMesh = null;
    this.listenKey = "";
  }

  /**
   * The dock's controls: {board: words, idea: words, stop: words}, each
   * null when it is not offered; `on`: the one at work now.
   */
  setDock({ board = null, idea = null, stop = null, on = null }) {
    for (const [id, words] of Object.entries({ board, idea, stop })) {
      const key = `${words}|${on === id}`;
      const was = this.dock.get(id);
      if (was?.userData.key === key) continue;
      if (was) { this.stage.remove(was); dispose(was); this.dock.delete(id); }
      if (!words) continue;
      const lit = on === id;
      const c = chip([{ text: words, role: "label", color: lit ? "#062b26" : C.ink }], { height: 0.034, bg: lit ? C.teal : C.surface + "f0", radius: 0.5, border: C.line });
      c.userData.key = key;
      c.userData.target = { kind: "dock", does: id };
      this.dock.set(id, c);
      this.stage.add(c);
    }
  }

  /** The dock where it is within reach: at the owner's left, following them as they move about. */
  placeDock(camera, dt) {
    const eye = this.eye;
    if (!this.dockAt) this.dockAt = eye.clone();
    // It stays put while they lean and look; it comes along as they walk.
    if (Math.hypot(eye.x - this.dockAt.x, eye.z - this.dockAt.z) > 0.35 || Math.abs(eye.y - this.dockAt.y) > 0.18) this.dockTo = eye.clone();
    if (this.dockTo) {
      this.dockAt.lerp(this.dockTo, Math.min(1, dt * 3));
      if (this.dockAt.distanceTo(this.dockTo) < 0.02) this.dockTo = null;
    }
    let y = this.dockAt.y - 0.34;
    const hovered = this.attend.hovered;
    for (const c of [...["back", "board", "idea", "stop"].map((id) => this.dock.get(id)), ...Object.values(this.views)]) {
      if (!c) continue;
      if (c.userData.target.kind === "dock") c.visible = !this.attend.board;
      if (!c.visible) continue;
      c.position.set(this.dockAt.x - 0.52, y, this.dockAt.z - 0.62);
      y -= 0.07;
      billboard(c, camera);
      const pointed = hovered && hovered.kind === c.userData.target.kind && hovered.does === c.userData.target.does && hovered.to === c.userData.target.to;
      c.scale.setScalar(pointed ? 1.08 : 1);
    }
  }

  set(data) {
    this.data = data;
    const seen = new Set();
    for (const room of data.rooms) {
      seen.add(room.id);
      let view = this.rooms.get(room.id);
      const asks = data.asks.filter((a) => a.room === room.id);
      const before = view ? view.askCount ?? 0 : asks.length;
      if (!view) {
        view = new RoomView(room, this.world);
        this.rooms.set(room.id, view);
        this.stage.add(view.group, view.stand, view.title);
      }
      view.set(room, asks);
      // A new question for the owner: a warm chime from where it is.
      if (asks.length > before) sound.attention(view.title.getWorldPosition(new THREE.Vector3()));
      view.askCount = asks.length;
      view.place.set(room.place.x, 0, room.place.z);
      view.yaw = room.place.yaw;
    }
    for (const [id, view] of this.rooms) {
      if (!seen.has(id)) {
        this.stage.remove(view.group, view.stand, view.title);
        view.dispose();
        this.rooms.delete(id);
      }
    }
    if (this.focused && !this.rooms.has(this.focused)) this.setFocus(null);
    else this.arrange();
  }

  /** Where the rooms not brought close wait, out of its way. */
  arrange() {
    if (!this.focused) return;
    const others = [...this.rooms.values()].filter((v) => v.id !== this.focused).sort((a, b) => a.room.slot - b.room.slot);
    const at = aside(others.map((v) => Math.atan2(v.place.x, -v.place.z)));
    others.forEach((v, i) => { v.asideAngle = at[i]; });
  }

  setFocus(room) {
    if (room && room !== this.focused) {
      const view = this.rooms.get(room);
      if (view) {
        view.greet = true;
        if (this.eye) view.bring(this.eye);
      }
      sound.focus();
    }
    this.focused = room;
    this.arrange();
    for (const [id, view] of this.rooms) {
      view.focusTarget = id === room ? 1 : 0;
      view.awayTarget = room && id !== room ? 1 : 0;
    }
  }

  /** Who the owner looks at, talks to, waits on, hears; levels; presses. */
  setAttention(attend) {
    this.attend = attend;
  }

  /** Words over an agent: what it says, or what the owner said to it. */
  say(target, text, who, seconds = 7) {
    const view = target && this.rooms.get(target.room)?.agents.get(target.agent ?? "lead");
    if (!view) return false;
    view.say(text, who, seconds);
    return true;
  }

  /** A note floating where the owner looks, for a few seconds. */
  /**
   * The owner talking: `null` when not, else { phase: "listening" |
   * "thinking", to: who hears them, words: their words so far, level }.
   */
  listening(state) {
    this.listenState = state;
    const key = state ? `${state.phase}|${state.to}|${state.words}` : "";
    if (key === this.listenKey) return;
    this.listenKey = key;
    if (this.listenMesh) { this.listenGroup.remove(this.listenMesh); dispose(this.listenMesh); this.listenMesh = null; }
    if (!state) { this.listenGroup.visible = false; this.listenPlaced = false; return; }
    const head = state.phase === "thinking" ? `Passing it on · ${state.to}` : `Listening · ${state.to}`;
    const lines = [{ text: head, role: "label", color: C.teal }];
    if (state.words) lines.push({ text: `“${clip(state.words, 140)}”`, role: "body", color: C.ink, lines: 3 });
    this.listenMesh = chip(lines, { height: 0.03, bg: C.surface + "f2", radius: 0.3, maxWidth: 0.62, border: C.teal + "88" });
    // Over the whiteboard's glass, which draws late.
    this.listenMesh.renderOrder = 40;
    this.listenGroup.add(this.listenMesh);
    this.listenMesh.geometry.computeBoundingBox();
    this.listenLevel.position.y = this.listenMesh.geometry.boundingBox.min.y - 0.012;
    this.listenGroup.visible = true;
  }

  toast(text, seconds = 4) {
    this.toastText = text;
    if (this.toastMesh) { this.toastGroup.remove(this.toastMesh); dispose(this.toastMesh); this.toastMesh = null; }
    if (!text) return;
    this.toastMesh = chip([{ text, role: "label", color: C.ink, lines: 3 }], { height: 0.03, bg: C.surface + "ee", radius: 0.5, maxWidth: 0.7 });
    this.toastMesh.renderOrder = 40;
    this.toastShown = new Spring(0, { speed: 12 }).to(1);
    this.toastGroup.add(this.toastMesh);
    this.toastUntil = performance.now() + seconds * 1000;
    this.toastPlaced = false;
  }

  happen(list) {
    for (const h of list) {
      const room = this.rooms.get(h.room);
      switch (h.kind) {
        case "delegated":
          if (room) this.among(room, h.from, h.to, h.task, 0xe3c88f);
          break;
        case "posted":
          if (room && h.to) this.among(room, h.from, h.to, h.text, 0xfff1a6, "note");
          else if (room) this.fly(room.agentChest(h.from), room.notes.getWorldPosition(new THREE.Vector3()), { kind: "note", color: 0xfff1a6, text: h.text });
          break;
        case "reported":
          if (room) this.among(room, h.from, h.to, h.outcome, h.failed ? 0xf3c2c2 : 0xf7f6f2);
          break;
        case "lead_message": {
          const from = this.rooms.get(h.from_room);
          const to = this.rooms.get(h.to_room);
          if (from && to) this.fly(from.agentHead("lead"), to.agentHead("lead"), { kind: "plane", height: 0.5, seconds: 2.4, text: h.text });
          break;
        }
        default:
          break;
      }
    }
  }

  /**
   * Something passes between two agents of a room: near, they turn to each
   * other and the one says it, one exchange after another; far, it flies
   * over with its words on it.
   */
  among(room, from, to, text, color, kind = "card") {
    if (room.focus < 0.5) {
      this.fly(room.agentChest(from), room.agentChest(to), { kind, color, text });
      return;
    }
    const now = performance.now();
    const at = Math.max(now, (this.nextAmong ?? 0));
    this.nextAmong = Math.min(at + 1400, now + 8000);
    setTimeout(() => {
      if (!this.rooms.has(room.id)) return;
      room.converse(from, to, text, Math.min(9, 4 + String(text ?? "").length / 28));
      this.fly(room.agentChest(from), room.agentChest(to), { kind, color, seconds: 1.8, height: 0.15 });
    }, at - now);
  }

  /** The owner's words handed to an agent, as a card from them to it. */
  handTo(target, from) {
    const room = this.rooms.get(target.room);
    const to = room?.agentChest(target.agent ?? "lead");
    if (to && from) this.fly(from, to, { kind: "card", color: 0xf7f6f2, height: 0.1, seconds: 0.9 });
  }

  fly(from, to, options) {
    if (!from || !to) return;
    sound.paper(from);
    this.flyers.push(new Flyer(this.stage.parent, from, to, options));
  }

  /**
   * What a ray lands on: {kind, room, agent | approval, decision}, or
   * null. It goes through the whiteboard's glass to an agent (or an ask)
   * behind it, the place on the glass kept as `glass`.
   */
  pick(raycaster) {
    let glass = null;
    const hits = raycaster.intersectObjects(this.stage.children, true);
    for (const hit of hits) {
      // Rays pass through what is hidden (a board not shown, a tablet put away).
      let shown = true;
      for (let v = hit.object; v; v = v.parent) if (v.visible === false) { shown = false; break; }
      if (!shown) continue;
      let o = hit.object;
      while (o) {
        if (o.userData.target) break;
        o = o.parent;
      }
      if (!o) continue;
      const found = { ...o.userData.target, point: hit.point, uv: hit.uv };
      if (found.kind === "board" && found.part === "glass") glass ??= found;
      else if (!glass) return found;
      else return found.kind === "agent" || found.kind === "answer" ? { ...found, glass } : glass;
    }
    return glass;
  }

  /** The buttons a fingertip can press: [{target, object, w, h}], half as wide and high as `w` and `h`. */
  buttons() {
    const out = [];
    for (const c of [...this.dock.values(), ...Object.values(this.views), this.dismiss]) {
      if (!c.visible) continue;
      c.geometry.boundingBox ?? c.geometry.computeBoundingBox();
      out.push({ target: c.userData.target, object: c, w: c.geometry.boundingBox.max.x, h: c.geometry.boundingBox.max.y });
    }
    for (const view of this.rooms.values()) {
      if (view.focus < 0.9) continue;
      for (const c of view.asks.children) {
        for (const b of c.children) {
          if (b.userData.button) out.push({ target: b.userData.target, object: b, w: 0.11, h: 0.045 });
        }
      }
    }
    return out;
  }

  /** Where a room's agent stands (for the voice's position), world space. */
  where(room, agent = "lead") {
    return this.rooms.get(room)?.agentHead(agent) ?? null;
  }

  /** The agent called over, as {room, agent}, or null. */
  visiting() {
    const v = this.visitor;
    return v && v.phase !== "returning" ? { room: v.room, agent: v.view.id } : null;
  }

  /**
   * Call `target`'s agent ({room, agent}: null for the lead) over: its pod
   * leaves its room and flies to the owner, `eye` (world) facing them.
   */
  callOver(target, eye) {
    const roomView = this.rooms.get(target.room);
    const view = roomView?.agents.get(target.agent ?? "lead");
    if (!view) return false;
    if (this.visitor?.view === view && this.visitor.phase !== "returning") return true;
    if (this.visitor) this.sendBack();
    // Out of its room into the owner's space, as it stands.
    this.stage.attach(view.group);
    view.visit = true;
    view.peek.flying = true;
    view.talk = null;
    this.visitor = {
      room: target.room, view, roomView, phase: "going", t: 0, seconds: 2.4,
      from: view.group.position.clone(), fromScale: view.group.scale.x, fromYaw: view.group.rotation.y,
      quiet: 0,
    };
    this.aimVisitor(eye);
    sound.open(view.group.getWorldPosition(new THREE.Vector3()));
    return true;
  }

  /** Where the visitor stops: in front of the owner, its eyes a little below theirs. */
  aimVisitor(eye) {
    const v = this.visitor;
    const local = this.stage.worldToLocal(eye.clone());
    const ahead = new THREE.Vector3(local.x, 0, local.z);
    // Toward the owner's front, the way they face; one of the council in
    // front of them steps forward from its own seat, so it hides no other.
    let forward = this._forward ?? new THREE.Vector3(0, 0, -1);
    if (v.roomView.focus > 0.5) {
      const seatAt = this.stage.worldToLocal(v.roomView.group.localToWorld(v.view.home.position.clone())).setY(0).sub(ahead);
      if (seatAt.lengthSq() > 0.25) forward = seatAt.normalize();
    }
    const to = ahead.clone().addScaledVector(forward, 1.15);
    // Clear of the console (where it stands, with its screen).
    const pod = { x: to.x, z: to.z, r: POD_R };
    apart([{ x: local.x, z: local.z, r: OWNER_R, still: true }, ...(this.fixtures ?? []).map((f) => ({ ...f, still: true })), pod], 30);
    to.set(pod.x, 0, pod.z);
    // Its head sits about 0.62 m over its root.
    to.y = Math.max(0.1, local.y - 0.62 - 0.12);
    v.to = to;
    v.eye = local;
  }

  /** The visitor goes back to its room and its desk. */
  sendBack() {
    const v = this.visitor;
    if (!v || v.phase === "returning") return;
    v.roomView.group.attach(v.view.group);
    v.phase = "returning";
    v.t = 0;
    v.seconds = 2.2;
    v.from = v.view.group.position.clone();
    v.fromScale = v.view.group.scale.x;
    v.fromYaw = v.view.group.rotation.y;
    v.view.peek.flying = true;
  }

  stepVisitor(dt, camera) {
    // The way the owner faces, flat, in the stage's space.
    this._forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.getWorldQuaternion(new THREE.Quaternion()))
      .transformDirection(new THREE.Matrix4().copy(this.stage.matrixWorld).invert()).setY(0);
    if (this._forward.lengthSq() < 1e-6) this._forward.set(0, 0, -1);
    this._forward.normalize();
    const v = this.visitor;
    this.dismiss.visible = !!v && v.phase === "here";
    if (!v) return;
    const g = v.view.group;
    v.t += dt;
    const k = Math.min(1, v.t / v.seconds);
    const e = k * k * (3 - 2 * k);
    const arc = (from, to, lift) => {
      const mid = from.clone().lerp(to, 0.5);
      mid.y = Math.max(from.y, to.y) + lift;
      // A curve through the air: up out of its place, over, and down.
      return from.clone().multiplyScalar((1 - e) * (1 - e)).addScaledVector(mid, 2 * e * (1 - e)).addScaledVector(to, e * e);
    };
    const turnTo = (yaw) => {
      let d = yaw - g.rotation.y;
      d = Math.atan2(Math.sin(d), Math.cos(d));
      g.rotation.y += d * Math.min(1, dt * 4);
    };
    if (v.phase === "going" || v.phase === "here") {
      if (v.phase === "here") {
        g.position.lerp(v.to, Math.min(1, dt * 2));
      } else {
        g.position.copy(arc(v.from, v.to, 0.7));
        g.scale.setScalar(v.fromScale + (1 - v.fromScale) * e);
      }
      // Facing the owner; on the way, facing where it flies.
      const look = v.phase === "here" || k > 0.6 ? v.eye : v.to;
      turnTo(Math.atan2(look.x - g.position.x, look.z - g.position.z));
      if (v.phase === "going" && k >= 1) {
        v.phase = "here";
        v.view.peek.flying = false;
        v.view.peek.wave = Math.max(v.view.peek.wave, 1.2);
      }
      if (v.phase === "here") {
        // Beside it, at the owner's right, low: in view and in reach.
        const right = new THREE.Vector3(-this._forward.z, 0, this._forward.x);
        const at = g.position.clone().addScaledVector(right, 0.5).add(new THREE.Vector3(0, 0.3, 0));
        this.dismiss.position.copy(at);
        billboard(this.dismiss, camera);
        this.dismiss.scale.setScalar(this.attend.hovered?.kind === "dismiss" ? 1.08 : 1);
      }
    } else {
      const home = v.view.home;
      g.position.copy(arc(v.from, home.position, 0.7 / Math.max(0.05, v.roomView.group.scale.x)));
      g.scale.setScalar(v.fromScale + (home.scale - v.fromScale) * e);
      g.rotation.y = v.fromYaw + Math.atan2(Math.sin(home.yaw - v.fromYaw), Math.cos(home.yaw - v.fromYaw)) * e;
      if (k >= 1) {
        g.position.copy(home.position);
        g.rotation.y = home.yaw;
        g.scale.setScalar(home.scale);
        v.view.visit = false;
        v.view.peek.flying = false;
        this.visitor = null;
      }
    }
  }

  /**
   * What the view switch offers: null (none: the deck entered alone, or no
   * headset), "room" (in the owner's room: offer the deck) or "deck" (on the
   * deck of a session that can see the room: offer the room).
   */
  setViewSwitch(mode) {
    this.viewMode = mode;
  }

  update(t, dt, camera) {
    this.eye = this.stage.worldToLocal(new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld));
    const here = this.visitor?.phase === "here" ? [this.visitor.view.group.getWorldPosition(new THREE.Vector3())] : [];
    for (const view of this.rooms.values()) {
      view.keepClear = view.focusTarget ? here : [];
      view.update(t, dt, camera, this.attend, this.world);
    }
    this.stepVisitor(dt, camera);
    for (const [to, c] of Object.entries(this.views)) {
      c.visible = this.viewMode !== null && this.viewMode !== to && !this.attend.board;
    }
    const close = this.focused && (this.rooms.get(this.focused)?.focus ?? 0) > 0.6;
    const backShown = this.backShown.to(close ? 1 : 0).step(dt);
    this.back.visible = backShown > 0.02 && !this.attend.board;
    this.back.material.opacity = backShown;
    this.placeDock(camera, dt);
    this.flyers = this.flyers.filter((f) => {
      const going = f.update(dt, camera);
      if (!going) f.dispose();
      return going;
    });
    // In front of the whiteboard's glass, when that is up.
    const near = this.attend.board ? 0.42 : 1;
    // What the owner says follows their gaze lazily, a little below it.
    if (this.listenGroup.visible) {
      const want = new THREE.Vector3(0, -0.16, -1.0).multiplyScalar(near).applyMatrix4(camera.matrixWorld);
      this.listenGroup.scale.setScalar(near);
      if (!this.listenPlaced) { this.listenGroup.position.copy(want); this.listenGroup.quaternion.copy(camera.quaternion); this.listenPlaced = true; }
      this.listenGroup.position.lerp(want, Math.min(1, dt * 3));
      this.listenGroup.quaternion.slerp(camera.quaternion, Math.min(1, dt * 3));
      const level = this.listenState?.phase === "listening" ? Math.min(1, (this.listenState.level ?? 0) * 3) : 0.15 + 0.1 * Math.sin(t * 6);
      this.listenLevel.scale.x = THREE.MathUtils.lerp(this.listenLevel.scale.x, 0.04 + 0.3 * level, Math.min(1, dt * 12));
    }
    // The toast follows the owner's gaze lazily, low in their view.
    if (this.toastMesh) {
      if (performance.now() > this.toastUntil) this.toast(null);
      else {
        const want = new THREE.Vector3(0, -0.28, -1.2).multiplyScalar(near).applyMatrix4(camera.matrixWorld);
        this.toastGroup.scale.setScalar(near);
        if (!this.toastPlaced) { this.toastGroup.position.copy(want); this.toastPlaced = true; }
        this.toastGroup.position.lerp(want, Math.min(1, dt * 2.5));
        // It rises a little as it appears and fades as it goes.
        const shown = this.toastShown.step(dt);
        const left = this.toastUntil - performance.now();
        this.toastMesh.material.opacity = Math.min(shown, left / 400);
        this.toastMesh.position.y = (1 - shown) * -0.02;
        this.toastGroup.quaternion.slerp(camera.quaternion, Math.min(1, dt * 3));
      }
    }
  }
}

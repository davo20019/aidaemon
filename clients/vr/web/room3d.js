// The room in three.js. Each conversation is a small oak-and-brass plinth
// on a stand around the owner, its agents (each a Peek) on it; brought
// close it grows to life size on the floor in front of them, with its
// glass board of sticky notes, a plant and a table. What happens between
// agents is shown as things passing between them: a paper card handed to a
// team member, a sticky note put on the board, a report handed back, a
// paper plane between rooms. Approvals are a card the agent holds out with
// two real buttons. What is said appears in bubbles over whoever says it.
// Drawing only: what the room holds comes from the Rust model
// (aidaemon_client_core::room) as JSON.

import * as THREE from "three";
import { Peek } from "./peek.js";
import { surfaces } from "./world.js";
import { C, Spring, canvasTexture, chip, roundRect, setType, sound, wrapText } from "./ui.js";

// Amber is for "needs you" alone.
const AMBER = 0xffb547;
const TEAL = 0x45d2bf;

// Overview: plinths on stands around the owner; focus: one room life size.
const TABLE_Y = 0.92;
const TABLE_SPREAD = 0.62;
const POD_SCALE = 0.13;
const FOCUS_DISTANCE = 2.6;
const PLINTH_R = 1.6;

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
function readable(object, eye, base = 1) {
  object.getWorldPosition(_at);
  const parent = object.parent ? object.parent.getWorldScale(_scale).x : 1;
  object.scale.setScalar(base * Math.max(1, _at.distanceTo(eye) / READ_AT) / Math.max(parent, 1e-3));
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
      this.tagline.add(tag);
    }
  }

  /** What it says (or what is said to it), over its head for a while. */
  say(text, who, seconds) {
    if (this.bubble) { this.group.remove(this.bubble); dispose(this.bubble); this.bubble = null; }
    if (!text) return;
    const you = who === "you";
    // The agent's words on warm ivory; the owner's own in teal.
    this.bubble = chip([{ text, role: "body", color: you ? "#062b26" : C.ivoryInk, lines: 5 }], {
      height: 0.046,
      bg: you ? C.teal : C.ivory,
      tail: "bottom",
      radius: 0.42,
      maxWidth: 0.72,
    });
    this.bubble.position.y = 1.22;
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
      readable(this.tagline, ctx.eye);
      for (const c of this.tagline.children) c.material.opacity = shown;
      this.tagline.position.y = 0.76 + (this.tagRaise ?? 0) + (1 - shown) * 0.03;
    }
    if (this.bubble) {
      // It fades in its last moments, then goes.
      const left = this.bubbleUntil - performance.now();
      if (left < -60) this.say(null);
      else {
        billboard(this.bubble, camera);
        readable(this.bubble, ctx.eye, Math.max(0.01, this.pop.step(ctx.dt)));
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
    this.group.add(this.top, rim, inlay);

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
    const stem = solid(geo("stem", () => new THREE.CylinderGeometry(0.03, 0.1, TABLE_Y - 0.012, 32, 1, true).translate(0, (TABLE_Y - 0.012) / 2, 0)), s.beam);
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
      const lines = [{ text: clip(room.name, 40), role: "heading", color: room.needs_you ? C.amberInk : C.ink }];
      if (glance) lines.push({ text: glance, role: "caption", color: room.needs_you ? C.amberInk : postureColor(g.posture) });
      const sign = chip(lines, {
        height: 0.034,
        bg: room.needs_you ? C.amber : C.surface + "e8",
        radius: glance ? 0.32 : 0.5,
      });
      sign.userData.target = { kind: "room", room: room.id };
      this.title.add(sign);
      // The beacon floats over the sign, however tall it is.
      sign.geometry.computeBoundingBox();
      this.signTop = sign.geometry.boundingBox.max.y;
    }
    this.needs = room.needs_you;
    this.live = room.live;

    // Agents: the lead at the back, its team either side in front of it,
    // never between it and the owner.
    const seen = new Set();
    const members = room.agents.filter((a) => !a.lead);
    room.agents.forEach((agent) => {
      seen.add(agent.id);
      let view = this.agents.get(agent.id);
      if (!view) {
        view = new AgentView(room.id, agent);
        this.agents.set(agent.id, view);
        this.group.add(view.group);
      } else view.set(agent);
      // Where it works; a visiting agent comes back to it (Room3D.callOver).
      const home = view.home ??= { position: new THREE.Vector3(), yaw: 0 };
      const placed = view.group;
      if (view.visit) view.group = new THREE.Object3D();
      if (agent.lead) view.group.position.set(0, 0, -0.45);
      else {
        const i = members.indexOf(agent);
        const side = i % 2 === 0 ? -1 : 1;
        // Around the lead, far enough apart for their bowls.
        const a = side * (44 + 36 * Math.floor(i / 2)) * (Math.PI / 180);
        view.group.position.set(Math.sin(a) * 1.12, 0, -0.45 + Math.cos(a) * 1.12 * 0.75);
        // A row farther back carries its tag higher, clear of the row before.
        view.tagRaise = 0.2 * Math.floor(i / 2);
      }
      // Each faces the owner's side of the room.
      view.group.rotation.set(0, Math.atan2(-view.group.position.x, 3 - view.group.position.z), 0);
      home.position.copy(view.group.position);
      home.yaw = view.group.rotation.y;
      view.group = placed;
    });
    for (const [id, view] of this.agents) {
      if (!seen.has(id)) { this.group.remove(view.group); view.dispose(); this.agents.delete(id); }
    }

    // Waiting: a dotted thread from the one who waits to whom it waits on.
    this.links.children.slice().forEach((c) => { this.links.remove(c); dispose(c); });
    for (const agent of room.agents) {
      const to = agent.waits_on && this.agents.get(agent.waits_on);
      const from = this.agents.get(agent.id);
      if (!to || !from) continue;
      const a = from.group.position.clone().setY(0.95);
      const b = to.group.position.clone().setY(0.95);
      const mid = a.clone().lerp(b, 0.5).setY(1.15);
      const points = new THREE.QuadraticBezierCurve3(a, mid, b).getPoints(24);
      const line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(points),
        new THREE.LineDashedMaterial({ color: 0x8c93a3, dashSize: 0.05, gapSize: 0.04, transparent: true, opacity: 0.9 }),
      );
      line.computeLineDistances();
      this.links.add(line);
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
    const at = holder ? holder.group.position : new THREE.Vector3();
    // Held out at chest height, below its face, tipped up to the owner;
    // when the room comes close it is handed over, to arm's reach.
    cardGroup.position.set(at.x, 0.62 + i * 0.4, at.z + 0.4);
    cardGroup.rotation.x = -0.5;
    cardGroup.userData.held = cardGroup.position.clone();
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
    return this.group.localToWorld(new THREE.Vector3(0, 0.6, -0.3));
  }

  update(t, dt, camera, attend, world) {
    this.focus += (this.focusTarget - this.focus) * Math.min(1, dt * 3.2);
    const f = this.focus < 0.001 ? 0 : this.focus > 0.999 ? 1 : this.focus;
    // Ease: it lifts off its stand, comes over and settles on the floor.
    const e = f * f * (3 - 2 * f);
    this.away += (this.awayTarget - this.away) * Math.min(1, dt * 2.6);
    const w = this.away * this.away * (3 - 2 * this.away);
    const home = new THREE.Vector3(this.place.x * TABLE_SPREAD, TABLE_Y, this.place.z * TABLE_SPREAD);
    // Aside: the same order around the owner, but at their sides and back,
    // clear of the room in front (0 is straight ahead).
    const ahead = Math.atan2(home.x, -home.z);
    const turned = Math.sign(ahead || 1) * (THREE.MathUtils.degToRad(78) + Math.abs(ahead) * (102 / 180));
    const aside = new THREE.Vector3(Math.sin(turned) * 3.2, TABLE_Y, -Math.cos(turned) * 3.2);
    const table = home.lerp(aside, w);
    const near = new THREE.Vector3(0, 0, -FOCUS_DISTANCE);
    this.group.position.lerpVectors(table, near, e);
    this.group.position.y += Math.sin(e * Math.PI) * 0.25;
    const pointed = attend.hovered && (attend.hovered.kind === "room" || attend.hovered.kind === "agent") && attend.hovered.room === this.id;
    const lift = this.hoverLift.to(pointed && e < 0.5 ? 1 : 0).step(dt);
    this.group.position.y += lift * 0.035 * (1 - e);
    this.group.scale.setScalar(POD_SCALE + (1 - POD_SCALE) * e);
    this.group.rotation.y = this.yaw * (1 - e);
    this.stand.position.copy(table).setY(0);
    this.stand.visible = e < 0.98;
    this.stand.scale.set(1, Math.max(0.001, 1 - e), 1);
    this.title.position.copy(table).add(new THREE.Vector3(0, 0.38, 0)).lerp(this.group.position.clone().add(new THREE.Vector3(0, 2.6, -1.3)), e);
    this.title.visible = e < 0.95 || this.needs;
    billboard(this.title, camera);
    readable(this.title, new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld));
    if (this.beacon) {
      this.beacon.position.set(0.0, (this.signTop ?? 0.02) + 0.05 + 0.01 * Math.sin(t * 4), 0);
    }
    const near1 = e > 0.5;
    this.board.visible = e > 0.3;
    this.top.receiveShadow = near1;
    this.inlayMaterial.color.setHex(this.needs ? AMBER : TEAL);
    this.inlayMaterial.opacity = Math.max(lift * 0.8, this.needs ? 0.7 + 0.25 * Math.sin(t * 4) : this.live ? 0.35 + 0.15 * Math.sin(t * 2) : 0);

    const eye = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
    const greet = this.greet;
    this.greet = false;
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
      const other = agent.waits_on ? this.agents.get(agent.waits_on) : agent.posture === "delegating" ? [...this.agents.values()].find((v) => v !== view) : null;
      view.update({
        t, dt, eye, attention,
        voice: attend.voice, mic: attend.mic, mouth: attend.mouth,
        focused: near,
        lookAt: other ? other.peek.headTop() : null,
        greet: greet && agent.lead,
      }, camera, near && (attention === "gazed" || attention === null || attention === "listening"));
    }
    const flat = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.getWorldQuaternion(new THREE.Quaternion())).setY(0);
    if (flat.lengthSq() < 1e-6) flat.set(0, 0, -1);
    flat.normalize();
    for (const c of this.asks.children) {
      // Handed over: within reach, below the owner's eyes, smaller than
      // it is held, so the agent who asks stays in view over it.
      const reach = eye.clone().addScaledVector(flat, 0.6).add(new THREE.Vector3(0, -0.44 + c.userData.order * 0.24, 0));
      const want = c.userData.held.clone().lerp(this.group.worldToLocal(reach.clone()), e);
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
    if (near1 && world) world.aim(this.center());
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
    this.back.position.set(-0.62, 1.12, -0.9);
    this.back.visible = false;
    this.backShown = new Spring(0, { speed: 10 });
    this.stage.add(this.back);
    // Entered in the owner's own room (passthrough), a switch to the deck
    // and back: always within reach, low at their left.
    this.views = {};
    for (const [to, text] of [["deck", "Enter the deck"], ["room", "See your room"]]) {
      const c = chip([{ text, role: "label", color: C.ink }], { height: 0.03, bg: C.surface + "f0", radius: 0.5, border: C.line });
      c.userData.target = { kind: "view", to };
      c.position.set(-0.62, 0.98, -0.9);
      c.visible = false;
      this.views[to] = c;
      this.stage.add(c);
    }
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
    this.listenLevel.renderOrder = 11;
    this.listenGroup.add(this.listenLevel);
    scene.add(this.listenGroup);
    this.listenMesh = null;
    this.listenKey = "";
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
  }

  setFocus(room) {
    if (room && room !== this.focused) {
      const view = this.rooms.get(room);
      if (view) view.greet = true;
      sound.focus();
    }
    this.focused = room;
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
          if (room) this.fly(room.agentChest(h.from), room.agentChest(h.to), { kind: "card", color: 0xe3c88f, text: h.task });
          break;
        case "posted":
          if (room) {
            const to = h.to ? room.agentChest(h.to) : room.notes.getWorldPosition(new THREE.Vector3());
            this.fly(room.agentChest(h.from), to, { kind: "note", color: 0xfff1a6, text: h.text });
          }
          break;
        case "reported":
          if (room) this.fly(room.agentChest(h.from), room.agentChest(h.to), { kind: "card", color: h.failed ? 0xf3c2c2 : 0xf7f6f2, text: h.outcome });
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

  /** What a ray lands on: {kind, room, agent | approval, decision}, or null. */
  pick(raycaster) {
    const hits = raycaster.intersectObjects(this.stage.children, true);
    for (const hit of hits) {
      // Rays pass through what is hidden (a board not shown, a tablet put away).
      let shown = true;
      for (let v = hit.object; v; v = v.parent) if (v.visible === false) { shown = false; break; }
      if (!shown) continue;
      let o = hit.object;
      while (o) {
        if (o.userData.target) return { ...o.userData.target, point: hit.point, uv: hit.uv };
        o = o.parent;
      }
    }
    return null;
  }

  /** The buttons a fingertip can press: [{target, world position}]. */
  buttons() {
    const out = [];
    for (const view of this.rooms.values()) {
      if (view.focus < 0.9) continue;
      for (const c of view.asks.children) {
        for (const b of c.children) {
          if (b.userData.button) out.push({ target: b.userData.target, object: b });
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
    // Toward the owner's front: from where they stand, the way they face.
    const forward = this._forward ?? new THREE.Vector3(0, 0, -1);
    const to = ahead.clone().addScaledVector(forward, 1.05);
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
      g.scale.setScalar(v.fromScale + (1 - v.fromScale) * e);
      g.rotation.y = v.fromYaw + Math.atan2(Math.sin(home.yaw - v.fromYaw), Math.cos(home.yaw - v.fromYaw)) * e;
      if (k >= 1) {
        g.position.copy(home.position);
        g.rotation.y = home.yaw;
        g.scale.setScalar(1);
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
    for (const view of this.rooms.values()) view.update(t, dt, camera, this.attend, this.world);
    this.stepVisitor(dt, camera);
    for (const [to, c] of Object.entries(this.views)) {
      c.visible = this.viewMode !== null && this.viewMode !== to;
      if (c.visible) {
        billboard(c, camera);
        c.scale.setScalar(this.attend.hovered?.kind === "view" ? 1.08 : 1);
      }
    }
    const close = this.focused && (this.rooms.get(this.focused)?.focus ?? 0) > 0.6;
    const backShown = this.backShown.to(close ? 1 : 0).step(dt);
    this.back.visible = backShown > 0.02;
    if (this.back.visible) {
      billboard(this.back, camera);
      const pointed = this.attend.hovered?.kind === "back";
      this.back.material.opacity = backShown;
      this.back.scale.setScalar(pointed ? 1.08 : 1);
    }
    this.flyers = this.flyers.filter((f) => {
      const going = f.update(dt, camera);
      if (!going) f.dispose();
      return going;
    });
    // What the owner says follows their gaze lazily, a little below it.
    if (this.listenGroup.visible) {
      const want = new THREE.Vector3(0, -0.16, -1.0).applyMatrix4(camera.matrixWorld);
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
        const want = new THREE.Vector3(0, -0.28, -1.2).applyMatrix4(camera.matrixWorld);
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

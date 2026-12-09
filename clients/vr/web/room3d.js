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

// Amber is for "needs you" alone.
const AMBER = 0xffb547;
const TEAL = 0x46d3c0;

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

const FONT = `-apple-system, "Segoe UI", Roboto, "Helvetica Neue", sans-serif`;
const HAND = `"Marker Felt", "Bradley Hand", "Segoe Print", "Comic Sans MS", cursive`;

/** Rounded-rectangle canvas text, as a plane `height` metres per line. */
function card(text, {
  height = 0.05, color = "#1b1d22", bg = "rgba(250,250,247,0.96)", bold = false, font = FONT, maxWidth = 0, pad = 0.6, radius = 0.42,
  border = null, tail = null,
} = {}) {
  const px = 64;
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  const f = `${bold ? "600 " : ""}${px}px ${font}`;
  ctx.font = f;
  const lines = String(text).split("\n");
  const textWidth = Math.max(1, ...lines.map((l) => ctx.measureText(l).width));
  const w = Math.ceil((maxWidth ? Math.max(textWidth, maxWidth * px) : textWidth) + px * pad * 2);
  const lineH = px * 1.28;
  const tailH = tail ? px * 0.55 : 0;
  const h = Math.ceil(lineH * lines.length + px * pad * 1.2);
  canvas.width = w;
  canvas.height = h + tailH;
  ctx.font = f;
  if (bg) {
    ctx.fillStyle = bg;
    ctx.beginPath();
    ctx.roundRect(2, 2, w - 4, h - 4, px * radius);
    if (tail) {
      const x = tail === "left" ? w * 0.22 : w * 0.5;
      ctx.moveTo(x - px * 0.35, h - 4);
      ctx.lineTo(x, h + tailH - 4);
      ctx.lineTo(x + px * 0.35, h - 4);
    }
    ctx.fill();
    if (border) {
      ctx.strokeStyle = border;
      ctx.lineWidth = 5;
      ctx.beginPath();
      ctx.roundRect(4, 4, w - 8, h - 8, px * radius);
      ctx.stroke();
    }
  }
  ctx.fillStyle = color;
  ctx.textBaseline = "middle";
  ctx.textAlign = "center";
  lines.forEach((line, i) => ctx.fillText(line, w / 2, px * pad * 0.6 + lineH * (i + 0.5)));
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  const worldH = (height / lineH) * canvas.height;
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry((worldH * canvas.width) / canvas.height, worldH),
    new THREE.MeshBasicMaterial({ map: texture, transparent: true, depthWrite: false, toneMapped: false }),
  );
  if (tail) mesh.geometry.translate(0, worldH / 2, 0);
  mesh.userData.text = text;
  return mesh;
}

function dispose(object) {
  object.traverse((o) => {
    if (o.userData.shared) return;
    o.geometry?.dispose();
    const m = o.material;
    if (m && !o.userData.sharedMaterial) (Array.isArray(m) ? m : [m]).forEach((mm) => { mm.map?.dispose(); mm.dispose(); });
  });
}

function clip(text, n) {
  text = String(text ?? "");
  return text.length > n ? text.slice(0, n - 1) + "…" : text;
}

function wrap(text, n, maxLines) {
  const words = String(text ?? "").split(/\s+/);
  const lines = [];
  let line = "";
  for (const w of words) {
    if ((line + " " + w).trim().length > n && line) { lines.push(line); line = w; } else line = (line + " " + w).trim();
  }
  if (line) lines.push(line);
  if (lines.length > maxLines) {
    lines.length = maxLines;
    lines[maxLines - 1] = clip(lines[maxLines - 1], n - 1) + "…";
  }
  return lines.join("\n");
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
function solid(geometry, material) {
  const mesh = new THREE.Mesh(geometry, material);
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
      geo("agentHit", () => new THREE.CylinderGeometry(0.34, 0.34, 1.35, 12).translate(0, 0.66, 0)),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    hit.userData.target = { kind: "agent", room, agent: agent.id };
    hit.userData.shared = true;
    this.group.add(hit);
    this.tagline = new THREE.Group();
    this.tagline.position.y = 1.3;
    this.group.add(this.tagline);
    this.bubble = null;
    this.bubbleUntil = 0;
    this.set(agent);
  }

  set(agent) {
    this.agent = agent;
    this.peek.set(agent);
    const key = `${agent.name}|${agent.posture}|${agent.doing}|${agent.lead}`;
    if (key !== this.key) {
      this.key = key;
      this.tagline.children.slice().forEach((c) => { this.tagline.remove(c); dispose(c); });
      const name = card(agent.name, { height: 0.06, bold: true, bg: "rgba(22,23,26,0.82)", color: "#f3f1ea" });
      name.position.y = 0.06;
      const words = agent.doing ? `${WORDS[agent.posture]} · ${clip(agent.doing, 40)}` : WORDS[agent.posture];
      const doing = card(words, {
        height: 0.038,
        bg: agent.posture === "needs_you" ? "rgba(255,181,71,0.95)" : "rgba(22,23,26,0.62)",
        color: agent.posture === "needs_you" ? "#1a1206" : "#d9dce3",
      });
      doing.position.y = -0.015;
      this.tagline.add(name, doing);
    }
  }

  /** What it says (or what is said to it), over its head for a while. */
  say(text, who, seconds) {
    if (this.bubble) { this.group.remove(this.bubble); dispose(this.bubble); this.bubble = null; }
    if (!text) return;
    const you = who === "you";
    this.bubble = card(wrap(text, 34, 5), {
      height: 0.058,
      bg: you ? "rgba(70,211,192,0.96)" : "rgba(252,252,250,0.97)",
      color: you ? "#08211d" : "#16171a",
      tail: "center",
      radius: 0.5,
    });
    this.bubble.position.y = 1.2;
    this.group.add(this.bubble);
    this.bubbleUntil = performance.now() + seconds * 1000;
  }

  update(ctx, camera, showTag) {
    this.peek.update(ctx);
    this.tagline.visible = showTag && !this.bubble;
    if (this.tagline.visible) billboard(this.tagline, camera);
    if (this.bubble) {
      if (performance.now() > this.bubbleUntil) this.say(null);
      else billboard(this.bubble, camera);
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
  g.fillStyle = "#23262c";
  g.font = `600 30px ${FONT}`;
  g.fillText(clip(author, 22), 26, 52);
  g.font = `34px ${HAND}`;
  wrap(text, 20, 7).split("\n").forEach((line, i) => g.fillText(line, 26, 110 + i * 40));
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

/** A conversation's plinth: its floor, agents, board, props and asks. */
class RoomView {
  constructor(room, world) {
    this.id = room.id;
    this.world = world;
    const s = surfaces();
    this.group = new THREE.Group();
    this.group.name = `room:${room.id}`;
    // Oak top with a brass edge.
    this.top = new THREE.Mesh(geo("plinth", () => new THREE.CylinderGeometry(PLINTH_R, PLINTH_R * 0.985, 0.08, 72).translate(0, -0.04, 0)), s.oak);
    this.top.userData.shared = true;
    this.top.userData.sharedMaterial = true;
    this.top.receiveShadow = true;
    this.top.userData.target = { kind: "room", room: room.id };
    const rim = solid(geo("rim", () => new THREE.TorusGeometry(PLINTH_R, 0.022, 10, 96).rotateX(-Math.PI / 2)), s.brass);
    // The state inlay: teal while it works, amber when it needs the owner.
    this.inlayMaterial = new THREE.MeshBasicMaterial({ color: TEAL, transparent: true, opacity: 0, toneMapped: false });
    const inlay = new THREE.Mesh(geo("inlay", () => new THREE.RingGeometry(PLINTH_R - 0.09, PLINTH_R - 0.05, 96).rotateX(-Math.PI / 2).translate(0, 0.002, 0)), this.inlayMaterial);
    inlay.userData.shared = true;
    this.group.add(this.top, rim, inlay);

    // The board: frosted glass on black steel legs, at the back.
    this.board = new THREE.Group();
    this.board.position.set(0, 0, -1.32);
    const panel = solid(geo("panel", () => new THREE.BoxGeometry(1.7, 0.95, 0.018).translate(0, 1.5, 0)), s.frost);
    panel.castShadow = true;
    for (const x of [-0.8, 0.8]) {
      const leg = solid(geo("leg", () => new THREE.CylinderGeometry(0.014, 0.014, 2.0, 12).translate(0, 1.0, -0.02)), s.blackSteel);
      leg.position.x = x;
      this.board.add(leg);
    }
    this.notes = new THREE.Group();
    this.notes.position.set(0, 1.5, 0.012);
    this.board.add(panel, this.notes);
    this.group.add(this.board);

    this.agents = new Map();
    this.links = new THREE.Group();
    this.asks = new THREE.Group();
    this.group.add(this.links, this.asks);
    this.props = null;
    this.place = new THREE.Vector3();
    this.yaw = 0;
    this.focus = 0;
    this.focusTarget = 0;
    // While another room is close, this one steps aside (out of its way).
    this.away = 0;
    this.awayTarget = 0;
    this.greet = false;

    // Its stand and its name live on the stage (they do not grow with it).
    this.stand = new THREE.Group();
    const stem = solid(geo("stem", () => new THREE.CylinderGeometry(0.011, 0.011, TABLE_Y - 0.012, 16).translate(0, (TABLE_Y - 0.012) / 2, 0)), s.brass);
    const base = solid(geo("base", () => new THREE.CylinderGeometry(0.09, 0.1, 0.014, 40).translate(0, 0.007, 0)), s.blackSteel);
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
    if (room.name !== this.nameText || room.needs_you !== this.nameNeeds) {
      this.nameText = room.name;
      this.nameNeeds = room.needs_you;
      this.title.children.slice().forEach((c) => { this.title.remove(c); dispose(c); });
      const sign = card(clip(room.name, 38), {
        height: 0.028, bold: true,
        bg: room.needs_you ? "rgba(255,181,71,0.96)" : "rgba(22,23,26,0.8)",
        color: room.needs_you ? "#1a1206" : "#f3f1ea",
      });
      sign.userData.target = { kind: "room", room: room.id };
      this.title.add(sign);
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
      if (agent.lead) view.group.position.set(0, 0, -0.45);
      else {
        const i = members.indexOf(agent);
        const side = i % 2 === 0 ? -1 : 1;
        const a = side * (40 + 32 * Math.floor(i / 2)) * (Math.PI / 180);
        view.group.position.set(Math.sin(a) * 1.05, 0, -0.45 + Math.cos(a) * 1.05 * 0.55);
      }
      // Each faces the owner's side of the room.
      view.group.rotation.set(0, Math.atan2(-view.group.position.x, 3 - view.group.position.z), 0);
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
      room.board.slice(-4).forEach((n, i) => {
        const author = `${names[n.from] ?? n.from}${n.to ? " → " + (names[n.to] ?? n.to) : ""}`;
        const note = new THREE.Mesh(
          geo("note", () => new THREE.PlaneGeometry(0.34, 0.34)),
          new THREE.MeshStandardMaterial({ map: stickyNote(n.text, NOTES[i % NOTES.length], author), roughness: 0.9 }),
        );
        note.userData.shared = true;
        note.position.set(-0.6 + i * 0.4, 0.02 * Math.sin(i * 2.3), 0);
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
      this.beacon = card("!", { height: 0.05, bold: true, bg: "rgba(255,181,71,0.98)", color: "#1a1206", radius: 0.9, pad: 0.45 });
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
      geo("askBand", () => new THREE.BoxGeometry(0.56, 0.05, 0.013).translate(0, 0.155, 0.001)),
      new THREE.MeshStandardMaterial({ color: AMBER, roughness: 0.5, emissive: AMBER, emissiveIntensity: 0.25 }),
    );
    band.userData.shared = true;
    const title = card("Needs your OK", { height: 0.026, bold: true, bg: null, color: "#1a1206" });
    title.position.set(0, 0.155, 0.009);
    const words = card(wrap(ask.summary, 34, 3), { height: 0.03, bg: null, color: "#1b1d22" });
    words.position.set(0, 0.05, 0.008);
    cardGroup.add(slab, band, title, words);
    if (!ask.choices) {
      const answers = ask.options.filter((o) => o === "approve_once" || o === "deny");
      answers.forEach((decision, k) => {
        const approve = decision !== "deny";
        const button = new THREE.Group();
        const cap = new THREE.Mesh(
          geo("button", () => new THREE.BoxGeometry(0.2, 0.075, 0.028).translate(0, 0, 0.014)),
          new THREE.MeshPhysicalMaterial({ color: approve ? AMBER : 0x2a2d33, roughness: 0.4, clearcoat: 0.6 }),
        );
        cap.userData.shared = true;
        cap.castShadow = true;
        const text = card(approve ? "Approve" : "Deny", { height: 0.03, bold: true, bg: null, color: approve ? "#1a1206" : "#f3f1ea" });
        text.position.z = 0.029;
        button.add(cap, text);
        button.position.set((k - (answers.length - 1) / 2) * 0.24, -0.1, 0.006);
        button.userData.target = { kind: "answer", approval: ask.id, decision, room: this.id };
        button.userData.button = true;
        cardGroup.add(button);
      });
    } else {
      const note = card("Answer it in the app", { height: 0.026, bg: null, color: "#4a4f59" });
      note.position.set(0, -0.1, 0.008);
      cardGroup.add(note);
    }
    // A steel clip at the top, as a real clipboard.
    const clipBar = solid(geo("clip", () => new THREE.BoxGeometry(0.12, 0.03, 0.02).translate(0, 0.185, 0.01)), s.steel);
    cardGroup.add(clipBar);
    return cardGroup;
  }

  /** Lazily add the plant and table when the room first comes close. */
  furnish() {
    if (this.props || !this.world?.props.plant) return;
    this.props = new THREE.Group();
    const plant = this.world.prop("plant");
    plant.position.set(-1.2, 0, -0.95);
    plant.scale.setScalar(2.2);
    const table = this.world.prop("table");
    table.position.set(1.12, 0, -0.78);
    table.rotation.y = -0.5;
    this.props.add(plant, table);
    this.props.traverse((o) => { o.userData.shared = true; o.userData.sharedMaterial = true; });
    this.group.add(this.props);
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
    this.group.scale.setScalar(POD_SCALE + (1 - POD_SCALE) * e);
    this.group.rotation.y = this.yaw * (1 - e);
    this.stand.position.copy(table).setY(0);
    this.stand.visible = e < 0.98;
    this.stand.scale.set(1, Math.max(0.001, 1 - e), 1);
    this.title.position.copy(table).add(new THREE.Vector3(0, 0.38, 0)).lerp(this.group.position.clone().add(new THREE.Vector3(0, 2.6, -1.3)), e);
    this.title.visible = e < 0.95 || this.needs;
    billboard(this.title, camera);
    if (this.beacon) {
      this.beacon.position.set(0.0, 0.07 + 0.01 * Math.sin(t * 4), 0);
    }
    const near1 = e > 0.5;
    if (near1) this.furnish();
    if (this.props) this.props.visible = e > 0.3;
    this.board.visible = e > 0.3;
    this.top.receiveShadow = near1;
    this.inlayMaterial.color.setHex(this.needs ? AMBER : TEAL);
    this.inlayMaterial.opacity = this.needs ? 0.7 + 0.25 * Math.sin(t * 4) : this.live ? 0.35 + 0.15 * Math.sin(t * 2) : 0;

    const eye = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
    const greet = this.greet;
    this.greet = false;
    for (const view of this.agents.values()) {
      view.peek.setDetail(near1);
      view.peek.setShadows(near1);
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
        voice: attend.voice, mic: attend.mic,
        focused: near1,
        lookAt: other ? other.peek.headTop() : null,
        greet: greet && agent.lead,
      }, camera, near1 && (attention === "gazed" || attention === null || attention === "listening"));
    }
    const flat = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.getWorldQuaternion(new THREE.Quaternion())).setY(0);
    if (flat.lengthSq() < 1e-6) flat.set(0, 0, -1);
    flat.normalize();
    for (const c of this.asks.children) {
      // Handed over: in front of the owner, a little below their eyes.
      const reach = eye.clone().addScaledVector(flat, 0.55).add(new THREE.Vector3(0, -0.36 + c.userData.order * 0.3, 0));
      const want = c.userData.held.clone().lerp(this.group.worldToLocal(reach.clone()), e);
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
      const words = card(clip(text, 40), { height: 0.026, bg: "rgba(22,23,26,0.78)", color: "#f3f1ea" });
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
    this.flyers = [];
    this.focused = null;
    this.data = { rooms: [], asks: [] };
    this.attend = {};
    // A note to the owner that floats where they look (status, errors).
    this.toastGroup = new THREE.Group();
    scene.add(this.toastGroup);
    this.toastMesh = null;
    this.toastUntil = 0;
  }

  set(data) {
    this.data = data;
    const seen = new Set();
    for (const room of data.rooms) {
      seen.add(room.id);
      let view = this.rooms.get(room.id);
      const asks = data.asks.filter((a) => a.room === room.id);
      if (!view) {
        view = new RoomView(room, this.world);
        this.rooms.set(room.id, view);
        this.stage.add(view.group, view.stand, view.title);
      }
      view.set(room, asks);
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
  toast(text, seconds = 4) {
    if (this.toastMesh) { this.toastGroup.remove(this.toastMesh); dispose(this.toastMesh); this.toastMesh = null; }
    if (!text) return;
    this.toastMesh = card(wrap(text, 46, 3), { height: 0.032, bg: "rgba(22,23,26,0.86)", color: "#f3f1ea" });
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
        if (o.userData.target) return { ...o.userData.target, point: hit.point };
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

  update(t, dt, camera) {
    for (const view of this.rooms.values()) view.update(t, dt, camera, this.attend, this.world);
    this.flyers = this.flyers.filter((f) => {
      const going = f.update(dt, camera);
      if (!going) f.dispose();
      return going;
    });
    // The toast follows the owner's gaze lazily, low in their view.
    if (this.toastMesh) {
      if (performance.now() > this.toastUntil) this.toast(null);
      else {
        const want = new THREE.Vector3(0, -0.28, -1.2).applyMatrix4(camera.matrixWorld);
        if (!this.toastPlaced) { this.toastGroup.position.copy(want); this.toastPlaced = true; }
        this.toastGroup.position.lerp(want, Math.min(1, dt * 2.5));
        this.toastGroup.quaternion.slerp(camera.quaternion, Math.min(1, dt * 3));
      }
    }
  }
}

// The room in three.js: each conversation a pod at its spot, its agents
// (one face for all), what they do (posture), who waits on whom (a dotted
// line), the board on its wall, approvals as amber cards, and what happens
// between them (cards and posts flying, reports going back to the lead,
// messages travelling between rooms). Drawing only: what the room holds
// comes from the Rust model (aidaemon_client_core::room) as JSON.

import * as THREE from "three";

// Amber is for "needs you" alone.
const AMBER = 0xffb547;
const POSTURE = {
  idle: { color: 0x6b7280, pulse: 0 },
  thinking: { color: 0x7aa7ff, pulse: 1.2 },
  reading: { color: 0x5ec8e5, pulse: 0.8 },
  searching: { color: 0x5ec8e5, pulse: 1.6 },
  writing: { color: 0x8fe3a8, pulse: 2.2 },
  running: { color: 0xc39bff, pulse: 2.6 },
  delegating: { color: 0xa6b8ff, pulse: 1.4 },
  waiting: { color: 0x7d8597, pulse: 0.4 },
  queued: { color: 0x4b5263, pulse: 0 },
  needs_you: { color: AMBER, pulse: 3 },
  done: { color: 0x8fe3a8, pulse: 0 },
  failed: { color: 0xff6b6b, pulse: 0 },
  stopped: { color: 0x6b7280, pulse: 0 },
};
const WORDS = {
  idle: "idle", thinking: "thinking", reading: "reading", searching: "searching",
  writing: "writing", running: "running", delegating: "handing out work", waiting: "waiting",
  queued: "queued", needs_you: "needs you", done: "done", failed: "failed", stopped: "stopped",
};

// Overview: pods on a table around the owner; focus: one room life size.
const TABLE_Y = 0.82;
const TABLE_SPREAD = 0.62;
const POD_SCALE = 0.13;
const FOCUS_DISTANCE = 2.8;

/** A text label on a plane, sized in metres by its height. */
function label(text, { height = 0.12, color = "#e8eaf0", bg = "rgba(20,24,34,0.86)", width = 0, bold = false } = {}) {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  const px = 48;
  const font = `${bold ? "600 " : ""}${px}px -apple-system, Segoe UI, Roboto, sans-serif`;
  ctx.font = font;
  const lines = String(text).split("\n");
  const textWidth = Math.max(...lines.map((l) => ctx.measureText(l).width));
  canvas.width = Math.ceil(width ? width * (px / height) * lines.length : textWidth + px);
  canvas.height = Math.ceil(px * 1.3 * lines.length + px * 0.3);
  ctx.font = font;
  if (bg) {
    ctx.fillStyle = bg;
    const r = px * 0.35;
    ctx.beginPath();
    ctx.roundRect(0, 0, canvas.width, canvas.height, r);
    ctx.fill();
  }
  ctx.fillStyle = color;
  ctx.textBaseline = "middle";
  ctx.textAlign = "center";
  lines.forEach((line, i) => ctx.fillText(line, canvas.width / 2, px * 0.8 + i * px * 1.3));
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  const h = height * lines.length * 1.1;
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry((h * canvas.width) / canvas.height, h),
    new THREE.MeshBasicMaterial({ map: texture, transparent: true, depthWrite: false }),
  );
  mesh.userData.text = text;
  return mesh;
}

function dispose(object) {
  object.traverse((o) => {
    o.geometry?.dispose();
    const m = o.material;
    if (m) (Array.isArray(m) ? m : [m]).forEach((mm) => { mm.map?.dispose(); mm.dispose(); });
  });
}

function clip(text, n) {
  text = String(text ?? "");
  return text.length > n ? text.slice(0, n - 1) + "…" : text;
}

/** Wrap text to lines of at most `n` characters. */
function wrap(text, n, maxLines) {
  const words = String(text ?? "").split(/\s+/);
  const lines = [];
  let line = "";
  for (const w of words) {
    if ((line + " " + w).trim().length > n && line) {
      lines.push(line);
      line = w;
    } else line = (line + " " + w).trim();
  }
  if (line) lines.push(line);
  if (lines.length > maxLines) {
    lines.length = maxLines;
    lines[maxLines - 1] = clip(lines[maxLines - 1], n - 1) + "…";
  }
  return lines.join("\n");
}

/** One agent: the same face for all, its posture in its ring and pose. */
class AgentView {
  constructor(room, agent) {
    this.room = room;
    this.id = agent.id;
    this.group = new THREE.Group();
    this.group.name = `agent:${room}:${agent.id}`;
    const target = { kind: "agent", room, agent: agent.id };

    const skin = new THREE.MeshStandardMaterial({ color: 0xd9dce6, roughness: 0.45, metalness: 0.1 });
    this.bodyMaterial = new THREE.MeshStandardMaterial({ color: 0x2a3042, roughness: 0.6 });
    const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.17, 0.55, 6, 16), this.bodyMaterial);
    body.position.y = 0.55;
    this.head = new THREE.Group();
    this.head.position.y = 1.22;
    const skull = new THREE.Mesh(new THREE.SphereGeometry(0.16, 32, 20), skin);
    // The face every agent shares: a visor with two eyes.
    const visor = new THREE.Mesh(
      new THREE.SphereGeometry(1, 32, 16),
      new THREE.MeshStandardMaterial({ color: 0x11141c, roughness: 0.2, metalness: 0.4 }),
    );
    visor.scale.set(0.125, 0.05, 0.06);
    visor.position.set(0, 0.012, 0.11);
    this.eyeMaterial = new THREE.MeshBasicMaterial({ color: 0x9cc2ff });
    const eyeGeo = new THREE.SphereGeometry(0.018, 12, 8);
    for (const x of [-0.05, 0.05]) {
      const eye = new THREE.Mesh(eyeGeo, this.eyeMaterial);
      eye.position.set(x, 0.012, 0.168);
      this.head.add(eye);
    }
    this.head.add(skull, visor);
    this.ringMaterial = new THREE.MeshBasicMaterial({ color: 0x6b7280, transparent: true, opacity: 0.9 });
    this.ring = new THREE.Mesh(new THREE.TorusGeometry(0.3, 0.018, 8, 48), this.ringMaterial);
    this.ring.rotation.x = -Math.PI / 2;
    this.ring.position.y = 0.02;
    // What a hand or the eyes land on: the whole figure.
    const hit = new THREE.Mesh(
      new THREE.CylinderGeometry(0.32, 0.32, 1.5, 12),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    hit.position.y = 0.75;
    hit.userData.target = target;
    this.group.add(body, this.head, this.ring, hit);
    this.labels = new THREE.Group();
    this.labels.position.y = 1.55;
    this.group.add(this.labels);
    this.posture = null;
    this.phase = Math.random() * 10;
    this.set(agent);
  }

  set(agent) {
    this.agent = agent;
    const key = `${agent.name}|${agent.posture}|${agent.doing}|${agent.lead}`;
    if (key !== this.key) {
      this.key = key;
      this.labels.children.slice().forEach((c) => { this.labels.remove(c); dispose(c); });
      const name = label(agent.name, { height: 0.075, bold: true, bg: agent.lead ? "rgba(40,52,84,0.9)" : undefined });
      name.position.y = 0.11;
      const words = agent.doing ? `${WORDS[agent.posture]} · ${clip(agent.doing, 46)}` : WORDS[agent.posture];
      const doing = label(words, {
        height: 0.05,
        color: agent.posture === "needs_you" ? "#ffcf87" : "#b9c0d0",
      });
      this.labels.add(name, doing);
    }
    const look = POSTURE[agent.posture] ?? POSTURE.idle;
    this.ringMaterial.color.setHex(look.color);
    this.eyeMaterial.color.setHex(agent.posture === "needs_you" ? AMBER : 0x9cc2ff);
    this.bodyMaterial.color.setHex(agent.lead ? 0x34406a : 0x2a3042);
    this.posture = agent.posture;
  }

  update(t, camera) {
    const look = POSTURE[this.posture] ?? POSTURE.idle;
    const p = this.phase + t;
    const live = look.pulse > 0;
    this.ring.scale.setScalar(live ? 1 + 0.07 * Math.sin(p * look.pulse * 2) : 1);
    this.ringMaterial.opacity = ["done", "stopped", "idle"].includes(this.posture) ? 0.45 : 0.95;
    // Postures by pose: reading looks down, thinking tilts, waiting droops,
    // writing and running nod, delegating turns to its team.
    const head = this.head.rotation;
    head.set(0, 0, 0);
    switch (this.posture) {
      case "reading": head.x = 0.35 + 0.04 * Math.sin(p * 2); break;
      case "searching": head.y = 0.35 * Math.sin(p * 1.3); head.x = 0.15; break;
      case "thinking": head.z = 0.12 * Math.sin(p * 0.8); head.x = -0.1; break;
      case "writing": case "running": head.x = 0.25 + 0.08 * Math.sin(p * 6); break;
      case "delegating": head.y = 0.5 * Math.sin(p * 0.9); break;
      case "waiting": case "queued": head.x = 0.2; break;
      case "needs_you": head.x = -0.15 + 0.05 * Math.sin(p * 3); break;
      default: break;
    }
    // Labels face whoever looks.
    if (camera) this.labels.quaternion.copy(camera.quaternion).premultiply(this.group.parent.getWorldQuaternion(new THREE.Quaternion()).invert());
  }

  /** Where a thing handed to it lands, in world space. */
  chest() {
    return this.group.localToWorld(new THREE.Vector3(0, 1.0, 0));
  }

  dispose() { dispose(this.group); }
}

/** A conversation's pod: its floor, name, wall, agents and waits. */
class RoomView {
  constructor(room) {
    this.id = room.id;
    this.group = new THREE.Group();
    this.group.name = `room:${room.id}`;
    this.floorMaterial = new THREE.MeshStandardMaterial({ color: 0x1b2030, roughness: 0.9, transparent: true, opacity: 0.92 });
    const floor = new THREE.Mesh(new THREE.CylinderGeometry(1.6, 1.6, 0.06, 48), this.floorMaterial);
    floor.position.y = -0.03;
    floor.userData.target = { kind: "room", room: room.id };
    this.edgeMaterial = new THREE.MeshBasicMaterial({ color: 0x3a4466 });
    const edge = new THREE.Mesh(new THREE.TorusGeometry(1.6, 0.025, 8, 96), this.edgeMaterial);
    edge.rotation.x = -Math.PI / 2;
    this.wall = new THREE.Group();
    this.wall.position.set(0, 1.85, -1.45);
    this.group.add(floor, edge, this.wall);
    this.agents = new Map();
    this.links = new THREE.Group();
    this.group.add(this.links);
    this.asks = new THREE.Group();
    this.group.add(this.asks);
    this.place = new THREE.Vector3();
    this.yaw = 0;
    this.focus = 0;
    this.focusTarget = 0;
    this.set(room, []);
  }

  set(room, asks) {
    this.room = room;
    const words = `${room.name}`;
    if (words !== this.nameText) {
      this.nameText = words;
      if (this.name) { this.group.remove(this.name); dispose(this.name); }
      this.name = label(clip(words, 40), { height: 0.16, bold: true });
      this.name.position.set(0, 2.55, -1.45);
      this.name.userData.target = { kind: "room", room: room.id };
      this.group.add(this.name);
    }
    this.edgeMaterial.color.setHex(room.needs_you ? AMBER : room.live ? 0x5b74c9 : 0x3a4466);
    // Agents: the lead at the back, its team in an arc in front of it.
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
      if (agent.lead) view.group.position.set(0, 0, -0.55);
      else {
        // Its team to either side in front of it, never between it and
        // the owner: left, right, left, right, each further round.
        const i = members.indexOf(agent);
        const side = i % 2 === 0 ? -1 : 1;
        const a = side * (38 + 34 * Math.floor(i / 2)) * (Math.PI / 180);
        view.group.position.set(Math.sin(a) * 1.2, 0, -0.55 + Math.cos(a) * 1.2);
      }
      view.group.rotation.set(0, Math.atan2(-view.group.position.x, 3 - view.group.position.z), 0);
    });
    for (const [id, view] of this.agents) {
      if (!seen.has(id)) { this.group.remove(view.group); view.dispose(); this.agents.delete(id); }
    }
    // Waiting: a dotted line from the one who waits to whom it waits on.
    this.links.children.slice().forEach((c) => { this.links.remove(c); dispose(c); });
    for (const agent of room.agents) {
      const to = agent.waits_on && this.agents.get(agent.waits_on);
      const from = this.agents.get(agent.id);
      if (!to || !from) continue;
      const geo = new THREE.BufferGeometry().setFromPoints([
        from.group.position.clone().setY(0.9),
        to.group.position.clone().setY(0.9),
      ]);
      const line = new THREE.Line(geo, new THREE.LineDashedMaterial({ color: 0x9aa1b2, dashSize: 0.06, gapSize: 0.05 }));
      line.computeLineDistances();
      this.links.add(line);
    }
    // The board: its latest posts on the wall.
    const boardKey = JSON.stringify(room.board);
    if (boardKey !== this.boardKey) {
      this.boardKey = boardKey;
      this.wall.children.slice().forEach((c) => { this.wall.remove(c); dispose(c); });
      if (room.board.length) {
        const names = Object.fromEntries(room.agents.map((a) => [a.id, a.name]));
        const text = room.board
          .map((n) => `${names[n.from] ?? n.from}${n.to ? " → " + (names[n.to] ?? n.to) : ""}: ${clip(n.text, 60)}`)
          .join("\n");
        const board = label(text, { height: 0.06, bg: "rgba(14,17,26,0.92)", color: "#cfd5e3" });
        this.wall.add(board);
      }
    }
    // Approvals: an amber card over the agent that asked, with answers.
    const askKey = JSON.stringify(asks.map((a) => [a.id, a.summary, a.options]));
    if (askKey !== this.askKey) {
      this.askKey = askKey;
      this.asks.children.slice().forEach((c) => { this.asks.remove(c); dispose(c); });
      asks.forEach((ask, i) => {
        const card = new THREE.Group();
        card.name = `ask:${ask.id}`;
        const view = this.agents.get(ask.agent) ?? this.agents.get("lead");
        const at = view ? view.group.position : new THREE.Vector3();
        card.position.set(at.x, 2.05 + i * 0.5, at.z + 0.2);
        const words = label(wrap(ask.summary, 38, 3), { height: 0.06, bg: "rgba(60,42,10,0.95)", color: "#ffe1b0" });
        words.position.y = 0.12;
        card.add(words);
        if (!ask.choices) {
          const answers = ask.options.filter((o) => o === "approve_once" || o === "deny");
          answers.forEach((decision, k) => {
            const button = label(decision === "deny" ? "Deny" : "Approve", {
              height: 0.07, bold: true,
              bg: decision === "deny" ? "rgba(70,40,40,0.95)" : "rgba(255,181,71,0.95)",
              color: decision === "deny" ? "#ffd0d0" : "#1a1206",
            });
            button.position.set((k - (answers.length - 1) / 2) * 0.32, -0.08, 0.01);
            button.userData.target = { kind: "answer", approval: ask.id, decision, room: room.id };
            card.add(button);
          });
        } else {
          const note = label("Answer it in the app", { height: 0.05 });
          note.position.y = -0.08;
          card.add(note);
        }
        this.asks.add(card);
      });
    }
  }

  agentChest(id) {
    return (this.agents.get(id) ?? this.agents.get("lead"))?.chest();
  }

  center() {
    return this.group.localToWorld(new THREE.Vector3(0, 1.0, -0.3));
  }

  update(t, dt, camera) {
    this.focus += (this.focusTarget - this.focus) * Math.min(1, dt * 4);
    // Between its place on the table and life size in front of the owner.
    const f = this.focus;
    const table = new THREE.Vector3(this.place.x * TABLE_SPREAD, TABLE_Y, this.place.z * TABLE_SPREAD);
    const near = new THREE.Vector3(0, 0, -FOCUS_DISTANCE);
    this.group.position.lerpVectors(table, near, f);
    this.group.scale.setScalar(POD_SCALE + (1 - POD_SCALE) * f);
    this.group.rotation.y = this.yaw * (1 - f);
    this.floorMaterial.opacity = 0.92;
    for (const view of this.agents.values()) view.update(t, camera);
    for (const card of this.asks.children) {
      card.quaternion.copy(camera.quaternion).premultiply(this.group.getWorldQuaternion(new THREE.Quaternion()).invert());
    }
  }

  dispose() { dispose(this.group); }
}

/** Something flying from one place to another (a task card, a post, a report). */
class Flyer {
  constructor(parent, from, to, { color, text, height = 0.25, seconds = 1.4 }) {
    this.parent = parent;
    this.from = from.clone();
    this.to = to.clone();
    this.mid = from.clone().lerp(to, 0.5);
    this.mid.y += height + from.distanceTo(to) * 0.25;
    this.mesh = new THREE.Group();
    const card = new THREE.Mesh(
      new THREE.PlaneGeometry(0.14, 0.09),
      new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide }),
    );
    this.mesh.add(card);
    if (text) {
      const words = label(clip(text, 40), { height: 0.035 });
      words.position.y = 0.08;
      this.mesh.add(words);
    }
    this.trail = new THREE.Mesh(
      new THREE.SphereGeometry(0.02, 8, 6),
      new THREE.MeshBasicMaterial({ color }),
    );
    this.mesh.add(this.trail);
    this.mesh.scale.setScalar(Math.max(0.35, from.distanceTo(to) / 2.5));
    parent.add(this.mesh);
    this.t = 0;
    this.seconds = seconds;
  }

  update(dt, camera) {
    this.t += dt / this.seconds;
    const s = Math.min(1, this.t);
    const a = this.from.clone().lerp(this.mid, s);
    const b = this.mid.clone().lerp(this.to, s);
    this.mesh.position.copy(a.lerp(b, s));
    this.mesh.quaternion.copy(camera.quaternion);
    return this.t < 1.15;
  }

  dispose() { this.parent.remove(this.mesh); dispose(this.mesh); }
}

export class Room3D {
  constructor(scene) {
    this.stage = new THREE.Group();
    this.stage.name = "stage";
    scene.add(this.stage);
    // The table the pods stand on.
    const table = new THREE.Mesh(
      new THREE.RingGeometry(1.15, 2.9, 96, 1, Math.PI * 0.02, Math.PI * 0.96),
      new THREE.MeshStandardMaterial({ color: 0x151a26, roughness: 0.95, side: THREE.DoubleSide, transparent: true, opacity: 0.85 }),
    );
    table.rotation.x = -Math.PI / 2;
    table.rotation.z = Math.PI;
    table.position.y = TABLE_Y - 0.01;
    this.stage.add(table);
    this.rooms = new Map();
    this.flyers = [];
    this.focused = null;
    this.data = { rooms: [], asks: [] };
  }

  /** Make the room what the model says. */
  set(data) {
    this.data = data;
    const seen = new Set();
    for (const room of data.rooms) {
      seen.add(room.id);
      let view = this.rooms.get(room.id);
      const asks = data.asks.filter((a) => a.room === room.id);
      if (!view) {
        view = new RoomView(room);
        this.rooms.set(room.id, view);
        this.stage.add(view.group);
      }
      view.set(room, asks);
      view.place.set(room.place.x, 0, room.place.z);
      view.yaw = room.place.yaw;
    }
    for (const [id, view] of this.rooms) {
      if (!seen.has(id)) { this.stage.remove(view.group); view.dispose(); this.rooms.delete(id); }
    }
    if (this.focused && !this.rooms.has(this.focused)) this.setFocus(null);
  }

  setFocus(room) {
    this.focused = room;
    for (const [id, view] of this.rooms) view.focusTarget = id === room ? 1 : 0;
  }

  /** Show what happened. */
  happen(list) {
    for (const h of list) {
      const room = this.rooms.get(h.room);
      switch (h.kind) {
        case "delegated":
          if (room) this.fly(room.agentChest(h.from), room.agentChest(h.to), { color: 0xa6b8ff, text: h.task });
          break;
        case "posted":
          if (room) {
            const to = h.to ? room.agentChest(h.to) : room.wall.getWorldPosition(new THREE.Vector3());
            this.fly(room.agentChest(h.from), to, { color: 0xe8eaf0, text: h.text });
          }
          break;
        case "reported":
          if (room) this.fly(room.agentChest(h.from), room.agentChest(h.to), { color: h.failed ? 0xff6b6b : 0x8fe3a8, text: h.outcome });
          break;
        case "lead_message": {
          const from = this.rooms.get(h.from_room);
          const to = this.rooms.get(h.to_room);
          if (from && to) this.fly(from.agentChest("lead"), to.agentChest("lead"), { color: 0x7aa7ff, height: 0.6, seconds: 2.2, text: h.text });
          break;
        }
        default:
          break;
      }
    }
  }

  fly(from, to, options) {
    if (!from || !to) return;
    this.flyers.push(new Flyer(this.stage.parent, from, to, options));
  }

  /** What a ray lands on: {kind, room, agent | approval, decision}, or null. */
  pick(raycaster) {
    const hits = raycaster.intersectObjects(this.stage.children, true);
    for (const hit of hits) {
      let o = hit.object;
      while (o) {
        if (o.userData.target) return { ...o.userData.target, point: hit.point };
        o = o.parent;
      }
    }
    return null;
  }

  /** Where a room's agent stands (for the voice's position), world space. */
  where(room, agent = "lead") {
    return this.rooms.get(room)?.agentChest(agent) ?? null;
  }

  update(t, dt, camera) {
    for (const view of this.rooms.values()) view.update(t, dt, camera);
    this.flyers = this.flyers.filter((f) => {
      const going = f.update(dt, camera);
      if (!going) f.dispose();
      return going;
    });
  }
}

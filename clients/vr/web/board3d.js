// The whiteboard: a sheet of dark glass the owner opens within arm's reach
// and draws on with a fingertip (or a pinch held close to it, a controller
// or a mouse), the agents in view behind it, so drawing and talking with
// them are one thing (ClearBoard, Ishii and Kobayashi 1992). A hand held
// back points through the glass, at the agents. What is on it is ink.js's;
// this draws it, and says what the owner's hands do to it.

import * as THREE from "three";
import { H, Ink, NOTE_H, NOTE_W, PENS, PEN_W, ERASER_W, Steady, W, drawStroke } from "./ink.js";
import { C, Spring, canvasTexture, chip, setType, sound, wrapText } from "./ui.js";

// The ink's canvas, about what a Quest 3 resolves across the glass.
const PX = 2048;
// What a picture of it is drawn at: for an agent, and for the voice.
const PICTURE = 1536;
const GLIMPSE = 1024;
const NOTE_COLORS = { agent: "#cfe7ff", voice: "#c9f2d9" };
// A fingertip draws from this near the glass, and stops this far off it.
const TOUCH = 0.01;
const LIFT = 0.028;
// A pinch this near draws too, and a hand this near does not point.
export const NEAR = 0.15;
// Drawn after everything behind it (whose chips write no depth).
const GLASS = 30;

/** Points a stroke keeps apart (m). */
const STEP = 0.0025;
const LIVE_MAX = 1500;

function noteTexture(note) {
  const c = document.createElement("canvas");
  c.width = 528;
  c.height = 384;
  const g = c.getContext("2d");
  g.fillStyle = note.color;
  g.fillRect(0, 0, c.width, c.height);
  setType(g, "overline", "#3a3d44", 1.7);
  g.fillText(String(note.who).slice(0, 30).toUpperCase(), 24, 46);
  // As large as the words allow.
  let scale = 2;
  let lines;
  do {
    setType(g, "heading", "#1d1f24", scale);
    lines = wrapText(g, note.text, c.width - 48);
    scale -= 0.1;
  } while (lines.length * 34 * scale > 300 && scale > 0.9);
  wrapText(g, note.text, c.width - 48, Math.floor(310 / (34 * scale))).forEach((line, i) => g.fillText(line, 24, 66 + (26 + i * 36) * scale));
  return c;
}

export class Board {
  /**
   * stage: what it stands on. `onTool(id)`: the owner pressed a tool the
   * board does not see to itself ("talk", "send", "close").
   */
  constructor(stage, { onTool } = {}) {
    this.stage = stage;
    this.onTool = onTool ?? (() => {});
    this.ink = new Ink();
    this.isOpen = false;
    this.pen = 0;
    this.erasing = false;
    /** Strokes being drawn, by whose hand. */
    this.live = new Map();
    this.group = new THREE.Group();
    this.group.name = "whiteboard";
    this.group.visible = false;
    stage.add(this.group);
    this.shown = new Spring(0, { speed: 11 });
    this.noteMeshes = new Map();
    this.tools = new Map();
    this.build();
  }

  build() {
    this.glass = new THREE.Mesh(
      new THREE.PlaneGeometry(W, H),
      new THREE.MeshBasicMaterial({ color: 0x071312, transparent: true, opacity: 0.5, depthWrite: false, side: THREE.DoubleSide }),
    );
    this.glass.renderOrder = GLASS;
    this.glass.userData.target = { kind: "board", part: "glass" };
    const edge = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(W + 0.006, H + 0.006)), new THREE.LineBasicMaterial({ color: C.teal, transparent: true, toneMapped: false }));
    edge.renderOrder = GLASS + 1;
    edge.raycast = () => {};
    this.edge = edge;
    this.canvas = document.createElement("canvas");
    this.canvas.width = PX;
    this.canvas.height = Math.round((PX * H) / W);
    this.g = this.canvas.getContext("2d");
    this.texture = canvasTexture(this.canvas);
    this.texture.generateMipmaps = false;
    this.texture.minFilter = THREE.LinearFilter;
    this.sheet = new THREE.Mesh(new THREE.PlaneGeometry(W, H), new THREE.MeshBasicMaterial({ map: this.texture, transparent: true, depthWrite: false, toneMapped: false }));
    this.sheet.position.z = 0.001;
    this.sheet.renderOrder = GLASS + 1;
    this.sheet.raycast = () => {};
    this.notes = new THREE.Group();
    this.notes.position.z = 0.003;
    this.lines = new THREE.Group();
    this.lines.position.z = 0.002;
    this.hint = chip([
      { text: "Draw with a fingertip", role: "title", color: C.ink },
      { text: "Point through the glass at an agent to talk with it", role: "label", color: C.ink2 },
    ], { height: 0.04, bg: null, shadow: false });
    this.hint.renderOrder = GLASS + 1;
    this.hint.raycast = () => {};
    this.hint.position.z = 0.002;
    // Held by its top edge, it moves.
    this.grip = new THREE.Mesh(new THREE.CapsuleGeometry(0.007, 0.2, 4, 12).rotateZ(Math.PI / 2), new THREE.MeshBasicMaterial({ color: C.teal, transparent: true, opacity: 0.5, toneMapped: false }));
    const held = new THREE.Mesh(new THREE.PlaneGeometry(0.34, 0.06), new THREE.MeshBasicMaterial({ visible: false }));
    this.grip.add(held);
    this.grip.position.y = H / 2 + 0.04;
    held.userData.target = this.grip.userData.target = { kind: "board", part: "move" };
    // The tools, along its lower edge, tipped up to the owner.
    this.row = new THREE.Group();
    this.row.position.set(0, -H / 2 - 0.05, 0.012);
    this.row.rotation.x = -0.45;
    this.group.add(this.glass, edge, this.sheet, this.lines, this.notes, this.hint, this.grip, this.row);
    PENS.forEach((color, i) => this.addTool(`pen${i}`, this.penDot(color)));
    this.setTool("erase", "Eraser");
    this.setTool("undo", "Undo");
    this.setTool("wipe", "Wipe");
    this.setTool("close", "Put away");
    this.setTool("send", "Ask the agents");
    this.layTools();
    this.redraw();
  }

  penDot(color) {
    const dot = new THREE.Mesh(new THREE.CircleGeometry(0.019, 32), new THREE.MeshBasicMaterial({ color, toneMapped: false, transparent: true }));
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.023, 0.026, 40), new THREE.MeshBasicMaterial({ color, toneMapped: false, transparent: true }));
    const group = new THREE.Group();
    group.add(dot, ring);
    group.userData.ring = ring;
    group.userData.size = { w: 0.056, h: 0.056 };
    dot.renderOrder = ring.renderOrder = GLASS + 3;
    return group;
  }

  addTool(id, object) {
    const was = this.tools.get(id);
    if (was) { this.row.remove(was); was.traverse((o) => { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose(); }); }
    object.traverse((o) => { o.userData.target = { kind: "board", part: "tool", tool: id }; });
    this.tools.set(id, object);
    this.row.add(object);
  }

  /** A tool's chip with these words (`on`: it is at work now). */
  setTool(id, words, on = false) {
    const key = `${words}|${on}`;
    if (this.tools.get(id)?.userData.key === key) return;
    if (words === null) {
      const was = this.tools.get(id);
      if (was) { this.row.remove(was); this.tools.delete(id); this.layTools(); }
      return;
    }
    const c = chip([{ text: words, role: "label", color: on ? "#062b26" : C.ink, lines: 1 }], { height: 0.028, bg: on ? C.teal : C.surface + "f4", radius: 0.5, border: id === "send" ? C.teal : C.line, shadow: false, maxWidth: 0.34 });
    c.renderOrder = GLASS + 3;
    c.geometry.computeBoundingBox();
    const b = c.geometry.boundingBox;
    c.userData.size = { w: b.max.x - b.min.x, h: b.max.y - b.min.y };
    c.userData.key = key;
    this.addTool(id, c);
    this.layTools();
  }

  /** From the left, what the hand draws with; from the right, whom it is for. */
  layTools() {
    const gap = 0.016;
    let x = -W / 2;
    for (const id of [...PENS.map((_, i) => `pen${i}`), "erase", "undo", "wipe"]) {
      const o = this.tools.get(id);
      if (!o) continue;
      o.position.x = x + o.userData.size.w / 2;
      x += o.userData.size.w + gap;
    }
    x = W / 2;
    for (const id of ["close", "send", "talk"]) {
      const o = this.tools.get(id);
      if (!o) continue;
      o.position.x = x - o.userData.size.w / 2;
      x -= o.userData.size.w + gap;
    }
  }

  // ----- Open, put away, moved -------------------------------------------

  /** In front of an owner whose eyes are at `eye`, toward `ahead` (the stage's space). */
  open(eye, ahead, away = 0.55) {
    const flat = new THREE.Vector3(ahead.x, 0, ahead.z).normalize();
    this.group.position.copy(eye).addScaledVector(flat, away);
    this.group.position.y = THREE.MathUtils.clamp(eye.y - 0.1, 0.75, 1.75);
    this.face(eye);
    this.isOpen = true;
    this.shown.to(1);
    sound.open(this.group.getWorldPosition(new THREE.Vector3()));
  }

  close() {
    if (!this.isOpen) return;
    this.isOpen = false;
    for (const who of [...this.live.keys()]) this.end(who);
    this.shown.to(0);
    sound.close(this.group.getWorldPosition(new THREE.Vector3()));
  }

  face(eye) {
    const p = this.group.position;
    this.group.rotation.set(0, Math.atan2(eye.x - p.x, eye.z - p.z), 0);
  }

  /** Carried by its grip: `point` (world) is where the hand holds it now. */
  carry(point, eye) {
    const at = this.stage.worldToLocal(point.clone());
    at.y -= H / 2 + 0.04;
    at.y = THREE.MathUtils.clamp(at.y, 0.5, 2.2);
    this.group.position.lerp(at, 0.35);
    this.face(eye);
  }

  // ----- Drawing ----------------------------------------------------------

  /** Where a ray meets the glass, in its own plane: {x, y}, or null. */
  under(ray) {
    this.glass.updateWorldMatrix(true, false);
    const o = this.glass.worldToLocal(ray.origin.clone());
    const d = this.glass.worldToLocal(ray.origin.clone().add(ray.direction)).sub(o);
    if (Math.abs(d.z) < 1e-6) return null;
    const t = -o.z / d.z;
    if (t <= 0) return null;
    const p = o.addScaledVector(d, t);
    return { x: p.x, y: p.y };
  }

  on(x, y, margin = 0) {
    return Math.abs(x) <= W / 2 + margin && Math.abs(y) <= H / 2 + margin;
  }

  /** A hand comes down on the glass: it draws, rubs out, or takes a note. */
  begin(who, x, y) {
    if (!this.isOpen || !this.on(x, y)) return false;
    const note = this.erasing ? null : this.ink.noteAt(x, y);
    const stroke = { points: [x, y], steady: new Steady().to(x, y, 1), at: performance.now(), note, erase: this.erasing, color: PENS[this.pen] };
    if (note) Object.assign(stroke, { dx: note.x - x, dy: note.y - y, nx: note.x, ny: note.y });
    else if (!this.erasing) stroke.ribbon = this.ribbon(stroke.color);
    this.live.set(who, stroke);
    return true;
  }

  move(who, x, y) {
    const s = this.live.get(who);
    if (!s) return;
    const now = performance.now();
    const at = s.steady.to(x, y, Math.max(1, now - s.at) / 1000);
    s.at = now;
    if (s.note) {
      s.nx = at.x + s.dx;
      s.ny = at.y + s.dy;
      this.noteMeshes.get(s.note.id)?.position.set(s.nx, s.ny, 0.004);
      return;
    }
    const n = s.points.length;
    if (Math.hypot(at.x - s.points[n - 2], at.y - s.points[n - 1]) < STEP) return;
    s.points.push(at.x, at.y);
    if (s.erase) {
      // Rubbed out as the hand goes, the glass redrawn a few times a second.
      drawStroke(this.g, { kind: "erase", width: ERASER_W, points: s.points.slice(-4) }, PX / W);
      if (now - (this.rubbedAt ?? 0) > 90) { this.rubbedAt = now; this.texture.needsUpdate = true; }
    } else if (n + 2 <= LIVE_MAX * 2) this.grow(s);
    else {
      // A very long line goes down as one, and on as another.
      this.end(who);
      this.begin(who, at.x, at.y);
    }
  }

  end(who) {
    const s = this.live.get(who);
    if (!s) return;
    this.live.delete(who);
    if (s.note) {
      if (Math.hypot(s.nx - s.note.x, s.ny - s.note.y) > 0.004) this.ink.move(s.note.id, s.nx, s.ny);
      this.layNotes();
      return;
    }
    this.dropRibbon(s);
    const width = s.erase ? ERASER_W : PEN_W;
    this.ink.stroke(s.points, { color: s.color, width, erase: s.erase });
    drawStroke(this.g, { kind: s.erase ? "erase" : "stroke", color: s.color, width, points: s.points }, PX / W);
    this.texture.needsUpdate = true;
    this.hint.visible = this.ink.empty;
  }

  /** A stroke that was no stroke after all (a click at what is behind). */
  drop(who) {
    const s = this.live.get(who);
    if (!s) return;
    this.live.delete(who);
    this.dropRibbon(s);
    if (s.erase) this.redraw();
    if (s.note) this.layNotes();
  }

  dropRibbon(s) {
    if (!s.ribbon) return;
    this.lines.remove(s.ribbon);
    s.ribbon.geometry.dispose();
    s.ribbon.material.dispose();
  }

  /** The line as it is drawn: a ribbon, put on the canvas once it is whole. */
  ribbon(color) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(LIVE_MAX * 6), 3).setUsage(THREE.DynamicDrawUsage));
    const index = new Uint16Array((LIVE_MAX - 1) * 6);
    for (let i = 0; i < LIVE_MAX - 1; i++) index.set([2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 2, 2 * i + 1, 2 * i + 3], i * 6);
    g.setIndex(new THREE.BufferAttribute(index, 1));
    g.setDrawRange(0, 0);
    const mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, transparent: true, depthWrite: false, toneMapped: false }));
    mesh.frustumCulled = false;
    mesh.raycast = () => {};
    mesh.renderOrder = GLASS + 2;
    this.lines.add(mesh);
    return mesh;
  }

  grow(s) {
    const { points } = s;
    const a = s.ribbon.geometry.attributes.position;
    const count = points.length / 2;
    const side = (i) => {
      const p = Math.max(0, i - 1) * 2;
      const q = Math.min(count - 1, i + 1) * 2;
      const dx = points[q] - points[p];
      const dy = points[q + 1] - points[p + 1];
      const d = Math.hypot(dx, dy) || 1;
      const nx = (-dy / d) * (PEN_W / 2);
      const ny = (dx / d) * (PEN_W / 2);
      a.setXYZ(2 * i, points[2 * i] + nx, points[2 * i + 1] + ny, 0);
      a.setXYZ(2 * i + 1, points[2 * i] - nx, points[2 * i + 1] - ny, 0);
    };
    for (let i = Math.max(0, count - 2); i < count; i++) side(i);
    a.clearUpdateRanges();
    a.addUpdateRange(Math.max(0, count - 2) * 6, 12);
    a.needsUpdate = true;
    s.ribbon.geometry.setDrawRange(0, (count - 1) * 6);
  }

  /** The canvas again, from what is kept. */
  redraw() {
    this.g.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.ink.draw(this.g, PX);
    this.texture.needsUpdate = true;
    this.layNotes();
    this.hint.visible = this.ink.empty;
  }

  layNotes() {
    const { notes } = this.ink.now();
    for (const [id, mesh] of this.noteMeshes) {
      if (notes.some((n) => n.id === id)) continue;
      this.notes.remove(mesh);
      mesh.geometry.dispose();
      mesh.material.map.dispose();
      mesh.material.dispose();
      this.noteMeshes.delete(id);
    }
    for (const note of notes) {
      let mesh = this.noteMeshes.get(note.id);
      if (!mesh) {
        const face = noteTexture(note);
        mesh = new THREE.Mesh(new THREE.PlaneGeometry(NOTE_W, NOTE_H), new THREE.MeshBasicMaterial({ map: canvasTexture(face), transparent: true, depthWrite: false, toneMapped: false }));
        mesh.renderOrder = GLASS + 2;
        mesh.userData = { target: { kind: "board", part: "glass" }, face, text: note.text };
        mesh.scale.setScalar(0.6);
        this.noteMeshes.set(note.id, mesh);
        this.notes.add(mesh);
      }
      mesh.position.set(note.x, note.y, 0);
    }
  }

  /** A note on it: an agent's answer, or an idea of the conversation's. */
  pin(text, who, kind = "agent") {
    const id = this.ink.note(text, who, NOTE_COLORS[kind]);
    if (id === null) return false;
    this.layNotes();
    this.hint.visible = false;
    if (this.isOpen) sound.paper(this.noteMeshes.get(id).getWorldPosition(new THREE.Vector3()));
    return true;
  }

  /** A picture of it as it is now, as a JPEG's base64. */
  picture(wide = PICTURE) {
    const c = document.createElement("canvas");
    c.width = wide;
    c.height = Math.round((wide * H) / W);
    const g = c.getContext("2d");
    g.fillStyle = "#101b1a";
    g.fillRect(0, 0, c.width, c.height);
    g.drawImage(this.canvas, 0, 0, c.width, c.height);
    // What a hand is drawing at this moment.
    const k = wide / W;
    for (const s of this.live.values()) if (!s.note && !s.erase) drawStroke(g, { kind: "stroke", color: s.color, width: PEN_W, points: s.points }, k);
    for (const n of this.ink.now().notes) {
      const face = this.noteMeshes.get(n.id)?.userData.face;
      if (face) g.drawImage(face, (n.x - NOTE_W / 2 + W / 2) * k, (H / 2 - n.y - NOTE_H / 2) * k, NOTE_W * k, NOTE_H * k);
    }
    return c.toDataURL("image/jpeg", 0.85).split(",")[1];
  }

  /** For the voice: a small picture, and what names this state of it. */
  glimpse() {
    return this.picture(GLIMPSE);
  }

  get version() {
    let drawing = 0;
    for (const s of this.live.values()) drawing += s.points.length;
    return this.ink.version * 1e5 + drawing;
  }

  // ----- Hands ------------------------------------------------------------

  /** A tool pressed. */
  press(tool, at) {
    sound.press(at);
    const pen = PENS.findIndex((_, i) => tool === `pen${i}`);
    if (pen >= 0) {
      this.pen = pen;
      this.erasing = false;
    } else if (tool === "erase") this.erasing = !this.erasing;
    else if (tool === "undo") { this.ink.undo(); this.redraw(); } else if (tool === "wipe") { this.ink.wipe(); this.redraw(); } else this.onTool(tool);
    this.setTool("erase", "Eraser", this.erasing);
  }

  /**
   * A fingertip (world position) at the board: it draws where it touches
   * the glass, or while it `pinches` near it, and presses tools. `state`
   * is the hand's own memory; `who` names it. Answers whether the hand is
   * the board's now (near it: it points at nothing else).
   */
  poke(tip, state, who, pinches) {
    if (!this.isOpen || this.shown.value < 0.8) { this.let(state, who); return false; }
    for (const [id, o] of this.tools) {
      const l = o.worldToLocal(tip.clone());
      const { w, h } = o.userData.size;
      if (Math.abs(l.x) > w / 2 + 0.004 || Math.abs(l.y) > h / 2 + 0.004 || l.z > 0.06 || l.z < -0.04) continue;
      this.let(state, who);
      if (l.z < 0.01 && !state.down) {
        state.down = true;
        this.press(id, tip);
      } else if (l.z > 0.024) state.down = false;
      state.over = id;
      return true;
    }
    state.over = null;
    state.down = false;
    const l = this.glass.worldToLocal(tip.clone());
    const near = this.on(l.x, l.y, 0.03) && l.z < NEAR && l.z > -0.1;
    if (!near) { this.let(state, who); state.front = false; return false; }
    // Only what comes at it from the owner's side draws.
    if (l.z > TOUCH) state.front = true;
    const draws = this.on(l.x, l.y) && (pinches || (state.front && l.z < (state.drawing ? LIFT : TOUCH)));
    if (draws && !state.drawing) state.drawing = this.begin(who, l.x, l.y);
    else if (draws) this.move(who, l.x, l.y);
    else this.let(state, who);
    return true;
  }

  let(state, who) {
    if (!state.drawing) return;
    state.drawing = false;
    this.end(who);
  }

  /** Where a hand draws now (world), or null: the agents' eyes follow it. */
  tip() {
    for (const s of this.live.values()) {
      if (!s.note) return this.glass.localToWorld(new THREE.Vector3(s.points.at(-2), s.points.at(-1), 0));
    }
    return null;
  }

  // ----- Motion -----------------------------------------------------------

  update(t, dt, hovered, over = []) {
    const s = this.shown.step(dt);
    this.group.visible = s > 0.01;
    if (!this.group.visible) return;
    this.group.scale.setScalar(0.9 + 0.1 * s);
    this.glass.material.opacity = 0.5 * s;
    this.sheet.material.opacity = s;
    this.hint.material.opacity = s;
    this.edge.material.opacity = 0.8 * s;
    const tool = hovered?.kind === "board" && hovered.part === "tool" ? hovered.tool : null;
    const held = hovered?.kind === "board" && hovered.part === "move";
    this.grip.material.opacity = (this.carrying ? 1 : held ? 0.85 : 0.5) * s;
    for (const [id, o] of this.tools) {
      const on = id === tool || over.includes(id);
      o.scale.setScalar(THREE.MathUtils.lerp(o.scale.x, on ? 1.12 : 1, Math.min(1, dt * 16)));
      const ring = o.userData.ring;
      if (ring) ring.visible = !this.erasing && id === `pen${this.pen}`;
    }
    for (const m of this.noteMeshes.values()) {
      m.scale.setScalar(THREE.MathUtils.lerp(m.scale.x, 1, Math.min(1, dt * 9)));
      m.material.opacity = s;
    }
  }
}

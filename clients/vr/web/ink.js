// What is on the owner's whiteboard: its strokes and notes as a list of
// things done (so each can be undone, the wipe too), kept on the device,
// and drawn to a canvas. Numbers and a 2D canvas: no three.js.
//
// Places are in metres from the board's middle, right and up.

/** The board's size (m). */
export const W = 1.2;
export const H = 0.72;
/** A sticky note's. */
export const NOTE_W = 0.22;
export const NOTE_H = 0.16;

/** The pens: ivory, teal, coral, sky (amber is for "needs you" alone). */
export const PENS = ["#f3f1ea", "#45d2bf", "#ff7d6e", "#7aa7ff"];
export const PEN_W = 0.006;
export const ERASER_W = 0.06;

const KEY = "aidaemon.vr.board";
// What an undo can go back through.
const MOST = 600;
const MOST_NOTES = 12;

const mm = (v) => Math.round(v * 1e4) / 1e4;

export class Ink {
  constructor(store = globalThis.localStorage) {
    this.store = store;
    /** Counts every change: what was sent of it is named by this. */
    this.version = 0;
    this.ops = [];
    try { this.ops = JSON.parse(store?.getItem(KEY) ?? "[]"); } catch {}
    if (!Array.isArray(this.ops)) this.ops = [];
    this.next = 1 + Math.max(0, ...this.ops.map((o) => o.id ?? 0));
  }

  /** What shows now: {strokes, notes}, after the last wipe. */
  now() {
    const strokes = [];
    const notes = new Map();
    for (const op of this.ops) {
      if (op.kind === "wipe") { strokes.length = 0; notes.clear(); }
      else if (op.kind === "note") notes.set(op.id, { ...op });
      else if (op.kind === "move") {
        const note = notes.get(op.of);
        if (note) Object.assign(note, { x: op.x, y: op.y });
      } else strokes.push(op);
    }
    return { strokes, notes: [...notes.values()] };
  }

  get empty() {
    const { strokes, notes } = this.now();
    return !strokes.some((s) => s.kind === "stroke") && !notes.length;
  }

  add(op) {
    this.ops.push(op);
    if (this.ops.length > MOST) this.ops.splice(0, this.ops.length - MOST);
    this.changed();
  }

  /** A stroke drawn (or rubbed out) through `points` ([x, y, x, y, …]). */
  stroke(points, { color = PENS[0], width = PEN_W, erase = false } = {}) {
    if (points.length < 2) return;
    this.add({ kind: erase ? "erase" : "stroke", color, width, points: points.map(mm) });
  }

  /** A note with `text`, signed `who`, where there is room for it. */
  note(text, who, color) {
    text = String(text ?? "").replace(/\s+/g, " ").trim();
    if (!text) return null;
    const { notes } = this.now();
    if (notes.length >= MOST_NOTES) return null;
    const id = this.next++;
    this.add({ kind: "note", id, text: text.slice(0, 220), who, color, ...place(notes) });
    return id;
  }

  move(id, x, y) {
    x = mm(Math.max(-W / 2 + NOTE_W / 2, Math.min(W / 2 - NOTE_W / 2, x)));
    y = mm(Math.max(-H / 2 + NOTE_H / 2, Math.min(H / 2 - NOTE_H / 2, y)));
    this.add({ kind: "move", of: id, x, y });
  }

  wipe() {
    if (!this.empty || this.now().strokes.length) this.add({ kind: "wipe" });
  }

  undo() {
    if (this.ops.pop()) this.changed();
  }

  changed() {
    this.version++;
    // What shows, and nothing under the last wipe: that only undoes now.
    const last = this.ops.findLastIndex((o) => o.kind === "wipe");
    try { this.store?.setItem(KEY, JSON.stringify(this.ops.slice(last + 1))); } catch {}
  }

  /** The note at (x, y), the uppermost, or null. */
  noteAt(x, y) {
    return this.now().notes.findLast((n) => Math.abs(x - n.x) < NOTE_W / 2 && Math.abs(y - n.y) < NOTE_H / 2) ?? null;
  }

  /** Draw the strokes on `g`, whose canvas is `px` wide. */
  draw(g, px) {
    const k = px / W;
    for (const s of this.now().strokes) drawStroke(g, s, k);
  }
}

/** One stroke on `g`, `k` px a metre, its corners rounded off. */
export function drawStroke(g, { kind, color, width, points }, k) {
  const at = (i) => [(points[i] + W / 2) * k, (H / 2 - points[i + 1]) * k];
  g.save();
  g.globalCompositeOperation = kind === "erase" ? "destination-out" : "source-over";
  g.strokeStyle = g.fillStyle = kind === "erase" ? "#000" : color;
  g.lineCap = g.lineJoin = "round";
  g.lineWidth = width * k;
  g.beginPath();
  const [x0, y0] = at(0);
  if (points.length < 4) {
    g.arc(x0, y0, (width * k) / 2, 0, Math.PI * 2);
    g.fill();
  } else {
    g.moveTo(x0, y0);
    for (let i = 2; i < points.length - 2; i += 2) {
      const [x, y] = at(i);
      const [nx, ny] = at(i + 2);
      g.quadraticCurveTo(x, y, (x + nx) / 2, (y + ny) / 2);
    }
    g.lineTo(...at(points.length - 2));
    g.stroke();
  }
  g.restore();
}

/** Where the next note goes: down the right side, the left, then between. */
function place(notes) {
  const clear = 0.015;
  const right = W / 2 - NOTE_W / 2 - 0.02;
  const top = H / 2 - NOTE_H / 2 - 0.02;
  const xs = [right, -right, right - NOTE_W - clear, -right + NOTE_W + clear];
  for (const x of xs) {
    for (let y = top; y > -H / 2 + NOTE_H / 2; y -= NOTE_H + clear) {
      if (notes.every((n) => Math.abs(n.x - x) >= NOTE_W || Math.abs(n.y - y) >= NOTE_H)) return { x: mm(x), y: mm(y) };
    }
  }
  return { x: 0, y: 0 };
}

/** A hand's tremble taken out of where it points: steady when slow, close behind when fast. */
export class Steady {
  constructor() { this.x = null; }

  to(x, y, dt) {
    if (this.x === null || dt <= 0) { this.x = x; this.y = y; return this; }
    const speed = Math.hypot(x - this.x, y - this.y) / dt;
    const cutoff = 4 + 14 * speed;
    const a = 1 / (1 + 1 / (2 * Math.PI * cutoff * dt));
    this.x += (x - this.x) * a;
    this.y += (y - this.y) * a;
    return this;
  }
}

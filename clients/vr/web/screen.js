// An agent's screen: a terminal on glass that shows what it types and what
// comes back, from its typed record (`room::ScreenLine`). A command or a
// step is typed out key by key, at the agent's own pace, and each key is
// handed to its paws (`keys()`), so its hands type what appears; output and
// its agent's words show as they come, once what came before is typed.
// The screen only draws: every line is data, never instructions.
import * as THREE from "three";

const W = 768;
const COLS = 44; // mono characters a row holds
const ROWS = 6; // terminal rows under the title
const TYPED = new Set(["command", "step"]);

/** A small stable number from a string: each agent its own pace. */
function hash(text) {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return (h >>> 0) / 4294967296;
}

/** `text` in rows of `cols`, broken at spaces where it can. */
function rows(text, cols) {
  const out = [];
  let rest = text;
  while (rest.length > cols) {
    let cut = rest.lastIndexOf(" ", cols);
    if (cut < cols * 0.5) cut = cols;
    out.push(rest.slice(0, cut));
    rest = rest.slice(cut).trimStart();
  }
  out.push(rest);
  return out;
}

export class Screen {
  /** `height` over `width` of the glass; `seed` makes its pace its own. */
  constructor(aspect, seed) {
    this.canvas = document.createElement("canvas");
    this.canvas.width = W;
    this.canvas.height = Math.round(W * aspect);
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.anisotropy = 4;
    // Its own pace: 9 to 16 keys a second, each key a little uneven.
    this.cps = 9 + hash(seed) * 7;
    this.lines = []; // {kind, text, shown}
    this.title = "";
    this.accent = "#45d2bf";
    this.wait = 0.4; // until the next key or line
    this.pending = []; // keys pressed since the last keys() call
    this.dirty = true;
    this.cursorOn = true;
    this.blinkAt = 0;
    this.rand = Math.floor(hash(seed + "k") * 4294967296) >>> 0;
  }

  random() {
    // A small generator of its own (mulberry32), so two agents never keep step.
    let t = (this.rand = (this.rand + 0x6d2b79f5) >>> 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /**
   * What it shows now: a title, its lines (`room::ScreenLine`s) and, with
   * none, `fallback` words shown as they are. A line it already showed
   * keeps how far it was typed; a new one starts from its first key.
   */
  set(title, lines, fallback, accent) {
    const before = this.lines;
    const next = (lines ?? []).map((line) => ({ kind: line.kind, text: line.text, shown: 0 }));
    if (!next.length && fallback) next.push({ kind: "said", text: fallback, shown: 0 });
    // Keep what was shown of each line still there, in order.
    let from = 0;
    for (const line of next) {
      const at = before.findIndex((old, i) => i >= from && old.kind === line.kind && old.text === line.text);
      if (at >= 0) {
        line.shown = before[at].shown;
        from = at + 1;
      }
    }
    this.lines = next;
    this.title = title;
    this.accent = accent;
    this.dirty = true;
  }

  /** The line being typed or shown next, or null when all is shown. */
  current() {
    return this.lines.find((line) => line.shown < line.text.length) ?? null;
  }

  /** Whether a key is being typed now (its paws at the keys). */
  typing() {
    const line = this.current();
    return !!line && TYPED.has(line.kind);
  }

  /** Time passes: keys are typed and lines come. `drawn` false skips drawing. */
  step(dt, drawn) {
    this.wait -= dt;
    while (this.wait <= 0) {
      const line = this.current();
      if (!line) {
        this.wait = 0.25;
        break;
      }
      if (TYPED.has(line.kind)) {
        const ch = line.text[line.shown];
        line.shown += 1;
        // A key per character: the space bar for a space; a line's end
        // is its Enter, a beat later.
        this.pending.push(line.shown === line.text.length ? (line.kind === "command" ? "enter" : "key") : ch === " " ? "space" : "key");
        const base = 1 / this.cps;
        this.wait += ch === " " ? base * 1.6 : base * (0.55 + this.random() * 0.9);
        if (line.shown === line.text.length) this.wait += 0.35 + this.random() * 0.3;
      } else {
        // Output and words show a line at a time.
        line.shown = line.text.length;
        this.wait += line.kind === "output" ? 0.09 : 0.2;
      }
      this.dirty = true;
    }
    // The cursor blinks where it types, or after the last line.
    this.blinkAt -= dt;
    if (this.blinkAt <= 0) {
      this.blinkAt = 0.5;
      this.cursorOn = !this.cursorOn;
      this.dirty = true;
    }
    if (drawn && this.dirty) this.draw();
  }

  /** The keys pressed since the last call: "key", "space" or "enter". */
  keys() {
    const keys = this.pending;
    this.pending = [];
    return keys;
  }

  draw() {
    this.dirty = false;
    const c = this.canvas;
    const g = c.getContext("2d");
    const H = c.height;
    g.clearRect(0, 0, W, H);
    const tint = g.createLinearGradient(0, 0, 0, H);
    tint.addColorStop(0, "rgba(69,210,191,0.16)");
    tint.addColorStop(1, "rgba(10,30,30,0.22)");
    g.fillStyle = tint;
    g.fillRect(0, 0, W, H);
    g.strokeStyle = "rgba(127,233,218,0.55)";
    g.lineWidth = 2;
    g.strokeRect(1, 1, W - 2, H - 2);
    g.strokeStyle = "rgba(180,250,240,0.95)";
    g.lineWidth = 5;
    for (const [x, y, dx, dy] of [[3, 3, 1, 1], [W - 3, 3, -1, 1], [3, H - 3, 1, -1], [W - 3, H - 3, -1, -1]]) {
      g.beginPath(); g.moveTo(x + dx * 34, y); g.lineTo(x, y); g.lineTo(x, y + dy * 34); g.stroke();
    }
    // Title: what it is at.
    g.fillStyle = this.accent;
    g.fillRect(30, 26, 7, 32);
    g.fillStyle = "rgba(235,255,251,0.98)";
    g.font = '700 32px "Figtree", "Inter", sans-serif';
    g.fillText(this.title, 48, 53);
    // The terminal: its newest rows, as far as each line is shown.
    const drawn = [];
    let cursor = null;
    const typingLine = this.current();
    for (const line of this.lines) {
      if (line.shown === 0 && line !== typingLine) continue;
      const prompt = line.kind === "command" ? "$ " : line.kind === "step" ? "› " : "";
      const text = prompt + line.text.slice(0, line.shown);
      const broken = rows(text, COLS);
      broken.forEach((row, i) => drawn.push({ row, kind: line.kind, prompt: i === 0 ? prompt : "" }));
      if (line === typingLine && TYPED.has(line.kind)) cursor = drawn.length - 1;
      if (line.shown < line.text.length) break;
    }
    if (cursor === null && !typingLine) {
      drawn.push({ row: "$ ", kind: "command", prompt: "$ " });
      cursor = drawn.length - 1;
    }
    const first = Math.max(0, drawn.length - ROWS);
    g.font = '26px "JetBrains Mono", ui-monospace, monospace';
    const charW = g.measureText("M").width;
    const top = 104;
    const lineH = (H - top - 20) / ROWS;
    drawn.slice(first).forEach((d, i) => {
      const y = top + i * lineH;
      let x = 30;
      if (d.prompt) {
        g.fillStyle = d.kind === "command" ? "rgba(127,233,218,1)" : "rgba(180,200,255,0.95)";
        g.fillText(d.prompt, x, y);
        x += charW * d.prompt.length;
      }
      g.fillStyle = d.kind === "output" ? "rgba(170,215,205,0.82)"
        : d.kind === "said" ? "rgba(235,225,200,0.92)"
        : "rgba(235,255,251,0.98)";
      g.fillText(d.row.slice(d.prompt.length), x, y);
      if (first + i === cursor && this.cursorOn) {
        g.fillStyle = "rgba(127,233,218,0.95)";
        g.fillRect(30 + charW * d.row.length, y - 22, charW * 0.6, 26);
      }
    });
    this.texture.needsUpdate = true;
  }

  dispose() {
    this.texture.dispose();
  }
}

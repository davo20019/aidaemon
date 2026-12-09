// The room's design system: one set of fonts, colours, text, motion and
// sound for everything drawn in it, from the brand's own (Figtree for
// headings, Inter for interface text, JetBrains Mono for numbers and code;
// graphite surfaces, warm ivory, teal for what works, amber only for what
// needs the owner).
//
// Text is drawn to canvas at a high density and shown on planes, so it is
// sharp at arm's length in a headset. Motion is springs (critically damped
// unless something should feel alive), never linear tweens. Sound is a few
// soft synthesized cues, quiet enough to live with.

import * as THREE from "three";

export const C = {
  bg: "#0f1012",
  surface: "#1a1b1f",
  raised: "#23252b",
  sunken: "#131417",
  line: "#2c2e34",
  ink: "#eceef1",
  ink2: "#a7acb6",
  ink3: "#6c717b",
  ivory: "#f3f1ea",
  ivoryInk: "#16171a",
  teal: "#45d2bf",
  tealDeep: "#0b7a6e",
  amber: "#ffb547",
  amberInk: "#2a1a03",
  red: "#ff6b6b",
  blue: "#7aa7ff",
  green: "#6fd49a",
};

/** A tone (the shared model's word for how a thing reads) as a colour. */
export const TONE = {
  plain: C.ink,
  good: C.teal,
  busy: C.blue,
  warn: C.amber,
  bad: C.red,
  muted: C.ink3,
};

export const hex = (css) => new THREE.Color(css).getHex();

// Typefaces, as canvas font strings at a size (px). Fallbacks keep the
// metrics close while the brand's load.
const FACE = {
  display: `"Figtree", "Inter", system-ui, sans-serif`,
  text: `"Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`,
  mono: `"JetBrains Mono", ui-monospace, Menlo, monospace`,
};

/** The type scale: the role of a line of text, never a raw size. */
export const TYPE = {
  display: { face: "display", weight: 700, size: 46, line: 1.15, track: -0.01 },
  title: { face: "display", weight: 650, size: 34, line: 1.2, track: -0.005 },
  heading: { face: "text", weight: 600, size: 26, line: 1.3, track: 0 },
  body: { face: "text", weight: 450, size: 24, line: 1.4, track: 0 },
  label: { face: "text", weight: 550, size: 21, line: 1.3, track: 0.01 },
  caption: { face: "text", weight: 450, size: 18, line: 1.35, track: 0.01 },
  overline: { face: "text", weight: 650, size: 15, line: 1.3, track: 0.08, upper: true },
  number: { face: "mono", weight: 500, size: 30, line: 1.2, track: 0 },
};

export function font(role, scale = 1) {
  const t = TYPE[role];
  return `${t.weight} ${Math.round(t.size * scale)}px ${FACE[t.face]}`;
}

/** Load the brand's fonts (for canvas and the page); resolves when ready. */
export const fontsReady = (async () => {
  const base = new URL("assets/fonts/", document.baseURI);
  const faces = [
    ["Inter", "inter-latin.woff2", "400 700"],
    ["Inter", "inter-latin-ext.woff2", "400 700", "U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF"],
    ["Figtree", "figtree-latin.woff2", "400 800"],
    ["Figtree", "figtree-latin-ext.woff2", "400 800", "U+0100-02BA, U+1E00-1EFF, U+2C60-2C7F, U+A720-A7FF"],
    ["JetBrains Mono", "jetbrains-mono-latin.woff2", "400 700"],
  ];
  await Promise.all(faces.map(async ([family, file, weight, range]) => {
    try {
      const face = new FontFace(family, `url(${new URL(file, base).href})`, { weight, ...(range ? { unicodeRange: range } : {}) });
      document.fonts.add(await face.load());
    } catch {
      // The fallbacks are close enough.
    }
  }));
})();

/** Words cut to fit `width` px in the current canvas font, at most `max` lines. */
export function wrapText(g, text, width, max = Infinity) {
  const lines = [];
  for (const para of String(text ?? "").split("\n")) {
    let line = "";
    for (const word of para.split(/\s+/).filter(Boolean)) {
      const next = line ? `${line} ${word}` : word;
      if (g.measureText(next).width > width && line) {
        lines.push(line);
        line = word;
      } else line = next;
    }
    lines.push(line);
  }
  if (lines.length > max) {
    lines.length = max;
    let last = lines[max - 1];
    while (last && g.measureText(last + "…").width > width) last = last.slice(0, -1);
    lines[max - 1] = last.trimEnd() + "…";
  }
  return lines;
}

/** One line cut to `width` px with an ellipsis. */
export function fit(g, text, width) {
  text = String(text ?? "");
  if (g.measureText(text).width <= width) return text;
  while (text && g.measureText(text + "…").width > width) text = text.slice(0, -1);
  return text.trimEnd() + "…";
}

export function setType(g, role, color, scale = 1) {
  const t = TYPE[role];
  g.font = font(role, scale);
  g.fillStyle = color;
  if ("letterSpacing" in g) g.letterSpacing = `${(t.track * t.size * scale).toFixed(2)}px`;
}

export function roundRect(g, x, y, w, h, r) {
  g.beginPath();
  g.roundRect(x, y, w, h, Math.min(r, h / 2, w / 2));
}

/** A canvas texture with the room's settings (sRGB, mipmaps, anisotropy). */
export function canvasTexture(canvas) {
  const t = new THREE.CanvasTexture(canvas);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  t.generateMipmaps = true;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  return t;
}

// Pixels per metre of text drawn in the world: sharp at arm's length.
const DENSITY = 2600;

/**
 * A chip of text in the world: a rounded tag, a bubble, a note. `blocks` is
 * [{text, role, color}] stacked; `height` is the first block's line height
 * in metres. Options: bg, fg, radius (fraction of height), pad, maxWidth
 * (metres), tail ("bottom"), border, align.
 */
export function chip(blocks, {
  height = 0.04, bg = C.surface, radius = 0.5, pad = 0.55, maxWidth = 0.8, tail = null, border = null, align = "center", shadow = true,
} = {}) {
  blocks = (Array.isArray(blocks) ? blocks : [blocks]).map((b) => (typeof b === "string" ? { text: b } : b));
  const first = TYPE[blocks[0].role ?? "label"];
  // Canvas px per metre so the first block's line is `height` metres.
  const k = (first.size * first.line) / height;
  const scale = Math.min(2.4, DENSITY / k);
  const canvas = document.createElement("canvas");
  const g = canvas.getContext("2d");
  const padPx = first.size * scale * pad;
  const maxPx = maxWidth * k * scale - padPx * 2;
  const laid = blocks.map((b) => {
    const role = b.role ?? "label";
    setType(g, role, b.color ?? C.ink, scale);
    const t = TYPE[role];
    const text = t.upper ? String(b.text).toUpperCase() : b.text;
    const lines = wrapText(g, text, maxPx, b.lines ?? 4);
    return { ...b, role, lines, lh: t.size * t.line * scale, w: Math.max(...lines.map((l) => g.measureText(l).width)) };
  });
  const inner = Math.max(...laid.map((b) => b.w));
  const w = Math.ceil(inner + padPx * 2);
  const textH = laid.reduce((s, b) => s + b.lh * b.lines.length, 0) + (laid.length - 1) * first.size * scale * 0.15;
  const h = Math.ceil(textH + padPx * 1.1);
  const tailH = tail ? Math.round(first.size * scale * 0.5) : 0;
  const sh = shadow && bg ? Math.round(first.size * scale * 0.35) : 0;
  canvas.width = w + sh * 2;
  canvas.height = h + tailH + sh * 2;
  if (bg) {
    g.save();
    if (sh) {
      g.shadowColor = "rgba(0,0,0,0.35)";
      g.shadowBlur = sh;
      g.shadowOffsetY = sh * 0.3;
    }
    g.fillStyle = bg;
    roundRect(g, sh, sh, w, h, h * radius);
    if (tail) {
      const x = sh + w / 2;
      g.moveTo(x - tailH * 0.8, sh + h - 1);
      g.quadraticCurveTo(x - tailH * 0.1, sh + h + tailH * 0.4, x, sh + h + tailH);
      g.quadraticCurveTo(x + tailH * 0.1, sh + h + tailH * 0.4, x + tailH * 0.8, sh + h - 1);
    }
    g.fill();
    g.restore();
    if (border) {
      g.strokeStyle = border;
      g.lineWidth = Math.max(2, scale * 2);
      roundRect(g, sh + 1, sh + 1, w - 2, h - 2, h * radius);
      g.stroke();
    }
  }
  let y = sh + (h - textH) / 2;
  g.textBaseline = "middle";
  for (const b of laid) {
    setType(g, b.role, b.color ?? C.ink, scale);
    for (const line of b.lines) {
      g.textAlign = align;
      const x = align === "center" ? sh + w / 2 : sh + padPx;
      g.fillText(line, x, y + b.lh / 2);
      y += b.lh;
    }
    y += first.size * scale * 0.15;
  }
  const worldPerPx = 1 / (k * scale);
  const geometry = new THREE.PlaneGeometry(canvas.width * worldPerPx, canvas.height * worldPerPx);
  // Anchor: a tailed chip at its tail's tip, others at their centre.
  if (tail) geometry.translate(0, (canvas.height / 2 - sh) * worldPerPx, 0);
  const material = new THREE.MeshBasicMaterial({ map: canvasTexture(canvas), transparent: true, depthWrite: false, toneMapped: false });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.userData.text = blocks.map((b) => b.text).join("\n");
  mesh.renderOrder = 10;
  return mesh;
}

/**
 * A spring toward a target. Critically damped by default (no overshoot);
 * `bounce` 0..1 lets it overshoot a little, for things that should feel
 * alive (a bubble popping in, a key springing back).
 */
export class Spring {
  constructor(value = 0, { speed = 14, bounce = 0 } = {}) {
    this.value = value;
    this.target = value;
    this.velocity = 0;
    this.speed = speed;
    this.bounce = bounce;
  }

  to(target) {
    this.target = target;
    return this;
  }

  set(value) {
    this.value = this.target = value;
    this.velocity = 0;
    return this;
  }

  step(dt) {
    const w = this.speed;
    const zeta = 1 - this.bounce * 0.75;
    // Semi-implicit Euler in small steps: stable at any frame rate.
    let left = Math.min(dt, 0.1);
    while (left > 0) {
      const h = Math.min(left, 1 / 240);
      const accel = w * w * (this.target - this.value) - 2 * zeta * w * this.velocity;
      this.velocity += accel * h;
      this.value += this.velocity * h;
      left -= h;
    }
    return this.value;
  }

  get settled() {
    return Math.abs(this.target - this.value) < 1e-3 && Math.abs(this.velocity) < 1e-3;
  }
}

/** Ease for a 0..1 progress: quick out, soft landing. */
export const easeOut = (t) => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 3);

/**
 * The room's sounds: soft, short and synthesized (nothing to download).
 * Spatial when given a position, so a cue comes from what made it.
 */
class Sounds {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.volume = 0.5;
    this.last = new Map();
  }

  ensure() {
    if (!this.ctx) {
      try {
        this.ctx = new AudioContext();
        this.master = this.ctx.createGain();
        this.master.gain.value = this.volume;
        this.master.connect(this.ctx.destination);
      } catch {
        return null;
      }
    }
    if (this.ctx.state === "suspended") this.ctx.resume().catch(() => {});
    return this.ctx;
  }

  out(at) {
    if (!at || !this.listener) return this.master;
    const p = this.ctx.createPanner();
    p.panningModel = "HRTF";
    p.distanceModel = "inverse";
    p.refDistance = 0.6;
    p.positionX.value = at.x;
    p.positionY.value = at.y;
    p.positionZ.value = at.z;
    p.connect(this.master);
    return p;
  }

  /** Keep the ears where the owner's head is. */
  listen(camera) {
    if (!this.ctx) return;
    this.listener = true;
    const l = this.ctx.listener;
    const p = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
    const f = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.getWorldQuaternion(new THREE.Quaternion()));
    const u = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.getWorldQuaternion(new THREE.Quaternion()));
    if (l.positionX) {
      l.positionX.value = p.x; l.positionY.value = p.y; l.positionZ.value = p.z;
      l.forwardX.value = f.x; l.forwardY.value = f.y; l.forwardZ.value = f.z;
      l.upX.value = u.x; l.upY.value = u.y; l.upZ.value = u.z;
    }
  }

  tone(freq, { at, dur = 0.08, gain = 0.2, type = "sine", glide = null, delay = 0 } = {}) {
    const ctx = this.ensure();
    if (!ctx) return;
    const t = ctx.currentTime + delay;
    const o = ctx.createOscillator();
    const g = ctx.createGain();
    o.type = type;
    o.frequency.setValueAtTime(freq, t);
    if (glide) o.frequency.exponentialRampToValueAtTime(glide, t + dur);
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(gain, t + 0.006);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(g).connect(this.out(at));
    o.start(t);
    o.stop(t + dur + 0.02);
  }

  noise({ at, dur = 0.25, gain = 0.08, from = 600, to = 3000, delay = 0 } = {}) {
    const ctx = this.ensure();
    if (!ctx) return;
    const t = ctx.currentTime + delay;
    const buffer = ctx.createBuffer(1, Math.ceil(ctx.sampleRate * dur), ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    const f = ctx.createBiquadFilter();
    f.type = "bandpass";
    f.Q.value = 1.2;
    f.frequency.setValueAtTime(from, t);
    f.frequency.exponentialRampToValueAtTime(to, t + dur);
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(gain, t + dur * 0.3);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    src.connect(f).connect(g).connect(this.out(at));
    src.start(t);
  }

  /** At most once per `gap` seconds for `key` (hover ticks never chatter). */
  limit(key, gap) {
    const now = performance.now() / 1000;
    if (now - (this.last.get(key) ?? 0) < gap) return false;
    this.last.set(key, now);
    return true;
  }

  hover(at) { if (this.limit("hover", 0.06)) this.tone(2600, { at, dur: 0.025, gain: 0.025 }); }
  press(at) { this.tone(1400, { at, dur: 0.05, gain: 0.12, glide: 700, type: "triangle" }); }
  release(at) { this.tone(2100, { at, dur: 0.03, gain: 0.05 }); }
  on(at) { this.tone(660, { at, dur: 0.09, gain: 0.1 }); this.tone(990, { at, dur: 0.12, gain: 0.1, delay: 0.06 }); }
  off(at) { this.tone(880, { at, dur: 0.09, gain: 0.08 }); this.tone(587, { at, dur: 0.12, gain: 0.08, delay: 0.06 }); }
  open(at) { this.noise({ at, dur: 0.35, gain: 0.05, from: 300, to: 2200 }); this.tone(523, { at, dur: 0.18, gain: 0.05, delay: 0.12 }); }
  close(at) { this.noise({ at, dur: 0.28, gain: 0.04, from: 2200, to: 300 }); }
  paper(at) { this.noise({ at, dur: 0.22, gain: 0.05, from: 1800, to: 5000 }); }
  focus(at) { this.noise({ at, dur: 0.5, gain: 0.035, from: 200, to: 900 }); }
  /** Something needs the owner: a warm two-note chime, from where it is. */
  attention(at) { this.tone(784, { at, dur: 0.35, gain: 0.12 }); this.tone(1175, { at, dur: 0.5, gain: 0.1, delay: 0.14 }); }
  done(at) { this.tone(1047, { at, dur: 0.18, gain: 0.06 }); this.tone(1568, { at, dur: 0.25, gain: 0.05, delay: 0.08 }); }
  error(at) { this.tone(330, { at, dur: 0.18, gain: 0.1, type: "triangle" }); this.tone(262, { at, dur: 0.22, gain: 0.1, type: "triangle", delay: 0.1 }); }
}

export const sound = new Sounds();

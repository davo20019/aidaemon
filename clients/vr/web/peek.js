// The Peek, AIDaemon's mascot, as each agent in the room: a rounded kitten
// head with short soft ears, black eyes and a small smile, a pear body and
// separate mittens, in warm ivory with a soft-touch finish (the brand's
// colours: ivory #f3f1ea, ink #16171a, teal #46d3c0). Every agent is a Peek;
// its collar's colour and the letter on its tag tell them apart.
//
// It behaves as someone you talk with: it looks at you when you look at it
// or talk to it, leans in and nods while you speak, thinks while it waits
// for its answer, moves its mouth with the voice, and shows its work with
// its hands (a tablet it reads or types on, a mitten to its chin, a wave
// when it needs you). Two levels of detail: the full figure in the room the
// owner faces, a light one on the table.

import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

const IVORY = 0xf3f1ea;
const INK = 0x16171a;
export const TEAL = 0x45d2bf;
const AMBER = 0xffb547;

// Collar colours for the team (never amber: amber is "needs you").
const COLLARS = [0x7aa7ff, 0xf08c6a, 0xb18cff, 0x6fcf97, 0xff8fb1, 0x8fd3ff, 0xd7a86e, 0x9be3d4];

const HEAD_Y = 0.58; // the neck
const HEAD_C = 0.21; // the head's centre above the neck

let shared = null;
function materials() {
  if (shared) return shared;
  shared = {
    // Soft-touch vinyl: a fine sheen and a faint coat, as a designer toy.
    ivory: new THREE.MeshPhysicalMaterial({
      color: IVORY, roughness: 0.46, sheen: 0.55, sheenRoughness: 0.55, sheenColor: new THREE.Color(0xffffff),
      clearcoat: 0.25, clearcoatRoughness: 0.4,
    }),
    // Glossy eyes: the room's light makes their catchlights.
    eye: new THREE.MeshPhysicalMaterial({ color: INK, roughness: 0.12, clearcoat: 1, clearcoatRoughness: 0.05 }),
    ink: new THREE.MeshStandardMaterial({ color: INK, roughness: 0.5 }),
    mouth: new THREE.MeshStandardMaterial({ color: 0x3b1f25, roughness: 0.65 }),
    spark: new THREE.MeshBasicMaterial({ color: 0xffffff }),
    brass: new THREE.MeshPhysicalMaterial({ color: 0xc9a352, metalness: 1, roughness: 0.32, clearcoat: 0.3 }),
    glass: new THREE.MeshPhysicalMaterial({ color: 0x0c0e12, roughness: 0.08, metalness: 0.2, clearcoat: 1 }),
    aluminium: new THREE.MeshStandardMaterial({ color: 0xb9bcc2, metalness: 1, roughness: 0.35 }),
    shadow: new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.42, depthWrite: false, alphaMap: blob() }),
    halo: new Map(),
    collar: new Map(),
  };
  return shared;
}

let geometry = null;
function geometries() {
  if (geometry) return geometry;
  const head = new THREE.SphereGeometry(0.23, 48, 32);
  head.scale(1.06, 0.95, 0.98);
  const ear = new THREE.SphereGeometry(1, 24, 16);
  ear.scale(0.085, 0.1, 0.048);
  ear.translate(0, 0.07, 0);
  const eye = new THREE.SphereGeometry(1, 24, 16);
  eye.scale(0.03, 0.042, 0.018);
  const smile = new THREE.TubeGeometry(
    new THREE.QuadraticBezierCurve3(
      new THREE.Vector3(-0.045, 0.145 - HEAD_C, 0.213),
      new THREE.Vector3(0, 0.085 - HEAD_C, 0.199),
      new THREE.Vector3(0.045, 0.145 - HEAD_C, 0.213),
    ),
    24, 0.0058, 8, false,
  );
  const mouth = new THREE.SphereGeometry(1, 20, 12);
  mouth.scale(0.034, 0.03, 0.012);
  const body = new THREE.LatheGeometry(
    [[0, 0], [0.15, 0.012], [0.2, 0.08], [0.215, 0.18], [0.2, 0.3], [0.16, 0.4], [0.11, 0.47], [0.06, 0.5], [0, 0.505]]
      .map(([r, y]) => new THREE.Vector2(r, y)),
    40,
  );
  body.translate(0, 0.07, 0);
  const palm = new THREE.SphereGeometry(1, 24, 16);
  palm.scale(0.062, 0.072, 0.052);
  const thumb = new THREE.SphereGeometry(1, 16, 10);
  thumb.scale(0.028, 0.034, 0.026);
  thumb.translate(0.045, 0.012, 0.018);
  const mittenR = mergeGeometries([palm, thumb]);
  const mittenL = mittenR.clone();
  mittenL.scale(-1, 1, 1);
  const foot = new THREE.SphereGeometry(1, 20, 12);
  foot.scale(0.075, 0.045, 0.1);
  const feet = mergeGeometries([foot.clone().translate(-0.085, 0.045, 0.035), foot.clone().translate(0.085, 0.045, 0.035)]);
  const collar = new THREE.TorusGeometry(0.105, 0.024, 14, 48);
  collar.rotateX(Math.PI / 2);
  const tag = new THREE.CylinderGeometry(0.03, 0.03, 0.006, 32);
  tag.rotateX(Math.PI / 2);
  const tablet = new THREE.BoxGeometry(0.21, 0.145, 0.009);
  const screen = new THREE.PlaneGeometry(0.196, 0.131);
  const shadow = new THREE.PlaneGeometry(0.62, 0.62);
  shadow.rotateX(-Math.PI / 2);
  const halo = new THREE.RingGeometry(0.27, 0.33, 64);
  halo.rotateX(-Math.PI / 2);
  geometry = { head, ear, eye, smile, mouth, body, mittenR, mittenL, feet, collar, tag, tablet, screen, shadow, halo };
  return geometry;
}

/** A soft round shadow (an alpha map), for grounding anything. */
export function blob() {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d");
  const r = g.createRadialGradient(64, 64, 4, 64, 64, 62);
  r.addColorStop(0, "#fff");
  r.addColorStop(0.45, "#888");
  r.addColorStop(1, "#000");
  g.fillStyle = r;
  g.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(c);
  return t;
}

function collarMaterial(hex) {
  const m = materials();
  if (!m.collar.has(hex)) {
    m.collar.set(hex, new THREE.MeshPhysicalMaterial({
      color: hex, roughness: 0.62, sheen: 1, sheenRoughness: 0.5, sheenColor: new THREE.Color(hex).lerp(new THREE.Color(0xffffff), 0.4),
    }));
  }
  return m.collar.get(hex);
}

function haloMaterial(hex) {
  const m = materials();
  if (!m.halo.has(hex)) {
    m.halo.set(hex, new THREE.MeshBasicMaterial({ color: hex, transparent: true, opacity: 0.55, depthWrite: false, toneMapped: false }));
  }
  return m.halo.get(hex);
}

/** The collar colour an agent keeps: teal for the lead, else by its name. */
export function collarOf(agent) {
  if (agent.lead) return TEAL;
  let h = 0;
  for (const c of String(agent.mark || agent.name)) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return COLLARS[h % COLLARS.length];
}

function tagTexture(letter) {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d");
  g.fillStyle = "#c9a352";
  g.fillRect(0, 0, 128, 128);
  g.fillStyle = "#6b5220";
  g.font = "700 78px -apple-system, Segoe UI, Roboto, sans-serif";
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillText(letter, 64, 70);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** What the tablet shows: the step the agent is on. */
function screenTexture(title, lines, accent) {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 342;
  const g = c.getContext("2d");
  const bg = g.createLinearGradient(0, 0, 0, 342);
  bg.addColorStop(0, "#151a24");
  bg.addColorStop(1, "#0d1017");
  g.fillStyle = bg;
  g.fillRect(0, 0, 512, 342);
  g.fillStyle = accent;
  g.fillRect(28, 30, 10, 36);
  g.fillStyle = "#e8eaf0";
  g.font = "600 30px -apple-system, Segoe UI, Roboto, sans-serif";
  g.fillText(title, 52, 58);
  g.font = "24px ui-monospace, Menlo, monospace";
  g.fillStyle = "#aab3c5";
  lines.slice(0, 6).forEach((line, i) => g.fillText(line, 28, 112 + i * 36));
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

function wrapLines(text, n) {
  const words = String(text ?? "").split(/\s+/);
  const out = [];
  let line = "";
  for (const w of words) {
    if ((line + " " + w).trim().length > n && line) { out.push(line); line = w; } else line = (line + " " + w).trim();
  }
  if (line) out.push(line);
  return out;
}

const damp = (a, b, rate, dt) => a + (b - a) * (1 - Math.exp(-rate * dt));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

// One meaning per colour: teal works, amber needs the owner, red failed,
// grey waits.
const POSTURE_HALO = {
  thinking: TEAL, reading: TEAL, searching: TEAL, writing: TEAL, running: TEAL, delegating: TEAL,
  waiting: 0x8c93a3, needs_you: AMBER, failed: 0xff6b6b,
};

export class Peek {
  constructor(agent) {
    const m = materials();
    const g = geometries();
    this.root = new THREE.Group();
    this.body = new THREE.Group();
    this.root.add(this.body);
    const body = new THREE.Mesh(g.body, m.ivory);
    const feet = new THREE.Mesh(g.feet, m.ivory);
    this.collar = new THREE.Mesh(g.collar, collarMaterial(collarOf(agent)));
    this.collar.position.y = HEAD_Y - 0.025;
    this.tag = new THREE.Mesh(g.tag, new THREE.MeshPhysicalMaterial({ color: 0xffffff, metalness: 1, roughness: 0.3, map: tagTexture(this.letter(agent)) }));
    this.tag.position.set(0, HEAD_Y - 0.07, 0.122);
    this.tag.rotation.x = -0.18;
    this.body.add(body, feet, this.collar, this.tag);

    // The head turns at the neck.
    this.head = new THREE.Group();
    this.head.position.y = HEAD_Y;
    this.body.add(this.head);
    const skull = new THREE.Mesh(g.head, m.ivory);
    skull.position.y = HEAD_C;
    this.head.add(skull);
    this.ears = [-1, 1].map((side) => {
      const pivot = new THREE.Group();
      pivot.position.set(side * 0.128, HEAD_C + 0.13, -0.015);
      pivot.rotation.z = -side * 0.42;
      pivot.add(new THREE.Mesh(g.ear, m.ivory));
      this.head.add(pivot);
      return { pivot, side, base: -side * 0.42 };
    });
    this.eyes = [-1, 1].map((side) => {
      const pivot = new THREE.Group();
      pivot.position.set(side * 0.078, HEAD_C + 0.006, 0.205);
      pivot.rotation.y = side * 0.35;
      const eye = new THREE.Mesh(g.eye, m.eye);
      const spark = new THREE.Mesh(new THREE.SphereGeometry(0.0062, 10, 8), m.spark);
      spark.position.set(-0.009, 0.016, 0.016);
      pivot.add(eye, spark);
      this.head.add(pivot);
      return { pivot, eye, spark, side, home: pivot.position.clone() };
    });
    this.smile = new THREE.Mesh(g.smile, m.ink);
    this.smile.position.y = HEAD_C;
    this.mouth = new THREE.Mesh(g.mouth, m.mouth);
    // Just under the smile's middle, on the face.
    this.mouth.position.set(0, 0.104, 0.193);
    this.mouth.scale.y = 0.001;
    this.mouth.visible = false;
    this.head.add(this.smile, this.mouth);

    // Mittens float beside it, as the mascot's do.
    this.mittens = [
      new THREE.Mesh(g.mittenL, m.ivory),
      new THREE.Mesh(g.mittenR, m.ivory),
    ];
    this.body.add(...this.mittens);
    this.rest = [new THREE.Vector3(-0.255, 0.3, 0.05), new THREE.Vector3(0.255, 0.3, 0.05)];
    this.mittens.forEach((mitten, i) => mitten.position.copy(this.rest[i]));

    // The tablet it reads and types on.
    this.tablet = new THREE.Group();
    const slab = new THREE.Mesh(g.tablet, m.glass);
    this.screenMaterial = new THREE.MeshBasicMaterial({ toneMapped: false });
    const screen = new THREE.Mesh(g.screen, this.screenMaterial);
    screen.position.z = 0.0047;
    this.tablet.add(slab, screen);
    this.tablet.position.set(0, 0.43, 0.23);
    this.tablet.rotation.x = -0.95;
    this.tablet.visible = false;
    this.body.add(this.tablet);

    // Grounding: a soft shadow under it, and its state as a faint halo.
    this.shadow = new THREE.Mesh(g.shadow, m.shadow);
    this.shadow.position.y = 0.003;
    this.shadow.renderOrder = -1;
    this.halo = new THREE.Mesh(g.halo, haloMaterial(0x7aa7ff));
    this.halo.position.y = 0.006;
    this.root.add(this.shadow, this.halo);
    this.casters = [body, feet, skull, this.collar, ...this.mittens, ...this.ears.map((e) => e.pivot.children[0])];

    this.phase = Math.random() * 100;
    this.blinkAt = 1 + Math.random() * 4;
    this.blink = 0;
    this.look = { yaw: 0, pitch: 0, bodyYaw: 0 };
    this.saccade = { x: 0, y: 0, at: 0 };
    this.mouthOpen = 0;
    this.nod = 0;
    this.wave = 0;
    this.joy = 0;
    this.lastMic = 0;
    this.detail = true;
    this.set(agent);
  }

  letter(agent) {
    return (String(agent.name || "?").trim()[0] || "?").toUpperCase();
  }

  set(agent) {
    const before = this.agent;
    this.agent = agent;
    if (!before || before.name !== agent.name || before.lead !== agent.lead) {
      this.collar.material = collarMaterial(collarOf(agent));
      this.tag.material.map?.dispose();
      this.tag.material.map = tagTexture(this.letter(agent));
      this.tag.material.needsUpdate = true;
    }
    if (before && before.posture !== agent.posture && agent.posture === "done") this.joy = 2.2;
    const screenKey = `${agent.posture}|${agent.doing}|${agent.task}`;
    if (screenKey !== this.screenKey) {
      this.screenKey = screenKey;
      this.screenMaterial.map?.dispose();
      const title = { reading: "Reading", searching: "Searching", writing: "Writing", running: "Running" }[agent.posture] ?? "Working";
      const lines = wrapLines(agent.doing || agent.task || "", 34);
      this.screenMaterial.map = screenTexture(title, lines, `#${collarOf(agent).toString(16).padStart(6, "0")}`);
      this.screenMaterial.needsUpdate = true;
    }
    const hue = POSTURE_HALO[agent.posture];
    this.halo.visible = hue !== undefined;
    if (hue !== undefined) this.halo.material = haloMaterial(hue);
  }

  /** Full figure or the light one (on the table). */
  setDetail(full) {
    if (full === this.detail) return;
    this.detail = full;
    for (const e of this.eyes) e.spark.visible = full;
    this.tag.visible = full;
    this.mittens.forEach((mitten) => { mitten.visible = full; });
    if (!full) {
      this.tablet.visible = false;
      this.mouth.visible = false;
    }
  }

  setShadows(on) {
    for (const mesh of this.casters) mesh.castShadow = on;
  }

  /**
   * ctx: {t, dt, eye: owner's head (world), attention: null | "gazed" |
   * "listening" | "awaiting" | "speaking", voice: 0..1 output level, mic:
   * 0..1 the owner's level, lookAt: a world point it attends to (whom it
   * waits on or hands work to), greet: true once when its room comes close}.
   */
  update(ctx) {
    const { t, dt } = ctx;
    const p = this.phase + t;
    const posture = this.agent.posture;
    const attention = ctx.attention;
    if (ctx.greet) this.wave = Math.max(this.wave, 1.6);
    this.wave = Math.max(0, this.wave - dt);
    this.joy = Math.max(0, this.joy - dt);

    // Breathing and a little life.
    const breath = Math.sin(p * 1.7);
    this.body.scale.set(1 + breath * 0.006, 1 + breath * 0.01, 1 + breath * 0.006);
    const bounce = this.joy > 0 ? Math.abs(Math.sin(this.joy * 7)) * 0.05 * (this.joy / 2.2) : 0;
    this.body.position.y = bounce;

    // Where it looks: at the owner when engaged, else at what it does.
    let target = null;
    const engaged = attention === "listening" || attention === "speaking" || attention === "gazed" || posture === "needs_you" || this.wave > 0;
    if (engaged && ctx.eye) target = ctx.eye;
    else if (attention === "awaiting") target = null;
    else if ((posture === "delegating" || posture === "waiting") && ctx.lookAt) target = ctx.lookAt;
    else if (ctx.eye && ctx.focused && Math.sin(p * 0.23) > 0.75) target = ctx.eye; // a glance now and then

    let yaw = 0;
    let pitch = 0;
    if (target) {
      const local = this.root.worldToLocal(target.clone());
      local.y -= HEAD_Y + HEAD_C;
      yaw = Math.atan2(local.x, local.z);
      pitch = -Math.atan2(local.y, Math.hypot(local.x, local.z));
    } else {
      switch (posture) {
        case "reading": case "writing": case "running": pitch = 0.42; yaw = 0.06 * Math.sin(p * 0.9); break;
        case "searching": pitch = 0.3; yaw = 0.5 * Math.sin(p * 1.1); break;
        case "thinking": pitch = -0.22; yaw = 0.25; break;
        case "failed": pitch = 0.45; break;
        case "queued": case "stopped": pitch = 0.2; break;
        default: yaw = 0.25 * Math.sin(p * 0.31); pitch = 0.05 * Math.sin(p * 0.43); break;
      }
      if (attention === "awaiting") { pitch = -0.28; yaw = 0.3; }
    }
    yaw = clamp(yaw, -2.2, 2.2);
    // The body turns some of the way when it engages; the head does the rest.
    const bodyShare = engaged ? 0.45 : 0.15;
    this.look.bodyYaw = damp(this.look.bodyYaw, clamp(yaw * bodyShare, -1.2, 1.2), 3, dt);
    const headYaw = clamp(yaw - this.look.bodyYaw, -1.1, 1.1);
    this.look.yaw = damp(this.look.yaw, headYaw, 7, dt);
    this.look.pitch = damp(this.look.pitch, clamp(pitch, -0.5, 0.6), 7, dt);
    this.body.rotation.y = this.look.bodyYaw;

    // Listening: it leans in, ears up, and nods as the owner pauses.
    const listening = attention === "listening";
    if (listening) {
      if (this.lastMic > 0.12 && ctx.mic < 0.05) this.nod = 1;
      this.lastMic = damp(this.lastMic, ctx.mic ?? 0, 10, dt);
    }
    this.nod = Math.max(0, this.nod - dt * 1.8);
    const nod = Math.sin((1 - this.nod) * Math.PI * 2) * 0.12 * this.nod;
    this.body.rotation.x = damp(this.body.rotation.x, listening ? 0.07 : 0, 4, dt);
    this.head.rotation.set(this.look.pitch + nod, this.look.yaw, 0, "YXZ");
    const tilt = posture === "thinking" || attention === "awaiting" ? 0.16 : listening ? -0.1 : 0;
    this.head.rotation.z = damp(this.head.rotation.z, tilt, 4, dt);

    // Ears: up when listening, down when it failed, a twitch now and then.
    const earLift = listening ? 0.18 : posture === "failed" || posture === "stopped" ? -0.45 : 0;
    const twitch = Math.sin(p * 13) > 0.995 ? 0.25 : 0;
    for (const ear of this.ears) {
      ear.pivot.rotation.z = damp(ear.pivot.rotation.z, ear.base - ear.side * earLift * 0.6, 8, dt);
      ear.pivot.rotation.x = damp(ear.pivot.rotation.x, -earLift * 0.5 + (ear.side > 0 ? twitch : 0), 10, dt);
    }

    // Eyes: blink, quick looks, happy squint when it is done.
    this.blinkAt -= dt;
    if (this.blinkAt <= 0) { this.blink = 0.16; this.blinkAt = 2 + Math.random() * 4; }
    this.blink = Math.max(0, this.blink - dt);
    const lid = this.blink > 0 ? Math.abs(Math.sin((this.blink / 0.16) * Math.PI)) : 0;
    const happy = this.joy > 0 || posture === "done";
    const sleepy = posture === "queued" || posture === "stopped" ? 0.55 : 1;
    if (t > this.saccade.at) {
      this.saccade = { x: (Math.random() - 0.5) * 0.012, y: (Math.random() - 0.5) * 0.008, at: t + 0.6 + Math.random() * 1.8 };
    }
    for (const e of this.eyes) {
      const open = (1 - lid * 0.92) * sleepy * (happy ? 0.38 : 1);
      e.pivot.scale.y = damp(e.pivot.scale.y, open, 25, dt);
      e.pivot.position.x = damp(e.pivot.position.x, e.home.x + this.saccade.x, 20, dt);
      e.pivot.position.y = damp(e.pivot.position.y, e.home.y + this.saccade.y + (happy ? 0.006 : 0), 20, dt);
    }

    // Mouth: open with the voice.
    const level = attention === "speaking" ? clamp((ctx.voice ?? 0) * 3.2, 0, 1) : 0;
    this.mouthOpen = damp(this.mouthOpen, level, 18, dt);
    this.mouth.visible = this.detail && this.mouthOpen > 0.04;
    this.mouth.scale.y = Math.max(0.001, this.mouthOpen);

    // Hands: what it does, or a wave, a mitten to its chin, a beat as it talks.
    const busy = this.detail && ["reading", "writing", "running", "searching"].includes(posture) && !engaged;
    this.tablet.visible = busy;
    const [L, R] = this.mittens;
    const want = [this.rest[0].clone(), this.rest[1].clone()];
    const sway = Math.sin(p * 1.3) * 0.012;
    want[0].y += sway;
    want[1].y -= sway;
    if (busy) {
      want[0].set(-0.115, 0.41, 0.215);
      want[1].set(0.115, 0.41, 0.215);
      if (posture === "writing" || posture === "running") {
        want[0].set(-0.05, 0.445 + Math.max(0, Math.sin(p * 14)) * 0.02, 0.25);
        want[1].set(0.05, 0.445 + Math.max(0, Math.sin(p * 14 + Math.PI)) * 0.02, 0.25);
      }
    } else if (posture === "needs_you" || this.wave > 0) {
      want[1].set(0.3, 0.86 + Math.sin(p * 9) * 0.035, 0.06 + Math.sin(p * 9) * 0.03);
    } else if (posture === "thinking" || attention === "awaiting") {
      want[1].set(0.055, HEAD_Y + 0.07, 0.19);
    } else if (posture === "delegating") {
      want[1].set(0.3, 0.46, 0.18);
    } else if (posture === "waiting") {
      want[0].set(-0.07, 0.28, 0.15);
      want[1].set(0.07, 0.28, 0.15);
    } else if (attention === "speaking") {
      want[1].set(0.25, 0.36 + level * 0.08, 0.12 + level * 0.06);
    } else if (attention === "listening") {
      want[0].set(-0.12, 0.3, 0.15);
      want[1].set(0.12, 0.3, 0.15);
    }
    if (this.joy > 0) {
      want[0].set(-0.28, 0.72, 0.05);
      want[1].set(0.28, 0.72, 0.05);
    }
    L.position.lerp(want[0], 1 - Math.exp(-10 * dt));
    R.position.lerp(want[1], 1 - Math.exp(-10 * dt));
    if (busy) {
      this.tablet.position.y = 0.43 + sway * 0.4;
    }
    this.halo.scale.setScalar(1 + 0.05 * Math.sin(p * 3));
  }

  /** Where something handed to it lands (its mittens), world space. */
  hands() {
    return this.body.localToWorld(new THREE.Vector3(0, 0.42, 0.2));
  }

  /** Its head (for speech bubbles and the voice), world space. */
  headTop() {
    return this.head.localToWorld(new THREE.Vector3(0, HEAD_C + 0.34, 0));
  }

  dispose() {
    this.tag.material.map?.dispose();
    this.tag.material.dispose();
    this.screenMaterial.map?.dispose();
    this.screenMaterial.dispose();
  }
}

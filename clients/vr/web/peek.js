// The Peek, AIDaemon's mascot, as each agent in the room, built from the
// brand art: a wide, soft kitten head with rounded pointed ears, two oval
// eyes and a small smile, and two mittens, peeking over a teal arc. In the
// room the arc is the cowling of its pod: a small hover cockpit it sits in,
// where it flies, works and talks. A dark hull ringed with light floats
// over a thruster's glow; a holographic screen shows its work, a holo
// keyboard takes its typing (its arms reach from inside the hull), and a
// comms ring and antenna light when it talks. Warm ivory shading to a warm
// grey below, as the art does (ivory #f3f1ea, ink #16171a, teal #46d3c0).
// Every agent is a Peek; the badge on its cowling (a colour and a letter)
// tells them apart.
//
// It behaves as someone you talk with: it turns from its screen and rises
// over its desk to look at you when you look at it or talk to it, leans in
// and nods while you speak, sinks to its eyes while it waits its turn,
// thinks with a mitten to its chin, moves its mouth with the voice, reads
// its screen or types while it works, and pops up to wave when it needs you. Two levels of
// detail: the full figure in the room the owner faces, a light one on the
// table.

import * as THREE from "three";
import { Screen } from "./screen.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

const IVORY = 0xf3f1ea;
const SHADE = 0xd9d4c7; // the art's lower-face shade
const INK = 0x16171a;
export const TEAL = 0x45d2bf;
const TEAL_DEEP = 0x2fae9f; // the art's lower arc
const AMBER = 0xffb547;

// Badge colours for the team (never amber: amber is "needs you").
const COLLARS = [0x7aa7ff, 0xf08c6a, 0xb18cff, 0x6fcf97, 0xff8fb1, 0x8fd3ff, 0xd7a86e, 0x9be3d4];

// The head's half extents (wider than tall, as the art), and where it rests.
const HX = 0.212;
const HY = 0.18;
const HZ = 0.17;
const RIM = 0.2; // the cowling's top, above the pod's floor
const HOVER = 0.1; // how high the pod floats
const SCREEN_W = 0.34;
const SCREEN_H = 0.18;
const SCREEN_Z = 0.268; // in the cowling's slot, in front of the face
const TAPER = 0.8; // the cowling's width at its foot, of its top's
const DESK_IN = 0.17; // the desk's curve, around the Peek
const DESK_OUT = 0.32;
const DESK_SPAN = (78 * Math.PI) / 180; // each side of straight ahead
const HEAD_REST = RIM + 0.11; // the head's centre when at ease
const HEAD_C = 0; // kept for the speech bubble's anchor (headTop)

/** The head's shape at a unit-sphere point: narrower above, fuller cheeks below, a softly flat face. */
function headPoint(v) {
  const x = v.x * HX * (1 - 0.05 * v.y);
  const y = v.y * HY;
  const z = v.z * HZ * (v.z > 0 ? 0.93 : 1);
  return new THREE.Vector3(x, y, z);
}

/** Where the face's surface is at (x, y), in front: for eyes and the smile. */
function faceZ(x, y) {
  const ny = y / HY;
  const nx = x / (HX * (1 - 0.05 * ny));
  return HZ * 0.93 * Math.sqrt(Math.max(0, 1 - nx * nx - ny * ny));
}

// The smile: a curve from (±SMILE_W, SMILE_END) dipping to SMILE_MID.
const SMILE_W = 0.052, SMILE_END = -0.092, SMILE_MID = -0.122;
const smileY = (t) => SMILE_END + 2 * (SMILE_MID - SMILE_END) * t * (1 - t);
const MOUTH_COLS = 14;

const MOUTH_TOP = new THREE.Color(0x2a1218), MOUTH_TONGUE = new THREE.Color(0x8a3a48);

/**
 * The open mouth: a lens hung from the smile's line, its corners closed
 * and its middle dropped by `open` (0..1); `wide` (0..1) is its vowel: a
 * spread "ee" is wider and flatter, a round "oo" narrower and taller. Dark
 * inside, the tongue showing low as it opens. Made once per agent, then
 * moved in place as it talks.
 */
function openMouth(geometry = null, open = 0, wide = 0.5) {
  if (!geometry) {
    geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array((MOUTH_COLS + 1) * 2 * 3), 3));
    const colors = new Float32Array((MOUTH_COLS + 1) * 2 * 3);
    for (let i = 0; i <= MOUTH_COLS; i++) {
      MOUTH_TOP.toArray(colors, i * 6);
      MOUTH_TONGUE.toArray(colors, i * 6 + 3);
    }
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const index = [];
    for (let i = 0; i < MOUTH_COLS; i++) {
      const a = i * 2, b = a + 1, c = a + 2, d = a + 3;
      index.push(a, b, c, c, b, d);
    }
    geometry.setIndex(index);
  }
  const pos = geometry.attributes.position;
  const span = 0.8 * (0.8 + 0.4 * wide) * Math.min(1, 0.85 + open);
  const tall = 1.25 - 0.5 * wide;
  for (let i = 0; i <= MOUTH_COLS; i++) {
    const t = 0.5 + span * (i / MOUTH_COLS - 0.5);
    const x = -SMILE_W + 2 * SMILE_W * t;
    const top = smileY(t) - 0.0015;
    // Rounder in the middle, closed at the corners.
    const drop = open * 0.03 * tall * Math.sin(Math.PI * (i / MOUTH_COLS)) ** (0.5 + 0.6 * wide);
    const bottom = top - Math.max(0.0005, drop);
    pos.setXYZ(i * 2, x, top, faceZ(x, top) + 0.0025);
    pos.setXYZ(i * 2 + 1, x, bottom, faceZ(x, bottom) + 0.0025);
  }
  pos.needsUpdate = true;
  geometry.computeBoundingSphere();
  return geometry;
}

/**
 * Shade a geometry from `light` above `top` to `dark` below `bottom` (its
 * own y), the band slanting a little across, as the art's shade does.
 */
function shade(geometry, top, bottom, light = IVORY, dark = SHADE, slant = 0) {
  const a = new THREE.Color(light);
  const b = new THREE.Color(dark);
  const pos = geometry.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  const c = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    const t = THREE.MathUtils.smoothstep(pos.getY(i) - slant * pos.getX(i), bottom, top);
    c.copy(a).lerp(b, 1 - t);
    colors.set([c.r, c.g, c.b], i * 3);
  }
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  return geometry;
}

let shared = null;
function materials() {
  if (shared) return shared;
  shared = {
    // Soft-touch vinyl: a fine sheen and a faint coat, as a designer toy.
    ivory: new THREE.MeshPhysicalMaterial({
      color: 0xffffff, vertexColors: true, roughness: 0.5, sheen: 0.45, sheenRoughness: 0.6, sheenColor: new THREE.Color(0xffffff),
      clearcoat: 0.18, clearcoatRoughness: 0.45,
    }),
    desk: new THREE.MeshPhysicalMaterial({ color: 0xffffff, vertexColors: true, roughness: 0.3, metalness: 0.15, clearcoat: 0.8, clearcoatRoughness: 0.15 }),
    hull: new THREE.MeshPhysicalMaterial({ color: 0x2a313c, metalness: 0.85, roughness: 0.3, clearcoat: 0.6, clearcoatRoughness: 0.2, side: THREE.DoubleSide }),
    light: new THREE.MeshBasicMaterial({ color: new THREE.Color(0x7fe9da), toneMapped: false }),
    glow: new THREE.MeshBasicMaterial({ color: TEAL, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false, alphaMap: blob() }),
    holo: new THREE.MeshBasicMaterial({ color: TEAL, transparent: true, opacity: 0.35, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, toneMapped: false }),
    keys: new THREE.MeshBasicMaterial({ map: keyboardTexture(), transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, toneMapped: false }),
    // Glossy eyes: the room's light makes their catchlights.
    eye: new THREE.MeshPhysicalMaterial({ color: INK, roughness: 0.12, clearcoat: 1, clearcoatRoughness: 0.05 }),
    ink: new THREE.MeshStandardMaterial({ color: INK, roughness: 0.5 }),
    mouth: new THREE.MeshStandardMaterial({ color: 0xffffff, vertexColors: true, roughness: 0.65, side: THREE.DoubleSide }),
    spark: new THREE.MeshBasicMaterial({ color: 0xffffff }),
    glass: new THREE.MeshPhysicalMaterial({ color: 0x0c0e12, roughness: 0.08, metalness: 0.2, clearcoat: 1 }),
    shadow: new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.45, depthWrite: false, alphaMap: blob() }),
    halo: new Map(),
    collar: new Map(),
  };
  return shared;
}

let geometry = null;
function geometries() {
  if (geometry) return geometry;
  // The head, shaped from a sphere.
  const head = new THREE.SphereGeometry(1, 64, 48);
  const pos = head.attributes.position;
  const v = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    pos.setXYZ(i, ...headPoint(v).toArray());
  }
  head.computeVertexNormals();
  shade(head, -0.03, -0.2, IVORY, SHADE, -0.35);
  // An ear: a soft rounded point, wide at its root, its pivot at the root.
  const ear = new THREE.SphereGeometry(1, 32, 20);
  const ep = ear.attributes.position;
  for (let i = 0; i < ep.count; i++) {
    v.fromBufferAttribute(ep, i);
    const up = (v.y + 1) / 2; // 0 at the root, 1 at the tip
    const taper = 1 - 0.62 * up * up;
    ep.setXYZ(i, v.x * 0.074 * taper, v.y * 0.085, v.z * 0.042 * (1 - 0.3 * up));
  }
  ear.translate(0, 0.06, 0);
  ear.computeVertexNormals();
  shade(ear, 0, -1);
  const eye = new THREE.SphereGeometry(1, 24, 16);
  eye.scale(0.024, 0.032, 0.009);
  const ends = [-SMILE_W, 0, SMILE_W].map((x, i) => {
    const y = i === 1 ? SMILE_MID : SMILE_END;
    return new THREE.Vector3(x, y, faceZ(x, y) + 0.002);
  });
  const smile = new THREE.TubeGeometry(new THREE.QuadraticBezierCurve3(...ends), 24, 0.0048, 8, false);
  // A paw: one soft rounded mitten, flat-ish, its fingers forward (+z),
  // their tips a gentle scallop of three, a little thumb on the inside.
  const paw = (thumbSide) => {
    const g = new THREE.SphereGeometry(1, 40, 28);
    const p = g.attributes.position;
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      // Fuller at the fingers, slimmer at the wrist; flat beneath.
      const front = clamp(v.z, 0, 1);
      const w = 0.04 * (0.86 + 0.14 * front + 0.06 * (1 - Math.abs(v.z)));
      let z = v.z * 0.05;
      // Three soft finger tips along the front edge.
      const lobes = Math.pow(Math.abs(Math.cos(v.x * Math.PI * 1.5)), 2);
      if (v.z > 0.2) z += 0.008 * lobes * front;
      // Two soft grooves between the fingers, over the front of the top.
      let y = v.y * (v.y < 0 ? 0.018 : 0.03);
      if (v.y > 0 && v.z > 0) y *= 1 - 0.18 * (1 - lobes) * smooth01((v.z - 0.1) / 0.6);
      p.setXYZ(i, v.x * w, y, z);
    }
    g.computeVertexNormals();
    const thumb = new THREE.SphereGeometry(1, 20, 14).scale(0.014, 0.013, 0.02).rotateY(thumbSide * 0.5).translate(thumbSide * 0.036, -0.002, 0.006);
    return shade(mergeGeometries([g, thumb]), 0.022, -0.016, IVORY, SHADE);
  };
  // Thumbs face in: the left paw's on its right, the right paw's on its left.
  const mittenL = paw(1);
  const mittenR = paw(-1);
  // The desk: the art's arc, from above: a curved teal counter around the
  // front of the Peek, soft-edged, lighter on top, deeper below.
  const arc = new THREE.Shape();
  const a0 = -Math.PI / 2 - DESK_SPAN;
  const a1 = -Math.PI / 2 + DESK_SPAN;
  arc.absarc(0, 0, DESK_OUT, a0, a1, false);
  arc.absarc(0, 0, DESK_IN, a1, a0, true);
  const bevel = 0.016;
  const desk = new THREE.ExtrudeGeometry(arc, {
    depth: RIM - bevel * 2, bevelEnabled: true, bevelThickness: bevel, bevelSize: bevel, bevelSegments: 5, curveSegments: 48,
  });
  desk.rotateX(-Math.PI / 2);
  desk.translate(0, bevel, 0);
  // Narrower below, as a craft's body: it curves in under the cowling.
  const dp = desk.attributes.position;
  for (let i = 0; i < dp.count; i++) {
    const f = TAPER + (1 - TAPER) * clamp(dp.getY(i) / RIM, 0, 1);
    dp.setX(i, dp.getX(i) * f);
    dp.setZ(i, dp.getZ(i) * f);
  }
  desk.computeVertexNormals();
  shade(desk, RIM - 0.02, 0.03, TEAL, TEAL_DEEP);
  // The hull it sits in: a rounded tub of dark metal behind the cowling,
  // with a short antenna at the back.
  const profile = [[0.0, 0.0], [0.12, 0.004], [0.2, 0.022], [0.255, 0.06], [0.285, 0.12], [0.296, RIM - 0.025], [0.29, RIM - 0.008], [0.272, RIM - 0.004]]
    .map(([r, y]) => new THREE.Vector2(r, y));
  // Its back rises into a seat back, behind the head.
  const BACK = 1.9; // radians of the seat back, centred behind
  const backTop = RIM + 0.17;
  // An engine each side: a nacelle on a short pylon, its exhaust behind.
  const engines = [-1, 1].flatMap((side) => [
    new THREE.CapsuleGeometry(0.046, 0.17, 6, 18).rotateX(Math.PI / 2).translate(side * 0.355, 0.1, -0.05),
    new THREE.BoxGeometry(0.08, 0.026, 0.1).translate(side * 0.3, 0.11, -0.05),
    // A fin on top, swept back.
    new THREE.BoxGeometry(0.008, 0.06, 0.1).translate(0, 0.03, 0).applyMatrix4(new THREE.Matrix4().makeRotationX(-0.45)).translate(side * 0.355, 0.15, -0.09),
  ]);
  const hull = mergeGeometries([
    new THREE.LatheGeometry(profile, 56),
    new THREE.CylinderGeometry(0.287, 0.292, backTop - RIM + 0.03, 28, 1, true, Math.PI - BACK / 2, BACK).translate(0, (backTop + RIM - 0.03) / 2, 0),
    // The antenna, at the seat back's right shoulder.
    new THREE.CylinderGeometry(0.004, 0.006, 0.15, 8).translate(0.15, backTop + 0.06, -0.24),
    ...engines,
  ].map((g) => g.toNonIndexed()));
  // Light: the hull's lip, the seat back's edge, the engines' exhausts and
  // intakes, and the thruster ring beneath.
  const trim = mergeGeometries([
    new THREE.TorusGeometry(0.293, 0.005, 6, 72).rotateX(Math.PI / 2).translate(0, RIM - 0.03, 0),
    new THREE.TorusGeometry(0.289, 0.005, 6, 32, BACK).rotateX(Math.PI / 2).rotateY(BACK / 2 + Math.PI / 2).translate(0, backTop, 0),
    new THREE.TorusGeometry(0.1, 0.01, 8, 48).rotateX(Math.PI / 2).translate(0, 0.006, 0),
    ...[-1, 1].flatMap((side) => [
      new THREE.CircleGeometry(0.036, 24).rotateY(Math.PI).translate(side * 0.355, 0.1, -0.188),
      new THREE.TorusGeometry(0.03, 0.005, 6, 24).translate(side * 0.355, 0.1, 0.088),
    ]),
  ].map((g) => g.toNonIndexed()));
  const tip = new THREE.SphereGeometry(0.011, 12, 8).translate(0.15, backTop + 0.14, -0.24);
  const glow = new THREE.PlaneGeometry(0.62, 0.62).rotateX(-Math.PI / 2);
  // The comms ring: two thin rings of light, side by side in the air.
  const comms = mergeGeometries([new THREE.RingGeometry(0.036, 0.042, 40), new THREE.RingGeometry(0.018, 0.022, 32), new THREE.CircleGeometry(0.008, 16)]);
  // The keyboard is light on air.
  const keyboard = new THREE.PlaneGeometry(0.17, 0.06).rotateX(-Math.PI / 2);
  // An arm: a soft tapered limb, from the shoulder (0) to the wrist (1).
  const arm = shade(new THREE.CylinderGeometry(0.017, 0.022, 1, 14, 1).translate(0, 0.5, 0), 1, 0, IVORY, SHADE);
  const tag = new THREE.CircleGeometry(0.036, 40);
  // Its screen: a pane of glass, bottom edge at the origin, that rises out
  // of the cowling in front of it.
  const screen = new THREE.PlaneGeometry(SCREEN_W, SCREEN_H).translate(0, SCREEN_H / 2, 0);
  const shadow = new THREE.PlaneGeometry(0.9, 0.9);
  shadow.rotateX(-Math.PI / 2);
  const halo = new THREE.RingGeometry(DESK_OUT + 0.04, DESK_OUT + 0.085, 64);
  halo.rotateX(-Math.PI / 2);
  geometry = { head, ear, eye, smile, mittenR, mittenL, desk, hull, trim, tip, glow, comms, keyboard, arm, tag, screen, shadow, halo };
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

function tagTexture(letter, hex) {
  // The lead's teal would vanish on its teal desk: its badge is ivory.
  if (hex === TEAL) hex = IVORY;
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d");
  g.fillStyle = `#${hex.toString(16).padStart(6, "0")}`;
  g.fillRect(0, 0, 128, 128);
  g.fillStyle = "#16171a";
  g.font = '800 76px "Figtree", "Inter", -apple-system, sans-serif';
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillText(letter, 64, 70);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

/** A small keyboard's keys, seen from above. */
function keyboardTexture() {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 180;
  const g = c.getContext("2d");
  // Keys drawn in light on a faint plate (it is shown additively).
  g.fillStyle = "rgba(69,210,191,0.12)";
  g.fillRect(0, 0, 512, 180);
  g.strokeStyle = "rgba(127,233,218,0.95)";
  g.lineWidth = 3;
  g.strokeRect(2, 2, 508, 176);
  g.fillStyle = "rgba(127,233,218,0.55)";
  const rows = [14, 14, 13, 12];
  rows.forEach((n, r) => {
    const w = (512 - 24 - (n - 1) * 6) / n;
    for (let i = 0; i < n; i++) g.fillRect(12 + i * (w + 6), 12 + r * 34, w, 28);
  });
  g.fillRect(140, 148, 232, 24); // the space bar
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

const UP = new THREE.Vector3(0, 1, 0);
const smooth01 = (x) => THREE.MathUtils.smoothstep(x, 0, 1);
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
    // The pod floats, bobbing a little, over its thruster's glow.
    this.craft = new THREE.Group();
    this.craft.position.y = HOVER;
    this.root.add(this.craft);
    this.thrust = new THREE.Mesh(g.glow, m.glow);
    this.thrust.position.y = 0.004;
    this.thrust.renderOrder = -1;
    this.root.add(this.thrust);
    // Its station turns with nothing: the cowling, hull, screen, keyboard, comms.
    this.station = new THREE.Group();
    this.craft.add(this.station);
    const desk = new THREE.Mesh(g.desk, m.desk);
    const hull = new THREE.Mesh(g.hull, m.hull);
    const trim = new THREE.Mesh(g.trim, m.light);
    this.tip = new THREE.Mesh(g.tip, m.light);
    this.tag = new THREE.Mesh(g.tag, new THREE.MeshPhysicalMaterial({ roughness: 0.4, clearcoat: 0.6, map: tagTexture(this.letter(agent), collarOf(agent)) }));
    // On the cowling's front.
    this.tag.position.set(0, RIM * 0.5, DESK_OUT * (1 + TAPER) / 2 + 0.012);
    this.tag.rotation.x = Math.atan((DESK_OUT * (1 - TAPER)) / RIM);
    // The glass screen, in a slot at the cowling's front: up in front of
    // its face while it works, down inside the cowling while it does not.
    this.monitor = new THREE.Group();
    this.monitor.position.set(0, RIM, SCREEN_Z);
    this.monitor.rotation.x = -0.12;
    // What it types and what comes back (screen.js), its own pace.
    this.term = new Screen(SCREEN_H / SCREEN_W, `${agent.id}|${agent.name}`);
    // It is the agent's screen: it reads right from the agent's side, and
    // the owner, across the desk, sees it from behind, mirrored.
    this.screenMaterial = new THREE.MeshBasicMaterial({ map: this.term.texture, toneMapped: false, transparent: true, depthWrite: false, side: THREE.DoubleSide });
    this.screen = new THREE.Mesh(g.screen, this.screenMaterial);
    this.screen.rotation.y = Math.PI;
    this.monitor.add(this.screen);
    this.screenUp = 0;
    this.keyboard = new THREE.Mesh(g.keyboard, m.keys);
    this.keyboard.position.set(0.02, RIM + 0.018, 0.232);
    this.keyboard.rotation.set(0.18, 0.12, 0, "YXZ");
    // The comms ring at its right, facing out: it lights as it talks.
    this.comms = new THREE.Mesh(g.comms, m.holo.clone());
    this.comms.position.set(0.27, RIM + 0.1, 0.1);
    this.comms.rotation.y = -0.9;
    this.station.add(desk, hull, trim, this.tip, this.tag, this.monitor, this.keyboard, this.comms);

    // The Peek turns to face what it attends to.
    this.body = new THREE.Group();
    this.craft.add(this.body);

    // The head rises and sinks behind the desk and turns where it looks.
    this.head = new THREE.Group();
    this.head.position.y = HEAD_REST;
    this.body.add(this.head);
    const skull = new THREE.Mesh(g.head, m.ivory);
    this.head.add(skull);
    this.ears = [-1, 1].map((side) => {
      const pivot = new THREE.Group();
      pivot.position.set(side * 0.118, 0.118, -0.012);
      const base = -side * 0.34;
      pivot.rotation.z = base;
      pivot.add(new THREE.Mesh(g.ear, m.ivory));
      this.head.add(pivot);
      return { pivot, side, base };
    });
    this.eyes = [-1, 1].map((side) => {
      const pivot = new THREE.Group();
      const x = side * 0.08;
      const y = -0.012;
      pivot.position.set(x, y, faceZ(x, y) - 0.003);
      pivot.rotation.y = side * 0.42;
      const eye = new THREE.Mesh(g.eye, m.eye);
      const spark = new THREE.Mesh(new THREE.SphereGeometry(0.005, 10, 8), m.spark);
      spark.position.set(-0.007, 0.012, 0.008);
      pivot.add(eye, spark);
      this.head.add(pivot);
      return { pivot, eye, spark, side, home: pivot.position.clone() };
    });
    this.smile = new THREE.Mesh(g.smile, m.ink);
    // Talking, the smile itself opens: its line is the upper lip and the
    // mouth drops open beneath it (its own geometry, as it moves).
    this.mouth = new THREE.Mesh(openMouth(), m.mouth);
    this.mouth.visible = false;
    this.head.add(this.smile, this.mouth);

    // Mittens on the desk, as the art's grip its arc.
    this.mittens = [
      new THREE.Mesh(g.mittenL, m.ivory),
      new THREE.Mesh(g.mittenR, m.ivory),
    ];
    this.body.add(...this.mittens);
    // Arms from shoulders inside the hull to the mittens.
    this.shoulders = [new THREE.Vector3(-0.13, RIM - 0.035, 0.0), new THREE.Vector3(0.13, RIM - 0.035, 0.0)];
    this.arms = this.shoulders.map((s) => {
      const arm = new THREE.Mesh(g.arm, m.ivory);
      arm.position.copy(s);
      this.body.add(arm);
      return arm;
    });
    this.rest = [new THREE.Vector3(-0.118, RIM + 0.02, 0.226), new THREE.Vector3(0.118, RIM + 0.02, 0.226)];
    this.mittens.forEach((mitten, i) => mitten.position.copy(this.rest[i]));

    // Grounding: a soft shadow under it, and its state as a faint halo.
    this.shadow = new THREE.Mesh(g.shadow, m.shadow);
    this.shadow.position.y = 0.003;
    this.shadow.renderOrder = -1;
    this.halo = new THREE.Mesh(g.halo, haloMaterial(0x7aa7ff));
    this.halo.position.y = 0.006;
    this.root.add(this.shadow, this.halo);
    this.casters = [desk, hull, skull, ...this.mittens, ...this.arms, ...this.ears.map((e) => e.pivot.children[0])];

    this.phase = Math.random() * 100;
    this.blinkAt = 1 + Math.random() * 4;
    this.blink = 0;
    this.look = { yaw: 0, pitch: 0, bodyYaw: 0 };
    this.saccade = { x: 0, y: 0, at: 0 };
    this.rise = 0;
    this.mouthOpen = 0;
    this.nod = 0;
    this.wave = 0;
    this.joy = 0;
    this.lastMic = 0;
    this.press = [0, 0];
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
      this.tag.material.map?.dispose();
      this.tag.material.map = tagTexture(this.letter(agent), collarOf(agent));
      this.tag.material.needsUpdate = true;
    }
    if (before && before.posture !== agent.posture && agent.posture === "done") this.joy = 2.2;
    const screenKey = `${agent.posture}|${agent.doing}|${agent.task}|${JSON.stringify(agent.screen ?? [])}`;
    if (screenKey !== this.screenKey) {
      this.screenKey = screenKey;
      const title = { reading: "Reading", searching: "Searching", writing: "Writing", running: "Running", delegating: "Handing work out", thinking: "Thinking" }[agent.posture] ?? "Working";
      this.term.set(title, agent.screen, agent.doing || agent.task || "", `#${collarOf(agent).toString(16).padStart(6, "0")}`);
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
    this.keyboard.visible = full;
    this.monitor.visible = full && this.screenUp > 0.02;
    this.comms.visible = full;
    this.tip.visible = full;
    if (!full) this.mouth.visible = false;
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

    // Where it looks: at the owner when engaged, else at what it does.
    let target = null;
    const engaged = attention === "listening" || attention === "speaking" || attention === "gazed" || posture === "needs_you" || this.wave > 0;
    if (engaged && ctx.eye) target = ctx.eye;
    else if (ctx.talking && ctx.lookAt) target = ctx.lookAt; // with another agent
    else if (attention === "awaiting") target = null;
    else if ((posture === "delegating" || posture === "waiting") && ctx.lookAt) target = ctx.lookAt;
    else if (ctx.eye && ctx.focused && Math.sin(p * 0.23) > 0.75) target = ctx.eye; // a glance now and then
    const working = ["reading", "writing", "running", "searching"].includes(posture);
    // Nothing to do: its screen down, it settles back and rests.
    const resting = (posture === "idle" || (posture === "done" && this.joy <= 0)) && !engaged && attention !== "awaiting";
    // Its screen: keys typed now go to its paws.
    this.term.step(dt, this.detail && this.screenUp > 0.02);
    for (const key of this.term.keys()) {
      const hand = key === "enter" ? 1 : key === "space" ? 0 : this.term.random() < 0.5 ? 0 : 1;
      this.press[hand] = key === "enter" ? 1.4 : 1;
    }
    this.press = this.press.map((v) => Math.max(0, v - dt / 0.09));
    const typing = this.term.typing() || this.press.some((v) => v > 0);
    if (!target && working && attention !== "awaiting") {
      // At its screen, as it works.
      target = this.screen.getWorldPosition(this._at ??= new THREE.Vector3());
    }

    // How far it rises over its desk says how present it is: up to look
    // at you or wave, at ease while it works, down to its eyes while it
    // waits its turn, and a hop when it is done.
    let rise = 0;
    if (posture === "needs_you" || this.wave > 0) rise = 0.09;
    else if (engaged) rise = 0.04;
    else if (posture === "queued" || posture === "stopped") rise = -0.105;
    else if (posture === "failed") rise = -0.07;
    else if (posture === "waiting") rise = -0.04;
    else if (["reading", "writing", "running", "searching"].includes(posture) || typing) rise = -0.025;
    else if (resting) rise = -0.035;
    const hop = this.joy > 0 ? Math.abs(Math.sin(this.joy * 6)) * 0.09 * (this.joy / 2.2) : 0;
    this.rise = damp(this.rise, rise, 5, dt);
    // At rest it breathes slower and deeper.
    const breath = resting ? Math.sin(p * 0.9) * 1.6 : Math.sin(p * 1.7);
    this.head.position.y = HEAD_REST + this.rise + hop + breath * 0.003;
    this.head.scale.set(1 + breath * 0.006, 1 - breath * 0.004, 1 + breath * 0.006);

    let yaw = 0;
    let pitch = 0;
    if (target) {
      const local = this.craft.worldToLocal(target.clone());
      local.y -= this.head.position.y;
      yaw = Math.atan2(local.x, local.z);
      pitch = -Math.atan2(local.y, Math.hypot(local.x, local.z));
    } else {
      switch (posture) {
        case "reading": case "writing": case "running": pitch = 0.2; yaw = 0; break;
        case "searching": pitch = 0.3; yaw = 0.5 * Math.sin(p * 1.1); break;
        case "thinking": pitch = -0.22; yaw = 0.25; break;
        case "failed": pitch = 0.4; break;
        case "queued": case "stopped": pitch = 0.08; break;
        case "idle": case "done": pitch = -0.16; yaw = 0.18 * Math.sin(p * 0.13); break;
        default: yaw = 0.25 * Math.sin(p * 0.31); pitch = 0.05 * Math.sin(p * 0.43); break;
      }
      if (attention === "awaiting") { pitch = -0.28; yaw = 0.3; }
    }
    yaw = clamp(yaw, -2.2, 2.2);
    // The Peek turns some of the way when it engages; the head does the rest.
    const bodyShare = engaged ? 0.5 : working ? 0.1 : 0.15;
    this.look.bodyYaw = damp(this.look.bodyYaw, clamp(yaw * bodyShare, -1.2, 1.2), 3, dt);
    const headYaw = clamp(yaw - this.look.bodyYaw, -1.0, 1.0);
    this.look.yaw = damp(this.look.yaw, headYaw, 7, dt);
    this.look.pitch = damp(this.look.pitch, clamp(pitch, -0.45, 0.6), 7, dt);
    this.body.rotation.y = this.look.bodyYaw;

    // Listening: it leans in, ears up, and nods as the owner pauses.
    const listening = attention === "listening";
    if (listening) {
      if (this.lastMic > 0.12 && ctx.mic < 0.05) this.nod = 1;
      this.lastMic = damp(this.lastMic, ctx.mic ?? 0, 10, dt);
    }
    this.nod = Math.max(0, this.nod - dt * 1.8);
    const nod = Math.sin((1 - this.nod) * Math.PI * 2) * 0.14 * this.nod;
    const lean = listening ? 0.08 : 0;
    this.head.rotation.set(this.look.pitch + nod + lean, this.look.yaw, 0, "YXZ");
    const tilt = posture === "thinking" || attention === "awaiting" ? 0.16 : listening ? -0.1 : 0;
    this.head.rotation.z = damp(this.head.rotation.z, tilt, 4, dt);

    // Ears: up when listening, down when it failed, a twitch now and then.
    const earLift = listening ? 0.2 : posture === "failed" || posture === "stopped" ? -0.5 : 0;
    const twitch = Math.sin(p * 13) > 0.995 ? 0.25 : 0;
    for (const ear of this.ears) {
      ear.pivot.rotation.z = damp(ear.pivot.rotation.z, ear.base - ear.side * earLift * 0.7, 8, dt);
      ear.pivot.rotation.x = damp(ear.pivot.rotation.x, -earLift * 0.4 + (ear.side > 0 ? twitch : 0), 10, dt);
    }

    // Eyes: blink, quick looks, happy squint when it is done.
    this.blinkAt -= dt;
    if (this.blinkAt <= 0) { this.blink = 0.16; this.blinkAt = 2 + Math.random() * 4; }
    this.blink = Math.max(0, this.blink - dt);
    const lid = this.blink > 0 ? Math.abs(Math.sin((this.blink / 0.16) * Math.PI)) : 0;
    const happy = this.joy > 0 || posture === "done";
    const sleepy = posture === "queued" || posture === "stopped" ? 0.6 : resting ? 0.5 : 1;
    if (t > this.saccade.at) {
      this.saccade = { x: (Math.random() - 0.5) * 0.01, y: (Math.random() - 0.5) * 0.007, at: t + 0.6 + Math.random() * 1.8 };
    }
    for (const e of this.eyes) {
      const open = (1 - lid * 0.92) * sleepy * (happy ? 0.38 : 1);
      e.pivot.scale.y = damp(e.pivot.scale.y, open, 25, dt);
      e.pivot.position.x = damp(e.pivot.position.x, e.home.x + this.saccade.x, 20, dt);
      e.pivot.position.y = damp(e.pivot.position.y, e.home.y + this.saccade.y + (happy ? 0.005 : 0), 20, dt);
    }

    // Mouth: its syllables and vowels, from the voice's sound. It opens
    // fast on each syllable and closes a little slower between them, as
    // a jaw does.
    const speaking = attention === "speaking";
    const lips = speaking ? ctx.mouth ?? { open: clamp((ctx.voice ?? 0) * 3.2, 0, 1), wide: 0.5 } : { open: 0, wide: 0.5 };
    const level = speaking ? clamp((ctx.voice ?? 0) * 3.2, 0, 1) : 0;
    this.mouthOpen = damp(this.mouthOpen, lips.open, lips.open > this.mouthOpen ? 38 : 16, dt);
    this.mouthWide = damp(this.mouthWide ?? 0.5, lips.wide, 14, dt);
    // A speaker's mouth shows even from afar: who talks must be seen to.
    this.mouth.visible = (this.detail || speaking) && this.mouthOpen > 0.03;
    if (this.mouth.visible) openMouth(this.mouth.geometry, this.mouthOpen, this.mouthWide);

    // Mittens: on the rim at rest; a wave, a mitten to its chin, typing,
    // a beat as it talks, both up for joy.
    const busy = (working || typing) && !engaged;
    const [L, R] = this.mittens;
    const want = [this.rest[0].clone(), this.rest[1].clone()];
    const headY = this.head.position.y;
    const sway = Math.sin(p * 1.3) * 0.006;
    want[0].y += sway;
    want[1].y -= sway;
    if (busy) {
      // At the keyboard: each key its screen types is a paw's press, so
      // its hands type what appears; between keys they hover, and while
      // output comes they rest on the keys. Reading, one paw rests aside.
      const k = this.keyboard.position;
      const lift = (i) => (typing ? 0.014 * (1 - Math.min(1, this.press[i])) : 0.004);
      want[0].set(k.x - 0.05, RIM + 0.03 + lift(0), k.z - 0.005);
      want[1].set(k.x + 0.05, RIM + 0.03 + lift(1), k.z + 0.005);
      // The Enter key is at the right, a reach further.
      if (this.press[1] > 1) want[1].x += 0.02;
      if (!typing && (posture === "reading" || posture === "searching")) want[0].set(-0.13, RIM + 0.035, 0.2);
    } else if (posture === "needs_you" || this.wave > 0) {
      want[1].set(0.27, headY + 0.13 + Math.sin(p * 9) * 0.03, 0.08 + Math.sin(p * 9) * 0.025);
    } else if (posture === "thinking" || attention === "awaiting") {
      // A paw up at its cheek, as it thinks (its chin is below the rim).
      want[1].set(0.19, headY - 0.06, 0.13);
    } else if (posture === "delegating") {
      want[1].set(0.3, RIM + 0.09, 0.2);
    } else if (attention === "speaking") {
      want[1].set(0.2, RIM + 0.07 + level * 0.06, 0.27 + level * 0.03);
    } else if (attention === "listening") {
      want[0].set(-0.1, RIM + 0.035, 0.235);
      want[1].set(0.1, RIM + 0.035, 0.235);
    } else if (resting) {
      // Paws folded together on the rim.
      want[0].set(-0.035, RIM + 0.03, 0.215);
      want[1].set(0.03, RIM + 0.042, 0.225);
    }
    if (this.joy > 0) {
      want[0].set(-0.25, headY + 0.1, 0.06);
      want[1].set(0.25, headY + 0.1, 0.06);
    }
    L.position.lerp(want[0], 1 - Math.exp(-10 * dt));
    R.position.lerp(want[1], 1 - Math.exp(-10 * dt));
    // Paws lie flat on the rim and the keys; raised, their fingers turn up.
    for (const [i, mitten] of this.mittens.entries()) {
      const up = clamp((mitten.position.y - RIM - 0.05) / 0.15, 0, 1);
      mitten.rotation.x = damp(mitten.rotation.x, 0.12 - up * 1.4, 8, dt);
      mitten.rotation.z = damp(mitten.rotation.z, (i === 0 ? 1 : -1) * up * 0.2, 8, dt);
      mitten.rotation.y = damp(mitten.rotation.y, (i === 0 ? 1 : -1) * 0.18 * (1 - up), 8, dt);
    }
    // The screen rises while it works and folds into its slot otherwise.
    const active = working || typing || posture === "thinking" || posture === "delegating";
    // A look leaves it up; a conversation dips it below its eyes.
    const talking = attention === "listening" || attention === "speaking" || posture === "needs_you" || this.wave > 0;
    const screenTo = active ? (talking ? 0.4 : 1) : 0;
    this.screenUp = damp(this.screenUp, screenTo, 4, dt);
    // It unrolls up out of its slot (scaled from its bottom edge), so it
    // never passes through the cowling's tapered wall.
    this.monitor.scale.y = Math.max(0.001, this.screenUp);
    this.monitor.visible = this.detail && this.screenUp > 0.02;
    // Arms follow the mittens, from the shoulder to the wrist.
    for (const [i, arm] of this.arms.entries()) {
      const wrist = this._wrist ??= new THREE.Vector3();
      wrist.set(0, 0.002, -0.036).applyQuaternion(this.mittens[i].quaternion).add(this.mittens[i].position);
      const dir = wrist.sub(this.shoulders[i]);
      const length = dir.length();
      arm.quaternion.setFromUnitVectors(UP, dir.divideScalar(length));
      arm.scale.y = length;
    }
    this.halo.scale.setScalar(1 + 0.04 * Math.sin(p * 3));
    // The pod bobs; its thruster breathes; the antenna blinks; comms light
    // with the voice (its own or the owner's while it listens).
    this.craft.position.y = HOVER + Math.sin(p * 1.1) * 0.006;
    // Flying, its thruster burns bright.
    this.thrust.material.opacity = (this.flying ? 0.85 : 0.45) + 0.1 * Math.sin(p * 5.3);
    this.thrust.scale.setScalar(this.flying ? 1.35 : 1);
    this.tip.visible = this.detail && Math.sin(p * 2.4) > 0.6;
    const talk = attention === "speaking" ? level : listening ? clamp((ctx.mic ?? 0) * 3, 0, 1) : 0;
    this.comms.material.opacity = 0.22 + talk * 0.7 + (attention ? 0.15 : 0);
    this.comms.scale.setScalar(1 + talk * 0.25);
  }

  /** Where something handed to it lands (over its desk), world space. */
  hands() {
    return this.body.localToWorld(new THREE.Vector3(0, RIM + 0.08, 0.24));
  }

  /** Over its head (for speech bubbles and the voice), world space. */
  headTop() {
    return this.head.localToWorld(new THREE.Vector3(0, HEAD_C + 0.3, 0));
  }

  dispose() {
    this.tag.material.map?.dispose();
    this.tag.material.dispose();
    this.term.dispose();
    this.screenMaterial.dispose();
    this.comms.material.dispose();
  }
}

// The control panel: the conversation brought close (to read), all the
// owner's conversations, their Memory, Automations, Settings and System
// on a console at their front right. Closed, it is a slim pedestal with
// one glowing key; pressed, the console rises and its screen tilts up.
// Physical keys choose the page; the screen is a display drawn in
// the brand's type, with switches and buttons that answer a pinch from
// afar or a fingertip on the glass. Its pages and what may be done there
// come from the shared client (`aidaemon_client_core::room::panel`):
// the console only draws and asks.

import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { C, TONE, TYPE, Spring, canvasTexture, fit, fontsReady, roundRect, setType, sound, wrapText } from "./ui.js";
import { surfaces } from "./world.js";

const TABS = [
  { id: "conversations", label: "Chats" },
  { id: "conversation", label: "Read" },
  { id: "memory", label: "Memory" },
  { id: "automations", label: "Automations" },
  { id: "settings", label: "Settings" },
  { id: "system", label: "System" },
];

// The screen: 16:10, drawn at about 1900 px a metre.
const SCREEN_W = 0.84;
const SCREEN_H = 0.525;
const PX_W = 1600;
const PX_H = 1000;
// Layout is in logical px, drawn 1.3 times up: type large enough to read
// at arm's length in a headset.
const K = 1.3;
const LW = PX_W / K;
const LH = PX_H / K;
const PAD = 44;

// Where it stands, in the stage: front right of the owner, facing them.
const SPOT = new THREE.Vector3(0.66, 0, -0.46);
// Where the owner set it down, kept on this device.
const SPOT_KEY = "aidaemon.vr.panel-spot";
// How near and how far from where the owner stands it may go (m).
const NEAREST = 0.45;
const FARTHEST = 2.4;
const HEAD_Y = 1.0;
const TILT = -0.5;

/** A rounded rectangle drawn by a shader: crisp at any size it springs to. */
function highlightMaterial() {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    toneMapped: false,
    uniforms: {
      size: { value: new THREE.Vector2(0.1, 0.05) },
      radius: { value: 0.01 },
      color: { value: new THREE.Color(C.teal) },
      fill: { value: 0.12 },
      ring: { value: 0.0016 },
      opacity: { value: 0 },
    },
    vertexShader: "varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.); }",
    fragmentShader: `
      uniform vec2 size; uniform float radius; uniform vec3 color; uniform float fill; uniform float ring; uniform float opacity;
      varying vec2 vUv;
      void main(){
        vec2 p = (vUv - 0.5) * size;
        vec2 q = abs(p) - size * 0.5 + radius;
        float d = length(max(q, 0.)) + min(max(q.x, q.y), 0.) - radius;
        float aa = fwidth(d);
        float inside = 1. - smoothstep(-aa, aa, d);
        float edge = 1. - smoothstep(0., aa * 1.5, abs(d + ring) - ring);
        gl_FragColor = vec4(color, opacity * max(inside * fill, edge));
      }`,
  });
}

function icon(g, id, x, y, s, color) {
  g.save();
  g.translate(x, y);
  g.strokeStyle = color;
  g.fillStyle = color;
  g.lineWidth = s * 0.09;
  g.lineCap = "round";
  g.lineJoin = "round";
  const r = s / 2;
  g.beginPath();
  switch (id) {
    case "conversations": // two speech bubbles
      g.roundRect(-r * 0.8, -r * 0.7, r * 1.1, r * 0.8, r * 0.2);
      g.moveTo(-r * 0.5, r * 0.1); g.lineTo(-r * 0.5, r * 0.4); g.lineTo(-r * 0.2, r * 0.1);
      g.roundRect(-r * 0.05, r * 0.05, r * 0.85, r * 0.65, r * 0.2);
      break;
    case "conversation": // lines of a page
      for (const [yy, w] of [[-0.6, 0.75], [-0.2, 0.75], [0.2, 0.75], [0.6, 0.2]]) { g.moveTo(-r * 0.75, r * yy); g.lineTo(r * w, r * yy); }
      break;
    case "memory": // a stack of cards
      g.roundRect(-r * 0.75, -r * 0.55, r * 1.5, r * 1.1, r * 0.18);
      g.moveTo(-r * 0.55, -r * 0.8); g.lineTo(r * 0.55, -r * 0.8);
      g.moveTo(-r * 0.4, -r * 0.1); g.lineTo(r * 0.4, -r * 0.1);
      g.moveTo(-r * 0.4, r * 0.2); g.lineTo(r * 0.15, r * 0.2);
      break;
    case "automations": // a clock with a return arrow
      g.arc(0, 0, r * 0.72, -Math.PI * 0.35, Math.PI * 1.45);
      g.moveTo(0, -r * 0.38); g.lineTo(0, 0); g.lineTo(r * 0.3, r * 0.2);
      g.moveTo(r * 0.38, -r * 0.82); g.lineTo(r * 0.48, -r * 0.55); g.lineTo(r * 0.2, -r * 0.48);
      break;
    case "settings": // three sliders
      for (const [yy, kx] of [[-0.5, 0.25], [0, -0.3], [0.5, 0.1]]) {
        g.moveTo(-r * 0.75, r * yy); g.lineTo(r * 0.75, r * yy);
        g.moveTo(r * kx + r * 0.12, r * yy); g.arc(r * kx, r * yy, r * 0.12, 0, Math.PI * 2);
      }
      break;
    case "system": // a pulse
      g.moveTo(-r * 0.8, 0); g.lineTo(-r * 0.35, 0); g.lineTo(-r * 0.15, -r * 0.55);
      g.lineTo(r * 0.1, r * 0.55); g.lineTo(r * 0.3, 0); g.lineTo(r * 0.8, 0);
      break;
    case "open": // the Peek's head
      g.arc(0, r * 0.1, r * 0.62, 0, Math.PI * 2);
      g.moveTo(-r * 0.5, -r * 0.25); g.lineTo(-r * 0.42, -r * 0.75); g.lineTo(-r * 0.12, -r * 0.48);
      g.moveTo(r * 0.5, -r * 0.25); g.lineTo(r * 0.42, -r * 0.75); g.lineTo(r * 0.12, -r * 0.48);
      g.stroke();
      g.beginPath();
      g.arc(-r * 0.22, r * 0.08, r * 0.08, 0, Math.PI * 2);
      g.arc(r * 0.22, r * 0.08, r * 0.08, 0, Math.PI * 2);
      g.fill();
      g.beginPath();
      g.arc(0, r * 0.2, r * 0.18, 0.2 * Math.PI, 0.8 * Math.PI);
      break;
    default:
      break;
  }
  g.stroke();
  g.restore();
}

/** A key cap's face: an icon over its word. */
function keyFace(id, label, active) {
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  const g = c.getContext("2d");
  g.fillStyle = active ? "#1d3b37" : C.raised;
  g.fillRect(0, 0, 256, 256);
  icon(g, id, 128, label ? 98 : 128, label ? 104 : 128, active ? C.teal : C.ink);
  if (label) {
    setType(g, "overline", active ? C.teal : C.ink2, label.length > 8 ? 1.9 : 2.3);
    g.textAlign = "center";
    g.fillText(label.toUpperCase(), 128, 212);
  }
  return canvasTexture(c);
}

export class Panel {
  /** `wasm`: the room's module (panel_open, panel_page, panel_act). */
  constructor(stage, wasm, { say } = {}) {
    this.wasm = wasm;
    this.say = say ?? (() => {});
    this.group = new THREE.Group();
    this.group.name = "panel";
    stage.add(this.group);
    // Where the owner last set it down, else at their front right.
    let kept = null;
    try { kept = JSON.parse(localStorage.getItem(SPOT_KEY) ?? "null"); } catch {}
    this.moveTo(kept && Number.isFinite(kept.x) && Number.isFinite(kept.z) ? new THREE.Vector3(kept.x, 0, kept.z) : SPOT);
    this.moving = false;
    this.isOpen = false;
    this.tab = "conversations";
    this.pageIndex = 0;
    this.pageJson = "";
    this.page = null;
    this.regions = [];
    this.hoverId = null;
    this.armed = null;
    this.toast = null;
    this.lift = new Spring(0, { speed: 9, bounce: 0.25 });
    this.tilt = new Spring(-Math.PI / 2, { speed: 8, bounce: 0.15 });
    this.glow = new Spring(0, { speed: 6 });
    this.build();
  }

  build() {
    const s = surfaces();
    const graphite = new THREE.MeshPhysicalMaterial({ color: 0x1b1c20, roughness: 0.42, metalness: 0.15, clearcoat: 0.6, clearcoatRoughness: 0.25 });
    // The foot and its column.
    const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.17, 0.19, 0.022, 48).translate(0, 0.011, 0), s.blackSteel);
    foot.receiveShadow = true;
    this.column = new THREE.Mesh(new RoundedBoxGeometry(0.07, 1, 0.05, 3, 0.012).translate(0, 0.5, 0), s.steel);
    this.column.castShadow = true;
    // A grip ring around the column: pinch and hold it (or the column) and
    // the console follows the hand across the floor.
    this.grip = new THREE.Mesh(new THREE.TorusGeometry(0.052, 0.009, 10, 48).rotateX(Math.PI / 2), new THREE.MeshBasicMaterial({ color: C.teal, toneMapped: false, transparent: true, opacity: 0.35 }));
    this.grip.position.y = 0.62;
    for (const o of [foot, this.column, this.grip]) o.userData.target = { kind: "panel", part: "move" };
    this.group.add(foot, this.column, this.grip);
    // Closed: a puck on the column with the one key that opens it.
    this.puck = new THREE.Group();
    const puckBody = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.08, 0.03, 48), graphite);
    this.puckCap = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.055, 0.014, 48), new THREE.MeshStandardMaterial({ map: keyFace("open", "", true), roughness: 0.5, emissive: C.teal, emissiveIntensity: 0.0 }));
    this.puckCap.material.map.rotation = Math.PI / 2;
    this.puckCap.position.y = 0.019;
    this.puckRing = new THREE.Mesh(new THREE.TorusGeometry(0.066, 0.004, 8, 64).rotateX(Math.PI / 2), new THREE.MeshBasicMaterial({ color: C.teal, toneMapped: false, transparent: true }));
    this.puckRing.position.y = 0.016;
    this.puck.add(puckBody, this.puckCap, this.puckRing);
    this.puck.rotation.x = 0.5;
    this.puck.traverse((o) => { o.userData.target = { kind: "panel", part: "toggle" }; });
    this.group.add(this.puck);

    // Open: the head, hinged at the column's top.
    this.hinge = new THREE.Group();
    this.group.add(this.hinge);
    this.head = new THREE.Group();
    this.hinge.add(this.head);
    const body = new THREE.Mesh(new RoundedBoxGeometry(1.06, 0.62, 0.05, 4, 0.03), graphite);
    body.position.set(-0.03, 0, -0.026);
    body.castShadow = true;
    this.head.add(body);
    // A thin teal light along its lower edge: on while it is open.
    this.lightLine = new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.004, 0.004), new THREE.MeshBasicMaterial({ color: C.teal, toneMapped: false, transparent: true, opacity: 0 }));
    this.lightLine.position.set(0.02, -0.305, 0.002);
    this.head.add(this.lightLine);

    // The screen.
    this.canvas = document.createElement("canvas");
    this.canvas.width = PX_W;
    this.canvas.height = PX_H;
    this.g = this.canvas.getContext("2d");
    this.texture = canvasTexture(this.canvas);
    this.screen = new THREE.Mesh(
      new THREE.PlaneGeometry(SCREEN_W, SCREEN_H),
      new THREE.MeshBasicMaterial({ map: this.texture, toneMapped: false, transparent: true, opacity: 0 }),
    );
    this.screen.position.set(0.07, 0, 0.0015);
    this.screen.userData.target = { kind: "panel", part: "screen" };
    // Glass over it: a faint reflection of the room.
    const glass = new THREE.Mesh(
      new THREE.PlaneGeometry(SCREEN_W + 0.02, SCREEN_H + 0.02),
      new THREE.MeshPhysicalMaterial({ color: 0x000000, roughness: 0.05, metalness: 0, transparent: true, opacity: 0.12, clearcoat: 1, depthWrite: false }),
    );
    glass.position.set(0.07, 0, 0.003);
    glass.raycast = () => {};
    this.head.add(this.screen, glass);

    // What the hand is over, and what it presses: a shape that springs
    // between targets.
    this.highlight = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), highlightMaterial());
    this.highlight.raycast = () => {};
    this.highlight.renderOrder = 20;
    this.highlight.position.z = 0.0035;
    this.head.add(this.highlight);
    this.hl = { x: new Spring(0, { speed: 22 }), y: new Spring(0, { speed: 22 }), w: new Spring(0.1, { speed: 22 }), h: new Spring(0.05, { speed: 22 }), o: new Spring(0, { speed: 18 }), press: new Spring(0, { speed: 30, bounce: 0.4 }) };

    // The page keys, down its left side.
    this.keys = TABS.map((tab, i) => {
      const key = new THREE.Group();
      key.position.set(-0.445, 0.235 - i * 0.094, 0.004);
      key.scale.setScalar(0.8);
      const well = new THREE.Mesh(new RoundedBoxGeometry(0.106, 0.112, 0.01, 2, 0.012), new THREE.MeshStandardMaterial({ color: 0x0c0d0f, roughness: 0.8 }));
      const cap = new THREE.Mesh(new RoundedBoxGeometry(0.094, 0.1, 0.024, 3, 0.012), [
        graphite, graphite, graphite, graphite,
        new THREE.MeshStandardMaterial({ map: keyFace(tab.id, tab.label, false), roughness: 0.55 }),
        graphite,
      ]);
      const led = new THREE.Mesh(new THREE.BoxGeometry(0.004, 0.05, 0.004), new THREE.MeshBasicMaterial({ color: C.teal, toneMapped: false, transparent: true, opacity: 0 }));
      led.position.set(-0.058, 0, 0.004);
      key.add(well, cap, led);
      key.traverse((o) => { o.userData.target = { kind: "panel", part: "key", tab: tab.id }; });
      this.head.add(key);
      return { ...tab, key, cap, led, travel: new Spring(0, { speed: 30, bounce: 0.35 }), hover: new Spring(0, { speed: 16 }) };
    });
    this.hinge.visible = false;
  }

  // ----- Opening and closing ----------------------------------------------

  toggle() {
    if (this.isOpen) this.close();
    else this.open();
  }

  open(tab = this.tab) {
    const was = this.isOpen;
    this.isOpen = true;
    this.hinge.visible = true;
    this.lift.to(1);
    this.tilt.to(TILT);
    this.glow.to(1);
    if (!was) sound.open(this.worldPos());
    this.show(tab);
    clearInterval(this.poll);
    // The page as it is now, a few times a second (it changes when the
    // daemon answers); its read again every so often.
    this.poll = setInterval(() => this.refresh(), 500);
    clearInterval(this.reread);
    this.reread = setInterval(() => { try { this.wasm.panel_open(this.tab); } catch {} }, 20_000);
  }

  close() {
    if (!this.isOpen) return;
    this.isOpen = false;
    this.lift.to(0);
    this.tilt.to(-Math.PI / 2);
    this.glow.to(0);
    sound.close(this.worldPos());
    clearInterval(this.poll);
    clearInterval(this.reread);
    try { this.wasm.panel_open(undefined); } catch {}
  }

  show(tab) {
    if (tab !== this.tab) {
      this.pageIndex = 0;
      this.armed = null;
    }
    this.tab = tab;
    for (const k of this.keys) {
      const active = k.id === tab;
      k.cap.material[4].map.dispose();
      k.cap.material[4].map = keyFace(k.id, k.label, active);
      k.cap.material[4].needsUpdate = true;
    }
    try { this.wasm.panel_open(tab); } catch (e) { this.note(String(e?.message ?? e), "bad"); }
    this.pageJson = "";
    this.refresh();
  }

  refresh() {
    let json;
    try { json = this.wasm.panel_page(this.tab); } catch { return; }
    if (json === this.pageJson && !this.dirty) return;
    this.pageJson = json;
    this.page = JSON.parse(json);
    this.draw();
  }

  note(text, tone = "good") {
    this.toast = { text, tone, at: performance.now(), until: performance.now() + 2600 };
    this.dirty = true;
    this.draw();
    clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => { this.toast = null; this.draw(); }, 2700);
  }

  worldPos() {
    return this.head.getWorldPosition(new THREE.Vector3());
  }

  // ----- The screen -------------------------------------------------------

  draw() {
    this.dirty = false;
    const g = this.g;
    const page = this.page;
    this.regions = [];
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, PX_W, PX_H);
    g.setTransform(K, 0, 0, K, 0, 0);
    // The display: graphite with a faint vignette.
    const bg = g.createLinearGradient(0, 0, 0, LH);
    bg.addColorStop(0, "#17181c");
    bg.addColorStop(1, "#111215");
    g.fillStyle = bg;
    roundRect(g, 0, 0, LW, LH, 36);
    g.fill();
    g.textBaseline = "alphabetic";
    g.textAlign = "left";

    // Header: the page's name and how fresh it is.
    setType(g, "overline", C.ink3, 1.15);
    g.fillText("AIDAEMON · CONTROL PANEL", PAD, PAD + 14);
    setType(g, "display", C.ink, 1.3);
    g.fillText(page?.title ?? TABS.find((t) => t.id === this.tab).label, PAD, PAD + 72);
    const state = page?.state ?? "loading";
    const pill = state === "ready" ? ["Live", C.teal] : state === "failed" ? ["Can't read", C.red] : ["Reading…", C.ink3];
    setType(g, "label", pill[1], 1.1);
    const pw = g.measureText(pill[0]).width + 64;
    g.fillStyle = pill[1] + "22";
    roundRect(g, LW - PAD - pw, PAD + 24, pw, 52, 26);
    g.fill();
    g.fillStyle = pill[1];
    g.beginPath();
    g.arc(LW - PAD - pw + 26, PAD + 50, 7, 0, Math.PI * 2);
    g.fill();
    setType(g, "label", pill[1], 1.1);
    g.fillText(pill[0], LW - PAD - pw + 44, PAD + 59);
    let y = PAD + 98;

    if (!page || state !== "ready") {
      setType(g, "body", state === "failed" ? C.red : C.ink2, 1.2);
      const text = state === "failed" ? page.error : "One moment…";
      wrapText(g, text, LW - PAD * 2, 4).forEach((line, i) => g.fillText(line, PAD, y + 40 + i * 40));
      this.footer(1, 0);
      this.texture.needsUpdate = true;
      return;
    }

    // Stats: tiles across the top.
    if (page.stats?.length) {
      const n = page.stats.length;
      const gap = 18;
      const w = (LW - PAD * 2 - gap * (n - 1)) / n;
      page.stats.forEach((stat, i) => {
        const x = PAD + i * (w + gap);
        g.fillStyle = C.raised;
        roundRect(g, x, y, w, 92, 20);
        g.fill();
        setType(g, "overline", C.ink3, 1.1);
        g.fillText(fit(g, stat.label.toUpperCase(), w - 48), x + 22, y + 32);
        let size = 1.05;
        setType(g, "number", TONE[stat.tone] ?? C.ink, size);
        while (size > 0.6 && g.measureText(stat.value).width > w - 48) setType(g, "number", TONE[stat.tone] ?? C.ink, (size -= 0.05));
        g.fillText(fit(g, stat.value, w - 48), x + 22, y + 74);
      });
      y += 92 + 16;
    }

    // A note and the page's own buttons.
    if (page.note || page.actions?.length) {
      let right = LW - PAD;
      for (const action of [...(page.actions ?? [])].reverse()) {
        const w = this.button(g, action, right, y, "page:" + JSON.stringify(action.intent), true);
        right -= w + 14;
      }
      if (page.note) {
        setType(g, "body", C.amber, 1.0);
        g.fillText(fit(g, page.note, right - PAD - 20), PAD, y + 36);
      }
      y += 70;
    }

    // The list, a page at a time.
    const listTop = y;
    const listBottom = LH - PAD - 64;
    const rows = [];
    for (const section of page.sections ?? []) {
      if (section.title) rows.push({ header: section.title });
      for (const row of section.rows) rows.push(...(row.whole ? this.pieces(g, row) : [row]));
    }
    const pages = [];
    let current = [];
    let h = 0;
    for (const row of rows) {
      const rh = this.rowHeight(g, row);
      if (h + rh > listBottom - listTop && current.length) {
        // A heading never ends a page.
        const carried = current.at(-1)?.header ? [current.pop()] : [];
        pages.push(current);
        current = carried;
        h = carried.reduce((s, r) => s + this.rowHeight(g, r), 0);
      }
      current.push(row);
      h += rh;
    }
    if (current.length) pages.push(current);
    if (!pages.length) pages.push([]);
    this.pageIndex = Math.min(this.pageIndex, pages.length - 1);
    y = listTop;
    for (const row of pages[this.pageIndex]) y = this.drawRow(g, row, y);
    if (!rows.length) {
      setType(g, "body", C.ink3, 1.1);
      g.fillText("Nothing here yet.", PAD, y + 40);
    }
    this.footer(pages.length, this.pageIndex);
    this.texture.needsUpdate = true;
    this.placeHighlight(true);
  }

  /** A row to be read whole, as pieces a page can end between. */
  pieces(g, row) {
    setType(g, "body", C.ink, 1.05);
    const lines = wrapText(g, row.detail, LW - PAD * 2 - 32);
    const out = [{ ...row, lines: lines.slice(0, 4), first: true }];
    for (let i = 4; i < lines.length; i += 4) out.push({ lines: lines.slice(i, i + 4), tone: row.tone });
    return out;
  }

  rowHeight(g, row) {
    if (row.header) return 40;
    if (row.lines) return (row.first ? 48 : 0) + row.lines.length * 36 + 8;
    let h = 14 + 34;
    if (row.detail) {
      setType(g, "body", C.ink2, 0.95);
      h += Math.min(2, wrapText(g, row.detail, this.textWidth(row), 2).length) * 30;
    }
    if (row.meta) h += 27;
    return Math.max(h + 16, 92);
  }

  textWidth(row) {
    const right = row.switch ? 150 : row.actions?.length ? 150 * row.actions.length + 20 : 0;
    return LW - PAD * 2 - 40 - right;
  }

  drawRow(g, row, y) {
    if (row.header) {
      setType(g, "overline", C.ink3, 1.15);
      g.fillText(row.header.toUpperCase(), PAD, y + 30);
      return y + 40;
    }
    const h = this.rowHeight(g, row);
    if (row.lines) {
      const left = PAD + 32;
      if (row.first) {
        g.fillStyle = TONE[row.tone] ?? C.ink;
        g.beginPath();
        g.arc(PAD + 8, y + 26, 7, 0, Math.PI * 2);
        g.fill();
        setType(g, "overline", C.ink2, 1.25);
        g.fillText([row.title, row.meta].filter(Boolean).join(" · ").toUpperCase(), left, y + 33);
      }
      setType(g, "body", C.ink, 1.05);
      row.lines.forEach((line, i) => g.fillText(line, left, y + (row.first ? 48 : 0) + 28 + i * 36));
      return y + h;
    }
    // A hairline between rows; a tone dot at the start.
    g.fillStyle = C.line;
    g.fillRect(PAD, y + h - 1, LW - PAD * 2, 1);
    g.fillStyle = TONE[row.tone] ?? C.ink;
    g.beginPath();
    g.arc(PAD + 8, y + 34, 7, 0, Math.PI * 2);
    g.fill();
    const x = PAD + 32;
    const width = this.textWidth(row);
    let ty = y + 42;
    setType(g, "heading", row.tone === "muted" ? C.ink2 : C.ink, 1.0);
    g.fillText(fit(g, row.title, width), x, ty);
    if (row.detail) {
      setType(g, "body", C.ink2, 0.95);
      for (const line of wrapText(g, row.detail, width, 2)) {
        ty += 30;
        g.fillText(line, x, ty);
      }
    }
    if (row.meta) {
      ty += 27;
      setType(g, "caption", C.ink3, 1.0);
      g.fillText(fit(g, row.meta, width), x, ty);
    }
    // Its controls, on the right, centred on its first line.
    let right = LW - PAD;
    const cy = y + 14;
    if (row.switch) {
      this.drawSwitch(g, right - 112, cy, row.switch.on, "switch:" + row.id, row.switch.intent);
    }
    for (const action of [...(row.actions ?? [])].reverse()) {
      const w = this.button(g, action, right, cy, `row:${row.id}:${action.label}`);
      right -= w + 14;
    }
    return y + h;
  }

  drawSwitch(g, x, y, on, id, intent) {
    const w = 112;
    const h = 60;
    g.fillStyle = on ? C.teal : "#3a3d45";
    roundRect(g, x, y, w, h, h / 2);
    g.fill();
    g.fillStyle = on ? "#062b26" : C.ink;
    g.beginPath();
    g.arc(on ? x + w - h / 2 : x + h / 2, y + h / 2, h / 2 - 7, 0, Math.PI * 2);
    g.fill();
    this.regions.push({ id, x: x - 10, y: y - 10, w: w + 20, h: h + 20, r: (h + 20) / 2, intent, kind: "switch", on });
  }

  /** A pill button right-aligned at `right`; its width. */
  button(g, action, right, y, id, filled = false) {
    const armed = this.armed?.id === id;
    const label = armed ? "Press again" : action.label;
    setType(g, "label", C.ink, 1.05);
    const w = Math.max(120, g.measureText(label).width + 56);
    const h = 60;
    const x = right - w;
    if (armed || (action.danger && filled)) {
      g.fillStyle = C.red;
      roundRect(g, x, y, w, h, h / 2);
      g.fill();
    } else if (filled) {
      g.fillStyle = C.teal;
      roundRect(g, x, y, w, h, h / 2);
      g.fill();
    } else {
      g.strokeStyle = action.danger ? C.red + "aa" : "#4a4e57";
      g.lineWidth = 2.5;
      roundRect(g, x + 1.5, y + 1.5, w - 3, h - 3, h / 2);
      g.stroke();
    }
    setType(g, "label", armed ? "#2b0606" : filled ? "#062b26" : action.danger ? C.red : C.ink, 1.05);
    g.textAlign = "center";
    g.fillText(label, x + w / 2, y + 40);
    g.textAlign = "left";
    this.regions.push({ id, x: x - 6, y: y - 6, w: w + 12, h: h + 12, r: (h + 12) / 2, intent: action.intent, danger: action.danger, kind: "action", label: action.label });
    return w;
  }

  footer(count, index) {
    const g = this.g;
    const y = LH - PAD - 44;
    if (count > 1) {
      const mid = LW / 2;
      setType(g, "label", C.ink2, 1.05);
      g.textAlign = "center";
      g.fillText(`${index + 1} of ${count}`, mid, y + 38);
      g.textAlign = "left";
      for (const [dir, x] of [[-1, mid - 190], [1, mid + 110]]) {
        const enabled = dir < 0 ? index > 0 : index < count - 1;
        g.strokeStyle = enabled ? "#4a4e57" : "#2a2c31";
        g.lineWidth = 2.5;
        roundRect(g, x, y, 80, 56, 28);
        g.stroke();
        g.strokeStyle = enabled ? C.ink : C.ink3;
        g.lineWidth = 4;
        g.beginPath();
        g.moveTo(x + 40 - dir * 8, y + 16);
        g.lineTo(x + 40 + dir * 8, y + 28);
        g.lineTo(x + 40 - dir * 8, y + 40);
        g.stroke();
        if (enabled) this.regions.push({ id: `page:${dir}`, x: x - 8, y: y - 8, w: 96, h: 72, r: 36, kind: "page", dir });
      }
    }
    // What just happened, at the left.
    if (this.toast) {
      const color = TONE[this.toast.tone] ?? C.teal;
      g.fillStyle = color;
      g.beginPath();
      g.arc(PAD + 10, y + 28, 8, 0, Math.PI * 2);
      g.fill();
      setType(g, "label", color, 1.05);
      g.fillText(fit(g, this.toast.text, 440), PAD + 30, y + 37);
    } else {
      setType(g, "caption", C.ink3, 1.0);
      g.fillText("Pinch or touch the glass", PAD, y + 36);
    }
  }

  // ----- Pointing and pressing ---------------------------------------------

  /** Where a region (by its label or id) is on the glass, in the world. */
  regionPoint(labelOrId, out = 0) {
    const r = this.regions.find((x) => x.label === labelOrId || x.id === labelOrId);
    if (!r) return null;
    const local = new THREE.Vector3(
      this.screen.position.x - SCREEN_W / 2 + ((r.x + r.w / 2) / LW) * SCREEN_W,
      SCREEN_H / 2 - ((r.y + r.h / 2) / LH) * SCREEN_H,
      0,
    );
    return this.screen.localToWorld(local.sub(this.screen.position).add(new THREE.Vector3(0, 0, out)));
  }

  /** Screen uv → the region under it. */
  regionAt(uv) {
    if (!uv) return null;
    const x = uv.x * LW;
    const y = (1 - uv.y) * LH;
    return this.regions.find((r) => x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) ?? null;
  }

  /** What the owner's ray or finger is over (a pick result, or null). */
  hover(hit) {
    let id = null;
    if (hit?.kind === "panel") {
      if (hit.part === "screen") id = this.regionAt(hit.uv)?.id ?? null;
      else if (hit.part === "key") id = "key:" + hit.tab;
      else if (hit.part === "toggle") id = "toggle";
      else if (hit.part === "move") id = "move";
    }
    if (id !== this.hoverId) {
      this.hoverId = id;
      if (id) sound.hover(hit.point);
      this.placeHighlight(false);
    }
    for (const k of this.keys) k.hover.to(this.hoverId === "key:" + k.id ? 1 : 0);
  }

  placeHighlight(instant) {
    const region = this.regions.find((r) => r.id === this.hoverId);
    if (!region || !this.isOpen) {
      this.hl.o.to(0);
      return;
    }
    const k = SCREEN_W / LW;
    const cx = this.screen.position.x - SCREEN_W / 2 + (region.x + region.w / 2) * k;
    const cy = SCREEN_H / 2 - (region.y + region.h / 2) * k;
    const set = (s, v) => (instant && this.hl.o.value < 0.05 ? s.set(v) : s.to(v));
    set(this.hl.x, cx);
    set(this.hl.y, cy);
    set(this.hl.w, region.w * k);
    set(this.hl.h, region.h * k);
    this.highlight.material.uniforms.radius.value = region.r * k;
    this.highlight.material.uniforms.color.value.set(region.danger || this.armed?.id === region.id ? C.red : C.teal);
    this.hl.o.to(1);
  }

  /**
   * Set the console down at `point` (the stage's floor, its own space),
   * no nearer or farther than it may go, facing where the owner stands.
   */
  moveTo(point) {
    const flat = new THREE.Vector3(point.x, 0, point.z);
    const d = flat.length();
    if (d < 1e-3) flat.set(SPOT.x, 0, SPOT.z);
    else flat.multiplyScalar(Math.min(FARTHEST, Math.max(NEAREST, d)) / d);
    this.group.position.copy(flat);
    this.group.rotation.y = Math.atan2(-flat.x, -flat.z);
  }

  /** Moving it starts or ends; where it ends is kept. */
  setMoving(on) {
    if (this.moving && !on) {
      const p = this.group.position;
      try { localStorage.setItem(SPOT_KEY, JSON.stringify({ x: +p.x.toFixed(3), z: +p.z.toFixed(3) })); } catch {}
      sound.press(this.group.getWorldPosition(new THREE.Vector3()));
    }
    if (!this.moving && on) sound.hover(this.group.getWorldPosition(new THREE.Vector3()));
    this.moving = on;
  }

  /** A pinch or a tap landed on `hit` (a pick result of kind "panel"). */
  press(hit) {
    // The grip moves it (a pinch held on it), it presses nothing.
    if (hit.part === "move") return;
    if (hit.part === "toggle") {
      sound.press(hit.point);
      this.toggle();
      return;
    }
    if (hit.part === "key") {
      const key = this.keys.find((k) => k.id === hit.tab);
      key.travel.velocity = -0.35;
      sound.press(hit.point);
      // The key of the page shown closes the panel, as the puck does.
      if (!this.isOpen) this.open(hit.tab);
      else if (hit.tab === this.tab) this.close();
      else this.show(hit.tab);
      return;
    }
    const region = this.regionAt(hit.uv);
    if (!region) return;
    this.hl.press.velocity = -6;
    if (region.kind === "page") {
      sound.press(hit.point);
      this.pageIndex += region.dir;
      this.draw();
      return;
    }
    if (region.danger && this.armed?.id !== region.id) {
      // Cannot be undone: a second press, within a few seconds.
      sound.press(hit.point);
      this.armed = { id: region.id };
      clearTimeout(this.armTimer);
      this.armTimer = setTimeout(() => { this.armed = null; this.draw(); }, 3500);
      this.draw();
      return;
    }
    this.armed = null;
    let done;
    try {
      done = this.wasm.panel_act(JSON.stringify(region.intent));
    } catch (e) {
      sound.error(hit.point);
      this.note(String(e?.message ?? e), "bad");
      return;
    }
    if (region.kind === "switch") (region.on ? sound.off : sound.on).call(sound, hit.point);
    else sound.press(hit.point);
    this.note(done, "good");
  }

  /**
   * A fingertip (world position) near the glass or a key: it hovers when
   * close and presses when it goes in. `state` is the hand's own memory.
   */
  poke(tip, state) {
    if (!this.isOpen || this.lift.value < 0.9) {
      // Closed: only the puck can be pressed (open, it is folded away
      // under the glass: the key of the page shown closes it).
      const local = this.puck.worldToLocal(tip.clone());
      const near = Math.hypot(local.x, local.z) < 0.07 && local.y < 0.04 && local.y > -0.03;
      if (near && !state.down) {
        state.down = true;
        this.press({ kind: "panel", part: "toggle", point: tip });
      } else if (!near) state.down = false;
      return near ? { kind: "panel", part: "toggle", point: tip } : null;
    }
    for (const k of this.keys) {
      const local = k.key.worldToLocal(tip.clone());
      const inside = Math.abs(local.x) < 0.05 && Math.abs(local.y) < 0.055;
      if (inside && local.z < 0.05 && local.z > -0.03) {
        const hit = { kind: "panel", part: "key", tab: k.id, point: tip };
        if (local.z < 0.012 && !state.down) {
          state.down = true;
          this.press(hit);
        } else if (local.z > 0.025) state.down = false;
        return hit;
      }
    }
    const local = this.screen.worldToLocal(tip.clone());
    const uv = new THREE.Vector2(local.x / SCREEN_W + 0.5, local.y / SCREEN_H + 0.5);
    if (uv.x < 0 || uv.x > 1 || uv.y < 0 || uv.y > 1 || local.z > 0.06 || local.z < -0.03) {
      state.down = false;
      return null;
    }
    const hit = { kind: "panel", part: "screen", uv, point: tip };
    if (local.z < 0.006 && !state.down) {
      state.down = true;
      this.press(hit);
    } else if (local.z > 0.02) state.down = false;
    return hit;
  }

  // ----- Motion -----------------------------------------------------------

  update(t, dt) {
    const lift = this.lift.step(dt);
    const tilt = this.tilt.step(dt);
    const glow = this.glow.step(dt);
    const open = Math.max(0, Math.min(1.2, lift));
    // The column rises; the head unfolds from flat to its tilt.
    const top = 0.82 + 0.16 * open;
    this.column.scale.y = top;
    this.puck.position.y = top + 0.02;
    this.puck.scale.setScalar(Math.max(0.001, 1 - Math.min(1, open) * 0.999));
    this.puck.visible = open < 0.98;
    this.hinge.position.set(0, top + 0.02 + 0.3 * open, 0.03);
    this.hinge.rotation.x = tilt;
    const s = Math.max(0.001, Math.min(1.1, open));
    this.head.scale.setScalar(s);
    this.hinge.visible = open > 0.02;
    this.screen.material.opacity = Math.max(0, Math.min(1, (open - 0.55) / 0.4));
    this.lightLine.material.opacity = glow * (0.75 + 0.2 * Math.sin(t * 2));
    // The grip glows when pointed at, brighter while it moves.
    this.grip.material.opacity = this.moving ? 0.95 : this.hoverId === "move" ? 0.75 : 0.35;
    this.grip.scale.setScalar(this.moving ? 1.15 : this.hoverId === "move" ? 1.08 : 1);
    // The puck breathes, to be found.
    this.puckRing.material.opacity = 0.45 + 0.35 * Math.sin(t * 2.2);
    this.puckCap.material.emissiveIntensity = this.hoverId === "toggle" ? 0.25 : 0.06;
    for (const k of this.keys) {
      const active = k.id === this.tab;
      k.travel.to(active ? -0.008 : 0);
      const travel = k.travel.step(dt);
      const hover = k.hover.step(dt);
      k.cap.position.z = 0.012 + travel + hover * 0.004;
      k.led.material.opacity = active ? 0.95 * glow : 0;
    }
    // The highlight springs between what the hand is over.
    const o = this.hl.o.step(dt);
    const press = this.hl.press.step(dt);
    this.highlight.visible = o > 0.01;
    this.highlight.position.x = this.hl.x.step(dt);
    this.highlight.position.y = this.hl.y.step(dt);
    const sx = this.hl.w.step(dt) * (1 + press * 0.04);
    const sy = this.hl.h.step(dt) * (1 + press * 0.04);
    this.highlight.scale.set(sx, sy, 1);
    const u = this.highlight.material.uniforms;
    u.size.value.set(sx, sy);
    u.opacity.value = o * this.screen.material.opacity;
    u.fill.value = 0.14 - press * 0.3;
  }
}

await fontsReady;

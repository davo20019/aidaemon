// The room's world: a command deck in orbit. A round deck of dark metal
// panels with teal guide rings, ribbed windows all around onto deep space
// (stars, a teal and violet nebula, a planet's lit limb), a ring of light
// overhead, racks of blinking machines and floating readouts along the
// wall. Everything is made here, nothing photographed: the sky is drawn
// once on the GPU into a texture that is both the background and, with
// the deck's lights, what surfaces reflect. In the headset's passthrough
// the deck goes and the owner's own room is the background, shadows
// falling on their real floor.
//
// It stays cheap for a Quest: the sky costs one texture lookup a pixel,
// repeated parts are instanced, and the deck is about a dozen draw calls.
//
// The deck itself is baked: `art/deck.py` builds it in Blender from
// Kenney's Space Station Kit and lights it in Cycles, and `assets/deck/`
// holds the mesh and its light. Until that loads (or if it cannot) the
// deck made here stands in.

import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

export function setupRenderer(renderer) {
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  // Neutral keeps the brand's colours true while handling bright light.
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
}

const TEAL = new THREE.Color(0x45d2bf);
const DECK_R = 10;
const WALL_H = 1.0; // the wall below the windows
const WINDOW_TOP = 4.3;
// The baked light's brightness against the live lights on the rooms.
const LIGHTMAP_GAIN = 0.9;

/** A canvas texture, made by `draw(g, w, h)`. */
function painted(w, h, draw, { repeat = 1, color = true } = {}) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  draw(c.getContext("2d"), w, h);
  const t = new THREE.CanvasTexture(c);
  if (color) t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(repeat, repeat);
  t.anisotropy = 8;
  return t;
}

/** Deck plating: square panels with fine seams, rivets and a marking. */
function plating(g, w, h, { base = "#1b1f27", seam = "#0c0e13", mark = "#2a8f84" } = {}) {
  g.fillStyle = base;
  g.fillRect(0, 0, w, h);
  const n = 4;
  const s = w / n;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      // Each panel a shade off its neighbours, as real plating is.
      const shade = Math.abs(Math.sin(i * 12.9898 + j * 78.233));
      g.fillStyle = `rgba(255,255,255,${0.01 + shade * 0.025})`;
      g.fillRect(i * s + 2, j * s + 2, s - 4, s - 4);
    }
  }
  g.strokeStyle = seam;
  g.lineWidth = 3;
  for (let i = 0; i <= n; i++) {
    g.beginPath(); g.moveTo(i * s, 0); g.lineTo(i * s, h); g.stroke();
    g.beginPath(); g.moveTo(0, i * s); g.lineTo(w, i * s); g.stroke();
  }
  g.fillStyle = "#30353f";
  for (let i = 0; i <= n; i++) for (let j = 0; j <= n; j++) {
    g.beginPath(); g.arc(i * s + 9, j * s + 9, 2.2, 0, Math.PI * 2); g.fill();
  }
  g.fillStyle = mark;
  g.globalAlpha = 0.5;
  g.fillRect(s * 1.15, s * 2.45, s * 0.7, 3);
  g.globalAlpha = 1;
}

let made = null;
/** The shared materials of the deck and of the rooms on it. */
export function surfaces() {
  if (made) return made;
  made = {
    // A room's hover platform: dark glass-metal with fine plating.
    platform: new THREE.MeshPhysicalMaterial({
      color: 0x9aa3b5,
      map: painted(512, 512, (g, w, h) => plating(g, w, h, { base: "#151921" }), { repeat: 3 }),
      metalness: 0.75, roughness: 0.32, clearcoat: 0.7, clearcoatRoughness: 0.15,
    }),
    // A strip of light, as the platform's edge.
    lightRing: new THREE.MeshBasicMaterial({ color: new THREE.Color(0x7fe9da), toneMapped: false }),
    // The light a platform floats on.
    beam: new THREE.MeshBasicMaterial({ color: TEAL, transparent: true, opacity: 0.12, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false }),
    steel: new THREE.MeshStandardMaterial({ color: 0xa8aeb8, metalness: 1, roughness: 0.3 }),
    blackSteel: new THREE.MeshStandardMaterial({ color: 0x161a20, metalness: 0.85, roughness: 0.35 }),
    // A hologram's glass: dark, tinted, see-through (cheap: no refraction).
    holo: new THREE.MeshPhysicalMaterial({
      color: 0x0d2a2a, emissive: 0x0a3833, emissiveIntensity: 0.6, roughness: 0.15, metalness: 0.1,
      transparent: true, opacity: 0.72, clearcoat: 1, clearcoatRoughness: 0.05,
    }),
    paper: new THREE.MeshStandardMaterial({ color: 0xfbfaf6, roughness: 0.85, side: THREE.DoubleSide }),
  };
  return made;
}

// Space, as one equirectangular picture drawn on the GPU.
const SKY_SHADER = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  float hash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
  float noise(vec3 x) {
    vec3 i = floor(x); vec3 f = fract(x); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
               mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
  }
  float fbm(vec3 p) { float v = 0.0; float a = 0.5; for (int i = 0; i < 6; i++) { v += a * noise(p); p *= 2.03; a *= 0.5; } return v; }
  float stars(vec3 d, float scale, float cut) {
    vec3 p = d * scale; vec3 c = floor(p); vec3 f = fract(p) - 0.5;
    float h = hash(c);
    if (h < cut) return 0.0;
    vec3 o = vec3(hash(c + 1.7), hash(c + 3.1), hash(c + 5.3)) - 0.5;
    float r = length(f - o * 0.6);
    return smoothstep(0.08, 0.0, r) * (h - cut) / (1.0 - cut);
  }
  void main() {
    float lon = (vUv.x - 0.5) * 6.2831853;
    float lat = (vUv.y - 0.5) * 3.1415927;
    vec3 d = vec3(cos(lat) * sin(lon), sin(lat), -cos(lat) * cos(lon));
    vec3 col = mix(vec3(0.004, 0.006, 0.014), vec3(0.010, 0.016, 0.034), smoothstep(-0.2, 0.5, d.y));
    // Nebula: teal and violet veils.
    float n = fbm(d * 2.2 + vec3(4.0));
    float m = fbm(d * 4.5 + vec3(1.3, 9.1, 2.7));
    float veil = smoothstep(0.45, 0.85, n) * (0.6 + 0.4 * m);
    col += veil * mix(vec3(0.02, 0.10, 0.095), vec3(0.07, 0.03, 0.12), smoothstep(0.3, 0.7, m)) * 1.4;
    // Stars, a few bright, many faint, thicker in the nebula's band.
    float band = 1.0 + 1.5 * smoothstep(0.4, 0.8, n);
    col += vec3(0.9, 0.95, 1.0) * (stars(d, 140.0, 0.985) * 1.6 + stars(d, 320.0, 0.975) * 0.7 * band + stars(d, 60.0, 0.996) * 3.0);
    // A planet low ahead and to the left: its night side, a lit limb, air.
    vec3 pc = normalize(vec3(-0.55, -0.42, -0.72));
    float pr = 0.42;
    float ang = acos(clamp(dot(d, pc), -1.0, 1.0));
    if (ang < pr) {
      vec3 sun = normalize(vec3(0.8, 0.3, 0.2));
      vec3 nrm = normalize(d - pc * cos(ang));
      float lit = smoothstep(-0.15, 0.5, dot(nrm, sun));
      float surf = fbm(nrm * 6.0);
      vec3 ground = mix(vec3(0.012, 0.03, 0.05), vec3(0.06, 0.16, 0.2), surf);
      col = ground * (0.06 + lit * 1.2);
      // City lights on the night side.
      col += vec3(1.0, 0.75, 0.4) * step(0.78, fbm(nrm * 40.0)) * (1.0 - lit) * 0.25;
    }
    float rim = smoothstep(pr + 0.05, pr, ang) * smoothstep(pr - 0.03, pr + 0.005, ang);
    col += vec3(0.25, 0.85, 0.8) * rim * 0.9;
    col += vec3(0.05, 0.22, 0.25) * smoothstep(pr + 0.25, pr, ang) * step(pr, ang) * 0.5;
    gl_FragColor = vec4(col, 1.0);
  }
`;

function drawSky(renderer) {
  const target = new THREE.WebGLRenderTarget(4096, 2048, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const quad = new THREE.Mesh(
    new THREE.PlaneGeometry(2, 2),
    new THREE.ShaderMaterial({
      vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
      fragmentShader: SKY_SHADER,
      depthTest: false,
      depthWrite: false,
    }),
  );
  scene.add(quad);
  const before = renderer.getRenderTarget();
  const xr = renderer.xr.enabled;
  renderer.xr.enabled = false;
  renderer.setRenderTarget(target);
  renderer.render(scene, camera);
  renderer.setRenderTarget(before);
  renderer.xr.enabled = xr;
  quad.geometry.dispose();
  quad.material.dispose();
  const sky = target.texture;
  sky.mapping = THREE.EquirectangularReflectionMapping;
  return sky;
}

/** What surfaces reflect: the sky, the overhead ring and the teal strips. */
function lightScene(sky) {
  const scene = new THREE.Scene();
  scene.background = sky;
  const glow = (color, intensity) => new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(intensity), side: THREE.DoubleSide });
  const ring = new THREE.Mesh(new THREE.TorusGeometry(5, 0.35, 8, 64).rotateX(Math.PI / 2).translate(0, 4.2, 0), glow(0xeaf2ff, 6));
  const band = new THREE.Mesh(new THREE.CylinderGeometry(9.6, 9.6, 0.4, 64, 1, true).translate(0, 1.2, 0), glow(0x45d2bf, 1.2));
  const floor = new THREE.Mesh(new THREE.CircleGeometry(10, 32).rotateX(-Math.PI / 2), glow(0x1a1f28, 1));
  const wall = new THREE.Mesh(new THREE.CylinderGeometry(10, 10, 1, 64, 1, true).translate(0, 0.5, 0), glow(0x12161d, 1));
  scene.add(ring, band, floor, wall);
  return scene;
}

export class World {
  constructor(renderer, scene) {
    this.renderer = renderer;
    this.scene = scene;
    this.pmrem = new THREE.PMREMGenerator(renderer);
    // A cool fill from the ring above and the deck below.
    this.fill = new THREE.HemisphereLight(0xcfe0ff, 0x0b0e14, 0.35);
    scene.add(this.fill);
    // The key light, from the ring overhead: it casts the shadows.
    this.key = new THREE.DirectionalLight(0xe6efff, 1.5);
    this.key.position.set(1.2, 4.6, 1.0);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(1024, 1024);
    this.key.shadow.camera.near = 0.5;
    this.key.shadow.camera.far = 12;
    this.key.shadow.camera.left = -2.6;
    this.key.shadow.camera.right = 2.6;
    this.key.shadow.camera.top = 2.6;
    this.key.shadow.camera.bottom = -2.6;
    this.key.shadow.bias = -0.0004;
    this.key.shadow.normalBias = 0.02;
    this.key.shadow.radius = 4;
    scene.add(this.key, this.key.target);
    // In passthrough, shadows land on the owner's real floor.
    this.catcher = new THREE.Mesh(new THREE.PlaneGeometry(12, 12).rotateX(-Math.PI / 2), new THREE.ShadowMaterial({ opacity: 0.28 }));
    this.catcher.receiveShadow = true;
    this.catcher.visible = false;
    scene.add(this.catcher);

    this.sky = drawSky(renderer);
    this.scene.environment = this.pmrem.fromScene(lightScene(this.sky), 0.04).texture;
    this.scene.environmentIntensity = 0.85;
    this.scene.background = this.sky;
    this.deck = this.buildDeck();
    scene.add(this.deck);
    this.passthrough = false;
    this.ready = this.loadBaked().then(
      () => this,
      (error) => {
        console.warn("the baked deck did not load; the made one stays:", error);
        return this;
      },
    );
  }

  /** The baked deck, in place of the made one's floor, walls and roof. */
  async loadBaked() {
    const base = new URL("./assets/deck/", import.meta.url);
    const [gltf, light, floorLight] = await Promise.all([
      new GLTFLoader().loadAsync(new URL("deck.glb", base).href),
      new THREE.TextureLoader().loadAsync(new URL("deck-light.jpg", base).href),
      new THREE.TextureLoader().loadAsync(new URL("floor-light.jpg", base).href),
    ]);
    light.colorSpace = THREE.SRGBColorSpace;
    light.flipY = false;
    light.anisotropy = 4;
    // The bake stored light over `scale`; three's lightmap is irradiance,
    // so a white surface lit by 1 needs pi.
    // The scales the bake stored them over, in the deck mesh's extras.
    const meta = gltf.scene.getObjectByName("deck").userData;
    const intensity = meta.light_scale * Math.PI * LIGHTMAP_GAIN;
    gltf.scene.traverse((o) => {
      if (!o.isMesh) return;
      const m = o.material;
      if (m.emissive && (m.emissive.r + m.emissive.g + m.emissive.b) > 0.01) {
        // Lamps, strips, screens: their own colour, unlit.
        const strength = m.emissiveIntensity ?? 1;
        // The roof's ring lamp sits in the top of every view: seen, it is
        // a soft line (its light is in the bake at full strength).
        o.geometry.computeBoundingBox();
        const overhead = o.geometry.boundingBox.min.y > 3.5 ? 0.38 : 1;
        o.material = new THREE.MeshBasicMaterial({ color: m.emissive.clone().multiplyScalar(Math.min(strength, 1.25) * overhead), toneMapped: false });
        m.dispose();
        return;
      }
      m.lightMap = light;
      m.lightMapIntensity = intensity;
      m.envMapIntensity = 0.55;
      m.side = THREE.FrontSide;
      o.receiveShadow = true;
    });
    // The floor stays the one made here, its plating a texture; the bake
    // lit it from above, in the disk's own UVs.
    floorLight.colorSpace = THREE.SRGBColorSpace;
    this.floor.material.lightMap = floorLight;
    this.floor.material.lightMapIntensity = meta.floor_light_scale * Math.PI * LIGHTMAP_GAIN;
    this.floor.material.needsUpdate = true;
    for (const part of this.made) part.visible = false;
    this.deck.add(gltf.scene);
    this.baked = gltf.scene;
  }

  buildDeck() {
    const deck = new THREE.Group();
    deck.name = "deck";
    // A little under the owner's floor: a room brought close sets its
    // platform on y = 0, and two surfaces there would fight.
    deck.position.y = -0.02;
    const m = new THREE.Matrix4();
    const q = new THREE.Quaternion();
    const up = new THREE.Vector3(0, 1, 0);
    const around = (a, r, y) => new THREE.Vector3(Math.sin(a) * r, y, -Math.cos(a) * r);
    // The floor: dark plating, a little glossy, catching shadows.
    const floor = new THREE.Mesh(
      new THREE.CircleGeometry(DECK_R, 96).rotateX(-Math.PI / 2),
      new THREE.MeshStandardMaterial({
        map: painted(1024, 1024, (g, w, h) => plating(g, w, h), { repeat: 6 }),
        color: 0xb8c0cc, metalness: 0.7, roughness: 0.42,
      }),
    );
    floor.receiveShadow = true;
    // Nothing is under the floor, so it hides nothing: drawn first and
    // writing no depth. In a headset's view its depth could otherwise win
    // over the rooms above it (seen in an emulated Quest looking level).
    floor.renderOrder = -2;
    floor.material.depthWrite = false;
    // Guide rings of light: around the owner and where rooms stand.
    const rings = [[0.9, 0.012], [3.2, 0.018], [6.4, 0.025], [DECK_R - 0.6, 0.04]].map(([r, w]) => new THREE.RingGeometry(r, r + w, 128));
    const ringMesh = new THREE.Mesh(
      mergeGeometries(rings).rotateX(-Math.PI / 2).translate(0, 0.003, 0),
      new THREE.MeshBasicMaterial({ color: TEAL, transparent: true, opacity: 0.55, toneMapped: false, depthWrite: false }),
    );
    // A soft glow where the owner stands.
    const pad = new THREE.Mesh(
      new THREE.CircleGeometry(0.9, 64).rotateX(-Math.PI / 2).translate(0, 0.002, 0),
      new THREE.MeshBasicMaterial({
        color: TEAL, transparent: true, opacity: 0.18, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false,
        alphaMap: painted(128, 128, (g) => {
          const r = g.createRadialGradient(64, 64, 2, 64, 64, 63);
          r.addColorStop(0, "#fff"); r.addColorStop(1, "#000");
          g.fillStyle = r; g.fillRect(0, 0, 128, 128);
        }, { color: false }),
      }),
    );
    // The wall below the windows, panelled, a teal line along its top.
    const wallMap = painted(1024, 256, (g, w, h) => {
      g.fillStyle = "#14181f"; g.fillRect(0, 0, w, h);
      for (let i = 0; i < 16; i++) {
        g.fillStyle = "#1c212a"; g.fillRect(i * 64 + 4, 20, 56, h - 60);
        g.fillStyle = i % 3 === 0 ? "#2fae9f" : "#283040"; g.fillRect(i * 64 + 10, h - 30, 18, 4);
      }
      g.fillStyle = "#45d2bf"; g.fillRect(0, 6, w, 3);
    });
    wallMap.repeat.set(8, 1);
    const wall = new THREE.Mesh(
      new THREE.CylinderGeometry(DECK_R, DECK_R, WALL_H, 96, 1, true).translate(0, WALL_H / 2, 0),
      new THREE.MeshStandardMaterial({ map: wallMap, side: THREE.BackSide, metalness: 0.6, roughness: 0.5 }),
    );
    // Window frames: ribs from the wall to the roof, each with a light strip.
    const ribs = 28;
    const mid = (WALL_H + WINDOW_TOP) / 2;
    const rib = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.16, WINDOW_TOP - WALL_H + 0.3, 0.3),
      new THREE.MeshStandardMaterial({ color: 0x1e232c, metalness: 0.8, roughness: 0.35 }),
      ribs,
    );
    const strip = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.025, WINDOW_TOP - WALL_H - 0.2, 0.02),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(0x45d2bf).multiplyScalar(1.4), toneMapped: false }),
      ribs,
    );
    for (let i = 0; i < ribs; i++) {
      const a = (i / ribs) * Math.PI * 2;
      q.setFromAxisAngle(up, -a);
      rib.setMatrixAt(i, m.compose(around(a, DECK_R, mid), q, new THREE.Vector3(1, 1, 1)));
      strip.setMatrixAt(i, m.compose(around(a, DECK_R - 0.16, mid), q, new THREE.Vector3(1, 1, 1)));
    }
    // The roof: a dark ring, open to the stars in the middle, lit by a ring.
    const roof = new THREE.Mesh(
      new THREE.RingGeometry(5.6, DECK_R + 0.2, 96).rotateX(Math.PI / 2).translate(0, WINDOW_TOP, 0),
      new THREE.MeshStandardMaterial({ color: 0x12161c, metalness: 0.7, roughness: 0.5, side: THREE.DoubleSide }),
    );
    const sill = new THREE.Mesh(
      new THREE.TorusGeometry(DECK_R - 0.05, 0.06, 8, 128).rotateX(Math.PI / 2).translate(0, WALL_H, 0),
      new THREE.MeshStandardMaterial({ color: 0x2a303b, metalness: 0.9, roughness: 0.25 }),
    );
    const halo = new THREE.Mesh(
      new THREE.TorusGeometry(5.6, 0.06, 8, 128).rotateX(Math.PI / 2).translate(0, WINDOW_TOP - 0.02, 0),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(0xeaf2ff).multiplyScalar(2), toneMapped: false }),
    );
    // Racks of machines along the wall, their lights blinking.
    this.ledMap = painted(256, 512, (g, w, h) => {
      g.fillStyle = "#11151b"; g.fillRect(0, 0, w, h);
      for (let y = 10; y < h; y += 22) {
        g.fillStyle = "#1a1f27"; g.fillRect(8, y, w - 16, 16);
        for (let x = 0; x < 9; x++) {
          const on = Math.sin(x * 7.1 + y * 0.31) > 0.1;
          g.fillStyle = on ? (x % 4 === 0 ? "#ffb547" : "#45d2bf") : "#20262f";
          g.fillRect(150 + x * 10, y + 5, 5, 5);
        }
      }
    });
    const racks = [-150, -140, -130, 130, 140, 150, -100, -92, 92, 100];
    const rack = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.6, 2.0, 0.5).translate(0, 1.0, 0),
      new THREE.MeshStandardMaterial({ color: 0xffffff, map: this.ledMap, emissiveMap: this.ledMap, emissive: 0xffffff, emissiveIntensity: 0.9, metalness: 0.5, roughness: 0.45 }),
      racks.length,
    );
    racks.forEach((deg, i) => {
      const a = (deg * Math.PI) / 180;
      q.setFromAxisAngle(up, -a);
      rack.setMatrixAt(i, m.compose(around(a, DECK_R - 0.5, 0), q, new THREE.Vector3(1, 1, 1)));
    });
    // Floating readouts high on the wall: what the machines are doing.
    this.readouts = [];
    const readout = (deg, y, kind) => {
      const t = painted(512, 256, (g, w, h) => {
        g.clearRect(0, 0, w, h);
        g.strokeStyle = "rgba(69,210,191,0.9)"; g.lineWidth = 3;
        g.strokeRect(4, 4, w - 8, h - 8);
        g.fillStyle = "rgba(69,210,191,0.08)"; g.fillRect(4, 4, w - 8, h - 8);
        g.fillStyle = "rgba(127,233,218,0.95)";
        g.font = '600 22px "Inter", sans-serif';
        g.fillText(kind === "graph" ? "MODEL CALLS · 24 H" : kind === "bars" ? "AGENTS AT WORK" : "LOG", 22, 38);
        if (kind === "graph") {
          g.beginPath();
          for (let x = 0; x <= 460; x += 10) g.lineTo(26 + x, 200 - 70 * (0.5 + 0.5 * Math.sin(x * 0.03) * Math.cos(x * 0.011)));
          g.stroke();
        } else if (kind === "bars") {
          for (let i = 0; i < 12; i++) g.fillRect(26 + i * 38, 220 - (40 + ((i * 53) % 130)), 24, 40 + ((i * 53) % 130));
        } else {
          g.font = '20px "JetBrains Mono", monospace';
          ["ok  link up", "ok  memory synced", "..  3 agents running", "ok  tests passed", "..  waiting on review"].forEach((l, i) => g.fillText(l, 26, 84 + i * 30));
        }
      });
      const mesh = new THREE.Mesh(
        new THREE.PlaneGeometry(1.8, 0.9),
        new THREE.MeshBasicMaterial({ map: t, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, toneMapped: false }),
      );
      const a = (deg * Math.PI) / 180;
      mesh.position.copy(around(a, DECK_R - 1.6, y));
      mesh.lookAt(0, y, 0);
      mesh.userData.y = y;
      this.readouts.push(mesh);
      return mesh;
    };
    deck.add(floor, ringMesh, pad, wall, rib, strip, roof, sill, halo, rack,
      readout(-120, 2.7, "graph"), readout(120, 2.7, "bars"), readout(180, 2.9, "log"));
    // What the baked deck replaces.
    this.made = [ringMesh, wall, rib, strip, roof, sill, halo, rack];
    this.floor = floor;
    return deck;
  }

  /** The owner's own room behind everything (passthrough), or the deck. */
  setPassthrough(on) {
    this.passthrough = on;
    this.scene.background = on ? null : this.sky;
    this.deck.visible = !on;
    this.catcher.visible = on;
  }

  /** Keep the shadow camera on what matters: the room in front. */
  aim(center) {
    this.key.target.position.copy(center);
    this.key.position.copy(center).add(new THREE.Vector3(1.2, 4.6, 1.0));
  }

  /** The deck's slow life: readouts drift, machine lights blink. */
  update(t) {
    for (const [i, r] of this.readouts.entries()) r.position.y = r.userData.y + Math.sin(t * 0.6 + i) * 0.03;
    this.ledMap.offset.y = Math.floor(t * 2) * 0.043;
  }
}

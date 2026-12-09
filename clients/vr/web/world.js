// The room's world: light and materials that read as real. Lighting comes
// from a photographed interior (an HDRI, Poly Haven, CC0), so every surface
// reflects a real place; a key light from its window casts soft shadows. In
// the headset's passthrough the owner's own room is the background and
// shadows fall on their real floor; elsewhere the photographed loft is.
// Props are scanned-quality models (Poly Haven, CC0); see assets/CREDITS.md.

import * as THREE from "three";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const ASSETS = new URL("assets/", document.baseURI);

export function setupRenderer(renderer) {
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  // Neutral keeps the brand's colours true while handling bright light.
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
}

let textures = null;
function textureLoader() {
  return (textures ??= new THREE.TextureLoader());
}

function tex(name, { color = false, repeat = 1 } = {}) {
  const t = textureLoader().load(new URL(name, ASSETS).href);
  if (color) t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(repeat, repeat);
  t.anisotropy = 8;
  return t;
}

let made = null;
/** The shared real-world materials. */
export function surfaces() {
  if (made) return made;
  made = {
    // Oak veneer, as a well-made table top.
    oak: new THREE.MeshPhysicalMaterial({
      map: tex("oak_diff.jpg", { color: true }),
      normalMap: tex("oak_nor_gl.jpg"),
      roughnessMap: tex("oak_rough.jpg"),
      roughness: 1,
      clearcoat: 0.35,
      clearcoatRoughness: 0.25,
    }),
    // The same oak for a life-size floor, its grain at floor scale.
    floor: new THREE.MeshPhysicalMaterial({
      map: tex("oak_diff.jpg", { color: true, repeat: 2.2 }),
      normalMap: tex("oak_nor_gl.jpg", { repeat: 2.2 }),
      roughnessMap: tex("oak_rough.jpg", { repeat: 2.2 }),
      roughness: 1,
      clearcoat: 0.2,
      clearcoatRoughness: 0.35,
    }),
    brass: new THREE.MeshPhysicalMaterial({ color: 0xc9a352, metalness: 1, roughness: 0.28, clearcoat: 0.4, clearcoatRoughness: 0.2 }),
    steel: new THREE.MeshStandardMaterial({ color: 0x9da2aa, metalness: 1, roughness: 0.38 }),
    blackSteel: new THREE.MeshStandardMaterial({ color: 0x1b1d21, metalness: 0.8, roughness: 0.45 }),
    // Frosted glass for boards and panels (cheap: no refraction).
    frost: new THREE.MeshPhysicalMaterial({ color: 0xf4f6f8, roughness: 0.35, metalness: 0, transparent: true, opacity: 0.82, clearcoat: 1, clearcoatRoughness: 0.08 }),
    paper: new THREE.MeshStandardMaterial({ color: 0xfbfaf6, roughness: 0.85, side: THREE.DoubleSide }),
  };
  return made;
}

export class World {
  constructor(renderer, scene) {
    this.renderer = renderer;
    this.scene = scene;
    this.pmrem = new THREE.PMREMGenerator(renderer);
    // A dim neutral fill until the photographed light has loaded.
    this.fill = new THREE.HemisphereLight(0xf4f1ea, 0x3a3530, 0.6);
    scene.add(this.fill);
    // The key light, from the loft's windows: it casts the shadows.
    this.key = new THREE.DirectionalLight(0xfff3e2, 1.6);
    this.key.position.set(2.2, 4.2, 1.4);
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
    this.backdrop = null;
    this.passthrough = false;
    this.props = {};
    this.ready = this.load();
  }

  async load() {
    const hdr = await new HDRLoader().loadAsync(new URL("loft_1k.hdr", ASSETS).href);
    hdr.mapping = THREE.EquirectangularReflectionMapping;
    this.scene.environment = this.pmrem.fromEquirectangular(hdr).texture;
    this.scene.environmentIntensity = 0.9;
    hdr.dispose();
    this.fill.intensity = 0.15;
    const backdrop = await textureLoader().loadAsync(new URL("loft_4k.jpg", ASSETS).href);
    backdrop.mapping = THREE.EquirectangularReflectionMapping;
    backdrop.colorSpace = THREE.SRGBColorSpace;
    this.backdrop = backdrop;
    if (!this.passthrough) this.scene.background = backdrop;
    this.scene.backgroundIntensity = 0.9;
    const gltf = new GLTFLoader();
    const [plant, table] = await Promise.all([
      gltf.loadAsync(new URL("models/potted_plant_04/potted_plant_04_1k.gltf", ASSETS).href),
      gltf.loadAsync(new URL("models/modern_coffee_table_01/modern_coffee_table_01_1k.gltf", ASSETS).href),
    ]);
    this.props.plant = prepare(plant.scene);
    this.props.table = prepare(table.scene);
    return this;
  }

  /** A copy of a prop (shares geometry and materials), or null before load. */
  prop(name) {
    const p = this.props[name];
    return p ? p.clone() : null;
  }

  /** The owner's own room behind everything (passthrough), or the loft. */
  setPassthrough(on) {
    this.passthrough = on;
    this.scene.background = on ? null : this.backdrop;
    this.catcher.visible = on;
  }

  /** Keep the shadow camera on what matters: the room in front. */
  aim(center) {
    this.key.target.position.copy(center);
    this.key.position.copy(center).add(new THREE.Vector3(2.2, 4.2, 1.4));
  }
}

function prepare(object) {
  object.traverse((o) => {
    if (o.isMesh) {
      o.castShadow = true;
      o.receiveShadow = true;
    }
  });
  return object;
}

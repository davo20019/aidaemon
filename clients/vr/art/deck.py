# The VR room's command deck, assembled from Kenney's Space Station Kit
# (CC0, https://kenney.nl/assets/space-station-kit) and lit once in Cycles:
# its light is baked into a lightmap, so the headset draws a lit,
# shadowed, bounce-lit deck for the price of a texture lookup.
#
#   blender -b --factory-startup -P art/deck.py -- <kit's "Models/GLB format"> web/assets/deck [samples]
#
# Writes deck.glb (what is lit, its lightmap UVs as TEXCOORD_0, and what
# glows), deck-light.jpg (its light, sRGB, over the scale kept in the
# mesh's extras; world.js multiplies it back) and floor-light.jpg (the
# floor's light: world.js draws the floor itself). The kit's palette
# is dropped: each face is classed by the swatch it used (body, accent,
# screen) and given the deck's own materials, the body's shade kept as a
# vertex colour.
#
# Blender is Z up; the glTF export turns it to three's Y up: a point at
# angle a around the deck, radius r, height h, is (r sin a, r cos a, h)
# here and (r sin a, h, -r cos a) there, as world.js places things.

import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

args = sys.argv[sys.argv.index("--") + 1 :]
KIT, OUT = args[0], args[1]
SAMPLES = int(args[2]) if len(args) > 2 else 96
os.makedirs(OUT, exist_ok=True)

DECK_R = 10.0
WALL_H = 1.0
WINDOW_TOP = 4.3
SEGMENTS = 16
# The polygon's flat walls stand at the circle's apothem.
APOTHEM = DECK_R * math.cos(math.pi / SEGMENTS)
SEG_W = 2 * DECK_R * math.sin(math.pi / SEGMENTS)
# The kit's pieces face -Y; turned this much, they face the deck's centre.
FACE = 0.0

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# --- materials --------------------------------------------------------------


def material(name, color, metal, rough, emit=None, strength=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes = m.node_tree.nodes
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Roughness"].default_value = rough
    if emit:
        bsdf.inputs["Emission Color"].default_value = (*emit, 1)
        bsdf.inputs["Emission Strength"].default_value = strength
    # The body's shade from the kit, as a vertex colour.
    if name in ("hull", "floor"):
        attr = nodes.new("ShaderNodeVertexColor")
        attr.layer_name = "shade"
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        mix.inputs["A"].default_value = (*color, 1)
        m.node_tree.links.new(attr.outputs["Color"], mix.inputs["B"])
        m.node_tree.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    return m


def lin(hex_):
    c = [((hex_ >> s) & 255) / 255 for s in (16, 8, 0)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


MATS = {
    "hull": material("hull", lin(0x9aa2b0), 0.75, 0.38),
    "dark": material("dark", lin(0x1a1e26), 0.8, 0.4),
    "floor": material("floor", lin(0x6d7482), 0.7, 0.45),
    "accent": material("accent", lin(0x45d2bf), 0.0, 0.5, lin(0x45d2bf), 6.0),
    "screen": material("screen", lin(0x0b1a1c), 0.2, 0.15, lin(0x0f4a44), 1.0),
    "light": material("light", lin(0xeaf2ff), 0.0, 0.5, lin(0xeaf2ff), 14.0),
}
ORDER = list(MATS)


def kind_of(rgb):
    """The kit's swatch, as one of the deck's materials."""
    r, g, b = rgb
    if r > 0.85 and b < 0.45:  # orange and yellow stripes
        return "accent"
    if max(r, g, b) < 0.3 and abs(r - b) < 0.08:  # the near-black screens
        return "screen"
    return "hull"


# --- pieces -----------------------------------------------------------------

_cache = {}
PAINTED = {"container-tall"}


def piece(name):
    """The kit's piece as one mesh, its faces classed, its shade kept."""
    if name in _cache:
        return _cache[name]
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(KIT, name + ".glb"))
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    bm = bmesh.new()
    for o in meshes:
        me = o.data.copy()
        me.transform(o.matrix_world)
        img = None
        for m in o.data.materials:
            for n in (m.node_tree.nodes if m and m.use_nodes else []):
                if n.type == "TEX_IMAGE":
                    img = n.image
        px = list(img.pixels) if img else None
        W, H = img.size if img else (1, 1)
        uv = me.uv_layers.active.data if me.uv_layers else None
        part = bmesh.new()
        part.from_mesh(me)
        shade = part.loops.layers.color.new("shade") if "shade" not in part.loops.layers.color else part.loops.layers.color["shade"]
        kinds = []
        for p in me.polygons:
            if px and uv:
                u = sum(uv[i].uv[0] for i in p.loop_indices) / p.loop_total
                v = sum(uv[i].uv[1] for i in p.loop_indices) / p.loop_total
                x = min(W - 1, max(0, int(u % 1 * W)))
                y = min(H - 1, max(0, int(v % 1 * H)))
                k = (y * W + x) * 4
                rgb = (px[k], px[k + 1], px[k + 2])
            else:
                rgb = (0.6, 0.62, 0.7)
            kinds.append((kind_of(rgb), rgb))
        part.faces.ensure_lookup_table()
        for f, (kind, rgb) in zip(part.faces, kinds):
            # A cabinet's stripes are paint, not a lamp.
            if kind == "accent" and name in PAINTED:
                kind = "dark"
            f.material_index = ORDER.index(kind)
            # The kit's lavender ramp as a grey from 0.6 to 1.
            lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            s = 0.6 + 0.4 * min(1.0, lum / 0.55)
            for loop in f.loops:
                loop[shade] = (s, s, s, 1)
        tmp = bpy.data.meshes.new("tmp")
        part.to_mesh(tmp)
        part.free()
        bm.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
        bpy.data.meshes.remove(me)
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    _cache[name] = bm
    return bm


DECK = bmesh.new()


def place(source, matrix):
    """Add a copy of `source` (a bmesh) to the deck, moved by `matrix`."""
    tmp = bpy.data.meshes.new("tmp")
    source.to_mesh(tmp)
    tmp.transform(matrix)
    DECK.from_mesh(tmp)
    bpy.data.meshes.remove(tmp)


def at(a, r, h, scale=(1, 1, 1), turn=0.0):
    """A piece at angle `a` around the deck, facing its centre."""
    pos = Vector((r * math.sin(a), r * math.cos(a), h))
    rot = Matrix.Rotation(-a + turn, 4, "Z")
    return Matrix.Translation(pos) @ rot @ Matrix.Diagonal((*scale, 1))


def prim(kind, build):
    """A primitive made with `build()` (an operator), as `kind`."""
    bm = bmesh.new()
    me = bpy.data.meshes.new("prim")
    build(bm)
    for f in bm.faces:
        f.material_index = ORDER.index(kind)
    shade = bm.loops.layers.color.new("shade")
    for f in bm.faces:
        for loop in f.loops:
            loop[shade] = (1, 1, 1, 1)
    bm.to_mesh(me)
    bm.free()
    out = bmesh.new()
    out.from_mesh(me)
    bpy.data.meshes.remove(me)
    return out


def box(kind, sx, sy, sz):
    return prim(kind, lambda bm: bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((sx, sy, sz, 1))))


def ring(kind, r_in, r_out, z, segs=128, down=False):
    def build(bm):
        verts = []
        for i in range(segs):
            a = i / segs * math.tau
            verts.append((bm.verts.new((r_in * math.sin(a), r_in * math.cos(a), z)), bm.verts.new((r_out * math.sin(a), r_out * math.cos(a), z))))
        for i in range(segs):
            (a0, b0), (a1, b1) = verts[i], verts[(i + 1) % segs]
            bm.faces.new((a0, b0, b1, a1) if down else (a0, a1, b1, b0))

    return prim(kind, build)


def torus(kind, major, minor, z):
    def build(bm):
        bpy.ops.mesh.primitive_torus_add(major_radius=major, minor_radius=minor, major_segments=128, minor_segments=8)
        o = bpy.context.active_object
        bm.from_mesh(o.data)
        bmesh.ops.translate(bm, vec=(0, 0, z), verts=bm.verts)
        bpy.data.objects.remove(o, do_unlink=True)

    return prim(kind, build)


# --- the deck ---------------------------------------------------------------

# The floor is a disk the page draws itself (its plating is a texture
# there); only its light is baked here, into its own map, seen from above:
# u, v = (x / R + 1) / 2, (y / R + 1) / 2, as three's CircleGeometry has it.
bpy.ops.mesh.primitive_circle_add(vertices=192, radius=DECK_R, fill_type="NGON")
floor = bpy.context.active_object
floor.name = "floor"
floor.data.materials.append(MATS["floor"])
floor_uv = floor.data.uv_layers.new(name="light")
for loop in floor.data.loops:
    x, y, _ = floor.data.vertices[loop.vertex_index].co
    floor_uv.data[loop.index].uv = ((x / DECK_R + 1) / 2, (y / DECK_R + 1) / 2)
floor.data.color_attributes.new("shade", "BYTE_COLOR", "CORNER")
for c in floor.data.color_attributes["shade"].data:
    c.color = (1, 1, 1, 1)

# The wall below the windows: a kit wall each segment, panels and screens
# on it, a light strip along its top.
wall = piece("wall")
detail = piece("wall-detail")
display = piece("display-wall-wide")
for s in range(SEGMENTS):
    a = (s + 0.5) / SEGMENTS * math.tau
    place(wall, at(a, APOTHEM + 0.15, 0, (SEG_W / 1.0 + 0.02, 1.0, WALL_H)))
    # Panels and screens by turns.
    if s % 2 == 0:
        place(display, at(a, APOTHEM - 0.05, 0.38, (1.4, 1.4, 1.4), FACE))
    else:
        place(detail, at(a, APOTHEM - 0.02, 0.12, (1.3, 1.3, 1.1), FACE))

# Machines along the wall: consoles, cabinets, pipes.
for deg, name, sc in [(-150, "computer-system", 1.6), (-140, "computer-wide", 1.6), (-128, "container-tall", 1.8),
                      (128, "container-tall", 1.8), (140, "computer-wide", 1.6), (150, "computer-system", 1.6),
                      (-100, "computer", 1.7), (-93, "computer-screen", 1.7), (93, "computer-screen", 1.7), (100, "computer", 1.7),
                      (180, "table-display", 1.5)]:
    a = math.radians(deg)
    p = piece(name)
    r = APOTHEM - (0.55 if name != "table-display" else 2.0)
    z = 0.45 if name == "table-display" else 0
    place(p, at(a, r, z, (sc, sc, sc), FACE))

# Window ribs from the wall to the roof, a light strip down each.
rib = box("dark", 0.16, 0.3, WINDOW_TOP - WALL_H + 0.3)
strip = box("accent", 0.03, 0.02, WINDOW_TOP - WALL_H - 0.3)
for s in range(SEGMENTS * 2):
    a = s / (SEGMENTS * 2) * math.tau
    mid = (WALL_H + WINDOW_TOP) / 2
    place(rib, at(a, DECK_R, mid))
    place(strip, at(a, DECK_R - 0.16, mid))

# The sill, the roof ring open to the stars, and the ring of light under it.
place(torus("hull", DECK_R - 0.12, 0.07, WALL_H + 0.02), Matrix())
place(ring("accent", DECK_R - 0.3, DECK_R - 0.27, WALL_H + 0.002), Matrix())
roof = ring("dark", 5.6, DECK_R + 0.25, WINDOW_TOP, down=True)
place(roof, Matrix())
place(torus("light", 5.6, 0.035, WINDOW_TOP - 0.03), Matrix())
# Guide rings on the floor: around the owner and where the rooms stand.
for r, w in [(0.9, 0.012), (3.2, 0.018), (6.4, 0.025), (DECK_R - 0.6, 0.04)]:
    place(ring("accent", r, r + w, 0.004), Matrix())

# Two meshes: what is lit (its light baked) and what glows (lamps, light
# strips, screens: their own light, nothing baked).
GLOWS = {ORDER.index(k) for k in ("accent", "screen", "light")}


def split(name, keep):
    bm = DECK.copy()
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if (f.material_index in GLOWS) != keep], context="FACES")
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in ORDER:
        me.materials.append(MATS[m])
    for p in me.polygons:
        p.use_smooth = False
    o = bpy.data.objects.new(name, me)
    scene.collection.objects.link(o)
    return o


deck = split("deck", False)
glow = split("deck-glow", True)
DECK.free()
me = deck.data

# --- light ------------------------------------------------------------------

world = bpy.data.worlds.new("space")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.006, 0.01, 0.02, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
scene.world = world
# The planet's lit limb, low ahead and to the left: a soft teal fill.
bpy.ops.object.light_add(type="SUN", rotation=(math.radians(110), 0, math.radians(-150)))
sun = bpy.context.active_object
sun.data.energy = 0.6
sun.data.color = (0.55, 0.9, 0.9)
sun.data.angle = math.radians(20)
# The overhead ring, as area lights over the deck.
for i in range(8):
    a = i / 8 * math.tau
    bpy.ops.object.light_add(type="AREA", location=(5.0 * math.sin(a), 5.0 * math.cos(a), WINDOW_TOP - 0.1))
    l = bpy.context.active_object
    l.data.energy = 220
    l.data.size = 1.6
    l.data.color = (0.9, 0.95, 1.0)

# --- bake -------------------------------------------------------------------

for o in scene.objects:
    o.select_set(o == deck)
bpy.context.view_layer.objects.active = deck
light_uv = me.uv_layers.new(name="light")
me.uv_layers.active = light_uv
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.006, area_weight=0.0)
bpy.ops.uv.pack_islands(margin=0.002)
bpy.ops.object.mode_set(mode="OBJECT")

SIZE = 2048


def bake_target(name, size):
    """Point every material's bake target at a new image."""
    image = bpy.data.images.new(name, size, size, float_buffer=True)
    for m in MATS.values():
        for n in [n for n in m.node_tree.nodes if n.type in ("TEX_IMAGE", "UVMAP")]:
            m.node_tree.nodes.remove(n)
        node = m.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        uvmap = m.node_tree.nodes.new("ShaderNodeUVMap")
        uvmap.uv_map = "light"
        m.node_tree.links.new(uvmap.outputs["UV"], node.inputs["Vector"])
        m.node_tree.nodes.active = node
    return image

scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
try:
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    scene.cycles.device = "GPU"
except Exception as error:  # no GPU here: the CPU bakes it, slower
    print("cpu bake:", error)
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = True
scene.render.bake.margin = 10
scene.render.bake.use_pass_direct = True
scene.render.bake.use_pass_indirect = True
scene.render.bake.use_pass_color = False
import array


def bake(obj, name, size):
    """Bake `obj`'s light into OUT/<name>.jpg, scaled so its brightest
    (bar the hottest half percent) fills the range; returns the scale."""
    image = bake_target(name, size)
    for o in scene.objects:
        o.select_set(o == obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"}, uv_layer="light")
    px = array.array("f", image.pixels[:])
    lums = sorted(0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2] for i in range(0, len(px), 4 * 97))
    top = max(1e-4, lums[int(len(lums) * 0.995)])
    for i in range(0, len(px), 4):
        for j in range(3):
            px[i + j] = min(1.0, px[i + j] / top)
    out = bpy.data.images.new(name + "-8", size, size)
    out.pixels[:] = px
    out.filepath_raw = os.path.join(OUT, name + ".jpg")
    out.file_format = "JPEG"
    scene.render.image_settings.quality = 88
    out.save(quality=88)
    print(f"LIGHT_SCALE {name} {top:.4f}")
    return top


top = bake(deck, "deck-light", SIZE)
floor_top = bake(floor, "floor-light", 1024)

# --- export -----------------------------------------------------------------

for m in MATS.values():
    for n in list(m.node_tree.nodes):
        if n.type in ("TEX_IMAGE", "UVMAP"):
            m.node_tree.nodes.remove(n)
# Only the light's UVs go out (as TEXCOORD_0); the glow needs none.
for layer in [l for l in me.uv_layers if l.name != "light"]:
    me.uv_layers.remove(layer)
for layer in list(glow.data.uv_layers):
    glow.data.uv_layers.remove(layer)
for o in (deck, glow):
    attrs = o.data.color_attributes
    if "shade" in attrs:
        attrs.active_color = attrs["shade"]
for m in MATS.values():
    m.use_backface_culling = True
# The lightmaps' scales travel in the mesh's extras (userData in three).
deck["light_scale"] = round(top, 5)
deck["floor_light_scale"] = round(floor_top, 5)
for o in list(scene.objects):
    o.select_set(o in (deck, glow))
bpy.ops.export_scene.gltf(
    filepath=os.path.join(OUT, "deck.glb"),
    use_selection=True,
    export_format="GLB",
    export_attributes=True,
    export_vertex_color="MATERIAL",
    export_all_vertex_colors=False,
    export_materials="EXPORT",
    export_lights=False,
    export_apply=True,
    export_extras=True,
)
print("TRIS", sum(len(p.vertices) - 2 for o in (deck, glow) for p in o.data.polygons))

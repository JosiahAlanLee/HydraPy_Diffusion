"""Blender script: preview the Armored Djinn R2 draft with the diffused atlas and animated core emission.

Run headless (through animation/djinn_preview.sh, which holds the GPU turn):
    <Blender> -b --factory-startup -P djinn_render_bpy.py -- GLB BASECOLOR NORMAL EMISSIVE_DIR OUT_DIR FRAMES
Writes OUT_DIR/anim/frame_####.png (front three-quarter, IDLE clip, animated emission) and OUT_DIR/still_*.png
(front, side, back, chest close-up at frame 1).
"""
import math, sys
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
GLB, BASE, NORM, EMIS, OUT, FRAMES = argv[0], argv[1], argv[2], Path(argv[3]), Path(argv[4]), int(argv[5])
OUT.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)
scene = bpy.context.scene

base = bpy.data.images.load(BASE)
norm = bpy.data.images.load(NORM)
norm.colorspace_settings.name = "Non-Color"
emis = bpy.data.images.load(str(EMIS / "emissive_0001.png"))
emis.source = "SEQUENCE"

for mat in bpy.data.materials:
    if not mat.use_nodes:
        continue
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    uvnode = None
    for n in list(nt.nodes):
        if n.type == "TEX_IMAGE" and n.image:
            nm = n.image.name.lower()
            if "basecolor" in nm:
                n.image = base
            elif "normal" in nm:
                n.image = norm
    if bsdf is None:
        continue
    if mat.name.startswith("core"):
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = emis
        tex.image_user.frame_duration = FRAMES
        tex.image_user.frame_start = 1
        tex.image_user.use_cyclic = True
        tex.image_user.use_auto_refresh = True
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 5.0

# play the IDLE clip on the armature
arm = next((o for o in scene.objects if o.type == "ARMATURE"), None)
act = bpy.data.actions.get("IDLE") or next((a for a in bpy.data.actions if "IDLE" in a.name), None)
if arm and act:
    arm.animation_data_create()
    arm.animation_data.action = act
    try:
        if getattr(act, "slots", None) and len(act.slots):
            arm.animation_data.action_slot = act.slots[0]
    except Exception as ex:  # noqa: BLE001
        print("[render] action slot:", ex)
    print("[render] IDLE assigned", flush=True)

# world, lights, camera
world = bpy.data.worlds.new("bg"); scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.012, 0.012, 0.016, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 1.0

# find the model's bounds (after import, Z up)
pts = []
for o in scene.objects:
    if o.type == "MESH":
        pts += [o.matrix_world @ Vector(c) for c in o.bound_box]
lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
centre, height = (lo + hi) / 2, hi.z - lo.z
print(f"[render] bounds {tuple(round(v, 1) for v in lo)} {tuple(round(v, 1) for v in hi)}", flush=True)
target = bpy.data.objects.new("target", None); scene.collection.objects.link(target); target.location = centre


def light(name, kind, loc, energy, size, colour):
    d = bpy.data.lights.new(name, kind); d.energy = energy; d.color = colour
    if kind == "AREA":
        d.size = size
    o = bpy.data.objects.new(name, d); scene.collection.objects.link(o); o.location = loc
    c = o.constraints.new("TRACK_TO"); c.target = target
    return o


k = height / 96.0
light("key", "AREA", centre + Vector((90, -70, 70)) * k, 90000 * k * k, 60 * k, (1.0, 0.93, 0.85))
light("fill", "AREA", centre + Vector((60, 90, 10)) * k, 25000 * k * k, 80 * k, (0.6, 0.7, 1.0))
light("rim", "AREA", centre + Vector((-90, 10, 60)) * k, 70000 * k * k, 40 * k, (0.75, 0.6, 1.0))

cam_d = bpy.data.cameras.new("cam"); cam_d.lens = 70
cam = bpy.data.objects.new("cam", cam_d); scene.collection.objects.link(cam); scene.camera = cam
tc = cam.constraints.new("TRACK_TO"); tc.target = target

for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try:
        scene.render.engine = eng
        break
    except TypeError:
        continue
try:
    scene.eevee.taa_render_samples = 32
except Exception:  # noqa: BLE001
    pass
scene.view_settings.view_transform = "AgX" if "AgX" in [v.identifier for v in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
scene.render.fps = 24
scene.frame_start, scene.frame_end = 1, FRAMES
scene.render.image_settings.file_format = "PNG"


def place(az_deg, dist, z_off=0.0):
    a = math.radians(az_deg)
    cam.location = centre + Vector((math.cos(a) * dist, math.sin(a) * dist, z_off)) * 1.0


# stills
scene.render.resolution_x, scene.render.resolution_y = 600, 800
scene.frame_set(1)
D = height * 2.6
for name, az, dist, z in (("front", 0, D, 0), ("side", -90, D, 0), ("back", 180, D, 0), ("threequarter", -35, D, 0)):
    place(az, dist, z * k)
    target.location = centre
    scene.render.filepath = str(OUT / f"still_{name}.png")
    bpy.ops.render.render(write_still=True)
# chest close-up
target.location = centre + Vector((0, 0, 0.18 * height))
place(-20, height * 1.05, 0.18 * height)
scene.render.resolution_x, scene.render.resolution_y = 800, 600
scene.render.filepath = str(OUT / "still_chest.png")
bpy.ops.render.render(write_still=True)

# animation: front three-quarter, IDLE + emission
target.location = centre + Vector((0, 0, 0.08 * height))
place(-30, height * 1.9, 0.08 * height)
scene.render.resolution_x, scene.render.resolution_y = 540, 720
scene.render.filepath = str(OUT / "anim" / "frame_")
bpy.ops.render.render(animation=True)
print("[render] done", flush=True)

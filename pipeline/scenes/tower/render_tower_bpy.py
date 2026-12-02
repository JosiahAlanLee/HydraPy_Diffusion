"""Render a spiral flight up the Armature tower in headless Blender (Eevee).

    Blender -b --factory-startup -P render_tower_bpy.py -- GLB OUT_DIR PASS START END [W H FRAMES FPS]

PASS = beauty    verdigris and bone (no amber: Josiah, 2026-12-01): pale bone stone with faint green-white joint
                 linework that fades out near the camera and far away (the nave's close joints turned to camouflage
                 blotches and its far ones to floating flecks), verdigris copper ribs and rail, cool lit lancets, a
                 bright oculus overhead, cool haze
PASS = position  world position + 10 m per pixel (float EXR), no anti-aliasing, for pinning the diffusion noise
PASS = camera    writes OUT_DIR/camera.json (per-frame location and rotation, lens, sensor) and renders nothing

The camera spirals up the open shaft at constant angular speed and constant climb (one turn over the flight), looking
along its direction of travel and 50 degrees up toward the dome: always turning the same way, never reversing.
"""
import json
import math
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
GLB, OUT, PASS, START, END = argv[0], argv[1], argv[2], int(argv[3]), int(argv[4])
W, H, FRAMES, FPS = (int(argv[5]), int(argv[6]), int(argv[7]), int(argv[8])) if len(argv) > 8 else (768, 384, 528, 12)
POS_OFFSET = 10.0
HAZE = (0.03, 0.05, 0.05)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)
scene = bpy.context.scene
engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = W, H, 100
scene.render.fps = FPS


def smooth_window(nt, dist, near0, near1, far0, far1):
    """0 below near0, rising to 1 by near1, falling back to 0 between far0 and far1 (smoothstep ramps)."""
    a = nt.nodes.new("ShaderNodeMapRange"); a.interpolation_type = "SMOOTHSTEP"
    a.inputs["From Min"].default_value, a.inputs["From Max"].default_value = near0, near1
    b = nt.nodes.new("ShaderNodeMapRange"); b.interpolation_type = "SMOOTHSTEP"
    b.inputs["From Min"].default_value, b.inputs["From Max"].default_value = far0, far1
    b.inputs["To Min"].default_value, b.inputs["To Max"].default_value = 1.0, 0.0
    nt.links.new(dist, a.inputs["Value"]); nt.links.new(dist, b.inputs["Value"])
    m = nt.nodes.new("ShaderNodeMath"); m.operation = "MULTIPLY"
    nt.links.new(a.outputs["Result"], m.inputs[0]); nt.links.new(b.outputs["Result"], m.inputs[1])
    return m.outputs[0]


def haze_mix(nt, surface, out, cam):
    ramp = nt.nodes.new("ShaderNodeMath"); ramp.operation = "MULTIPLY"; ramp.inputs[1].default_value = -1 / 45.0
    ex = nt.nodes.new("ShaderNodeMath"); ex.operation = "EXPONENT"
    inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
    nt.links.new(cam.outputs["View Distance"], ramp.inputs[0]); nt.links.new(ramp.outputs[0], ex.inputs[0])
    nt.links.new(ex.outputs[0], inv.inputs[1])
    haze = nt.nodes.new("ShaderNodeEmission"); haze.inputs["Color"].default_value = (*HAZE, 1); haze.inputs["Strength"].default_value = 0.4
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(inv.outputs[0], mix.inputs[0]); nt.links.new(surface, mix.inputs[1]); nt.links.new(haze.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])


def beauty_material(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    cam = nt.nodes.new("ShaderNodeCameraData")
    name = mat.name
    if "glass" in name:
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (0.7, 1.0, 0.85, 1) if "window" in name else (0.95, 1.0, 0.98, 1)
        em.inputs["Strength"].default_value = 1.8 if "window" in name else 6.0
        haze_mix(nt, em.outputs[0], out, cam)
        return
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    wpos = nt.nodes.new("ShaderNodeNewGeometry")      # patterns in world metres (object space is map units)
    if "copper" in name or "metal" in name:
        bsdf.inputs["Base Color"].default_value = (0.16, 0.36, 0.3, 1)
        bsdf.inputs["Metallic"].default_value = 0.45; bsdf.inputs["Roughness"].default_value = 0.55
        bsdf.inputs["Emission Color"].default_value = (0.5, 1.0, 0.8, 1); bsdf.inputs["Emission Strength"].default_value = 0.08
        haze_mix(nt, bsdf.outputs[0], out, cam)
        return
    stair = "stair" in name
    noise = nt.nodes.new("ShaderNodeTexNoise"); noise.inputs["Scale"].default_value = 1.2; noise.inputs["Detail"].default_value = 2.5
    nt.links.new(wpos.outputs["Position"], noise.inputs["Vector"])
    base = nt.nodes.new("ShaderNodeMix"); base.data_type = "RGBA"
    nt.links.new(noise.outputs["Fac"], base.inputs["Factor"])
    base.inputs[6].default_value = (0.07, 0.072, 0.068, 1) if stair else (0.11, 0.105, 0.095, 1)    # bone / worn stone
    base.inputs[7].default_value = (0.16, 0.165, 0.155, 1) if stair else (0.26, 0.25, 0.22, 1)
    nt.links.new(base.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.85
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.12
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    vor = nt.nodes.new("ShaderNodeTexVoronoi"); vor.feature = "DISTANCE_TO_EDGE"; vor.inputs["Scale"].default_value = 1.1
    nt.links.new(wpos.outputs["Position"], vor.inputs["Vector"])
    thin = nt.nodes.new("ShaderNodeMapRange"); thin.inputs["From Max"].default_value = 0.022
    thin.inputs["To Min"].default_value, thin.inputs["To Max"].default_value = 1.0, 0.0
    nt.links.new(vor.outputs["Distance"], thin.inputs["Value"])
    window = smooth_window(nt, cam.outputs["View Distance"], 2.5, 6.0, 25.0, 45.0)   # gentle near and far
    g1 = nt.nodes.new("ShaderNodeMath"); g1.operation = "MULTIPLY"
    nt.links.new(thin.outputs["Result"], g1.inputs[0]); nt.links.new(window, g1.inputs[1])
    g2 = nt.nodes.new("ShaderNodeMath"); g2.operation = "MULTIPLY"; g2.inputs[1].default_value = 0.3
    nt.links.new(g1.outputs[0], g2.inputs[0])
    bsdf.inputs["Emission Color"].default_value = (0.65, 1.0, 0.85, 1)
    nt.links.new(g2.outputs[0], bsdf.inputs["Emission Strength"])
    haze_mix(nt, bsdf.outputs[0], out, cam)


def position_material(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    add = nt.nodes.new("ShaderNodeVectorMath"); add.operation = "ADD"; add.inputs[1].default_value = (POS_OFFSET,) * 3
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = 1.0
    nt.links.new(geo.outputs["Position"], add.inputs[0]); nt.links.new(add.outputs[0], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])


# --- the camera: one constant-speed turn up the shaft ---
RADIUS, Z0, Z1, TURNS, PITCH = 1.6, 3.0, 46.0, 1.0, math.radians(50)
cd = bpy.data.cameras.new("flight"); cd.lens = 18.0; cd.sensor_width = 36.0; cd.clip_start = 0.1; cd.clip_end = 300
cam = bpy.data.objects.new("flight", cd); scene.collection.objects.link(cam); scene.camera = cam
poses = []
for f in range(FRAMES):
    t = f / (FRAMES - 1)
    th = 2 * math.pi * TURNS * t
    loc = Vector((RADIUS * math.cos(th), RADIUS * math.sin(th), Z0 + (Z1 - Z0) * t))
    tang = Vector((-math.sin(th), math.cos(th), 0.0))
    look = (tang * math.cos(PITCH) + Vector((0, 0, 1)) * math.sin(PITCH)).normalized()
    q = look.to_track_quat("-Z", "Y")
    poses.append((loc, q))
if PASS == "camera":
    rows = []
    for loc, q in poses:
        R = q.to_matrix()
        rows.append({"loc": list(loc), "R": [list(R[0]), list(R[1]), list(R[2])]})
    json.dump({"lens": cd.lens, "sensor_width": cd.sensor_width, "width": W, "height": H, "frames": rows}, open(f"{OUT}/camera.json", "w"))
    print(f"TOWER camera.json written: {len(rows)} frames")
    sys.exit(0)

for m in bpy.data.materials:
    (beauty_material if PASS == "beauty" else position_material)(m)
world = bpy.data.worlds.new("tower_world"); scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.006, 0.006, 1) if PASS == "beauty" else (0, 0, 0, 1)

if PASS == "beauty":
    for k in range(0, 290, 9):           # cool lights by the windows up the stair
        th = k * 2 * math.pi / 37.5 + 2 * math.pi / 37.5 * 4.5
        ld = bpy.data.lights.new(f"win_{k}", "POINT"); ld.energy = 110; ld.color = (0.7, 1.0, 0.88); ld.shadow_soft_size = 0.8
        lo = bpy.data.objects.new(ld.name, ld); scene.collection.objects.link(lo)
        lo.location = (6.2 * math.cos(th), 6.2 * math.sin(th), 0.6 + k * 0.2 + 2.6)
    sd = bpy.data.lights.new("oculus_sun", "SPOT"); sd.energy = 30000; sd.color = (0.9, 1.0, 0.97)
    sd.spot_size = math.radians(70); sd.shadow_soft_size = 1.5
    so = bpy.data.objects.new("oculus_sun", sd); scene.collection.objects.link(so)
    so.location = (0, 0, 70.0); so.rotation_euler = (0, 0, 0)          # spot points down -Z by default
    vts = [v.identifier for v in scene.view_settings.bl_rna.properties["view_transform"].enum_items]
    scene.view_settings.view_transform = "AgX" if "AgX" in vts else "Filmic"
    scene.view_settings.exposure = 0.2
    scene.render.image_settings.file_format = "PNG"
    try:
        scene.eevee.taa_render_samples = 32
    except AttributeError:
        pass
else:
    scene.view_settings.view_transform = "Standard"; scene.view_settings.look = "None"
    scene.render.image_settings.file_format = "OPEN_EXR"; scene.render.image_settings.color_depth = "32"
    scene.render.filter_size = 0.01
    try:
        scene.eevee.taa_render_samples = 1
    except AttributeError:
        pass

ext = ".png" if PASS == "beauty" else ".exr"
for f in range(START, min(END, FRAMES)):
    loc, q = poses[f]
    cam.location = loc; cam.rotation_mode = "QUATERNION"; cam.rotation_quaternion = q
    scene.render.filepath = f"{OUT}/f{f:04d}{ext}"
    bpy.ops.render.render(write_still=True)
print(f"TOWER rendered {PASS} {START}-{min(END, FRAMES) - 1} at {W}x{H}")

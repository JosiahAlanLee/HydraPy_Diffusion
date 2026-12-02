"""Render a flight down the Armature nave in headless Blender (Eevee), with the shader over the stone.

    Blender -b --factory-startup -P render_nave_bpy.py -- GLB OUT_DIR PASS START END [W H FRAMES FPS]

PASS = beauty    the shaded flight (PNG): dark umber masonry with a faint glowing linework pattern in object space,
                 glowing amber ribs, lit lancet and rose windows, distance haze toward the rose window
PASS = position  each pixel's world position (float EXR, metres), no anti-aliasing: lets the diffusion noise be
                 pinned to the stone, so texture sticks to surfaces as the camera flies

The camera flies straight down the nave at constant speed (no easing, no reversals: Josiah's comfort rule), rising
gently, looking at the rose window. Frames START..END-1 of FRAMES total.
"""
import math
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
GLB, OUT, PASS, START, END = argv[0], argv[1], argv[2], int(argv[3]), int(argv[4])
W, H, FRAMES, FPS = (int(argv[5]), int(argv[6]), int(argv[7]), int(argv[8])) if len(argv) > 8 else (768, 384, 528, 12)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items} else "BLENDER_EEVEE"
scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = W, H, 100
scene.render.fps = FPS
scene.frame_start, scene.frame_end = 0, FRAMES - 1

HAZE = (0.035, 0.05, 0.085)      # cold moonlit haze toward the far end (no amber for now: Josiah)
POS_OFFSET = 10.0                # position pass is written as world position + 10 m (all positive)
MOVING = PASS in ("beauty_moving", "glow")
GLOW = PASS == "glow"          # the sandwich top slice: post-shader lines only, occluded by the geometry  # the moving shader: a HydraPy texture sequence wrapped onto the stone in world space
SHADER_TEX = __import__("os").path.join(__import__("os").path.dirname(GLB), "post_tex" if PASS == "glow" else "shader_tex")
TEX_NODES = []


def haze_mix(nt, surface, out):
    """Mix a surface shader toward a dim warm haze with camera distance (atmosphere without the compositor)."""
    cam = nt.nodes.new("ShaderNodeCameraData")
    ramp = nt.nodes.new("ShaderNodeMath"); ramp.operation = "MULTIPLY"; ramp.inputs[1].default_value = -1 / 55.0
    ex = nt.nodes.new("ShaderNodeMath"); ex.operation = "EXPONENT"
    inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
    nt.links.new(cam.outputs["View Distance"], ramp.inputs[0]); nt.links.new(ramp.outputs[0], ex.inputs[0])
    nt.links.new(ex.outputs[0], inv.inputs[1])
    haze = nt.nodes.new("ShaderNodeEmission"); haze.inputs["Color"].default_value = (*HAZE, 1); haze.inputs["Strength"].default_value = 0.3
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(inv.outputs[0], mix.inputs[0]); nt.links.new(surface, mix.inputs[1]); nt.links.new(haze.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])


def beauty_material(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    name = mat.name
    if GLOW and not ("masonry" in name):   # glow pass: ribs, glass and anything else just occlude (black)
        em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Color"].default_value = (0, 0, 0, 1)
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        return
    if "glass" in name:            # the lit windows: the light sources of the scene
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (0.12, 0.28, 1.0, 1) if "amber" in name else (0.45, 0.22, 1.0, 1)   # cobalt lancets, violet rose
        em.inputs["Strength"].default_value = 2.2 if "amber" in name else 3.2
        haze_mix(nt, em.outputs[0], out)
        return
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    # patterns in WORLD metres: the GLB's metre scale lives on a parent node, so object coordinates are map units
    # (32 per metre) and every pattern came out 32x too fine
    wpos = nt.nodes.new("ShaderNodeNewGeometry")
    if "rib" in name or "metal" in name:     # bronze ribs with a glazed amber glow: the scaffold lines
        bsdf.inputs["Base Color"].default_value = (0.5, 0.49, 0.45, 1)          # pale bone limestone ribs
        bsdf.inputs["Metallic"].default_value = 0.0; bsdf.inputs["Roughness"].default_value = 0.6
        bsdf.inputs["Emission Color"].default_value = (0.75, 0.85, 1.0, 1); bsdf.inputs["Emission Strength"].default_value = 0.12
        haze_mix(nt, bsdf.outputs[0], out)
        return
    # masonry and floor: dark umber stone, bump from noise, a faint glowing linework pattern in object space
    floor = "floor" in name
    noise = nt.nodes.new("ShaderNodeTexNoise"); noise.inputs["Scale"].default_value = 1.4; noise.inputs["Detail"].default_value = 2.5
    nt.links.new(wpos.outputs["Position"], noise.inputs["Vector"])
    base = nt.nodes.new("ShaderNodeMix"); base.data_type = "RGBA"; base.inputs["Factor"].default_value = 0.0
    nt.links.new(noise.outputs["Fac"], base.inputs["Factor"])
    base.inputs[6].default_value = (0.022, 0.026, 0.034, 1) if floor else (0.03, 0.035, 0.045, 1)   # slate blue-grey
    base.inputs[7].default_value = (0.065, 0.075, 0.095, 1) if floor else (0.085, 0.095, 0.12, 1)
    nt.links.new(base.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.8
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.15
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"]); nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    if MOVING:   # the HydraPy texture, box-projected from world metres (4 m tiles, mirrored), glowing on the stone
        sc = nt.nodes.new("ShaderNodeVectorMath"); sc.operation = "SCALE"; sc.inputs["Scale"].default_value = 0.25
        nt.links.new(wpos.outputs["Position"], sc.inputs[0])
        tn = nt.nodes.new("ShaderNodeTexImage"); tn.projection = "BOX"; tn.projection_blend = 0.3; tn.extension = "MIRROR"
        nt.links.new(sc.outputs["Vector"], tn.inputs["Vector"])
        TEX_NODES.append(tn)
        if GLOW:   # emission only, fading with distance like the haze, on black
            cam = nt.nodes.new("ShaderNodeCameraData")
            fall = nt.nodes.new("ShaderNodeMath"); fall.operation = "MULTIPLY"; fall.inputs[1].default_value = -1 / 55.0
            ex = nt.nodes.new("ShaderNodeMath"); ex.operation = "EXPONENT"
            nt.links.new(cam.outputs["View Distance"], fall.inputs[0]); nt.links.new(fall.outputs[0], ex.inputs[0])
            em = nt.nodes.new("ShaderNodeEmission")
            nt.links.new(tn.outputs["Color"], em.inputs["Color"]); nt.links.new(ex.outputs[0], em.inputs["Strength"])
            nt.links.new(em.outputs[0], out.inputs["Surface"])
            return
        nt.links.new(tn.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 0.45 if floor else 0.8
        haze_mix(nt, bsdf.outputs[0], out)
        return
    if floor:   # stone flags with glowing joints
        pat = nt.nodes.new("ShaderNodeTexBrick"); pat.inputs["Scale"].default_value = 0.6; pat.inputs["Mortar Size"].default_value = 0.012
        nt.links.new(wpos.outputs["Position"], pat.inputs["Vector"])
        line = pat.outputs["Fac"]
    else:       # a Voronoi linework (ashlar-like cells) in object space
        pat = nt.nodes.new("ShaderNodeTexVoronoi"); pat.feature = "DISTANCE_TO_EDGE"; pat.inputs["Scale"].default_value = 0.9
        nt.links.new(wpos.outputs["Position"], pat.inputs["Vector"])
        thin = nt.nodes.new("ShaderNodeMapRange"); thin.inputs["From Min"].default_value = 0.0; thin.inputs["From Max"].default_value = 0.032
        thin.inputs["To Min"].default_value = 1.0; thin.inputs["To Max"].default_value = 0.0
        nt.links.new(pat.outputs["Distance"], thin.inputs["Value"])
        line = thin.outputs["Result"]
    glow = nt.nodes.new("ShaderNodeMath"); glow.operation = "MULTIPLY"; glow.inputs[1].default_value = 1.2
    nt.links.new(line, glow.inputs[0])
    bsdf.inputs["Emission Color"].default_value = (0.55, 0.75, 1.0, 1)   # joints glow faint silver-blue
    nt.links.new(glow.outputs[0], bsdf.inputs["Emission Strength"])
    haze_mix(nt, bsdf.outputs[0], out)


def position_material(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = 1.0
    add = nt.nodes.new("ShaderNodeVectorMath"); add.operation = "ADD"; add.inputs[1].default_value = (POS_OFFSET,) * 3
    nt.links.new(geo.outputs["Position"], add.inputs[0]); nt.links.new(add.outputs[0], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])


for m in bpy.data.materials:
    (beauty_material if PASS.startswith("beauty") or PASS == "glow" else position_material)(m)

world = bpy.data.worlds.new("nave_world"); scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.003, 0.004, 0.007, 1) if PASS.startswith("beauty") else (0, 0, 0, 1)

if PASS == "glow":
    scene.view_settings.view_transform = "Standard"; scene.render.image_settings.file_format = "PNG"
elif PASS.startswith("beauty"):
    # warm lights by the windows (the emissive glass shows the light; these cast it), and one at the rose window
    for i in range(14):
        for side in (1, -1):
            ld = bpy.data.lights.new(f"win_{i}_{side}", "POINT"); ld.energy = 70; ld.color = (0.45, 0.6, 1.0)
            ld.shadow_soft_size = 1.2
            lo = bpy.data.objects.new(ld.name, ld); scene.collection.objects.link(lo)
            lo.location = (i * 6.0 + 3.0, side * 4.6, 5.2)
    rd = bpy.data.lights.new("rose", "POINT"); rd.energy = 500; rd.color = (0.6, 0.45, 1.0); rd.shadow_soft_size = 2.5
    ro = bpy.data.objects.new("rose", rd); scene.collection.objects.link(ro); ro.location = (81.0, 0.0, 11.0)
    scene.view_settings.view_transform = "AgX" if "AgX" in [v.identifier for v in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.exposure = -0.6
    try:
        scene.eevee.taa_render_samples = 32
    except AttributeError:
        pass
else:
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.filter_size = 0.01
    try:
        scene.eevee.taa_render_samples = 1
    except AttributeError:
        pass

# The camera: constant speed straight down the nave, rising gently, looking slightly up toward the rose window.
cd = bpy.data.cameras.new("flight"); cd.lens = 20.0; cd.sensor_width = 36.0; cd.clip_start = 0.1; cd.clip_end = 200
cam = bpy.data.objects.new("flight", cd); scene.collection.objects.link(cam); scene.camera = cam
X0, X1, Z0, Z1 = 2.0, 70.0, 5.0, 6.4
cam.rotation_euler = (math.radians(90 + 7), 0.0, math.radians(-90))   # looking +X, pitched up 7 degrees
for f, x, z in ((0, X0, Z0), (FRAMES - 1, X1, Z1)):
    cam.location = (x, 0.0, z); cam.keyframe_insert("location", frame=f)
for fc in cam.animation_data.action.fcurves if hasattr(cam.animation_data.action, "fcurves") else []:
    for kp in fc.keyframe_points:
        kp.interpolation = "LINEAR"
try:   # Blender 5 layered actions
    for layer in cam.animation_data.action.layers:
        for strip in layer.strips:
            for cb in strip.channelbags:
                for fc in cb.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "LINEAR"
except AttributeError:
    pass

ext = ".png" if PASS.startswith("beauty") or PASS == "glow" else ".exr"
for f in range(START, min(END, FRAMES)):
    scene.frame_set(f)
    if TEX_NODES:
        img = bpy.data.images.load(f"{SHADER_TEX}/f{f:04d}.png", check_existing=True)
        for tn in TEX_NODES:
            tn.image = img
    scene.render.filepath = f"{OUT}/f{f:04d}{ext}"
    bpy.ops.render.render(write_still=True)
print(f"NAVE rendered {PASS} {START}-{min(END, FRAMES) - 1} at {W}x{H}; camera at end {tuple(round(v, 2) for v in cam.location)}")

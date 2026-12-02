import bpy, sys, mathutils
glb = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
lo = mathutils.Vector((1e9,) * 3); hi = -lo
for o in bpy.context.scene.objects:
    if o.type == "MESH":
        for c in o.bound_box:
            w = o.matrix_world @ mathutils.Vector(c)
            lo = mathutils.Vector(map(min, lo, w)); hi = mathutils.Vector(map(max, hi, w))
print("PROBE bbox lo", tuple(round(v, 2) for v in lo), "hi", tuple(round(v, 2) for v in hi))
print("PROBE meshes", sorted(o.name for o in bpy.context.scene.objects if o.type == "MESH"))
print("PROBE materials", sorted(m.name for m in bpy.data.materials))

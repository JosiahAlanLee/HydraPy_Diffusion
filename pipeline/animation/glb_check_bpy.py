import bpy, sys
argv = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=argv[0])
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in meshes)
nonmanifold = 0
import bmesh
for o in meshes:
    bm = bmesh.new(); bm.from_mesh(o.data)
    nonmanifold += sum(1 for e in bm.edges if not e.is_manifold); bm.free()
print(f"[glbcheck] objects {len(meshes)} triangles {tris} non-manifold edges {nonmanifold} materials {[m.name for m in bpy.data.materials]}", flush=True)

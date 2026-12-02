# 05: Painted, looping skins for 3D game models

The goal: game monsters that look hand-painted and alive, in a heavily modified UZDoom. The look is "Spider-Verse or
Arcane", without the thousands of hours of hand painting. The output is a **flipbook texture**: a short painted loop
in the model's own UV space, which the engine plays with a tiny shader. Diffusion paints; a shader moves; the engine
lights.

There are two paths:
- **The Armature path** for models built in Armature (the Armored Djinn helmet): Armature's own conditioning views
  and reprojection.
- **The mesh-agnostic path** for any existing game model: an OBJ in bind pose with the engine's UVs, plus its current
  albedo. This uses our own rasteriser and reprojection.

## The deliverable (agreed with the engine side)
- **One sheet:** `flipbook_basecolor.png`, 2048x2048 (the engine's cap), **4x4 cells of 512x512**, **row-major,
  frame 0 top-left**, sRGB albedo, no alpha. 16 frames at 12 fps is a 1.33 s loop.
- **Never one texture per frame.** That leaks in the engine.
- **Cells use the model's existing UV layout.** The sheet replaces `albedo.png` on the rigged model unchanged; the
  skin lives in UV space, so skeletal animation does not matter. Paint in the rest pose.
- **Engine side:** a GLDEFS material with a custom fragment shader. Frame = `floor(mod(timer*12, 16))`, mapped into
  the cell. A crossfade variant, `mix(cell f, cell f+1, fract(timer*8))`, plays slower without stepping.
- **Normal map** (Armature models): static, 512, same UVs. Green-up (OpenGL), unsigned, with a UV-derivative
  (non-MikkTSpace) tangent basis matching UZDoom's per-fragment `cotangent_frame`.

## Path A: Armature models ([`scenes/mob_djinn/mob_paint.py`](../../pipeline/scenes/mob_djinn/mob_paint.py))
1. `armature condition helmet --surface-source --camera-normals --material-masks` gives 6 orthographic views at 512:
   front, left, back, right, top and bottom, each with depth, normals, material ids and silhouette, plus a manifest.
   - **Material ids are in the R channel of an RGBA PNG with alpha 0.** Do not `.convert("L")`: that reads them all
     as 0, and the armour came out black.
2. `armature unwrap` at 512 (283 charts), then `armature bake` for normal and ORM maps (98.9% of texels valid).
3. Per view pixel, the world point is `sensor_origin + u*right + v*up - depth*toward_camera`. Set background depth to
   0 so background pixels are distinct points.
4. **Shader slice:** material base colours lit by the normal, plus thin veins flowing over the 3D surface, with phase
   `pi*f/16`. |sin| has period pi, so the veins move one spacing per loop and frame 16 = frame 0 exactly.
5. **Paint:** SD at strength 0.5, deterministic Euler, integral noise pinned to the surface, cross-view attention
   with the front of frame 0 as anchor. Colour mean is matched to the shader inside the silhouette.
6. **Reproject:** candidates JSON, then `armature reproject helmet OUT --uv uv512 --candidates FILE --bake bake512`.
   - Keep the candidates file **beside `cond/`**: Armature requires the conditioning manifest beside or below the
     candidates file's folder.
   - Seam repair cut seam error 0.055 → 0.014.
   - **Unseen texels:** about half the helmet is a hollow interior no outside view sees. Armature fills those with
     each material's base colour, which was tan ("bronze"). Supply `material_tiles` in the candidates JSON (one
     seamless square tile per material, triplanar at `texels_per_unit`); we made dark tiles from the paint's own
     median colours.
7. `armature build helmet helmet.glb --surface surface/f00` gives a textured GLB whose base colour is cell 0.

## Path B: any mesh ([`scenes/mobs/`](../../pipeline/scenes/mobs/))
- **[`mesh_core.py`](../../pipeline/scenes/mobs/mesh_core.py)** handles mesh loading and rasterising:
  - `load_obj`: positions, UVs in image space (`vt = (u, 1 - v)`: the OBJ convention flips v), and triangles.
  - **Inside-out meshes:** if the signed volume is negative (clockwise winding), flip the faces at load. One mesh
    measured −44,583 and no view "saw" it: 0.2% of texels reprojected.
  - `vertex_normals`: area-weighted and welded across UV-seam duplicates, so seams don't shade.
  - `raster`: a vectorised numpy z-buffer rasteriser (small triangles in batches, big ones one at a time). It does 6
    views plus a UV bake of a 40k-triangle mob in about 1 s.
  - `uv_bake`: rasterises the UV layout, giving each texel its 3D rest position and normal.
  - `dilate`: edge padding.
- **[`mob_skin.py`](../../pipeline/scenes/mobs/mob_skin.py)** is the painter. Per mob:
  - which way the model faces;
  - view size: 640x384 for tall figures, 512x512 for quadrupeds;
  - the shader kind;
  - the prompt;
  - region prompts.

  The six views face front, left, back, right, top and bottom relative to the model's facing (top and bottom with
  the face up in the image). Their order matters: every view attends to the previous view and the anchor.
- **Exposure:** game albedos are near-black, and SD does nothing useful with black. Use a **gamma lift**,
  `x = (albedo * light) ^ (1/g)` with g chosen so the mean is 0.3. It is invertible and never clips: a linear gain
  blew out pale bone plates. De-light on the way back with `y^g / light`.
- **Lighting for SD:** a mild key, `0.78 + 0.3 * max(0, n·L)`, so SD sees form without much baked shading.
- **Reprojection:** a texel is visible in a view if its depth matches the view's z-buffer within 2.5 pixel sizes.
  - Its weight is `|n·toward_camera|^4`. Use abs: the depth test already decides visibility, and abs is robust to
    winding.
  - Texels weakly seen blend toward the shader's own albedo at that texel (k = 0.05), and texels no view sees keep it.
    Coverage was 61-92% of texels per mob.
  - **Dry-run test:** feed the unpainted shader views through the whole path. The atlas matched the shader evaluated
    per texel to **0.55/255**.
- **[`overlay.py`](../../pipeline/scenes/mobs/overlay.py)** and **[`preview.py`](../../pipeline/scenes/mobs/preview.py)**:
  see "The overlay" and "Preview and checks" below.

## What strength, and why ControlNet
| Setting | Result |
|---|---|
| Strength 0.5, no control | Beautiful paint, but SD **redesigns the creature** in side views (a new skull, tendrils, a shifted head). Reprojection keeps only pixels inside the true silhouette, so the redesign lands as smears. |
| Strength 0.38 / 0.32 | Silhouette holds; the paint is weaker. |
| Region prompts alone (0.5) | Views collapse into flat blocky shapes, hidden by the silhouette cut. |
| **0.5 + ControlNet depth 0.8 + lineart 0.6, from the mesh** | **True to the model in every view, still painterly.** The muscles follow the mesh's own anatomy. |

The control images are rendered from the mesh, not estimated (doc 01):
- **Region prompts** split parts with different materials (e.g. plates vs body), using masks from the current albedo.
  Plates are found by chroma or brightness, judged on a blurred albedo so texture grain is not a region. Colour is
  then matched **per region**: a single global match let a stone body drift brown.
- **Negatives:** also `rust, copper`. SD slipped a rust stain onto iron plates, which reads warm (no-amber period).

## The overlay: motion that must read goes back on top
At strength 0.5 with ControlNet, SD treats the shader's moving pattern as noise and paints it away:
- On the front view, the shader moved 2.45/255 per frame, the paint 0.83/255.
- Their frame-to-frame changes correlated at only **0.20**.
- The loop looked beautiful and almost still.

The fix is the sandwich again, in UV space
([`scenes/mobs/overlay.py`](../../pipeline/scenes/mobs/overlay.py)):
```
m_f(texel)   = lum(shader_f) / mean over the loop of lum(shader_f)     # only the moving part
final_f      = painted_f * m_f                                          # inside the islands, then pad
```
The static shading is already in the paint; the overlay adds back only what moves, exactly and periodically. On the
armoured brute, the per-step change went 0.8 → 3.1/255. Cracks and a shadow tide crawl visibly over the body, and in
engine "the sandwich reads at game distance".

The author chose the overlay as the default: "the painted on element is going to get a bit of engine crunch". Both
sheets (paint-only and overlay) are delivered so the engine side can compare.

Shader kinds used ([`mob_skin.py`](../../pipeline/scenes/mobs/mob_skin.py) `shader()`). All of them only darken or
recolour, never glow, and are exactly periodic: drift is along circles whose period is the loop.
- **`rd`:** creeping darkness. A domain-warped field banded with soft edges eats light from cold, desaturated skin.
  On a near-black body the dark had nothing to eat until the body was lifted to cold mid-tones.
- **`seep`:** a ridged crack network plus a slow shadow tide on the body; plates (found by chroma) stay matte.
- **`fur`:** a faint stir, ±10%, for a calm animal.

## Preview and checks
[`preview.py`](../../pipeline/scenes/mobs/preview.py) renders the sheet playing on the mesh with the same rasteriser:
- Panels: current albedo | loop, still | loop, turning. One soft key light, fixed exposure.
- It reads OBJ or GLB (with node transforms; glTF Y-up is converted to Z-up).
- It also writes the frames for the flash check (doc 06).

Checks per loop:
- the regional luminance step around the loop on the sheet;
- the **seam**: step 15→0 vs the median step. These must match;
- the flash check on the preview;
- then the engine side runs its calibrated checker in engine.

## Results
| Loop | Paint | Per-step change | Flash | Engine |
|---|---|---|---|---|
| Helmet v1 | bright veins, full speed | 31.8/255 | **fail:** 23% local steps at 1.5 Hz | not shipped |
| Helmet v2 | half speed, dim, thin veins | 9.3/255 (seam 9.0) | pass (the only 11.2% step is a plate edge in the turning panel) | runs in UZDoom, v2.1 PASS |
| Armoured brute, paint | 0.5 + regions + depth/lineart | 0.8/255 | pass (5.2%) | v2.1 PASS |
| Armoured brute, overlay | + moving darkness | 3.1/255 | pass (5.2%) | v2.1 PASS; "clearly visible at game distance" |

## Modeling notes from the first full set (12-01)
Five darkness mobs went through this, plus the helmet. Per model type:

- **Tall, thin humanoids:** ControlNet depth + lineart is essential at strength 0.5. Without it, SD redesigns the
  head and limbs in the side views.
- **Heavy armoured humanoids:** use region prompts (plates vs body) with ControlNet, and colour held per region. The
  overlay's crack network reads at game distance.
- **Compact quadrupeds:** **skip ControlNet.** A compact body barely drifts, and lineart traced from fur flattened
  the matted fur into plain felt and invented tan bands. Strength 0.5 alone kept the fur.
- **Near-black bodies:** the moving darkness needs light to eat. Lift the body to cold mid-tones first.
- **Warm albedos with a "cold" brief:** keep only about 25% of the original albedo's colour (`0.25 A + 0.75 L x cold`).
  At 55%, SD amplified the warmth into a maroon sheen.
- **Inside-out meshes:** check the signed volume; the loader flips negative ones.
- **Mirrored UV islands:** these don't matter. Reprojection works per texel in 3D (one mesh had ~48% mirrored
  triangles).
- **Stray warm specks:** SD can leave a few bright warm specks. On a creature, one landing on the face reads as a
  glowing eye, which may break the design brief. A fixed rule cleans them without repainting: replace texels with
  chroma > 0.05 and R > B + 0.035, grown 1 px, with the half-desaturated local mean (0.3% of texels on the quadruped).
- **Seams:** the wrap 15 -> 0 should match a normal step. A ~1.6x seam on a near-black body (+0.3% luminance) is
  invisible; spreading low-frequency drift across the loop didn't change it, because the excess is fine detail.
  Don't chase it.
- **Where to run it:** an RTX 4090 paints a 16-frame loop with two ControlNets in ~3 minutes, against ~35 on the
  M4 Max. The 4090's output matched the Mac's to 0.04/255 (correlation 1.000) with the same seam numbers. Run the
  painting on the 4090; keep prep, reprojection checks, overlay, previews and the flash check on the Mac's CPU.

## Running it
```
# one test frame, then the loop
python scenes/mobs/mob_skin.py MOB runs/MOB_f0 --frames 0 1 --regions --control depth:0.8,lineart:0.6
python scenes/mobs/mob_skin.py MOB runs/MOB_loop16 --frames 0 16 --close-loop --regions --control depth:0.8,lineart:0.6 --sheet
python scenes/mobs/overlay.py MOB runs/MOB_loop16
python scenes/mobs/preview.py MOB.obj runs/MOB_loop16/flipbook_basecolor_overlay.png out.mp4 --orig albedo.png --facing 0 -1 0
python scenes/photosafe.py out_frames
```
- Per-mob configs (`MOBS`, `REGIONS`) live in `mob_skin.py`. The game's real mob configs are kept out of this public
  repository; the two examples show their shape.
- Meshes come from `$MOB_SRC/<mob>/<mob>.obj` + `albedo.png`.
- About 21 minutes per 16-frame loop on the M4 Max with two ControlNets.

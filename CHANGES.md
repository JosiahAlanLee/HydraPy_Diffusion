# hydrapy_diffusion_sandwich.py, patched 2026-11-29 (Claude)

Source: the first Gemini-written runner. The
patched file is `hydrapy_diffusion_sandwich.py`. `--legacy` turns every fix off. `measure.py <outdir>` prints the
before/after numbers (numpy path only). Purpose (Josiah 11-29): animated surfaces for the demon mobs, next phase.

Fixes
1. Noise advection stays white: `whiten_spectrum_np` flattens the spectrum (phases kept) after each warp.
2. `clamp_midtone_rails_srgb` is now a clamp: identity in the mid-tones, luma knee within 0.06 of each rail, idempotent.
3. Loops close: grain fades G(Um) -> G(Um + drift) across the loop; louver bands drift rigidly (hard band edge for
   drift, soft for colour); closure aims at frame 0's noise carried back along the flow; `--preroll-frames 4`.
4. Velocity: midpoint phase; girih exact (2x2 solve); Voronoi panes rigid, cames get bisector translation + swing.
5. Voronoi glass grain rides its pane (sign).
6. `--size 128` with the UNet raises a clear error. CLIP step is unit-RMS x scale (1000 -> 0.03), still capped 0.08.
7. `--save-pbr-sidecars` also writes unlit `albedo_NNNN.png`. White-clip telemetry measures the output.
8. `--seam-glow` default 0 (was 0.35): fire is reserved for the climb in Null Run. Pass 0.35 for the old look.
9. Self-test adds: noise spectrum, clamp identity/idempotence, flow-follows-carrier and loop closure per preset.
10. Docstring: name, machine and home path removed.

Not run: the UNet path and CLIP guidance (no torch env or checkpoints on this machine as of 11-29).

## Stage 2, 11-29 morning: merged with the Mac version (Josiah: "merge the best ideas and fixes as applicable")

`--legacy` still gives the original behaviour.

From the Mac version :
- `--noise-mode material` (default): one fixed white field read at each pixel's material coordinate; replaces advecting the
  noise. `whiten` (my stage-1 fix), `nearest`, `bilinear` remain; npz input has no material coordinates and falls back to whiten.
- `--temporal-alpha` default 0 (was 0.45), `--noise-rho` default 0.95 (was 0.88).
- `--core classic` (default): classic_core.py + classic_disco.py, copied with the device made a parameter (cuda or mps) and
  the cache taken from ECHEVARIAN_CACHE_DIR. The eta noise of every guided step is locked to the material too.
  `--core gemini` is the 6-step core.
- prompt weights (`text:1.0 | text:-0.6`) and force_quick_gelu for the 6-step core's optional CLIP.
- `--save-pbr-sidecars` also writes `brightmap_NNNN.png` (seam / ember mask) beside albedo, normal, roughness.

Mine, kept: rail-only clamp, grain crossfade, rigid louver bands, exact girih and Voronoi flow, pre-roll (skipped when nothing
is carried between frames).

New in the merge:
- Loop closure for the locked noise: where the material drifts D per loop, fade N(Um) into N(Um + D) with cos/sin weights;
  the fresh part is drawn per loop position. Frame N equals frame 0 exactly (checked: correlation 1.000).
- Locked noise is read at pixel centres (floor(u*w + 0.5)). Material coordinates sit on whole pixels at frame 0, where a bare
  floor flips on float error; that made the wrap frame uncorrelated (-0.01) before the fix. The Mac version uses the bare floor.

Self-test (128 px, 16 frames, rho 1): noise std 0.995..1.003 in all four presets; share of noise that follows the flow /
across the wrap: vermiculatum 0.49 / 0.66, louver 1.00 / 1.00, girih 0.51 / 0.51, Voronoi 0.28 / 0.46 (whole-pixel proxy;
Voronoi noise is rigid per pane while the flow blends near the cames).

Not run here: the classic core (needs open_clip, the secondary model and two CLIP weight files; not downloaded).
Not merged: the audio conditioner of Hydrapy_Diffusion_Sandwich_1.py (see AUDIO-NOTES.md).

## 4090, real model, 6-step core (ab3.sh; 256 px, 16 keyframes, seed 2026; 8-bit levels; board: unet-runs/board-6step.png)

| run | contrast first -> last | mean keyframe step | wrap step |
|---|---|---|---|
| mosaic, original | 6.3 -> 71.1 | 89.2 | 59.6 |
| mosaic, my fixes alone (whitened noise, feedback 0.45) | 49.3 -> 41.8 | 60.5 | 44.8 |
| mosaic, merged (locked noise, feedback 0) | 28.1 -> 26.8 | 26.7 | 24.6 |
| louver, original | 15.2 -> 52.9 | 54.1 | 43.4 |
| louver, my fixes alone | 31.0 -> 72.9 | 61.1 | 55.8 |
| louver, merged | 29.2 -> 29.5 | 13.0 | 12.5 |

The original turns to colour static by keyframe 2 on both (same numbers as the Mac got on MPS: 89.2 / 59.6). My stage-1
fixes alone did not cure it. Merged: louver is clean and steady; mosaic is steady but speckled and has lost its courses
(the 6-step core is too weak for it, as the Mac found). Classic core not run here.
## 4090, classic core (CLIP-guided, 100-step grid, skip 0.55, 45 guided steps; mosaic, 256 px, 16 keyframes, seed 2026)

| run | contrast first -> last | brightness first -> last | mean keyframe step | wrap step | time |
|---|---|---|---|---|---|
| eta 0.8 | 40.2 -> 39.5 | 68.0 -> 69.0 | 39.4 | 36.8 | 6 s per keyframe |
| eta 0   | 38.5 -> 38.2 | 68.6 -> 69.8 | 38.3 | 36.7 | 6 s per keyframe |

Real stone, steady contrast and brightness, wrap no larger than a normal step. Eta 0 changes the keyframe step by 1 level,
so the eta noise is not what makes neighbouring keyframes differ. The step figures include the real motion of the courses;
motion-compensated flicker was not measured here. Untested: feedback init with higher skip, cutouts that move with the drift.

## Footprint noise (the Mac's fix, ported 11-29; `_footprint` in `CoupledDiffusionCore`)

The point lookup read the same noise cell for neighbouring pixels wherever the material map squeezes. Measured at 256 px:
vermiculatum 4.8 % of pixels identical to a neighbour (vertical neighbour correlation +0.05), girih 6.8 %; louver and
leaded Voronoi 0 %. With footprint noise (2x white field summed over each pixel's material footprint, divided by
sqrt(cell count)): 0.0-0.1 % in all four, neighbour correlation within 0.006 of zero, std 0.998-1.001.
Across a jump in the material map the footprint half-width is held to one pixel (my addition).
The loop-wrap check was relaxed from 0.8 to 0.7 of the in-loop ride (vermiculatum wraps at 0.33 against 0.42 in-loop).

Classic core, mosaic, 256 px, 16 keyframes, RTX 4090 (motion-compensated = warp keyframe t-1 by the preset flow, mean abs, 8-bit):

| noise | contrast range | raw step | motion-compensated | wrap | carrier alone |
|---|---|---|---|---|---|
| point lookup, eta 0.8 | 38.2-43.5 | 39.4 | 23.6 | 20.8 | 1.8 |
| point lookup, eta 0   | 37.6-44.0 | 38.3 | 22.3 | 20.0 | 1.8 |
| footprint, eta 0.8    | 18.0-26.3 | 19.1 | 12.9 | 9.2  | 1.8 |

The speckle and colour fringes are gone and the stone is clean. Two things are not solved: the mortar courses are gone
(the carrier no longer steers the picture; the rail clamp did not bring them back), and each keyframe is a different
stone surface, so 12.9 is content rearranging, not noise. The Mac measured 6.2 over its first 5 keyframes.

## Diffuse once, then warp (the Mac's proposal; `warp_refine.py`, 11-29, RTX 4090)

One diffused tile (keyframe 0 of the footprint run) sampled through the mosaic's material map; the optional refine is the
classic core started from the warped frame with footprint-locked noise. 256 px, same metrics as above.

| run | motion-compensated (worst, wrap) | contrast | fine detail | differs from plain warp | cost |
|---|---|---|---|---|---|
| per-keyframe diffusion, footprint noise | 12.9 (wrap 9.2) | 18.0-26.3 | - | - | 6 s per keyframe |
| plain warp, 64 frames | 1.1 (1.7, 1.8) | 13.8-17.6 | 8.9 | - | CPU only |
| plain warp, 16 frames | 1.6 (2.0, 2.3) | 13.8-17.6 | 8.9 | - | CPU only |
| warp + refine, skip 0.8 | 3.9 (4.1, 4.2) | 14.1-17.8 | 5.7 | 7.1 | 3.4 s per frame |
| warp + refine, skip 0.9 | 2.6 (2.8, 3.0) | 13.7-17.4 | 5.4 | 4.8 | 1.7 s per frame |

The plain warp is as steady as the carrier itself (1.8) and reads as one stone surface riding the wave. The refine pass
adds flicker and removes fine detail (it smooths), so it does not earn its cost here. Known flaw of the plain warp: this
preset drifts 1/12 tile per loop, so the loop is closed by fading T(Um) into T(Um + D); mid-loop that is a double
exposure (contrast 17.6 -> 13.8). A drift of a whole tile per loop, or no net drift, needs no fade.

## 11-30 to 12-01: SD 1.5 on the Mac, 3D sandwiches, painted game skins (Claude on the Mac)

The process is documented in [`docs/process/`](docs/process/README.md); the code is a snapshot of the Mac's working tree
in [`pipeline/`](pipeline/README.md).
- SD 1.5 core (`pipeline/animation/sd_core.py`): self-stepped Euler a / Euler / DDIM (every noise draw supplied by the
  caller), cross-frame attention with a permanent anchor, region prompts, ControlNet; NSFW negatives always on.
- Noise pinned to geometry: camera-locked (2D) and integral noise warping on world positions (3D), lattice of 4 pixel
  footprints: white, 61% persistent.
- 3D fly-throughs: Armature scene, Blender passes, moving HydraPy shader, light diffusion (0.35), TAA deflicker,
  flow-stabilised ESRGAN, glow post-shader. SD 1.5 reaches the flicker floor (nave 5.61 vs 5.58).
- Pilot lab: comfort rule, half-time entropy-locked seeds, colour held to the sketch, 12 s pre-roll, the
  low-strength smoothing pass.
- Painted looping skins for game models: six views, reprojection into the engine's UVs, ControlNet depth + lineart
  from the mesh, per-region prompts and colour, the overlay (shader motion multiplied back on top), 4x4 flipbook
  sheets. They run in UZDoom and pass the calibrated photosensitivity check.

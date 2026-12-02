# 03: 3D fly-throughs, the full sandwich

The goal was to prove that SD 1.5 can animate without flicker. The author had tried and failed at this
professionally; a startup spent six months on the same problem in 2022. The answer: let a 3D render carry everything
that moves, and let diffusion only paint.

## Stack (nave, the reference run)

```
Armature recipe ──> GLB ──> Blender (Eevee, headless): beauty_moving + position (+ glow) passes, 528 frames, 12 fps
                                   │
     moving HydraPy shader ────────┘ (box-projected onto the stone in world space)
                                   ▼
   light diffusion: SD 1.5 at strength 0.35, video-input, integral noise pinned to the stone, deterministic Euler,
                    one seed, cross-frame attention
                                   ▼
   TAA-style deflicker (alpha 0.4, carried through the exact 3D camera, clamped to the 3x3 range of the new frame)
                                   ▼
   Real-ESRGAN 4x, flow-stabilised (detail band carried along the motion, persist 0.7)
                                   ▼
   glow post-shader (HydraPy tracery, emission-only render pass) screened on top with bloom: "the sandwich"
```

Drivers: [`pipeline/scenes/fly_moving.sh`](../../pipeline/scenes/fly_moving.sh) (render, diffuse, filter, upscale) and
[`pipeline/scenes/nave/sandwich.sh`](../../pipeline/scenes/nave/sandwich.sh) (glow pass, composite).

## 1. Geometry: Armature
[`make_nave.py`](../../pipeline/scenes/nave/make_nave.py) writes an `armature.recipe.v0.1` recipe: 14 bays of 6 m,
piers, ribbed vault, lancets, a rose window. Armature is the author's Rust headless asset compiler; its shapes are
lathe, lathe_shell, loft and sweep, each with copies. Its units are 32 per metre, and `--metres` wraps the GLB in a
scale node. The tower ([`make_tower.py`](../../pipeline/scenes/tower/make_tower.py)) is a 60 m cylinder with a spiral
stair, ribs, ring courses, lancets and an open oculus.

Lessons:
- Diagonal ribs must be built on the vault surface, or they poke through it.
- End-wall profiles need the right orientation and concavity.

## 2. Render: Blender 5.2.3 headless, Eevee
[`render_nave_bpy.py`](../../pipeline/scenes/nave/render_nave_bpy.py) renders numbered PNGs per pass, in chunks of 132
frames (driven by `fly.sh`, with `turn.py` taking GPU turns):

| Pass | What | Why |
|---|---|---|
| `beauty` | the shaded flight | init for the steady pipeline |
| `beauty_moving` | the same, with the moving shader on the stone | init for the sandwich |
| `position` | each pixel's world position, float EXR, **+10 m offset** | pins the noise; also lets the deflicker carry frames exactly (EXR clipped negative values before the offset) |
| `glow` | only the post-shader's emission, distance falloff, everything else black | the top layer |
| `camera.json` (tower) | the camera per frame | for the camera model in the diffuser |

Lessons:
- **Patterns must be driven by world Position.** Object coordinates are in Armature map units, which made the
  patterns 32x too fine.
- Lights were too hot at first; they were lowered.
- **Camera: the comfort rule.** Constant speed, no easing reversals, gentle rise.
- **Cold palette.** No amber in this period: amber, orange and gold are negated in prompts.

## 3. The moving shader (bottom layer)
[`moving_shader.py`](../../pipeline/scenes/nave/moving_shader.py) renders a HydraPy patch to a texture sequence on the
CPU: drifting voronoi cells, warped by a slow oscillator, cobalt to ice-blue, with a faint kaleidoscopic tracery
(0.71/255 change per frame: slow, never pulsing). Blender box-projects it in world space (4 m tiles, MIRROR
extension), so the pattern lies on the stone and moves with it, not with the camera.

## 4. Light diffusion (middle layer)
[`nave_diffuse.py`](../../pipeline/scenes/nave/nave_diffuse.py):
```
nave_diffuse.py RUN --beauty-dir render/beauty_moving --sampler euler --noise integral --seed-policy fixed \
    --skip 0.65 --mix 1.0 --cross-frame --prompt "...:1.0 | ...:-0.6"
```
- Video-input: the init is the render every frame.
- `--skip 0.65` means strength 0.35. The author's call was to "back off on the filter but increase the amount of the
  rendered image somewhat, only very lightly diffuse".
- The noise is integral warping on the position pass (doc 02), with one seed and the deterministic sampler.
- Cross-frame attention, primed on the frames before the range when resuming.
- 528 frames, of which the first 144 (12 s) are pre-roll while the attention memory settles; they are cut on output.
- About 7 s per frame on the M4 Max.

## 5. Deflicker (TAA-style)
[`scenes/deflicker.py`](../../pipeline/scenes/deflicker.py):
```
S_t = alpha * clamp(S_{t-1} carried to t) + (1 - alpha) * D_t     where the carry is valid (same surface point)
S_t = D_t                                                          where it is not (revealed, off-frame)
```
- **The carry:** project frame t's world positions into camera t-1, then check the position pass there; within 2%
  of the distance counts as the same point.
- **The clamp:** to the 3x3 neighbourhood range of D_t (±0.04). Real changes pass straight through, and only the
  boil inside that range is averaged away.
- **Flicker metric:** the mean change against the previous frame carried through the camera, on valid pixels.

## 6. Flow-stabilised ESRGAN
[`animation/gan_video.py`](../../pipeline/animation/gan_video.py):
- Real-ESRGAN 4x with reflect padding.
- The output is split into a base band and a GAN detail band. The detail band is carried along estimated flow and
  blended (persist 0.7), so the GAN's hallucinated detail stays on the surface instead of re-rolling every frame.
- The author has "a very stubborn preference for GAN hallucinations": this keeps them.
- Writes `gan_stable.mp4`, `gan_per_frame.mp4`, a 1536-wide version and a detail-crop comparison.

## 7. The glow post-shader (top layer)
[`post_shader.py`](../../pipeline/scenes/nave/post_shader.py):
`osc(24,0.01,0).kaleid(8).rotate(0,0.004).luma(0.62,0.06).edge(1).color(0.8,0.92,1.0).contrast(1.6)`, a HydraPy
tracery rendered by Blender as an emission-only pass on the stone. Composite:
```
Gc = clip(G + 0.6 blur(G, 3) + 0.35 blur(G, 10))     # bloom
F  = 1 - (1 - D) (1 - 0.85 Gc)                         # screen: adds light, never darkens
```
The glow is computed from geometry, so it does not flicker; it reads like projected light (cheap caustics). Note: at
0.85 it dominates the paint, so lower K to show more of the diffusion.

## Numbers

| Run | Frame-to-frame change beyond the camera (/255) | Notes |
|---|---|---|
| Nave, steady (beauty), heavy pass + filter | 5.61 | render's own floor 5.58 |
| Tower, steady | 3.70 | floor 4.12 |
| Nave, light 0.35 + alpha 0.4 | 6.76 | sharper: 8.52 vs 8.79 heavy (6.26) |
| Nave, moving shader + light + alpha 0.4 | 6.61 → 4.17 | sharpness 3.66 → 3.15 |
| Upscale (stabilised vs per-frame GAN) | shimmer 0.67 vs 1.63 | detail 1.38 vs 1.35 |

**Flash check:**

| Output | Largest regional step | Steps ≥ 10% | Flash pairs | Verdict |
|---|---|---|---|---|
| Filtered light pass | 5.42% | 0 | 0 | pass |
| Sandwich | 7.62% | 0 | 0 | pass |
| Upscale | 5.37% | 0 | 0 | pass |

# 02: Noise and coherence

Diffusion output is a function of its init image and its noise. If the noise is redrawn every frame, the material
re-rolls every frame, however steady the init. If the noise is fixed to the screen, the picture sticks to the glass
while the world moves behind it. **The noise has to move with the thing being painted.** That is the single most
important lesson of this work.

## Progression (what was tried, in order)

| Scheme | Where | Result |
|---|---|---|
| Fresh noise per frame | first SD flights | Boil: every frame repaints its material. |
| Screen-fixed noise | pilot, 2D feedback | The picture pins to the screen: only 0-50% of the camera zoom carried into the image. |
| **Camera-locked noise** | pilot (2D) | Sample a white field in camera-world coordinates through the camera's accumulated transform (footprint / summed-area-table sampling, so zooming keeps it white), re-anchored every beat. **100% of the camera motion followed.** |
| World-position hashed noise with LOD | nave (3D) | Pinned, but per-pixel hashing below the pixel footprint leaves little to persist. |
| Smooth (trilinear) world noise | nave | **Fails:** correlated noise becomes colour blotches; SD needs white noise. |
| Persistent noise + feedback (previous output as init) | nave | **Fails:** burn-in. The same noise keeps pushing the same pixels until they fill with confetti. |
| Sub-pixel integral lattice | nave | White, but only 17% persistence frame to frame. |
| **Integral noise warping, lattice = 4 pixel footprints** | nave, tower, mobs | White, exactly unit-normal, **61% persistent**: the steady pipeline's noise. |

## Integral noise warping (the method we kept)

Implemented in `world_noise_integral` ([`pipeline/scenes/nave/nave_diffuse.py`](../../pipeline/scenes/nave/nave_diffuse.py))
and `pinned_noise` ([`pipeline/scenes/mob_djinn/mob_paint.py`](../../pipeline/scenes/mob_djinn/mob_paint.py)):

1. Every pixel knows its world position P: from the renderer's position pass, or from the mesh rasteriser.
2. A world lattice is chosen with spacing ≈ `k` × the pixel's footprint (`k = 4`). In the fly-throughs, the spacing
   snaps to a power-of-two level of 0.5 mm, so it follows distance (LOD).
3. Each pixel takes the Gaussian value of its lattice cell, from a hash of the cell index and the seed. Pixels on the
   same patch of surface share a value.
4. Each 8x8 block of pixels (one latent cell) sums its pixels' values and divides by `sqrt(sum of squared counts of
   pixels sharing each lattice cell)`. The result is **exactly N(0, 1)** per latent cell, and independent of its
   neighbours (white).
5. When the camera moves, pixels still on the same patch keep their values, so the latent noise changes only as much
   as the view does.

It is the discrete form of "noise warping": the noise is a property of the surface, integrated over what each latent
cell sees.

Use the **same noise for every sampler step** (`[nz] * n`) with the deterministic Euler sampler. For ancestral
sampling, pinned per-step noises work too, but deterministic is steadier.

## Cross-frame attention and the anchor

Pinned noise makes the inputs agree; attention makes SD's decisions agree. Every frame's self-attention also sees the
previous frame's keys and values (doc 01). For multi-view painting, the first front view is kept as a permanent anchor,
so six views of one object are painted "by one hand". Neither alone is enough; together, with a deterministic sampler
and one seed, they get SD 1.5 to its flicker floor.

## Video-input mode, never feedback, for 3D

For anything with a render underneath, the init is **the render, every frame**, never the previous output (no
Deforum-style feedback). Feedback accumulates error: burn-in, drift, colour creep. The render already carries the
motion exactly; diffusion only has to paint it the same way twice. Feedback remains the right tool for the 2D pilot
flights (doc 04), where there is no geometry.

## Loops

For a loop of N frames (doc 05), the shader is exactly periodic (frame N == frame 0) and the noise depends only on the
surface, not time. To close the attention loop cheaply, warm the memory with exactly what frame 0 needs:
1. the anchor (front view of frame 0);
2. then the last view of frame N-1 as "previous".

Then paint 0..N-1. The wrap from N-1 to 0 then measures the same as any other step. This costs 2 extra views, not a
second pass over the loop.

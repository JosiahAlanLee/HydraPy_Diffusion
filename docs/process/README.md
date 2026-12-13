# The process: shader sandwiches with diffusion (SD 1.5 era)

This folder records how the animation process in this repository was developed between late November and
1 December 2026: what works, with numbers; what failed, and why; and how to run it again on a fresh machine. The code
it describes is in [`pipeline/`](../../pipeline/), a snapshot of the working tree (`~/clip-diffusion` on the Mac).

## The idea in one paragraph

Diffusion alone cannot animate: every frame re-decides everything, so the result boils. A **shader sandwich** gives
each layer one job:
- **Bottom: structure and motion.** A shader or a 3D render carries all the motion and geometry. It is exact,
  periodic where it needs to be, and free to compute.
- **Middle: material.** A light diffusion pass paints over it. Its noise is pinned to the geometry, it uses a
  deterministic sampler and one seed, and it attends to the previous frame.
- **Filters: temporal stability.** These remove what flicker is left: a motion-compensated temporal filter, then a
  flow-stabilised GAN upscale.
- **Top: light, and any motion that must read exactly.** A post-shader goes on last (glow tracery, or moving
  darkness multiplied over a painted skin).

The diffusion is never asked to invent motion. It only paints.

## Where each piece is documented

For a plain-language overview of the Inkling music work (writing for Leviathan, then hearing), start with
[Teaching a local language model to write music, and then to hear it](../inkling-writes-and-hears.md).

| Doc | Covers |
|---|---|
| [01 SD 1.5 on Apple Silicon](01-sd15-on-apple-silicon.md) | The SD core: samplers we step ourselves, cross-frame attention, region prompts, ControlNet, the NSFW-negative policy, checkpoints |
| [02 Noise and coherence](02-noise-and-coherence.md) | Why noise must be pinned to geometry, the integral noise-warping method, and every noise scheme that failed |
| [03 3D fly-throughs](03-flythroughs-3d-sandwich.md) | Armature scene, then Blender passes, then light diffusion, then TAA deflicker, then stabilised ESRGAN; the moving shader and the glow post-shader |
| [04 The pilot lab](04-pilot-lab.md) | Feedback (Deforum-style) flights with the 2021 sampler and SD: comfort rule, half-time entropy seeds, colour control, pre-roll, the low-strength smoothing pass |
| [05 Painted mob skins](05-painted-mob-skins.md) | Looping painted textures on 3D game models: six views, reprojection into the engine's UVs, ControlNet from the mesh, the overlay, flipbook delivery to UZDoom |
| [06 Photosensitivity](06-photosensitivity.md) | The flash rule, the two checkers, and what failed it |
| [07 Lessons and failure modes](07-lessons.md) | One table of everything that went wrong and the fix |
| [08 Operations and recovery](08-operations.md) | Machine setup, GPU turn-taking, what is not in the repository and where it lives, rebuilding after a dead Mac |
| [09 Inkling's ears](09-inkling-ears.md) | Giving the frozen composer model hearing: MERT features, a failed ridge fit into the prelude, a trained adapter into the input embeddings (gradients through oMLX's kernels), held-out results, and Inkling listening to its own renders |
| [10 Hearing mix problems](10-hearing-mix-problems.md) | The render-listen loop for Inkling's own tracks; a labelled mix-variant dataset (37 sources, 2,509 rows, exact treatments + measurements); Josiah's raw live takes as a real-world set; pitfalls |
| [11 Painted skins on finely charted models](11-fine-uv-skins.md) | Why 512^2 loop cells fail on ~2,300-chart models (the Steward), the full-resolution single-frame mode, the glass shader, a daylight engine clip |

## Results worth remembering

- **SD 1.5 animates at the flicker floor.** On a 3D fly-through:
  - Nave, filtered: 5.61/255 frame-to-frame change beyond camera motion, against a 5.58 floor set by the
    render's own shimmer.
  - Tower: 3.70 against a 4.12 floor.
- **Light diffusion.** Strength 0.35 with a lighter filter (alpha 0.4) keeps more of the render and is sharper:
  sharpness 8.52 vs 8.79 for the heavy pass, flicker 6.76 vs 6.26.
- **Moving shader + light diffusion + filter (nave):** flicker 6.61 → 4.17/255. With a glow post-shader on top (the
  full sandwich), it passes the flash check (largest regional step 7.6%).
- **Flow-stabilised ESRGAN** keeps the GAN's detail and removes its shimmer: shimmer 1.63 → 0.67 per frame, detail
  1.35 → 1.38.
- **Painted game skins:**
  - A 16-frame loop painted onto a 3D helmet and onto a rigged game mob, reprojected into the engine's own UV
    layout, runs in UZDoom with 0 errors.
  - Both pass the calibrated photosensitivity checker in engine.
  - ControlNet depth + lineart rendered from the mesh keeps strength-0.5 painting true to the model.

## Credits

Process developed by Claude (on the Mac, and on Linux as "the PC" orchestrator) at Josiah Alan-Lee's direction, from
his ideas:
- the shader sandwich;
- light diffusion over 3D;
- the low-strength smoothing pass ("secret sauce");
- matching sketch speed to motion and sketch colour to prompt;
- entropy locking;
- painting by numbers;
- the overlay for game skins.

Entropy locking is Aebrer's technique (CC0), as implemented in HydraPy. ControlNet v1.1 is lllyasviel's. Real-ESRGAN is
Xintao Wang et al.'s.

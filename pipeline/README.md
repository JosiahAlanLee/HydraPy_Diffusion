# pipeline/: snapshot of the working tree

A copy of `~/clip-diffusion` on the Mac (code and notes only) as of 1 December 2026. The process it implements is
documented in [`docs/process/`](../docs/process/README.md). Restore it as `~/clip-diffusion`: the scripts locate
themselves with `Path.home() / "clip-diffusion"`.

Left out:
- model weights and renders/frames;
- backups (`*.before-*`, `*.v1.py`);
- third-party checkouts (guided-diffusion, the Armature build);
- per-round lab records;
- the game's private mob configs, cipher/panel work and lab notebooks.

## Reproducible run manifests

`render_round.py` now writes `ROUND_DIR/run-manifest.json` when a round starts and
refreshes its status and output hashes when it finishes. The manifest preserves
the complete `jobs.json` settings (including seeds), hashes selected renderer
source files, the diffusion weights under `cache/models/`, init and
parent images, and round outputs. Finalization refreshes only status and outputs
so large model files are not hashed twice. A process that crashes can therefore
leave an honest `running` manifest rather than a false success record.

Create or verify a manifest without importing the GPU stack:

```sh
python3 run_manifest.py create /path/to/round --status recorded
python3 run_manifest.py verify /path/to/round
```

Verification fails if jobs, code, recognized model files, inputs, or outputs
change, go missing, or gain extra outputs. Run it from the same working directory
as the render when jobs contain relative input paths. Standard model suffixes
under `cache/models/` are covered; externally cached OpenCLIP weights and other
dependencies outside that directory are not magically identified or hashed.
Hashes establish exactly which files were present, not bit-identical behavior
across different hardware and runtime versions.

Run the standard-library tests with:

```sh
python3 -m unittest -v test_run_manifest.py
```

## Map
| Path | What |
|---|---|
| `animation/sd_core.py` | SD 1.5 core: self-stepped Euler / Euler a / DDIM, cross-frame attention, region prompts, ControlNet, NSFW negatives (doc 01) |
| `animation/smooth_pass.py` | flow interpolation + low-strength re-diffusion ("secret sauce"); also frame/video helpers |
| `animation/gan_video.py` | flow-stabilised Real-ESRGAN for animation (doc 03) |
| `animation/pilot_prep.py`, `pilot_render.py`, `pilot.py` | pilot flights: sandboxed schedules and shader, camera-world sketch coordinates, render (doc 04) |
| `animation/entropy_lock.py`, `entropy_loop.py` | entropy-locked HydraPy sketches with diffusion over and in the loop |
| `animation/classic_core.py`, `classic_disco.py`, `echevarian_clip_diffusion_mps.py` | the 2021 CLIP-guided core used by the earlier labs |
| `pilot_lab.py`, `seed_lab.py`, `motion_lab.py`, `art_loop.py` | the Inkling-directed labs; `art_loop.wait_turn()` |
| `gpu_turn.sh` | GPU exclusivity (doc 08) |
| `scenes/nave/`, `scenes/tower/` | Armature recipes, Blender render passes, diffusers, moving and glow shaders, sandwich composite (doc 03) |
| `scenes/fly_steady.sh`, `scenes/fly_moving.sh` | end-to-end fly-through drivers |
| `scenes/deflicker.py` | TAA-style motion-compensated deflicker |
| `scenes/photosafe.py` | the flash check (doc 06) |
| `scenes/mob_djinn/mob_paint.py` | painted loops for Armature models (helmet) (doc 05) |
| `scenes/mobs/mesh_core.py`, `mob_skin.py`, `overlay.py`, `preview.py` | painted loops for any mesh + overlay + preview (doc 05); full-resolution single frame, per-mob negatives, glass shader (doc 11) |
| `models/controlnet/convert.py` | A1111 ControlNet v1.1 `.pth` → diffusers fp16, offline |
| `upscale.py`, `tile_pbr_pipeline.py` | seam-safe ESRGAN and PBR maps for tiling textures |
| `ears/adapter.py`, `run_adapter.sh`, `listen.py` | Inkling's ears: the trained audio adapter (train, eval) and listening to renders (doc 09) |
| `ears/ears_core.py`, `ears_fit.py`, `ears_eval.py`, `run_all.sh` | attempt 1, the ridge fit into the prelude; `ears_core.load()` is oMLX's loader (doc 09) |
| `ears/caption_feats_pc.py`, `listen_feats_pc.py` | the PC's MERT feature scripts, for reference (doc 09) |
| `ears/mix_feats_pc.py`, `wild_feats_pc.py` | the PC's mix-variant dataset (seeded treatments + measurements) and the real-world set from Josiah's live takes (doc 10) |

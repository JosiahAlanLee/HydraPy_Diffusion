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
| `scenes/mobs/mesh_core.py`, `mob_skin.py`, `overlay.py`, `preview.py` | painted loops for any mesh + overlay + preview (doc 05) |
| `models/controlnet/convert.py` | A1111 ControlNet v1.1 `.pth` → diffusers fp16, offline |
| `upscale.py`, `tile_pbr_pipeline.py` | seam-safe ESRGAN and PBR maps for tiling textures |

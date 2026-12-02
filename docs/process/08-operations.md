# 08: Operations and recovery

## The machines
- **Mac (M4 Max, 36 GB):** all the SD work in this folder, Blender renders, Armature, and Inkling 2 Mini, a local
  multimodal model served by oMLX on localhost, which acts as the labs' art director.
- **Render PC:** the original checkpoints and A1111 install, the game engine (UZDoom fork) and the calibrated flash
  checker. It tests every game texture in engine and coordinates the engine side.
- **Hand-off:** files move between them through dated `~/agent-jobs/<name>-YYYYMMDD/` folders, each with a README and
  `SHA256SUMS`.

## GPU turn-taking
One GPU, three heavy users: Inkling, Blender, and SD/ESRGAN. Never Inkling and a render at the same time.
- **[`gpu_turn.sh`](../../pipeline/gpu_turn.sh) COMMAND...** takes the GPU in this order:
  1. hold the Inkling job queue;
  2. wait for a running Inkling job to finish;
  3. refuse if a render runs;
  4. unload Inkling from oMLX;
  5. take an `fcntl` lock (shared with the render gates);
  6. run COMMAND;
  7. always release.

  It exits 5 if the lock is held.
- **[`art_loop.py`](../../pipeline/art_loop.py) `wait_turn()`:** yields while an Inkling job runs, while a job folder
  from the PC is waiting, or while a render holds the lock.
- **Workers:** long jobs run as `script.py RUN --worker A B` inside `gpu_turn.sh`, and the driver retries on exit 5.
  This is why `mob_skin.py`, `nave_diffuse.py` and `mob_paint.py` have a driver mode and a worker mode.
- **Blender:** wrapper scripts (`fly.sh`, `turn.py`) keep the word "blender" off the `gpu_turn` command line, because
  `gpu_turn.sh` refuses to start while a process matching "blender" runs.

## Fresh machine setup
1. **Python 3.13 venv:**
   ```
   pip install torch diffusers==0.43.* transformers safetensors numpy pillow av spandrel
   ```
   Versions used: torch 2.15, diffusers 0.43.0, transformers 5.24, safetensors 0.8, numpy 2.5, Pillow 13, PyAV 19.
2. **Blender 5.2.3** for the fly-through renders (headless, Eevee).
3. **Armature:** build the author's Rust compiler (`cargo build --release`) and put the binary at
   `tools/armature/target/release/armature` under the working tree.
4. **HydraPy:** a checkout at `~/dev/hydrapy-claude`, imported read-only by the shader scripts.
5. **Real-ESRGAN weights**: `RealESRGAN_x4plus.pth` (public) at `cache/models/` under the working tree, loaded with
   `spandrel` by `gan_video.py` and `upscale.py`.
6. **The working tree:** copy `pipeline/` to `~/clip-diffusion`. The scripts use `Path.home() / "clip-diffusion"`.

## Not in this repository, and where it lives
| What | Where | Why not here |
|---|---|---|
| SD 1.5 checkpoints (the author's Kompromat finetunes) | render PC (originals); Mac `models/sd/*.fp16.safetensors` | size, and they are the author's private models |
| VAE `vae-ft-mse-840000-ema-pruned` | Mac `~/agent-jobs/sd-checkpoints-*/`; public on Hugging Face | size |
| ControlNet v1.1 SD 1.5 (depth, lineart, normalbae, seg, softedge) | render PC A1111 `models/ControlNet`; Mac `models/controlnet/` (fp16, made by `convert.py`) | size; lllyasviel's weights |
| Renders, frames, videos, sheets | Mac working tree; deliveries in `~/agent-jobs/` | size |
| Game meshes and albedos, per-mob configs and prompts | render PC (engine), `~/agent-jobs/` | game content, kept private |
| Inkling, oMLX, lab notebooks | Mac | private tooling and notes |
| Cipher and panel work | Mac | the author's, unpublished |

## Recovering from a dead Mac
1. Set up the machine as above. Restore `pipeline/` as `~/clip-diffusion`.
2. Ask the render PC for the checkpoints and ControlNets, the same way they first came over. Convert them to fp16:
   `models/controlnet/convert.py` for the ControlNets; for checkpoints, load and save with `torch_dtype=float16`.
3. Re-render anything from its scripts: everything here is deterministic given the seed (Euler sampler, pinned
   noise), so the same inputs give the same frames **on the same backend and software versions**.

**Objection on record (12-01): cross-backend output is not bit-identical, and that was not tested.**
- Metal (MPS) and CUDA use different kernels and reduction orders, and the VAE runs fp32 on MPS but fp16 on CUDA. Two
  machines will drift in the low bits, and long feedback runs can diverge visibly.
- The portable-device change (`pipeline/hpd_device.py`) was not regression-tested on the Mac: the author declined the
  test for now.
- Judge ports by the metrics (flicker, seam, flash check) and by eye, not by bytes. If the Mac ever looks different
  after this change, compare against the commit before it.
4. The process lives in these docs. The numbers to beat are in [README.md](README.md) and in each topic doc.

# 09: The same process on Linux / CUDA (render PC, RTX 4090)

On 1 December 2026, the painted mob-skin job ran on the render PC (RTX 4090, 24 GB, NVIDIA driver 580) and
reproduced the Mac's delivered sheet. It used the code from the portable-device change (`pipeline/hpd_device.py`) and
no other code changes.

## Result

Job: `occluder_var_flue`, using the Mac's exact command (from that mob's `settings.json`):
```
mob_skin.py occluder_var_flue RUN --frames 0 16 --close-loop --regions --control depth:0.8,lineart:0.6 --sheet --skip 0.5 --seed 4242
overlay.py occluder_var_flue RUN
```

| | Mac (M4 Max, MPS) | Render PC (RTX 4090, CUDA) |
|---|---|---|
| Time, 16 frames × 6 views + overlay | about 22 min | **2 min 47 s** (157 s paint + 10 s overlay) |
| Texels seen by a view | 81.5 % (Nightmare, same mesh) | 81.3 % |
| Loop seam vs a normal step | 0.09 % vs 0.11 % | 0.10 % vs 0.11 % |
| Largest regional step on the sheet | — | 0.16 % (rule < 10 %) |
| Sheet vs the Mac's sheet | — | mean \|difference\| **0.04/255** on painted texels, correlation 1.000, for both paint and overlay |

The deterministic Euler sampler and the noise pinned to the geometry carry across Metal and CUDA closely enough
that the delivered sheets are practically identical, not merely similar. In the engine, the CUDA sheet needs no
separate pass: it is the Mac's sheet to within 0.04/255.

## Setup that worked

1. **Python 3.13 environment** (conda) with [`pipeline/requirements-cuda.txt`](../../pipeline/requirements-cuda.txt)
   from plain PyPI. The torch 2.15 wheels bundle CUDA 13.2.
2. **A self-contained working tree.** The scripts read `Path.home()`, so the run sets `HOME` to a folder holding:
   - `clip-diffusion/`: a copy of `pipeline/`;
   - `clip-diffusion/.venv/bin/python`: a symlink to the environment's Python;
   - `clip-diffusion/models/sd/KompromatDiffusion_5_8_PerfectDarkness.fp16.safetensors`: the author's A1111
     `.ckpt`, loaded with `torch.load(weights_only=True)` and saved as fp16 safetensors;
   - `clip-diffusion/models/controlnet/`: made by `models/controlnet/convert.py` from the A1111 ControlNet v1.1
     `.pth` files, with 0 missing and 0 unexpected tensors;
   - `clip-diffusion/cache/models/RealESRGAN_x4plus.pth`;
   - `agent-jobs/sd-checkpoints-20261130/vae-ft-mse-840000-ema-pruned.safetensors`;
   - `agent-jobs/mobs/<mob>/`: the bind-pose OBJ with engine UVs, plus `albedo.png`;
   - `dev/hydrapy-claude`: a symlink to the HydraPy checkout.

   `from_single_file` needs the SD 1.5 config and tokenizer files once (about 2 MB, no weights). Fetch them with
   `HF_HUB_OFFLINE=0` on the first load; after that everything runs offline.
3. **The GPU gate.** Copy [`pipeline/gpu_turn_linux.sh`](../../pipeline/gpu_turn_linux.sh) over `gpu_turn.sh` in the
   working tree. It refuses to start while a playtest marker exists or the game runs, and it shares the engine tests'
   `flock`, exiting 5 when busy. Because `HOME` is overridden, point it at the real files with
   `HYDRAPY_PLAYTEST_MARKER` and `HYDRAPY_GPU_LOCK`.
4. **The device.** Set `HPD_DEVICE=cuda`; `auto` also picks CUDA. On CUDA the VAE runs in fp16 unless
   `HPD_VAE_FP32=1`.

The per-mob configs (`MOBS` / `REGIONS` entries) are private game content. They come with each delivery's
`settings.json` and go into the working copy only, never into this repository.

## Not tested here

Following the author's rule against extra test runs, nothing else was rerun: not the classic 2021 core, the
fly-throughs or the pilot lab. These numbers come from one real job.

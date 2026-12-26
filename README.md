# HydraPy Diffusion

Animation using diffusion and shader sandwiches: an analytic, tileable pre-shader gives the motion, a pixel-space
diffusion UNet adds material detail on keyframes, and a 60 fps PBR post-shader lights the result.

Work in progress. Numbers and known problems are in [CHANGES.md](CHANGES.md).

**The process as developed with SD 1.5 (late 2026)** (3D fly-throughs, feedback flights on a music clock, painted
looping skins for game models) is documented in [docs/process/](docs/process/README.md). The code is in
[pipeline/](pipeline/README.md), a snapshot of the working tree.

## Files
- `hydrapy_diffusion_sandwich.py`: the runner. `--self-test` needs only numpy and Pillow; `--no-unet` previews the shaders.
- `classic_core.py`, `classic_disco.py`: the CLIP-guided keyframe core (`--core classic`, the default).
- `hydrapy_bridge.py`: turns a HydraPy patch into tiling, looping keyframes with motion vectors, for `--hydrapy-patch`.
- `measure.py`: prints frame-to-frame and loop-closure numbers for an output folder.

## Requirements
- Self-test and shader preview (`--self-test`, `--no-unet`): Python with `numpy` and `Pillow`.
- Diffusion keyframes: also `torch` and `open_clip_torch`, plus the checkout and checkpoints under [Models](#models).
- `ffmpeg` on the path is optional. With it the runner also writes an MP4 of the loop; without it you get the frames only.
- Device: `--device auto` (the default) picks Apple `mps`, then `cuda`, then the CPU.

```
python hydrapy_diffusion_sandwich.py --self-test
```

## Models
Set `ECHEVARIAN_CACHE_DIR` (default `~/.cache/echevarian_clip_diff`). It needs a `guided-diffusion` checkout and, in `models/`,
`256x256_diffusion_uncond.pt` (or the 512 finetune for `--size 512`) and `secondary_model_imagenet_2.pth`.
`open_clip_torch` fetches the two CLIP models on first use.

## Example
```
python hydrapy_diffusion_sandwich.py --core classic --preset vermiculatum_wave --size 256 --frames 16 \
  --classic-steps 100 --skip-ratio 0.55 --eta 0.8 --cutn-batches 2 --save-pbr-sidecars \
  --prompt "wavy courses of dark basalt tesserae, soot-black mortar:1.0 | glossy plastic, cartoon:-0.6" --out-dir out/stone
```

## Your own patch as the pre-shader
`--hydrapy-patch` takes a HydraPy `patch.py` (or a Hydra `sketch.js`) in place of a preset. It needs
[HydraPy](https://github.com/JosiahAlanLee/hydrapy) installed. Try the look without a UNet first:
```
python hydrapy_diffusion_sandwich.py --hydrapy-patch patch.py --no-unet --size 256 --frames 48 --out-dir out/patch
```
The patch's edges are faded into each other so it tiles, its end into its start so it loops, and its motion is measured from
the picture. A loop plays at the patch's own speed; `--hydrapy-seconds 8` fits eight seconds of it into the loop instead.
More `--frames` make a longer loop. The keyframes stay in `out/patch/hydrapy_npz`, for `--hydrapy-npz-dir`.

## Credits
The runner was first written by Gemini, the material-locked noise and classic core by Claude on a Mac, and the loop,
flow and clamp fixes and the merge by Claude on Linux, all at Josiah Alan-Lee's direction. The classic sampler follows
Disco Diffusion v5 and Katherine Crowson's CLIP-guided diffusion and secondary model; it uses OpenAI's guided-diffusion
and CLIP weights. No licence has been chosen for this repository yet.

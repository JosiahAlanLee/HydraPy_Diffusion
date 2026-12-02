# 01: SD 1.5 on Apple Silicon (the SD core)

File: [`pipeline/animation/sd_core.py`](../../pipeline/animation/sd_core.py). Every SD-based tool here goes through the
`SDCore` class: the pilot lab, the fly-throughs and the mob skins.

## Environment
- **Hardware:** Mac with an M4 Max (36 GB unified memory). The PyTorch MPS backend runs the UNet in fp16 and the VAE
  in fp32 (the fp16 VAE produced NaNs or banding).
- **Software:** Python 3.13, torch 2.15, diffusers 0.43, transformers 5.24, safetensors 0.8, numpy 2.5, Pillow 13,
  PyAV 19.
- **Checkpoints:** the author's own SD 1.5 finetunes (on his generative art; there is no trigger word), converted to
  fp16 safetensors. Kompromat 5.8 "PerfectDarkness" is the one used throughout.
- **VAE:** `vae-ft-mse-840000-ema-pruned`.
- **Speed:** about 7 s per 768x384 frame at strength 0.35 (around 10 of 30 steps), and about 10 s per 512-class view
  with two ControlNets.

## Construction
```python
SDCore(checkpoint, size=H, width=W, prompt="positive:1.0 | negative:-0.6", steps=30, skip=0.5, eta=0.0, cfg=7.0,
       vae=VAE, sampler="euler", cross_frame=True, region_prompts=None, controlnets=None)
y = core.render(init01, init_noise, step_noises)      # init01: HxWx3 float 0..1; noises: (H/8, W/8, 4)
```
- **`skip`:** the fraction of the schedule skipped, so img2img strength = 1 - skip. 0.65 gives "light diffusion"
  (0.35); 0.5 gives a real repaint.
- **Prompt syntax:** A1111-ish weights, `text:1.0 | text:-0.6`. Negative parts become the negative prompt.
- **The noise is always supplied by the caller:** `init_noise`, plus one noise per step for ancestral samplers. This
  is the whole point. Pinned noise (doc 02) needs to control every draw, so the core never draws its own.

## Samplers
We step them ourselves rather than calling a diffusers scheduler's `step()`, so we own every noise draw:
- **`euler_a`** (A1111/k-diffusion "Euler a"): sigmas from `EulerAncestralDiscreteScheduler(timestep_spacing="linspace")`,
  then
  ```
  denoised = x - sigma * eps(x / sqrt(sigma^2 + 1))
  s_up = min(s_next, sqrt(s_next^2 (s^2 - s_next^2) / s^2));  s_down = sqrt(s_next^2 - s_up^2)
  x = x + (x - denoised) / s * (s_down - s) + noise_i * s_up
  ```
- **`euler`**: the same with `s_up = 0`. It is fully deterministic given the init noise, and it is what every
  steady/animated pipeline uses.
- **`ddim`**: the diffusers scheduler, with our own variance noise.

## Cross-frame attention
`FrameMemory` + `CrossFrameProcessor` replace every self-attention (`attn1`):
- Each frame's queries also attend to the previous frame's keys and values at the same layer and step
  (Text2Video-Zero / Rerender-A-Video style).
- With `memory.keep_anchor = True`, the first frame painted stays as a permanent extra reference. For multi-view
  painting, every view then shares one hand.
- K/V are concatenated `[current, previous, anchor]` and fed to `F.scaled_dot_product_attention`.

The effect is that SD keeps its earlier decisions instead of re-deciding them, which is necessary for animation but
not sufficient: the noise must also be pinned (doc 02).

## Region prompts ("paint by numbers")
`region_prompts=[...]` encodes one prompt per region, and `set_region_masks(list of HxW)` sets soft masks per image:
- The masks are area-averaged to the latent grid, box-blurred once, and normalised to sum to 1.
- The UNet batch becomes `[uncond, region_1 .. region_R]`, and the conditional prediction is the mask-weighted sum.
- This is the Latent-Couple idea, built into our own sampler; no A1111 extension is involved.
- With regions off, the batch is exactly the old `[uncond, cond]`.
- On its own it does not hold geometry at strength 0.5. Use it with ControlNet.

## ControlNet
`controlnets=[(folder, scale), ...]` loads diffusers ControlNets, and `set_control([image per net])` supplies the
conditioning:
- Every net's down/mid residuals are summed into the one batched UNet call (cond and uncond alike).
- Models: the author's A1111 ControlNet v1.1 `.pth` files (depth, normalbae, seg, lineart, softedge), verified by
  SHA-256 and converted offline by [`pipeline/models/controlnet/convert.py`](../../pipeline/models/controlnet/convert.py):
  - the architecture comes from our own UNet (`ControlNetModel.from_unet`), so nothing is fetched;
  - each model maps 340 tensors, none missing or unexpected;
  - each is 723 MB in fp16.
- Control images for 3D work are **rendered from the mesh**, never estimated:
  - depth: near is bright, as the A1111 preprocessors draw it;
  - lineart: white lines on black, built from the silhouette, depth breaks, normal creases and edges in the existing
    albedo.
- Not yet used: normalbae, because its colour convention is unverified.

## NSFW negatives, always
Community SD 1.5 blends often carry NSFW training. `NSFW_NEGATIVE` is prepended to every negative prompt (first, so
the 77-token truncation cannot drop it), whatever the caller passes. It cannot be turned off.

## Checkpoint housekeeping
- Full-precision checkpoints are converted to fp16 safetensors (half the size, same output at fp16 inference). The
  originals stay on the render PC.
- `.pth` inputs are loaded with `torch.load(weights_only=True)` only.

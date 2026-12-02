#!/usr/bin/env python3
"""Stable Diffusion img2img with every bit of randomness supplied by the caller, for animation on the Mac (MPS).

Samplers: "ddim" (eta noise supplied), "euler_a" (A1111's Euler a, stepped here so its ancestral noise is supplied),
"euler" (the same schedule, deterministic). cross_frame=True: self-attention also attends to the previous frame.
Same interface as classic_core.ClassicCore, so pilot mode, the entropy loop and the continuity pass can use either:
    core = SDCore(checkpoint, size=256, width=512, prompt="...", steps=30, skip=0.65, eta=0.8, cfg=7.0)
    out = core.render(init01, init_noise, step_noises)      # HxWx3 in 0..1
The noise lives in SD's latent space, one cell per 8x8 pixels with 4 channels: core.noise_shape is (H/8, W/8, 4)
and core.noise_cell is 8, so camera-locked noise can be sampled on the latent grid. init_noise is added to the
encoded frame at the starting timestep; step_noises feed DDIM's eta noise, one per active step. The init frame is
encoded with the VAE's mean (no hidden sampling), so nothing random happens that the caller didn't choose.

skip is Deforum's strength: the share of the schedule skipped, so 0.65 keeps most of the frame (img2img denoise 0.35).
Prompts use the lab's format: "positive text:1.0 | things to avoid:-0.6" (or weight first); positive parts become
the prompt, negative parts the negative prompt for classifier-free guidance (weights beyond the sign are ignored).
NSFW_NEGATIVE is always put first in the negative prompt (Josiah's rule for his checkpoints).
"""
import re
from pathlib import Path

import numpy as np
import torch

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hpd_device  # noqa: E402  (cuda > mps > cpu; HPD_DEVICE overrides)

# Many community SD 1.5 checkpoints and blends carry NSFW training, so art runs ALWAYS carry these negatives, whatever
# the prompt says (put first in the negative prompt, so truncation at 77 tokens can't drop them).
NSFW_NEGATIVE = "nsfw, nude, naked, nudity, nipples, bare breasts, cleavage, sexual, erotic"


class FrameMemory:
    """Self-attention keys/values of the previous frame, per (layer, step): cross-frame attention lets each frame's
    self-attention also look at the previous frame's features (Text2Video-Zero / Rerender-A-Video style), so SD keeps
    its earlier decisions instead of re-deciding them every frame."""
    def __init__(self):
        self.prev, self.cur, self.anchor, self.step, self.enabled = {}, {}, {}, 0, True
        self.keep_anchor = False      # True: the first frame rendered stays as a permanent reference (multi-view)

    def end_frame(self):
        if self.keep_anchor and not self.anchor:
            self.anchor = dict(self.cur)
        self.prev, self.cur = self.cur, {}


class CrossFrameProcessor:
    def __init__(self, mem, name):
        self.mem, self.name = mem, name

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        import torch.nn.functional as F
        b = hidden_states.shape[0]
        q, k, v = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
        key = (self.name, self.mem.step)
        self.mem.cur[key] = (k, v)
        prev = self.mem.prev.get(key)
        ks, vs = [k], [v]
        if prev is not None and self.mem.enabled and prev[0].shape == k.shape:
            ks.append(prev[0]); vs.append(prev[1])
        anc = self.mem.anchor.get(key)
        if anc is not None and self.mem.enabled and anc[0].shape == k.shape:
            ks.append(anc[0]); vs.append(anc[1])
        k, v = torch.cat(ks, 1), torch.cat(vs, 1)
        hd = q.shape[-1] // attn.heads
        q = q.view(b, -1, attn.heads, hd).transpose(1, 2)
        k = k.view(b, -1, attn.heads, hd).transpose(1, 2)
        v = v.view(b, -1, attn.heads, hd).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, -1, attn.heads * hd).to(q.dtype)
        out = attn.to_out[1](attn.to_out[0](out))
        if attn.residual_connection:
            out = out + hidden_states
        return out / attn.rescale_output_factor


def split_prompt(s):
    pos, neg = [], []
    for part in s.split("|"):
        part = part.strip()
        if not part:
            continue
        wf = re.match(r"^([-+]?\d+(?:\.\d+)?)\s*:\s*(.+)$", part, re.S)
        tw = re.match(r"^(.*?):\s*([-+]?\d+(?:\.\d+)?)\s*$", part, re.S)
        text, w = (wf.group(2), float(wf.group(1))) if wf else (tw.group(1), float(tw.group(2))) if tw else (part, 1.0)
        (pos if w > 0 else neg).append(text.strip())
    return ", ".join(pos), ", ".join(neg)


class SDCore:
    def __init__(self, checkpoint, size=256, width=None, prompt="", steps=30, skip=0.65, eta=0.8, cfg=7.0,
                 vae=None, sampler="ddim", cross_frame=False, region_prompts=None, controlnets=None, **_):
        from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline
        self.h, self.w = size, (width or size)
        assert self.h % 8 == 0 and self.w % 8 == 0
        self.dev = hpd_device.device()
        ck = Path(checkpoint)
        pipe = (StableDiffusionPipeline.from_single_file(str(ck), torch_dtype=torch.float16, safety_checker=None)
                if ck.is_file() else StableDiffusionPipeline.from_pretrained(str(ck), torch_dtype=torch.float16,
                                                                             safety_checker=None))
        self.unet = pipe.unet.to(self.dev).eval()
        self.vae = (AutoencoderKL.from_single_file(vae) if vae else pipe.vae).to(self.dev, hpd_device.vae_dtype(self.dev)).eval()  # fp32 on MPS
        self.sf = self.vae.config.scaling_factor
        self.sampler = sampler
        self.skip_steps = int(round(skip * steps))
        if sampler in ("euler_a", "euler"):
            # A1111/k-diffusion's "Euler a": sigmas at t = linspace(999, 0, steps), then 0; we step it ourselves so the
            # ancestral noise of every step is ours (diffusers' scheduler draws its own)
            from diffusers import EulerAncestralDiscreteScheduler
            es = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="linspace")
            es.set_timesteps(steps)
            self.sigmas = es.sigmas.float()[self.skip_steps:]            # steps - skip + 1 values, ending at 0
            self.timesteps = es.timesteps[self.skip_steps:]
        else:
            self.sched = DDIMScheduler.from_config(pipe.scheduler.config)
            self.sched.set_timesteps(steps)
            self.timesteps = self.sched.timesteps[self.skip_steps:]
        self.n_active = len(self.timesteps)
        self.eta, self.cfg = eta, cfg
        self.noise_shape, self.noise_cell = (self.h // 8, self.w // 8, 4), 8
        pos, neg = split_prompt(prompt)
        neg = f"{NSFW_NEGATIVE}, {neg}" if neg else NSFW_NEGATIVE     # first, so truncation at 77 tokens can't drop it
        with torch.no_grad():
            def enc(t):
                ids = pipe.tokenizer(t, padding="max_length", max_length=pipe.tokenizer.model_max_length, truncation=True,
                                     return_tensors="pt").input_ids.to(self.dev)
                return pipe.text_encoder.to(self.dev)(ids)[0]
            self.cond = torch.cat([enc(neg), enc(pos)]).to(torch.float16)
            # paint by numbers: one prompt per region; the conditional prediction is blended by soft region masks
            # (set per image with set_region_masks); regions off -> exactly the old two-row batch
            self.region_cond = (torch.cat([enc(r) for r in region_prompts]).to(torch.float16) if region_prompts else None)
        self.region_masks = None
        # ControlNet (Josiah's A1111 v1.1 models, converted to diffusers fp16): [(folder, scale), ...]; each needs a
        # control image per render (set_control); residuals of all of them are summed into the one UNet call
        self.controlnets = []
        if controlnets:
            from diffusers import ControlNetModel
            for path, scale in controlnets:
                self.controlnets.append((ControlNetModel.from_pretrained(str(path), torch_dtype=torch.float16).to(self.dev).eval(),
                                         float(scale)))
        self.control_images = None
        del pipe
        self.memory = None
        if cross_frame:   # each frame's self-attention also attends to the previous frame's keys/values
            self.memory = FrameMemory()
            procs = {}
            for name in self.unet.attn_processors:
                procs[name] = (CrossFrameProcessor(self.memory, name) if name.endswith("attn1.processor")
                               else self.unet.attn_processors[name])
            self.unet.set_attn_processor(procs)

    def _t(self, a, dtype=torch.float32):
        return torch.from_numpy(np.ascontiguousarray(np.asarray(a).transpose(2, 0, 1)[None])).to(self.dev, dtype)

    def _eps(self, x_in, t, i=0):
        if self.memory is not None:
            self.memory.step = i
        regions = self.region_cond is not None and self.region_masks is not None
        enc = torch.cat([self.cond[:1], self.region_cond]) if regions else self.cond
        B = enc.shape[0]
        xb = torch.cat([x_in] * B).to(torch.float16)
        extra = {}
        if self.controlnets and self.control_images is not None:
            down, mid = None, None
            for (cn, scale), img in zip(self.controlnets, self.control_images):
                d, m = cn(xb, t, encoder_hidden_states=enc, controlnet_cond=img.expand(B, -1, -1, -1),
                          conditioning_scale=scale, return_dict=False)
                down = d if down is None else [a + b for a, b in zip(down, d)]
                mid = m if mid is None else mid + m
            extra = {"down_block_additional_residuals": down, "mid_block_additional_residual": mid}
        e = self.unet(xb, t, encoder_hidden_states=enc, **extra).sample.float()
        e_u = e[:1]
        e_c = (e[1:] * self.region_masks).sum(0, keepdim=True) if regions else e[1:2]
        return e_u + self.cfg * (e_c - e_u)

    def set_control(self, images):
        """One HxWx3 image (0..1) per ControlNet, at the render size; None switches control off."""
        if images is None:
            self.control_images = None; return
        self.control_images = [self._t(im, torch.float16) for im in images]

    def set_region_masks(self, masks, soften=1):
        """masks: list (one per region prompt) of HxW weights at image resolution, or None to switch regions off.
        Area-averaged to the latent grid, softened by a small box blur, normalised to sum to 1 per latent pixel."""
        if masks is None:
            self.region_masks = None; return
        h, w = self.h // 8, self.w // 8
        M = np.stack([np.asarray(m, np.float64).reshape(h, 8, w, 8).mean((1, 3)) for m in masks])
        for _ in range(soften):
            P = np.pad(M, ((0, 0), (1, 1), (1, 1)), mode="edge")
            M = sum(P[:, dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)) / 9
        M = M + 1e-4
        M = M / M.sum(0, keepdims=True)
        self.region_masks = torch.from_numpy(M[:, None].astype(np.float32)).to(self.dev)

    @torch.no_grad()
    def render(self, init01, init_noise, step_noises):
        x = self._t(init01 * 2 - 1)
        lat = self.vae.encode(x.to(self.vae.dtype)).latent_dist.mean.float() * self.sf
        if self.sampler in ("euler_a", "euler"):
            sig = self.sigmas.to(self.dev)
            lat = lat + self._t(init_noise) * sig[0]
            for i, t in enumerate(self.timesteps):
                s, s_next = sig[i], sig[i + 1]
                eps = self._eps(lat / torch.sqrt(s * s + 1), t, i)          # c_in scaling, eps prediction
                denoised = lat - s * eps
                if self.sampler == "euler":                                # deterministic: no noise added per step
                    s_up, s_down = torch.zeros_like(s_next), s_next
                else:
                    s_up = torch.minimum(s_next, torch.sqrt(s_next ** 2 * (s ** 2 - s_next ** 2) / s ** 2))
                    s_down = torch.sqrt(s_next ** 2 - s_up ** 2)
                lat = lat + (lat - denoised) / s * (s_down - s)
                if s_next > 0:
                    lat = lat + self._t(step_noises[i]) * s_up
            img = self.vae.decode((lat / self.sf).to(self.vae.dtype)).sample
            if self.memory is not None:
                self.memory.end_frame()
            return ((img[0].permute(1, 2, 0).float().cpu().numpy() + 1) / 2).clip(0, 1)
        lat = self.sched.add_noise(lat, self._t(init_noise), self.timesteps[:1])
        for i, t in enumerate(self.timesteps):
            eps = self._eps(lat, t)
            vn = self._t(step_noises[i]) if i < len(step_noises) else None
            lat = self.sched.step(eps, t, lat, eta=self.eta, variance_noise=vn).prev_sample
        img = self.vae.decode((lat / self.sf).to(self.vae.dtype)).sample
        return ((img[0].permute(1, 2, 0).float().cpu().numpy() + 1) / 2).clip(0, 1)

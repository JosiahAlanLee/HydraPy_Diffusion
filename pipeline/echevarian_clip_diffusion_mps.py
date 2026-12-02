#!/usr/bin/env python3
"""
echevarian_clip_diffusion_mps.py
================================
Modernized 2021 Pixel-Space CLIP-Guided Diffusion for Apple Silicon (MPS, 36 GB Unified RAM)
& CUDA / CPU PyTorch 2.x — zero bit-rotted Colab dependencies.

Preserves the three core mechanisms responsible for the 2021 CLIP-Guided / Disco aesthetic:
  1. Unconditional pixel-space ImageNet priors (`256x256_diffusion_uncond.pt` and
     `512x512_diffusion_uncond_finetune_008100.pt` from openai/guided-diffusion)
  2. Multi-scale `MakeCutouts` framing (overview + `cut_pow`-weighted inner detail crops)
  3. Spherical geodesic CLIP cosine loss + Total Variation (TV) & pixel range losses
     pulling raw RGB pixels against natural image statistics

Eliminates ~95% of 2021 compute waste & fixes Apple Silicon MPS crashes:
  - Zero primary-UNet backprop: runs the 552M-param OpenAI UNet strictly under
    `torch.no_grad()` + `torch.autocast("mps", dtype=torch.float16)`, computing spatial
    gradients via Katherine Crowson's 55 MB `SecondaryDiffusionImageNet2` proxy
    (`--guidance-mode secondary`, default) or direct Tweedie x0_hat energy guidance
    (`--guidance-mode tweedie`, FreeDoM / Universal Guidance style).
  - Zero MPS `float64` crashes: precomputes the 1000-step linear beta schedule in CPU
    FP64 and casts all alphas/sigmas to `float32` before transferring to `mps`.
  - 28-step `DPM-Solver++(2M)` / `DDIM` trajectory with windowed guidance (`0.78 -> 0.18`)
    and mid-band self-recurrence ("time-travel" micro-steps in `0.68 -> 0.32`).
  - Low-discrepancy 2D Halton stratified cutouts (`--cutn 16` covers the canvas like 48
    uniform random crops).
  - Two-stage `256 -> 512` pixel pyramid (`--pyramid`): keeps both 256 and 512 UNets
    resident in 36 GB unified memory (~5.2 GB total footprint), negotiating global form at
    256x256 and refining tactile surface crust at 512x512.
  - Classic 2021 studio hooks: mixed octave `--perlin-init`, `--init-image` + `--skip-ratio`
    (for Daz3D / GIMP / dithered mask inputs), `--symmetry-x`, and weighted multi-prompts.

Quickstart on macOS (Apple Silicon, 36 GB Unified RAM):
  python3 -m venv .venv && source .venv/bin/activate
  pip install --upgrade pip
  pip install torch torchvision open-clip-torch pillow numpy
  python3 echevarian_clip_diffusion_mps.py --setup

Example renders:
  # 1. Two-stage 256->512 render with mixed Perlin noise init (like 2021 'carcosa1')
  python3 echevarian_clip_diffusion_mps.py \
    --prompt "Zdzislaw Beksinski monolithic cast iron tower rising from ash:1.0 | blurry, text:-0.35" \
    --pyramid --perlin-init --steps 28 --time-travel-steps 2 --seed 2021

  # 2. Dithered mask or 3D render input (like 2021 'mask1', 'mask3', or 'sobek 1')
  python3 echevarian_clip_diffusion_mps.py \
    --prompt "carved ebony and oxidized bronze Central African mask, oil impasto:1.0" \
    --init-image my_dithered_mask.png --skip-ratio 0.45 --size 512 --steps 28

Verified Source Repositories & Checkpoints:
  - OpenAI Guided Diffusion: https://github.com/openai/guided-diffusion
  - Katherine Crowson fork:  https://github.com/crowsonkb/guided-diffusion
  - v-diffusion-pytorch:     https://github.com/crowsonkb/v-diffusion-pytorch
  - FreeDoM (ICCV 2023):     https://arxiv.org/abs/2303.09833
  - DPM-Solver++:            https://arxiv.org/abs/2211.01095
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Verified Live Model URLs & SHA-256 Digests
# ---------------------------------------------------------------------------
CACHE_ROOT = Path(os.environ.get("ECHEVARIAN_CACHE_DIR", "~/.cache/echevarian_clip_diff")).expanduser()
GUIDED_DIFFUSION_REPO = "https://github.com/crowsonkb/guided-diffusion.git"

CHECKPOINTS: Dict[str, Dict[str, object]] = {
    "256": {
        "filename": "256x256_diffusion_uncond.pt",
        "urls": [
            "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt",
        ],
        "sha256": "a37c32fffd316cd494cf3f35b339936debdc1576dad13fe57c42399a5dbc78b1",  # matches OpenAI server MD5 + HF mirrors (script had a wrong value)
        "expected_min_bytes": 2_000_000_000,
    },
    "512": {
        "filename": "512x512_diffusion_uncond_finetune_008100.pt",
        "urls": [
            "https://huggingface.co/lowlevelware/512x512_diffusion_unconditional_ImageNet/resolve/main/512x512_diffusion_uncond_finetune_008100.pt",
        ],
        "sha256": "9c111ab89e214862b76e1fa6a1b3f1d329b1a88281885943d2cdbe357ad57648",
        "expected_min_bytes": 2_000_000_000,
    },
    "secondary": {
        "filename": "secondary_model_imagenet_2.pth",
        "urls": [
            "https://huggingface.co/spaces/huggi/secondary_model_imagenet_2.pth/resolve/main/secondary_model_imagenet_2.pth",
        ],
        "sha256": "983e3de6f95c88c81b2ca7ebb2c217933be1973b1ff058776b970f901584613a",  # HF LFS checksum (was wrongly on the 256 entry)
        "expected_min_bytes": 50_000_000,
    },
}

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


# ---------------------------------------------------------------------------
# Pure-NumPy Utilities (Testable Without PyTorch Installed)
# ---------------------------------------------------------------------------
def halton_sequence(index: int, base: int) -> float:
    """Low-discrepancy Van der Corput / Halton radical inverse in (0, 1)."""
    result = 0.0
    f = 1.0 / base
    i = index
    while i > 0:
        result += f * (i % base)
        i //= base
        f /= base
    return result


def stratified_cutout_boxes(
    side_x: int,
    side_y: int,
    overview_n: int,
    inner_n: int,
    cut_pow: float,
    rng: np.random.Generator,
    step_seed_offset: int = 1,
) -> List[Tuple[int, int, int]]:
    """
    Returns a list of `(offsetx, offsety, size)` square crop boxes covering `[0..side_x, 0..side_y]`.
    Uses jittered 2D Halton (bases 2, 3) centers for inner cutouts so 12-16 crops cover the image
    uniformly without clustering on corners like naive uniform random sampling.
    """
    max_size = min(side_x, side_y)
    min_size = min(side_x, side_y, 224)
    boxes: List[Tuple[int, int, int]] = []

    # 1. Overview crops (full-frame context)
    for _ in range(overview_n):
        offsetx = (side_x - max_size) // 2
        offsety = (side_y - max_size) // 2
        boxes.append((offsetx, offsety, max_size))

    # 2. Stratified Halton inner detail crops
    for k in range(inner_n):
        u_size = (k + rng.random()) / max(inner_n, 1)
        size = int(min_size + (max_size - min_size) * (u_size ** cut_pow))
        size = max(min(size, max_size), 64)

        hx = (halton_sequence(step_seed_offset + k + 1, 2) + rng.uniform(-0.06, 0.06)) % 1.0
        hy = (halton_sequence(step_seed_offset + k + 1, 3) + rng.uniform(-0.06, 0.06)) % 1.0

        span_x = max(side_x - size, 0)
        span_y = max(side_y - size, 0)
        offsetx = int(round(hx * span_x))
        offsety = int(round(hy * span_y))
        boxes.append((offsetx, offsety, size))

    return boxes


def generate_mixed_perlin_rgb(width: int, height: int, seed: int) -> np.ndarray:
    """
    Generates multi-octave mixed fractal Perlin-style value noise in `[-1.0, 1.0]`
    with shape `(3, height, width)` in float32 — matching 2021 'carcosa1' Perlin init.
    """
    rng = np.random.default_rng(seed)
    acc = np.zeros((3, height, width), dtype=np.float32)
    total_amp = 0.0

    for octave in range(6):
        freq = 2 ** (octave + 1)
        amp = 0.65 ** octave
        total_amp += amp
        grid = rng.standard_normal((3, freq + 1, freq + 1)).astype(np.float32)

        # Smooth cosine-interpolated upsampling per channel
        gy = np.linspace(0, freq, height, endpoint=False, dtype=np.float32)
        gx = np.linspace(0, freq, width, endpoint=False, dtype=np.float32)
        y0 = np.floor(gy).astype(np.int32)
        x0 = np.floor(gx).astype(np.int32)
        y1 = np.clip(y0 + 1, 0, freq)
        x1 = np.clip(x0 + 1, 0, freq)

        wy = (0.5 - 0.5 * np.cos(np.pi * (gy - y0)))[:, None]
        wx = (0.5 - 0.5 * np.cos(np.pi * (gx - x0)))[None, :]

        for c in range(3):
            c00 = grid[c][np.ix_(y0, x0)]
            c01 = grid[c][np.ix_(y0, x1)]
            c10 = grid[c][np.ix_(y1, x0)]
            c11 = grid[c][np.ix_(y1, x1)]
            top = c00 * (1.0 - wx) + c01 * wx
            bot = c10 * (1.0 - wx) + c11 * wx
            acc[c] += amp * (top * (1.0 - wy) + bot * wy)

    acc /= max(total_amp, 1e-6)
    acc = np.tanh(acc * 0.9).astype(np.float32)
    return acc


def parse_weighted_prompts(prompt_str: str) -> List[Tuple[str, float]]:
    """
    Parses pipe-separated prompts with optional `:weight` suffixes, e.g.:
      "Zdzislaw Beksinski cast iron spire:1.0 | blurry, watermark:-0.35"
    """
    parsed: List[Tuple[str, float]] = []
    for raw_part in prompt_str.split("|"):
        part = raw_part.strip()
        if not part:
            continue
        if ":" in part:
            head, tail = part.rsplit(":", 1)
            try:
                weight = float(tail.strip())
                text = head.strip()
            except ValueError:
                text, weight = part, 1.0
        else:
            text, weight = part, 1.0
        if text and weight != 0.0:
            parsed.append((text, weight))
    if not parsed:
        raise ValueError("At least one non-empty prompt is required.")
    return parsed


def build_linear_alpha_schedule_fp32(num_timesteps: int = 1000) -> Dict[str, np.ndarray]:
    """
    Computes OpenAI guided-diffusion's exact 1000-step linear beta schedule in FP64 on CPU,
    then downcasts to FP32 so Apple Silicon MPS never encounters an unsupported FP64 tensor.
    """
    scale = 1000.0 / num_timesteps
    betas = np.linspace(scale * 0.0001, scale * 0.02, num_timesteps, dtype=np.float64)
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas, axis=0)
    sqrt_alphas_cumprod = np.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - alphas_cumprod)
    # Log-SNR lambda_t = log(alpha_t / sigma_t) used by DPM-Solver++
    lambdas = np.log(np.clip(sqrt_alphas_cumprod, 1e-12, None)) - np.log(
        np.clip(sqrt_one_minus_alphas_cumprod, 1e-12, None)
    )
    return {
        "betas": betas.astype(np.float32),
        "alphas_cumprod": alphas_cumprod.astype(np.float32),
        "sqrt_alphas": sqrt_alphas_cumprod.astype(np.float32),
        "sigmas": sqrt_one_minus_alphas_cumprod.astype(np.float32),
        "lambdas": lambdas.astype(np.float32),
    }


def make_step_schedule(
    total_steps: int,
    start_ratio: float = 1.0,
    end_ratio: float = 0.0,
    num_diffusion_timesteps: int = 1000,
) -> List[int]:
    """Builds strictly descending integer timesteps in `[0, num_diffusion_timesteps - 1]`."""
    t_start = int(round((num_diffusion_timesteps - 1) * np.clip(start_ratio, 0.02, 1.0)))
    t_end = int(round((num_diffusion_timesteps - 1) * np.clip(end_ratio, 0.0, 0.98)))
    raw = np.linspace(t_start, t_end, total_steps + 1)
    steps: List[int] = []
    for val in raw:
        ti = int(round(float(val)))
        if not steps or ti < steps[-1]:
            steps.append(ti)
    if steps[-1] != t_end:
        steps.append(t_end)
    return steps


# ---------------------------------------------------------------------------
# Auto-Setup Downloader (`--setup`)
# ---------------------------------------------------------------------------
def download_file_with_progress(url: str, dest: Path, min_bytes: int = 1024) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"  [cached] {dest.name} ({dest.stat().st_size / (1024**2):.1f} MiB)")
        return

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [downloading] {url}\n             -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        t0 = time.time()
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = 100.0 * done / total
                mb_s = (done / (1024**2)) / max(time.time() - t0, 1e-3)
                print(
                    f"\r    {done / (1024**2):7.1f} / {total / (1024**2):7.1f} MiB "
                    f"({pct:5.1f}%) @ {mb_s:5.1f} MiB/s",
                    end="",
                    flush=True,
                )
        print()
    if tmp.stat().st_size < min_bytes:
        raise RuntimeError(f"Downloaded file {tmp} looks truncated ({tmp.stat().st_size} bytes).")
    tmp.replace(dest)


def ensure_environment_assets(need_256: bool, need_512: bool, need_secondary: bool) -> Path:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    gd_dir = CACHE_ROOT / "guided-diffusion"
    if not (gd_dir / "guided_diffusion").exists():
        print(f"[setup] Cloning crowsonkb/guided-diffusion into {gd_dir} ...")
        subprocess.check_call(["git", "clone", "--depth", "1", GUIDED_DIFFUSION_REPO, str(gd_dir)])
    else:
        print(f"  [cached] guided-diffusion repo at {gd_dir}")

    models_dir = CACHE_ROOT / "models"
    needed_keys = []
    if need_256:
        needed_keys.append("256")
    if need_512:
        needed_keys.append("512")
    if need_secondary:
        needed_keys.append("secondary")

    for key in needed_keys:
        spec = CHECKPOINTS[key]
        dest = models_dir / str(spec["filename"])
        last_err: Optional[Exception] = None
        for url in spec["urls"]:  # type: ignore[index]
            try:
                download_file_with_progress(url, dest, int(spec["expected_min_bytes"]))  # type: ignore[arg-type]
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                print(f"  [warn] Failed from {url}: {exc}")
        if last_err is not None:
            raise RuntimeError(f"Could not download checkpoint '{key}': {last_err}")

        if spec.get("sha256") and os.environ.get("VERIFY_SHA256", "0") == "1":
            h = hashlib.sha256(dest.read_bytes()).hexdigest()
            if h != spec["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch on {dest.name}: got {h}")

    return CACHE_ROOT


# ---------------------------------------------------------------------------
# PyTorch / MPS Runtime Engine
# ---------------------------------------------------------------------------
def run_generation(args: argparse.Namespace) -> Path:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        import open_clip
    except ImportError as exc:
        raise SystemExit(
            f"Missing dependency ({exc}). Activate your venv and install:\n"
            "  pip install torch torchvision open-clip-torch pillow numpy"
        )

    need_256 = args.pyramid or args.size == 256
    need_512 = args.pyramid or args.size == 512
    need_secondary = args.guidance_mode == "secondary"

    cache_dir = ensure_environment_assets(need_256, need_512, need_secondary)
    if args.setup:
        print("\n[setup complete] All repos and checkpoints are cached and ready.")
        if not args.prompt:
            return cache_dir

    gd_repo = cache_dir / "guided-diffusion"
    if str(gd_repo) not in sys.path:
        sys.path.insert(0, str(gd_repo))

    from guided_diffusion.script_util import create_model, model_and_diffusion_defaults

    # Select optimal compute device (Apple Silicon MPS first)
    if args.device != "auto":
        device = torch.device(args.device)
    else:   # one picker for the pipeline: cuda > mps > cpu, HPD_DEVICE overrides
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == 'animation' else Path(__file__).resolve().parent))
        import hpd_device
        device = hpd_device.device()

    use_autocast = device.type in ("mps", "cuda") and not args.no_fp16
    print(f"[device] Using '{device}' | FP16 autocast={use_autocast} | guidance={args.guidance_mode}")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # --- Define Katherine Crowson's SecondaryDiffusionImageNet2 (exact state_dict match) ---
    @dataclasses.dataclass
    class DiffusionOutput:
        v: torch.Tensor
        pred: torch.Tensor
        eps: torch.Tensor

    class ConvBlock(nn.Sequential):
        def __init__(self, c_in: int, c_out: int):
            super().__init__(nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(inplace=True))

    class SkipBlock(nn.Module):
        def __init__(self, main: Sequence[nn.Module], skip: Optional[nn.Module] = None):
            super().__init__()
            self.main = nn.Sequential(*main)
            self.skip = skip if skip is not None else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.cat([self.main(x), self.skip(x)], dim=1)

    class FourierFeatures(nn.Module):
        def __init__(self, in_features: int, out_features: int, std: float = 1.0):
            super().__init__()
            self.weight = nn.Parameter(torch.randn([out_features // 2, in_features]) * std)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            f = 2.0 * math.pi * x @ self.weight.T
            return torch.cat([f.cos(), f.sin()], dim=-1)

    class SecondaryDiffusionImageNet2(nn.Module):
        def __init__(self):
            super().__init__()
            c = 64
            cs = [c, c * 2, c * 2, c * 4, c * 4, c * 8]
            self.timestep_embed = FourierFeatures(1, 16)
            self.down = nn.AvgPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.net = nn.Sequential(
                ConvBlock(3 + 16, cs[0]),
                ConvBlock(cs[0], cs[0]),
                SkipBlock([
                    self.down,
                    ConvBlock(cs[0], cs[1]),
                    ConvBlock(cs[1], cs[1]),
                    SkipBlock([
                        self.down,
                        ConvBlock(cs[1], cs[2]),
                        ConvBlock(cs[2], cs[2]),
                        SkipBlock([
                            self.down,
                            ConvBlock(cs[2], cs[3]),
                            ConvBlock(cs[3], cs[3]),
                            SkipBlock([
                                self.down,
                                ConvBlock(cs[3], cs[4]),
                                ConvBlock(cs[4], cs[4]),
                                SkipBlock([
                                    self.down,
                                    ConvBlock(cs[4], cs[5]),
                                    ConvBlock(cs[5], cs[5]),
                                    ConvBlock(cs[5], cs[5]),
                                    ConvBlock(cs[5], cs[4]),
                                    self.up,
                                ]),
                                ConvBlock(cs[4] * 2, cs[4]),
                                ConvBlock(cs[4], cs[3]),
                                self.up,
                            ]),
                            ConvBlock(cs[3] * 2, cs[3]),
                            ConvBlock(cs[3], cs[2]),
                            self.up,
                        ]),
                        ConvBlock(cs[2] * 2, cs[2]),
                        ConvBlock(cs[2], cs[1]),
                        self.up,
                    ]),
                    ConvBlock(cs[1] * 2, cs[1]),
                    ConvBlock(cs[1], cs[0]),
                    self.up,
                ]),
                ConvBlock(cs[0] * 2, cs[0]),
                nn.Conv2d(cs[0], 3, 3, padding=1),
            )

        def forward(self, x: torch.Tensor, t: torch.Tensor) -> DiffusionOutput:
            te = self.timestep_embed(t[:, None])[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
            v = self.net(torch.cat([x, te], dim=1))
            alphas = torch.cos(t * math.pi / 2.0)[:, None, None, None]
            sigmas = torch.sin(t * math.pi / 2.0)[:, None, None, None]
            pred = x * alphas - v * sigmas
            eps = x * sigmas + v * alphas
            return DiffusionOutput(v, pred, eps)

    def make_tileable(model: nn.Module) -> None:
        """Seamless tiling: every padded convolution wraps around the edges instead of zero-padding,
        so the left edge continues the right edge and the top continues the bottom."""
        for mod in model.modules():
            if isinstance(mod, nn.Conv2d) and any(p > 0 for p in mod.padding):
                mod.padding_mode = "circular"

    # --- Load Primary OpenAI Pixel UNet(s) in FP32 (`use_fp16=False` avoids MPS GroupNorm bug) ---
    def load_openai_unet(image_size: int, ckpt_path: Path) -> nn.Module:
        cfg = model_and_diffusion_defaults()
        cfg.update({
            "attention_resolutions": "32, 16, 8",
            "class_cond": False,
            "diffusion_steps": 1000,
            "rescale_timesteps": True,
            "timestep_respacing": "1000",
            "image_size": image_size,
            "learn_sigma": True,
            "noise_schedule": "linear",
            "num_channels": 256,
            "num_head_channels": 64,
            "num_res_blocks": 2,
            "resblock_updown": True,
            "use_checkpoint": False,
            "use_fp16": False,  # We use native PyTorch autocast instead of CUDA-only convert_to_fp16
            "use_scale_shift_norm": True,
        })
        unet_keys = [
            "image_size", "num_channels", "num_res_blocks", "num_heads", "num_heads_upsample",
            "num_head_channels", "attention_resolutions", "channel_mult", "dropout",
            "class_cond", "use_checkpoint", "use_scale_shift_norm", "resblock_updown",
            "use_fp16", "use_new_attention_order", "learn_sigma",
        ]
        model = create_model(**{k: cfg[k] for k in unet_keys if k in cfg})
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state)
        model.eval().requires_grad_(False).to(device)
        if args.tile:
            make_tileable(model)
        return model

    models_dir = cache_dir / "models"
    unet_256 = load_openai_unet(256, models_dir / "256x256_diffusion_uncond.pt") if need_256 else None
    unet_512 = load_openai_unet(512, models_dir / "512x512_diffusion_uncond_finetune_008100.pt") if need_512 else None

    secondary_model: Optional[nn.Module] = None
    if need_secondary:
        secondary_model = SecondaryDiffusionImageNet2()
        sec_state = torch.load(models_dir / "secondary_model_imagenet_2.pth", map_location="cpu")
        secondary_model.load_state_dict(sec_state)
        secondary_model.eval().requires_grad_(False).to(device)
        if args.tile:
            make_tileable(secondary_model)

    # --- Load CLIP Critic(s) via modern `open_clip` ---
    parsed_prompts = parse_weighted_prompts(args.prompt)
    clip_specs = [("ViT-B-16", "openai"), ("ViT-B-32", "openai")]
    if args.vit_l14:
        clip_specs.append(("ViT-L-14", "openai"))

    class PatchEmbedMatmul(nn.Module):
        """Same maths as CLIP's patch Conv2d (kernel = stride = patch size, no bias), done as reshape + matmul.
        On Apple GPUs the Conv2d backward pass takes a very slow path: 3.2 s (ViT-B/16) and 12 s (ViT-B/32)
        per 16-cutout step on an M4 Max, versus 0.15 s and 0.04 s this way. Shares the original weight."""

        def __init__(self, conv: nn.Conv2d):
            super().__init__()
            self.p = conv.kernel_size[0]
            self.out = conv.out_channels
            self.weight = conv.weight

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, c, h, w = x.shape
            p = self.p
            x = x.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // p) * (w // p), c * p * p)
            y = x @ self.weight.reshape(self.out, -1).t().to(x.dtype)
            return y.transpose(1, 2).reshape(b, self.out, h // p, w // p)

    clip_critics = []
    for arch, pretrained in clip_specs:
        c_model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained, device=device,
                                                            force_quick_gelu=(pretrained == "openai"))
        c_model.eval().requires_grad_(False)
        conv1 = getattr(c_model.visual, "conv1", None)
        if (device.type == "mps" and isinstance(conv1, nn.Conv2d) and conv1.bias is None
                and conv1.kernel_size == conv1.stride and conv1.padding == (0, 0)):
            c_model.visual.conv1 = PatchEmbedMatmul(conv1)
        tokenizer = open_clip.get_tokenizer(arch)
        texts = [p[0] for p in parsed_prompts]
        weights = torch.tensor([p[1] for p in parsed_prompts], device=device, dtype=torch.float32)
        with torch.no_grad():
            tokens = tokenizer(texts).to(device)
            t_emb = F.normalize(c_model.encode_text(tokens).float(), dim=-1)
        clip_critics.append((c_model, t_emb, weights))

    mean_t = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    sched = build_linear_alpha_schedule_fp32(1000)

    def spherical_dist_loss(x_emb: torch.Tensor, y_emb: torch.Tensor) -> torch.Tensor:
        x_n = F.normalize(x_emb, dim=-1)
        y_n = F.normalize(y_emb, dim=-1)
        return (x_n - y_n).norm(dim=-1).div(2.0).arcsin().pow(2.0).mul(2.0)

    def tv_loss(img: torch.Tensor) -> torch.Tensor:
        dy = (img[:, :, 1:, :] - img[:, :, :-1, :]).pow(2).mean()
        dx = (img[:, :, :, 1:] - img[:, :, :, :-1]).pow(2).mean()
        return 0.5 * (dx + dy)

    def range_loss(img: torch.Tensor) -> torch.Tensor:
        return (img - img.clamp(-1.0, 1.0)).pow(2).mean()

    def make_stratified_cutouts(img_01: torch.Tensor, step_idx: int) -> torch.Tensor:
        _, _, h, w = img_01.shape
        overview_n = max(4, args.cutn // 4)
        inner_n = max(4, args.cutn - overview_n)
        boxes = stratified_cutout_boxes(w, h, overview_n, inner_n, args.cut_pow, rng, step_idx * 37 + 1)
        crops = []
        for ox, oy, sz in boxes:
            patch = img_01[:, :, oy : oy + sz, ox : ox + sz]
            # MPS-safe bilinear antialias resize to 224x224
            resized = F.interpolate(patch, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
            if rng.random() < 0.5:
                resized = torch.flip(resized, dims=[3])
            if args.ic_grey_p > 0.0 and rng.random() < args.ic_grey_p:
                luma = resized.mean(dim=1, keepdim=True)
                resized = luma.expand_as(resized)
            crops.append(resized)
        return torch.cat(crops, dim=0)

    def unet_predict_x0_eps(unet: nn.Module, x_t: torch.Tensor, t_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha_t = float(sched["sqrt_alphas"][t_idx])
        sigma_t = float(sched["sigmas"][t_idx])
        t_tensor = torch.tensor([float(t_idx)], device=device, dtype=torch.float32)
        with torch.no_grad():
            if use_autocast:
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    raw = unet(x_t, t_tensor)
            else:
                raw = unet(x_t, t_tensor)
            eps = raw[:, :3].float()  # first 3 channels = predicted epsilon (second 3 = learned var)
            x0_hat = (x_t - sigma_t * eps) / max(alpha_t, 1e-6)
        return x0_hat, eps

    def compute_clip_pixel_grad(x_t: torch.Tensor, x0_hat_detached: torch.Tensor, t_idx: int, step_counter: int) -> torch.Tensor:
        alpha_t = float(sched["sqrt_alphas"][t_idx])
        sigma_t = float(sched["sigmas"][t_idx])

        with torch.enable_grad():
            if secondary_model is not None:
                x_var = x_t.detach().requires_grad_(True)
                cosine_t = torch.tensor([math.atan2(sigma_t, alpha_t) * 2.0 / math.pi], device=device, dtype=torch.float32)
                sec_pred = secondary_model(x_var, cosine_t).pred
                x_in = sec_pred * sigma_t + x_var * (1.0 - sigma_t)
                reg_target = sec_pred
            else:
                # Zero-UNet-backprop Tweedie energy guidance: differentiate directly wrt clean blend
                x_in = (x0_hat_detached * sigma_t + x_t.detach() * (1.0 - sigma_t)).requires_grad_(True)
                x_var = x_in
                reg_target = x_in

            canvas = x_in.add(1.0).mul(0.5).clamp(0.0, 1.0)
            if args.tile:  # random wrap-around shift so cutouts straddle the seams too
                canvas = torch.roll(canvas, shifts=(int(rng.integers(canvas.shape[2])), int(rng.integers(canvas.shape[3]))),
                                    dims=(2, 3))
            cuts = make_stratified_cutouts(canvas, step_counter)
            clip_in = (cuts - mean_t) / std_t

            total_clip_loss = torch.zeros((), device=device, dtype=torch.float32)
            for c_model, target_embs, p_weights in clip_critics:
                if use_autocast:
                    with torch.autocast(device_type=device.type, dtype=torch.float16):
                        img_embs = c_model.encode_image(clip_in).float()
                else:
                    img_embs = c_model.encode_image(clip_in).float()
                dists = spherical_dist_loss(img_embs.unsqueeze(1), target_embs.unsqueeze(0))  # [cutn, P]
                weighted = (dists * p_weights.unsqueeze(0)).sum(dim=-1).mean()
                total_clip_loss = total_clip_loss + weighted / len(clip_critics)

            loss = (
                total_clip_loss * args.clip_guidance_scale
                + tv_loss(x_in) * args.tv_scale
                + range_loss(reg_target) * args.range_scale
            )
            grad = torch.autograd.grad(loss, x_var)[0]

        # Clamp extreme gradient spikes to prevent NaN/fried highlights without dulling contrast
        grad_norm = grad.norm()
        max_norm = args.grad_clip * math.sqrt(grad.numel())
        if grad_norm > max_norm:
            grad = grad * (max_norm / (grad_norm + 1e-8))
        return -grad.detach()  # ascent direction toward lower spherical distance

    def run_stage(
        unet: nn.Module,
        x: torch.Tensor,
        t_schedule: List[int],
        stage_label: str,
    ) -> torch.Tensor:
        prev_guided_x0: Optional[torch.Tensor] = None
        prev_h: Optional[float] = None
        step_counter = 0

        for idx in range(len(t_schedule) - 1):
            t_cur = t_schedule[idx]
            t_next = t_schedule[idx + 1]
            t_frac = t_cur / 999.0

            in_guidance_band = args.guidance_end <= t_frac <= args.guidance_start
            in_tt_band = args.time_travel_steps > 1 and (0.32 <= t_frac <= 0.68)
            inner_iters = args.time_travel_steps if (in_guidance_band and in_tt_band) else 1

            for sub in range(inner_iters):
                step_counter += 1
                x0_hat, eps = unet_predict_x0_eps(unet, x, t_cur)
                alpha_cur = float(sched["sqrt_alphas"][t_cur])
                sigma_cur = float(sched["sigmas"][t_cur])

                if in_guidance_band and args.clip_guidance_scale > 0:
                    grad_dir = compute_clip_pixel_grad(x, x0_hat, t_cur, step_counter)
                    # Variance-scaled Tweedie clean shift. guided-diffusion's condition_score (what 2021
                    # DDIM + cond_fn used) moves eps by -sigma*g, which moves x0 by sigma^2*g/alpha. Without
                    # the /alpha, CLIP pulled ~20x weaker at the start of guidance, where composition forms.
                    guided_x0 = x0_hat + (sigma_cur ** 2 / max(alpha_cur, 1e-6)) * grad_dir
                else:
                    guided_x0 = x0_hat

                guided_x0 = guided_x0.clamp(-1.5, 1.5)
                if args.symmetry_x and (0.38 <= t_frac <= 0.65):
                    guided_x0 = 0.65 * guided_x0 + 0.35 * torch.flip(guided_x0, dims=[3])

                if t_next == 0:
                    x_next = guided_x0.clamp(-1.0, 1.0)
                elif args.solver == "dpmpp":
                    lam_cur = float(sched["lambdas"][t_cur])
                    lam_next = float(sched["lambdas"][t_next])
                    h = lam_next - lam_cur
                    alpha_next = float(sched["sqrt_alphas"][t_next])
                    sigma_next = float(sched["sigmas"][t_next])

                    if prev_guided_x0 is not None and prev_h is not None and sub == 0:
                        r = prev_h / max(h, 1e-6)
                        d0 = (1.0 + 1.0 / (2.0 * r)) * guided_x0 - (1.0 / (2.0 * r)) * prev_guided_x0
                    else:
                        d0 = guided_x0

                    x_next = (sigma_next / max(sigma_cur, 1e-6)) * x - alpha_next * math.expm1(-h) * d0
                    if sub == inner_iters - 1:
                        prev_guided_x0 = guided_x0.detach()
                        prev_h = h
                else:
                    # Classic deterministic / eta DDIM step
                    alpha_next = float(sched["sqrt_alphas"][t_next])
                    sigma_next = float(sched["sigmas"][t_next])
                    guided_eps = (x - alpha_cur * guided_x0) / max(sigma_cur, 1e-6)
                    x_next = alpha_next * guided_x0 + sigma_next * guided_eps

                # FreeDoM self-recurrence ("time-travel"): re-noise x_next back to t_cur for another pass
                if sub < inner_iters - 1 and t_next > 0:
                    alpha_next = float(sched["sqrt_alphas"][t_next])
                    sigma_next = float(sched["sigmas"][t_next])
                    x0_est = (x_next - sigma_next * eps) / max(alpha_next, 1e-6)
                    noise = torch.randn_like(x)
                    x = alpha_cur * x0_est.clamp(-1.2, 1.2) + sigma_cur * noise
                else:
                    x = x_next

            print(
                f"\r  [{stage_label}] step {idx + 1:2d}/{len(t_schedule) - 1:2d} "
                f"(t={t_cur:3d} -> {t_next:3d} | guided={in_guidance_band} | tt={inner_iters})",
                end="",
                flush=True,
            )
        print()
        return x

    # --- Initialize Canvas (Gaussian, Mixed Perlin, or Init Image) ---
    t0_wall = time.time()
    init_size = 256 if (args.pyramid or args.size == 256) else 512

    if args.init_image:
        pil_in = Image.open(args.init_image).convert("RGB").resize((init_size, init_size), Image.Resampling.LANCZOS)
        arr_in = (np.asarray(pil_in, dtype=np.float32) / 127.5) - 1.0
        clean_init = torch.from_numpy(arr_in).permute(2, 0, 1).unsqueeze(0).to(device)
        start_ratio = 1.0 - np.clip(args.skip_ratio, 0.05, 0.90)
        t_init = int(round(999 * start_ratio))
        x = float(sched["sqrt_alphas"][t_init]) * clean_init + float(sched["sigmas"][t_init]) * torch.randn_like(clean_init)
    elif args.perlin_init:
        perlin_np = generate_mixed_perlin_rgb(init_size, init_size, args.seed)
        perlin_t = torch.from_numpy(perlin_np).unsqueeze(0).to(device)
        start_ratio = 0.94
        t_init = int(round(999 * start_ratio))
        x = float(sched["sqrt_alphas"][t_init]) * perlin_t + float(sched["sigmas"][t_init]) * torch.randn_like(perlin_t)
    else:
        start_ratio = 1.0
        x = torch.randn((1, 3, init_size, init_size), device=device, dtype=torch.float32)

    if args.pyramid:
        assert unet_256 is not None and unet_512 is not None
        handoff_ratio = args.pyramid_handoff
        stage1_steps = max(12, int(round(args.steps * 0.68)))
        stage2_steps = max(8, args.steps - stage1_steps + 2)

        sched_1 = make_step_schedule(stage1_steps, start_ratio=start_ratio, end_ratio=handoff_ratio)
        x_256_mid = run_stage(unet_256, x, sched_1, "256px structure")

        # Decode clean estimate at handoff, upsample to 512x512, and re-noise into 512 stage
        t_hand = sched_1[-1]
        x0_256, _ = unet_predict_x0_eps(unet_256, x_256_mid, t_hand)
        src_256 = x0_256.clamp(-1.0, 1.0)
        if args.tile:  # pad by wrapping so the bicubic upsample has no edge seam
            src_256 = F.pad(src_256, (4, 4, 4, 4), mode="circular")
            x0_512 = F.interpolate(src_256, size=(528, 528), mode="bicubic", align_corners=False)[:, :, 8:520, 8:520]
        else:
            x0_512 = F.interpolate(src_256, size=(512, 512), mode="bicubic", align_corners=False, antialias=True)
        noise_512 = torch.randn_like(x0_512)
        x_512 = float(sched["sqrt_alphas"][t_hand]) * x0_512 + float(sched["sigmas"][t_hand]) * noise_512

        sched_2 = make_step_schedule(stage2_steps, start_ratio=handoff_ratio, end_ratio=0.0)
        x_final = run_stage(unet_512, x_512, sched_2, "512px crust")
    else:
        active_unet = unet_256 if args.size == 256 else unet_512
        assert active_unet is not None
        sched_single = make_step_schedule(args.steps, start_ratio=start_ratio, end_ratio=0.0)
        x_final = run_stage(active_unet, x, sched_single, f"{args.size}px")

    if device.type == "mps":
        torch.mps.synchronize()

    elapsed = time.time() - t0_wall
    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rgb = (
        x_final[0]
        .detach()
        .clamp(-1.0, 1.0)
        .add(1.0)
        .mul(127.5)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    Image.fromarray(rgb, mode="RGB").save(out_path)

    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(
        json.dumps(
            {
                "prompt": args.prompt,
                "parsed_prompts": parsed_prompts,
                "seed": args.seed,
                "device": str(device),
                "guidance_mode": args.guidance_mode,
                "solver": args.solver,
                "pyramid": args.pyramid,
                "size": 512 if args.pyramid else args.size,
                "steps": args.steps,
                "cutn": args.cutn,
                "clip_guidance_scale": args.clip_guidance_scale,
                "perlin_init": args.perlin_init,
                "tile": args.tile,
                "init_image": args.init_image,
                "elapsed_seconds": round(elapsed, 2),
            },
            indent=2,
        )
    )
    print(f"[done] Saved {out_path} (+ {meta_path.name}) in {elapsed:.2f}s")
    return out_path


# ---------------------------------------------------------------------------
# Built-in Math & Schedule Self-Test (`--self-test`, runs without GPU/weights)
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    rng = np.random.default_rng(42)
    boxes = stratified_cutout_boxes(512, 512, overview_n=4, inner_n=12, cut_pow=0.5, rng=rng, step_seed_offset=7)
    assert len(boxes) == 16, f"Expected 16 boxes, got {len(boxes)}"
    for ox, oy, sz in boxes:
        assert 0 <= ox and ox + sz <= 512 and 0 <= oy and oy + sz <= 512, f"Out-of-bounds box: {(ox, oy, sz)}"

    perlin = generate_mixed_perlin_rgb(256, 256, seed=101)
    assert perlin.shape == (3, 256, 256) and perlin.dtype == np.float32
    assert -1.0 <= float(perlin.min()) < float(perlin.max()) <= 1.0

    prompts = parse_weighted_prompts("Beksinski iron tower:1.0 | watermark, text:-0.4")
    assert prompts == [("Beksinski iron tower", 1.0), ("watermark, text", -0.4)]

    sched = build_linear_alpha_schedule_fp32(1000)
    assert sched["sqrt_alphas"].dtype == np.float32 and sched["lambdas"].dtype == np.float32
    assert sched["sqrt_alphas"][0] > 0.99 and sched["sigmas"][-1] > 0.99

    steps_1 = make_step_schedule(20, start_ratio=0.94, end_ratio=0.32)
    steps_2 = make_step_schedule(10, start_ratio=0.32, end_ratio=0.0)
    assert all(a > b for a, b in zip(steps_1, steps_1[1:]))
    assert steps_1[-1] == steps_2[0] and steps_2[-1] == 0
    print("[self-test] All schedule, Halton cutout, Perlin noise, and prompt checks passed.")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fast 2021-faithful Pixel-Space CLIP-Guided Diffusion for Apple Silicon (MPS)"
    )
    p.add_argument("--setup", action="store_true", help="Clone guided-diffusion & cache checkpoints")
    p.add_argument("--self-test", action="store_true", help="Run pure-NumPy math/schedule verification")
    p.add_argument("--prompt", type=str, default="", help="Pipe-separated weighted prompt(s)")
    p.add_argument("--output", type=str, default="clip_guided_out.png", help="Output PNG path")
    p.add_argument("--seed", type=int, default=2021, help="Random seed")
    p.add_argument("--size", type=int, choices=[256, 512], default=512, help="Target size when --pyramid is off")
    p.add_argument("--pyramid", action="store_true", help="Two-stage 256->512 pixel pyramid (recommended on 36GB Mac)")
    p.add_argument("--pyramid-handoff", type=float, default=0.32, help="Noise ratio (0..1) for 256->512 handoff")
    p.add_argument("--steps", type=int, default=28, help="Total solver steps (default: 28)")
    p.add_argument("--solver", choices=["dpmpp", "ddim"], default="dpmpp", help="Sampler (dpmpp or ddim)")
    p.add_argument(
        "--guidance-mode",
        choices=["secondary", "tweedie"],
        default="secondary",
        help="'secondary' = Crowson SecondaryDiffusionImageNet2 Jacobian; 'tweedie' = zero-UNet-backprop FreeDoM",
    )
    p.add_argument("--clip-guidance-scale", type=float, default=5500.0, help="Spherical CLIP guidance scale")
    p.add_argument("--tv-scale", type=float, default=150.0, help="Total variation smoothing scale")
    p.add_argument("--range-scale", type=float, default=150.0, help="Out-of-range clamping scale")
    p.add_argument("--grad-clip", type=float, default=0.05, help="RMS gradient clip per pixel")
    p.add_argument("--cutn", type=int, default=16, help="Stratified Halton cutouts per step")
    p.add_argument("--cut-pow", type=float, default=0.5, help="Inner crop size exponent (lower = smaller detail crops)")
    p.add_argument("--ic-grey-p", type=float, default=0.15, help="Fraction of greyscale cutouts (boosts sculptural form)")
    p.add_argument("--guidance-start", type=float, default=0.78, help="Start guidance at t/T <= this value")
    p.add_argument("--guidance-end", type=float, default=0.18, help="Stop guidance at t/T < this value")
    p.add_argument("--time-travel-steps", type=int, default=2, help="Self-recurrence micro-steps in [0.68, 0.32] (1=off)")
    p.add_argument("--perlin-init", action="store_true", help="Initialize from multi-octave mixed Perlin noise")
    p.add_argument("--init-image", type=str, default=None, help="Optional init image (sketch, Daz3D render, dithered mask)")
    p.add_argument("--skip-ratio", type=float, default=0.45, help="Fraction of schedule to skip when using --init-image")
    p.add_argument("--symmetry-x", action="store_true", help="Soft horizontal symmetry blend across mid-band steps")
    p.add_argument("--tile", action="store_true", help="Seamless tiling texture (wrap-around convolutions and cutouts)")
    p.add_argument("--vit-l14", action="store_true", help="Add ViT-L/14 alongside ViT-B/16 + ViT-B/32 (trivial on 36GB RAM)")
    p.add_argument("--device", type=str, default="auto", help="Compute device: auto, mps, cuda, or cpu")
    p.add_argument("--no-fp16", action="store_true", help="Disable FP16 autocast and run strictly in FP32")
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.setup and not args.prompt:
        parser.print_help()
        sys.exit(0)
    run_generation(args)


if __name__ == "__main__":
    main()
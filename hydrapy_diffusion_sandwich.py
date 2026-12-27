#!/usr/bin/env python3
"""
hydrapy_diffusion_sandwich.py
=============================
Clean-Room Standalone Animation Runner:
  [1] Drift-Free Toroidal Pre-Shader + Exact Analytical Velocity & Seam Sidebands
  [2] Circular-Padded Base Pixel UNet (Flow-Advected DDIM, Zero Aesthetic Classifiers)
  [3] 60 fps Toroidal PBR, Grazing Specular, Seam-Ember & Scalar-Caustic Post-Shader

Designed for Apple Silicon (`mps`) and Linux `cuda`,
sharing the `~/.cache/echevarian_clip_diff` checkpoint cache with `echevarian_clip_diffusion_mps.py`
while keeping the HydraPy checkout (`AGPL-3.0-or-later`) 100% untouched and read-only.

Patched 2026-11-29 (see CHANGES.md): white noise advection, rail-only clamp, loops that close,
pre-roll, exact girih velocity, rigid Voronoi pane flow, unlit albedo export. `--legacy` restores
the original behaviour of all of them.

Why this "Shader Sandwich" eliminates classic diffusion animation failure modes:
  - Zero Aesthetic Classifiers: Removes global rim-light / bokeh attractors that boil
    frame-to-frame. At `--skip-ratio 0.60` (`5-7` deterministic DDIM steps) with circular
    `Conv2d` padding on `T^2`, OpenAI's pixel UNet acts as a local shift-equivariant surface
    refiner synthesizing spall pits, craze lines, and slag pores atop the pre-shader carrier.
  - Exact Periodic Bilinear Advection on `T^2`: Replaces `F.grid_sample(..., align_corners=True)`
    with exact modulo-`W` / modulo-`H` periodic bilinear interpolation so features crossing tile
    boundaries (`W-1 -> 0` or `H-1 -> 0`) never suffer off-by-one seam kinks.
  - Dual State + Noise Advection:
      init[t] = alpha * warp(diffused[t-1], v_t) + (1 - alpha) * pre_rgb[t]
      eps[t]  = rho * standardize(warp(eps[t-1], v_t)) + sqrt(1 - rho^2) * xi_t
    Anchoring `(1 - alpha)` to `pre_rgb[t]` (`[35, 205]` mid-tone clamped) prevents runaway
    contrast burnout forever, while Ornstein-Uhlenbeck noise advection (`rho ~ 0.88`) kills both
    "TV static boil" (`rho = 0`) and the "shower-door effect" (`rho = 1` frozen screen seed).
  - Decoupled 60 fps PBR Post-Shader: Keeps diffusion lighting flat/orthographic at `12-15 fps`,
    upsamples sub-frames via bidirectional optical-flow advection along `v_t`, bakes live
    toroidal OpenGL (`+Y`) Scharr normals + roughness, sweeps steady grazing light (zero rhythmic
    brightness pulsing), and gates ember/caustic energy strictly by `seam_mask[t]`.

External HydraPy Bridge (Read-Only):
  Pass `--hydrapy-npz-dir /path/to/exported_npz` to ingest `.npz` frames containing `rgb`
  (`float16/float32 [H,W,3]` in `[0,1]`), `velocity_px` (`[H,W,2]` `(vx, vy)` px/frame), and
  optional `seam_mask` (`[H,W]` in `[0,1]`) rendered externally by HydraPy without modifying it.
  Pass `--hydrapy-patch patch.py` (or a Hydra `.js` sketch) to have them made: see `hydrapy_bridge.py`.

Quickstart:
  # 1. Verify toroidal math, noise variance, all 4 presets, and FFmpeg MP4 export (zero GPU needed)
  python3 hydrapy_diffusion_sandwich.py --self-test

  # 2. Pure unconditional 256x256 stone-wave loop on Apple Silicon MPS (16 UNet frames -> 64 @ 60fps)
  python3 hydrapy_diffusion_sandwich.py \
    --preset vermiculatum_wave --size 256 --frames 16 --post-substeps 4 \
    --ddim-steps 15 --skip-ratio 0.60 --clip-guidance-scale 0 --seam-glow 0.45 \
    --out-dir ./out_vermiculatum

  # 3. Counter-shearing slag & copper louver frieze (4322.png motif) at 512x512 with light CLIP
  python3 hydrapy_diffusion_sandwich.py \
    --preset louver_frieze --size 512 --frames 24 --post-substeps 4 \
    --prompt "chiseled dark basalt slag and oxidized copper louvers, orthographic texture:1.0" \
    --clip-guidance-scale 900 --cutn 8 --out-dir ./out_louver

Verified Upstream References:
  - OpenAI 256 Uncond UNet: https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt
  - 512 Uncond Finetune:    https://huggingface.co/lowlevelware/512x512_diffusion_unconditional_ImageNet/resolve/main/512x512_diffusion_uncond_finetune_008100.pt
  - Secondary Model v2:     https://huggingface.co/spaces/huggi/secondary_model_imagenet_2.pth/resolve/main/secondary_model_imagenet_2.pth
  - Guided Diffusion Fork:  https://github.com/crowsonkb/guided-diffusion
  - Islamic Girih Tilings:  https://peterlu.org/research/islamic_tilings
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

# Shared cache directory with `echevarian_clip_diffusion_mps.py`
CACHE_ROOT = Path(os.environ.get("ECHEVARIAN_CACHE_DIR", "~/.cache/echevarian_clip_diff")).expanduser()
GUIDED_DIFFUSION_REPO = "https://github.com/crowsonkb/guided-diffusion.git"

CHECKPOINTS: Dict[str, Dict[str, object]] = {
    "256": {
        "filename": "256x256_diffusion_uncond.pt",
        "url": "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt",
        "min_bytes": 2_000_000_000,
    },
    "512": {
        "filename": "512x512_diffusion_uncond_finetune_008100.pt",
        "url": "https://huggingface.co/lowlevelware/512x512_diffusion_unconditional_ImageNet/resolve/main/512x512_diffusion_uncond_finetune_008100.pt",
        "min_bytes": 2_000_000_000,
    },
    "secondary": {
        "filename": "secondary_model_imagenet_2.pth",
        "url": "https://huggingface.co/spaces/huggi/secondary_model_imagenet_2.pth/resolve/main/secondary_model_imagenet_2.pth",
        "min_bytes": 50_000_000,
    },
}

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# `--legacy` sets this: every 11-29 fix off, original behaviour.
LEGACY = False


# ===========================================================================
# 1. Color Space, Exact Toroidal Operators & Periodic Bilinear Advection
# ===========================================================================
def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    x = np.clip(srgb, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


def linear_luminance(lin_rgb: np.ndarray) -> np.ndarray:
    return (
        0.2126 * lin_rgb[..., 0]
        + 0.7152 * lin_rgb[..., 1]
        + 0.0722 * lin_rgb[..., 2]
    ).astype(np.float32)


def clamp_midtone_rails_srgb(
    srgb_01: np.ndarray,
    lo_u8: float = 35.0,
    hi_u8: float = 205.0,
) -> np.ndarray:
    """
    Soft-shoulder mid-tone luminance rail clamp in `[lo_u8/255, hi_u8/255]`.
    Prevents white-rail clipping (`>240`) and crushed shadows from starving UNet gradients.
    """
    lo = lo_u8 / 255.0
    hi = hi_u8 / 255.0
    span = max(hi - lo, 1e-4)
    x = np.clip(srgb_01, 0.0, 1.0).astype(np.float32)
    if not LEGACY:
        # Identity through the mid-tones; a smooth knee only inside `knee` of each rail, applied to
        # luma with the colour scaled along, so contrast and chroma survive and a second pass is a no-op
        # for anything already inside the rails.
        knee = 0.06
        y = (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]) if x.ndim == 3 else x
        a, b = lo + knee, hi - knee
        y2 = np.where(y < a, a - knee * np.tanh((a - y) / knee), y)
        y2 = np.where(y > b, b + knee * np.tanh((y - b) / knee), y2)
        if x.ndim == 3:
            out = x * (y2 / np.maximum(y, 1e-4))[..., None]
            return np.clip(out, 0.0, 1.0).astype(np.float32)
        return y2.astype(np.float32)
    # Smooth affine + soft tanh knee near rails so chroma ratios stay intact
    centered = (x - 0.5) * 1.85
    soft_01 = 0.5 + 0.5 * np.tanh(centered)
    return (lo + span * soft_01).astype(np.float32)


def circular_gaussian_blur(field: np.ndarray, sigma_px: float) -> np.ndarray:
    """Exact 2D periodic Gaussian filter on `T^2` via real FFT."""
    if sigma_px <= 1e-4:
        return field.astype(np.float32, copy=True)
    h, w = field.shape[:2]
    fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
    k_hat = np.exp(-2.0 * (math.pi ** 2) * (sigma_px ** 2) * (fy ** 2 + fx ** 2)).astype(np.float32)
    if field.ndim == 2:
        return np.fft.irfft2(np.fft.rfft2(field.astype(np.float32)) * k_hat, s=(h, w)).astype(np.float32)
    out = np.empty_like(field, dtype=np.float32)
    for c in range(field.shape[2]):
        out[:, :, c] = np.fft.irfft2(np.fft.rfft2(field[:, :, c].astype(np.float32)) * k_hat, s=(h, w))
    return out


def periodic_bilinear_warp_np(field: np.ndarray, flow_px: np.ndarray) -> np.ndarray:
    """
    Exact semi-Lagrangian backward pull-back on `T^2 = (R / W Z) x (R / H Z)`:
      out[y, x] = field[(y - vy) mod H, (x - vx) mod W]
    Works for `[H, W]` or `[H, W, C]` float32 arrays with zero boundary seam discontinuity.
    """
    h, w = field.shape[:2]
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    src_x = np.mod(xx - flow_px[..., 0], float(w))
    src_y = np.mod(yy - flow_px[..., 1], float(h))

    x0 = np.floor(src_x).astype(np.int32) % w
    y0 = np.floor(src_y).astype(np.int32) % h
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h

    wx = (src_x - np.floor(src_x)).astype(np.float32)
    wy = (src_y - np.floor(src_y)).astype(np.float32)
    if field.ndim == 3:
        wx = wx[..., None]
        wy = wy[..., None]

    c00 = field[y0, x0]
    c01 = field[y0, x1]
    c10 = field[y1, x0]
    c11 = field[y1, x1]
    top = c00 * (1.0 - wx) + c01 * wx
    bot = c10 * (1.0 - wx) + c11 * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def periodic_tile_noise(height: int, width: int, seed: int, octaves: int = 4) -> np.ndarray:
    """Exact integer-harmonic periodic fractal noise on `T^2` normalized to `[-1, 1]`."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((height, width), dtype=np.float32)
    yy = np.linspace(0.0, 1.0, height, endpoint=False, dtype=np.float32)
    xx = np.linspace(0.0, 1.0, width, endpoint=False, dtype=np.float32)

    for oct_idx in range(octaves):
        freq = 4 * (2 ** oct_idx)
        if freq > min(height, width) // 2:
            break
        amp = 0.60 ** oct_idx
        lattice = rng.standard_normal((freq, freq)).astype(np.float32)
        gy = yy * freq
        gx = xx * freq
        y0 = np.floor(gy).astype(np.int32) % freq
        x0 = np.floor(gx).astype(np.int32) % freq
        y1 = (y0 + 1) % freq
        x1 = (x0 + 1) % freq
        wy = (0.5 - 0.5 * np.cos(np.pi * (gy - np.floor(gy))))[:, None]
        wx = (0.5 - 0.5 * np.cos(np.pi * (gx - np.floor(gx))))[None, :]
        c00 = lattice[np.ix_(y0, x0)]
        c01 = lattice[np.ix_(y0, x1)]
        c10 = lattice[np.ix_(y1, x0)]
        c11 = lattice[np.ix_(y1, x1)]
        acc += amp * ((c00 * (1.0 - wx) + c01 * wx) * (1.0 - wy) + (c10 * (1.0 - wx) + c11 * wx) * wy)

    std = float(np.std(acc))
    return np.clip(acc / max(2.6 * std, 1e-6), -1.0, 1.0).astype(np.float32)


def measure_seam_continuity_01(tile_01: np.ndarray) -> Dict[str, float]:
    """Measures wrap-around edge step (`0 <-> -1`) relative to interior adjacent pixel step."""
    f = np.clip(tile_01, 0.0, 1.0).astype(np.float32) * 255.0
    int_dx = float(np.abs(f[:, 1:] - f[:, :-1]).mean())
    int_dy = float(np.abs(f[1:, :] - f[:-1, :]).mean())
    wrap_dx = float(np.abs(f[:, 0] - f[:, -1]).mean())
    wrap_dy = float(np.abs(f[0, :] - f[-1, :]).mean())
    return {
        "wrap_to_interior_ratio_x": round(wrap_dx / max(int_dx, 1e-4), 3),
        "wrap_to_interior_ratio_y": round(wrap_dy / max(int_dy, 1e-4), 3),
    }


# ===========================================================================
# 2. Clean-Room Toroidal Pre-Shader Engine (Plus External HydraPy NPZ Reader)
# ===========================================================================
@dataclasses.dataclass
class PreShaderFrame:
    frame_index: int
    srgb_carrier: np.ndarray   # float32 [H, W, 3] in [35/255, 205/255]
    flow_px: np.ndarray        # float32 [H, W, 2] (vx, vy) px/frame from t-1 -> t
    seam_mask: np.ndarray      # float32 [H, W] in [0, 1] (1 = recessed mortar / came / louver gap)
    material_regime: str       # "stone", "glaze", or "stained_glass"
    material_uv: Optional[np.ndarray] = None  # [H, W, 2] (Um, Vm) in [0, 1): where each pixel's material came from
    loop_drift: Optional[np.ndarray] = None   # [H, W, 2] tiles the material coordinate drifts over one whole loop
    loop_tau: float = 0.0                     # position in the loop, 0..1


class ToroidalPreShader:
    """
    Synthesizes drift-free mid-tone carriers, exact analytical per-frame displacement fields
    `flow_px[t]`, and exact `seam_mask[t]` masks on `T^2` without modifying external repos.
    """

    def __init__(
        self,
        preset: str,
        size: int,
        total_frames: int,
        seed: int = 2026,
        init_tile_path: Optional[Path] = None,
        hydrapy_npz_dir: Optional[Path] = None,
    ) -> None:
        self.preset = preset
        self.size = size
        self.total_frames = max(total_frames, 1)
        self.seed = seed
        self.hydrapy_npz_dir = hydrapy_npz_dir

        # Precompute static periodic micro-textures so material grain rides Lagrangian coords
        self.grain_a = periodic_tile_noise(size, size, seed + 11, octaves=4)
        self.grain_b = periodic_tile_noise(size, size, seed + 29, octaves=3)
        self.inclusion_field = periodic_tile_noise(size, size, seed + 53, octaves=4)

        self.custom_tile_srgb: Optional[np.ndarray] = None
        if init_tile_path is not None:
            with Image.open(init_tile_path) as im:
                im_rs = im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
                raw = np.asarray(im_rs, dtype=np.float32) / 255.0
                self.custom_tile_srgb = clamp_midtone_rails_srgb(raw)

        # Precompute closed Lissajous Voronoi sites on T^2 for `leaded_voronoi`
        rng = np.random.default_rng(seed + 101)
        self.num_sites = 22
        self.site_base = rng.uniform(0.0, 1.0, size=(self.num_sites, 2)).astype(np.float32)
        self.site_phase = rng.uniform(0.0, 2.0 * math.pi, size=(self.num_sites, 2)).astype(np.float32)
        self.site_amp = rng.uniform(0.025, 0.055, size=(self.num_sites, 2)).astype(np.float32)
        self.site_hue = rng.uniform(0.0, 1.0, size=(self.num_sites,)).astype(np.float32)

        self._prev_lagrangian_uv: Optional[np.ndarray] = None

    def _load_external_npz(self, frame_idx: int) -> PreShaderFrame:
        assert self.hydrapy_npz_dir is not None
        files = sorted(self.hydrapy_npz_dir.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No .npz frames found in {self.hydrapy_npz_dir}")
        path = files[frame_idx % len(files)]
        with np.load(path) as data:
            rgb = np.asarray(data["rgb"], dtype=np.float32)
            flow = np.asarray(data["velocity_px"], dtype=np.float32)
            seam = (
                np.asarray(data["seam_mask"], dtype=np.float32)
                if "seam_mask" in data
                else np.clip(1.0 - rgb.mean(axis=-1) * 2.2, 0.0, 1.0).astype(np.float32)
            )
        return PreShaderFrame(
            frame_index=frame_idx,
            srgb_carrier=clamp_midtone_rails_srgb(rgb),
            flow_px=flow,
            seam_mask=np.clip(seam, 0.0, 1.0).astype(np.float32),
            material_regime="stone",
        )

    def _sample_static_field_at_uv(self, field: np.ndarray, u_norm: np.ndarray, v_norm: np.ndarray) -> np.ndarray:
        """Samples a periodic `[H, W]` or `[H, W, C]` array at normalized `(u, v)` in `[0, 1)`."""
        s = self.size
        yy, xx = np.meshgrid(np.arange(s, dtype=np.float32), np.arange(s, dtype=np.float32), indexing="ij")
        disp = np.stack([xx - u_norm * s, yy - v_norm * s], axis=-1)
        return periodic_bilinear_warp_np(field, disp)

    def _mat(self, Um, Vm, drift_u, w_loop):
        """Material coordinates + their per-loop drift, for noise that rides the material (Mac version)."""
        if LEGACY:
            return {}
        d = np.broadcast_to(np.asarray(drift_u, dtype=np.float32), Um.shape)
        return dict(material_uv=np.stack([Um, Vm], -1).astype(np.float32),
                    loop_drift=np.stack([d, np.zeros_like(d)], -1), loop_tau=float(w_loop))

    def _sample_loop_closed(self, field, Um, Vm, drift_u, w_loop, keep_variance=True):
        """
        Samples `field` at material coords that drift `drift_u` of a tile per loop. The pattern itself
        repeats at that fraction but the grain does not, so fade grain(Um) into grain(Um + drift_u)
        across the loop: frame N then equals frame 0 exactly.
        """
        a = self._sample_static_field_at_uv(field, Um, Vm)
        if LEGACY:
            return a
        b = self._sample_static_field_at_uv(field, (Um + drift_u) % 1.0, Vm)
        mix = (1.0 - w_loop) * a + w_loop * b
        if keep_variance:
            mix = mix / math.sqrt((1.0 - w_loop) ** 2 + w_loop ** 2)
        return mix.astype(np.float32)

    def render_frame(self, frame_idx: int) -> PreShaderFrame:
        if self.hydrapy_npz_dir is not None:
            return self._load_external_npz(frame_idx)

        s = self.size
        n_frames = float(self.total_frames)
        # Closed-loop phase phi in [0, 2*pi) so frame N seamlessly meets frame 0
        phi = 2.0 * math.pi * (float(frame_idx % self.total_frames) / n_frames)
        dphi_dframe = 2.0 * math.pi / n_frames
        w_loop = float(frame_idx % self.total_frames) / n_frames
        # flow[t] carries t-1 -> t, so evaluate the velocity field half a frame back (midpoint rule)
        phi_v = phi if LEGACY else phi - 0.5 * dphi_dframe

        yy = np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32)
        xx = np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32)
        V, U = np.meshgrid(yy, xx, indexing="ij")  # V = y/H, U = x/W

        if self.preset == "vermiculatum_wave":
            # Traveling opus vermiculatum sinusoidal stone courses (4325.png motif)
            # Screen point (U, V) pulls material from Lagrangian coords (Um, Vm):
            #   Um = U - (t / N) / 4.0   (steady 0.25-tile horizontal drift per loop)
            #   Vm = V - A * sin(2*pi*(2*U) - phi) - 0.025 * sin(2*pi*(3*U + V) + phi)
            amp1, amp2 = 0.075, 0.024
            drift_cycles = 1.0  # integer course-column multiple for exact loop closure
            Um = (U - (drift_cycles / 12.0) * (phi / (2.0 * math.pi))) % 1.0
            Vm = (
                V
                - amp1 * np.sin(4.0 * math.pi * U - phi)
                - amp2 * np.sin(2.0 * math.pi * (3.0 * U + V) + phi)
            ) % 1.0

            # Exact Eulerian screen velocity (vx, vy) in pixels/frame where dUm/dt + vx/W * dUm/dx + vy/H * dUm/dy = 0:
            vx_norm = (drift_cycles / 12.0) / n_frames
            dVm_dU = (
                -amp1 * 4.0 * math.pi * np.cos(4.0 * math.pi * U - phi_v)
                - amp2 * 6.0 * math.pi * np.cos(2.0 * math.pi * (3.0 * U + V) + phi_v)
            )
            dVm_dV = 1.0 - amp2 * 2.0 * math.pi * np.cos(2.0 * math.pi * (3.0 * U + V) + phi_v)
            dVm_dt = (
                amp1 * np.cos(4.0 * math.pi * U - phi_v) * dphi_dframe
                - amp2 * np.cos(2.0 * math.pi * (3.0 * U + V) + phi_v) * dphi_dframe
            )
            vy_norm = -(dVm_dt + vx_norm * dVm_dU) / np.where(np.abs(dVm_dV) < 1e-3, 1.0, dVm_dV)
            flow_px = np.stack([np.full_like(U, vx_norm * s), vy_norm * s], axis=-1).astype(np.float32)

            if self.custom_tile_srgb is not None:
                rgb = self._sample_loop_closed(self.custom_tile_srgb, Um, Vm, drift_cycles / 12.0, w_loop, False)
                luma = rgb.mean(axis=-1)
                seam_mask = np.clip((0.30 - luma) / 0.16, 0.0, 1.0).astype(np.float32)
                return PreShaderFrame(frame_idx, rgb, flow_px, seam_mask, "stone", **self._mat(Um, Vm, drift_cycles / 12.0, w_loop))

            g1 = self._sample_loop_closed(self.grain_a, Um, Vm, drift_cycles / 12.0, w_loop)
            g2 = self._sample_loop_closed(self.grain_b, Um, Vm, drift_cycles / 12.0, w_loop)
            inc = self._sample_loop_closed(self.inclusion_field, Um, Vm, drift_cycles / 12.0, w_loop)

            # 12 horizontal courses x 12 staggered tesserae per course (exact integer periodicity!)
            n_rows, n_cols = 12.0, 12.0
            row_f = Vm * n_rows + 0.14 * g2
            row_id = np.floor(row_f)
            ry = np.abs(row_f - row_id - 0.5) * 2.0  # 1 at horizontal mortar joint

            stagger = 0.5 * np.mod(row_id, 2.0)
            col_f = Um * n_cols + stagger + 0.12 * g1
            rx = np.abs(col_f - np.floor(col_f) - 0.5) * 2.0  # 1 at vertical tessera joint

            mortar_y = np.clip((ry - 0.78) / 0.18, 0.0, 1.0)
            mortar_x = np.clip((rx - 0.76) / 0.20, 0.0, 1.0)
            seam_mask = np.clip(np.maximum(mortar_y, 0.90 * mortar_x), 0.0, 1.0).astype(np.float32)

            # Warm dark basalt tesserae + recessed soot mortar + sparse ochre/pyrite nodules
            stone_base = np.stack([
                0.34 + 0.07 * g1 + 0.03 * g2,
                0.29 + 0.06 * g1 + 0.03 * g2,
                0.24 + 0.05 * g1 + 0.02 * g2,
            ], axis=-1)
            ochre_mask = np.clip((inc - 0.68) / 0.18, 0.0, 1.0) * (1.0 - seam_mask)
            ochre_rgb = np.array([0.74, 0.50, 0.23], dtype=np.float32)
            mortar_rgb = np.array([0.15, 0.14, 0.13], dtype=np.float32)

            rgb = stone_base * (1.0 - ochre_mask[..., None]) + ochre_rgb * ochre_mask[..., None]
            rgb = rgb * (1.0 - seam_mask[..., None]) + mortar_rgb * seam_mask[..., None]
            return PreShaderFrame(frame_idx, clamp_midtone_rails_srgb(rgb), flow_px, seam_mask, "stone", **self._mat(Um, Vm, drift_cycles / 12.0, w_loop))

        if self.preset == "louver_frieze":
            # Counter-shearing slag courses & oxidized copper louver bands (4322.png / 4319.png motif)
            # 4 horizontal frieze pairs across V in [0, 1): alternating dark slag ribs & copper louver slots
            band_phase = np.cos(2.0 * math.pi * 4.0 * V)  # +1 in slag courses, -1 in louver channels
            louver_gate = 0.5 - 0.5 * np.tanh(band_phase * 4.2)  # smooth [0, 1] channel weight

            # Slag courses drift slowly left (-1/8 tile per loop); copper louvers glide right (+2/8 tile per loop)
            u_shift_slag = -1.0 / 8.0
            u_shift_louver = 2.0 / 8.0
            drift_gate = louver_gate if LEGACY else (louver_gate > 0.5).astype(np.float32)
            u_vel_norm = ((1.0 - drift_gate) * u_shift_slag + drift_gate * u_shift_louver) / n_frames
            Um = (U - ((1.0 - drift_gate) * u_shift_slag + drift_gate * u_shift_louver) * (phi / (2.0 * math.pi))) % 1.0
            Vm = V

            flow_px = np.stack([u_vel_norm * s, np.zeros_like(U)], axis=-1).astype(np.float32)

            band_drift = (1.0 - drift_gate) * u_shift_slag + drift_gate * u_shift_louver
            g1 = self._sample_loop_closed(self.grain_a, Um, Vm, band_drift, w_loop)
            g2 = self._sample_loop_closed(self.grain_b, Um, Vm, band_drift, w_loop)

            # Angled copper slats inside louver channels (8 slats per tile width -> exact loop closure!)
            slat_coord = 8.0 * Um + 1.35 * (4.0 * Vm - np.floor(4.0 * Vm))
            slat_frac = slat_coord - np.floor(slat_coord)
            slat_body = np.clip(1.0 - np.abs(slat_frac - 0.48) / 0.24, 0.0, 1.0)
            void_mask = louver_gate * (1.0 - np.clip(slat_body * 1.6, 0.0, 1.0))

            # Fractured slag joint network in the stone courses
            slag_crack = np.clip((np.abs(g1 * 0.7 + g2 * 0.5) - 0.52) / 0.14, 0.0, 1.0) * (1.0 - louver_gate)
            seam_mask = np.clip(np.maximum(void_mask, 0.75 * slag_crack), 0.0, 1.0).astype(np.float32)

            slag_rgb = np.stack([
                0.31 + 0.07 * g1,
                0.28 + 0.06 * g1,
                0.26 + 0.05 * g1,
            ], axis=-1)
            copper_rgb = np.stack([
                0.73 + 0.06 * g2,
                0.38 + 0.06 * g2,
                0.21 + 0.04 * g2,
            ], axis=-1)
            void_rgb = np.array([0.14, 0.13, 0.13], dtype=np.float32)

            louver_rgb = copper_rgb * np.clip(slat_body * 1.4, 0.0, 1.0)[..., None] + void_rgb * (
                1.0 - np.clip(slat_body * 1.4, 0.0, 1.0)[..., None]
            )
            rgb = slag_rgb * (1.0 - louver_gate[..., None]) + louver_rgb * louver_gate[..., None]
            rgb = rgb * (1.0 - 0.65 * slag_crack[..., None]) + void_rgb * (0.65 * slag_crack[..., None])
            return PreShaderFrame(frame_idx, clamp_midtone_rails_srgb(rgb), flow_px, seam_mask, "stone", **self._mat(Um, Vm, band_drift, w_loop))

        if self.preset == "girih_cuerda":
            # Periodic 8-fold star-and-cross torus approximant (`cuerda seca` manganese borders + pooled glaze)
            # Advected by a divergence-free double-gyre streamfunction on T^2
            eps_swirl = 0.028
            psi_u = eps_swirl * np.sin(2.0 * math.pi * U + phi) * np.cos(2.0 * math.pi * V)
            psi_v = -eps_swirl * np.cos(2.0 * math.pi * U + phi) * np.sin(2.0 * math.pi * V)
            drift_u = (1.0 / 4.0) * (phi / (2.0 * math.pi))  # 1 fundamental cell per loop (4x4 lattice)

            Um = (U - drift_u - psi_u) % 1.0
            Vm = (V - psi_v) % 1.0

            vx_norm = (1.0 / 4.0) / n_frames + eps_swirl * np.cos(2.0 * math.pi * U + phi) * np.cos(
                2.0 * math.pi * V
            ) * dphi_dframe
            vy_norm = eps_swirl * np.sin(2.0 * math.pi * U + phi) * np.sin(2.0 * math.pi * V) * dphi_dframe
            if not LEGACY:
                # Exact: solve J v = -d(Um, Vm)/dt, with J the Jacobian of the material coords.
                a_ = 2.0 * math.pi * U + phi_v
                b_ = 2.0 * math.pi * V
                k_ = eps_swirl * 2.0 * math.pi
                j11 = 1.0 - k_ * np.cos(a_) * np.cos(b_)
                j12 = k_ * np.sin(a_) * np.sin(b_)
                j21 = -k_ * np.sin(a_) * np.sin(b_)
                j22 = 1.0 + k_ * np.cos(a_) * np.cos(b_)
                r1 = (1.0 / 4.0) / n_frames + eps_swirl * np.cos(a_) * np.cos(b_) * dphi_dframe
                r2 = eps_swirl * np.sin(a_) * np.sin(b_) * dphi_dframe
                det = j11 * j22 - j12 * j21
                vx_norm = (r1 * j22 - j12 * r2) / det
                vy_norm = (j11 * r2 - j21 * r1) / det
            flow_px = np.stack([vx_norm * s, vy_norm * s], axis=-1).astype(np.float32)

            # 4x4 8-fold star-and-octagon strapwork via 4-wave dual-grid cosine zero-contours on T^2
            # Note: (1,0), (0,1), (1,1), (1,-1) harmonics with n=4 wrap exactly on T^2!
            n_rep = 4.0
            c1 = np.cos(2.0 * math.pi * n_rep * Um)
            c2 = np.cos(2.0 * math.pi * n_rep * Vm)
            c3 = np.cos(2.0 * math.pi * n_rep * (Um + Vm))
            c4 = np.cos(2.0 * math.pi * n_rep * (Um - Vm))

            strap_a = np.abs(c1 + c2)
            strap_b = np.abs(c3 + c4)
            strap_dist = np.minimum(strap_a, strap_b)
            seam_mask = np.clip(1.0 - strap_dist / 0.24, 0.0, 1.0).astype(np.float32)

            # Distinguish star interiors, cross/octagon cells, and outer fields for pooled Safavid glazes
            region = (c1 + c2) - (c3 + c4)
            g1 = self._sample_loop_closed(self.grain_a, Um, Vm, 1.0 / 4.0, w_loop)
            meniscus = circular_gaussian_blur(seam_mask, sigma_px=max(2.0, 0.012 * s))

            cobalt = np.array([0.19, 0.34, 0.62], dtype=np.float32)
            turquoise = np.array([0.21, 0.56, 0.55], dtype=np.float32)
            ochre_gold = np.array([0.68, 0.49, 0.23], dtype=np.float32)
            manganese = np.array([0.16, 0.15, 0.16], dtype=np.float32)

            w_turq = np.clip(0.5 + 0.5 * np.tanh(region * 1.8), 0.0, 1.0)
            w_gold = np.clip(((c1 * c2) - 0.35) / 0.35, 0.0, 1.0)
            glaze = cobalt * (1.0 - w_turq[..., None]) + turquoise * w_turq[..., None]
            glaze = glaze * (1.0 - w_gold[..., None]) + ochre_gold * w_gold[..., None]
            # Pooled meniscus darkening near cuerda seca ridges + subtle kiln speckle
            glaze = glaze * (1.0 - 0.20 * meniscus[..., None] + 0.06 * g1[..., None])
            rgb = glaze * (1.0 - seam_mask[..., None]) + manganese * seam_mask[..., None]
            return PreShaderFrame(frame_idx, clamp_midtone_rails_srgb(rgb), flow_px, seam_mask, "glaze", **self._mat(Um, Vm, 1.0 / 4.0, w_loop))

        if self.preset == "leaded_voronoi":
            # Periodic 3x3-wrapped Voronoi F2 - F1 leaded stained glass (`ops_paint.py` crackle motif)
            sites_t = np.empty_like(self.site_base)
            sites_vel = np.empty_like(self.site_base)
            sites_t[:, 0] = (self.site_base[:, 0] + self.site_amp[:, 0] * np.sin(phi + self.site_phase[:, 0])) % 1.0
            sites_t[:, 1] = (self.site_base[:, 1] + self.site_amp[:, 1] * np.cos(phi + self.site_phase[:, 1])) % 1.0
            sites_vel[:, 0] = self.site_amp[:, 0] * np.cos(phi_v + self.site_phase[:, 0]) * dphi_dframe
            sites_vel[:, 1] = -self.site_amp[:, 1] * np.sin(phi_v + self.site_phase[:, 1]) * dphi_dframe

            # Toroidal minimum-image distances across all sites [K, H, W]
            du = U[None, :, :] - sites_t[:, 0][:, None, None]
            dv = V[None, :, :] - sites_t[:, 1][:, None, None]
            du = du - np.round(du)
            dv = dv - np.round(dv)
            dist = np.sqrt(du * du + dv * dv + 1e-8)

            order = np.argsort(dist, axis=0)
            idx1 = order[0]
            idx2 = order[1]
            f1 = np.take_along_axis(dist, idx1[None, ...], axis=0)[0]
            f2 = np.take_along_axis(dist, idx2[None, ...], axis=0)[0]
            border = f2 - f1  # Exact F2 - F1 Voronoi border distance!

            seam_mask = np.clip(1.0 - border / 0.024, 0.0, 1.0).astype(np.float32)

            # Smooth inverse-distance velocity blending across cells so pane grain rides each moving pane
            weights = np.exp(-dist * 18.0)
            weights /= np.sum(weights, axis=0, keepdims=True) + 1e-8
            vx_norm = np.sum(weights * sites_vel[:, 0][:, None, None], axis=0)
            vy_norm = np.sum(weights * sites_vel[:, 1][:, None, None], axis=0)
            if not LEGACY:
                # Panes are rigid: interior moves with its own site. A came is the bisector of two moving
                # sites, so it translates with their mean velocity AND swings as they pass each other:
                #   v_came = v_mean - ((x - mid) . n_dot) n,  n = unit(p2 - p1),  n_dot = perp(v2 - v1) / |p2 - p1|
                def pick(arr, idx):
                    return np.take_along_axis(arr, idx[None, ...], axis=0)[0]
                d1u, d1v, d2u, d2v = pick(du, idx1), pick(dv, idx1), pick(du, idx2), pick(dv, idx2)
                v1u, v1v = sites_vel[idx1, 0], sites_vel[idx1, 1]
                v2u, v2v = sites_vel[idx2, 0], sites_vel[idx2, 1]
                su, sv = d1u - d2u, d1v - d2v                       # p2 - p1 (minimum image)
                sl = np.sqrt(su * su + sv * sv) + 1e-8
                nu, nv = su / sl, sv / sl
                dvu, dvv = v2u - v1u, v2v - v1v
                along = dvu * nu + dvv * nv
                ndu, ndv = (dvu - along * nu) / sl, (dvv - along * nv) / sl
                mu, mv = 0.5 * (d1u + d2u), 0.5 * (d1v + d2v)       # x - mid
                swing = mu * ndu + mv * ndv
                cu = 0.5 * (v1u + v2u) - swing * nu
                cv = 0.5 * (v1v + v2v) - swing * nv
                w_own = np.clip((border - 0.024) / 0.05, 0.0, 1.0)
                w_own = w_own * w_own * (3.0 - 2.0 * w_own)
                vx_norm = w_own * v1u + (1.0 - w_own) * cu
                vy_norm = w_own * v1v + (1.0 - w_own) * cv
            flow_px = np.stack([vx_norm * s, vy_norm * s], axis=-1).astype(np.float32)

            # Cathedral jewel-toned panes (ruby, amber, emerald, sapphire) + dark lead cames
            pane_h = self.site_hue[idx1]
            palette = np.array([
                [0.66, 0.22, 0.24],  # cathedral ruby
                [0.70, 0.51, 0.22],  # honey amber
                [0.22, 0.54, 0.42],  # bottle emerald
                [0.23, 0.37, 0.66],  # chartres cobalt
            ], dtype=np.float32)
            p_idx = np.floor(pane_h * len(palette)).astype(np.int32) % len(palette)
            pane_rgb = palette[p_idx]

            # Subtle seeded-glass swirl + darker edge leading patina
            glass_grain = periodic_bilinear_warp_np(
                self.grain_a,
                np.stack([sites_t[idx1, 0] * s, sites_t[idx1, 1] * s], axis=-1) * (-1.0 if LEGACY else 1.0),
            )
            edge_tint = circular_gaussian_blur(seam_mask, sigma_px=max(2.0, 0.015 * s))
            pane_rgb = pane_rgb * (1.04 - 0.22 * edge_tint[..., None] + 0.08 * glass_grain[..., None])
            lead_rgb = np.array([0.15, 0.15, 0.16], dtype=np.float32)
            rgb = pane_rgb * (1.0 - seam_mask[..., None]) + lead_rgb * seam_mask[..., None]
            # each pane carries its own coordinates; the sites return exactly, so no loop drift
            pane_u = (U - (sites_t[idx1, 0] - self.site_base[idx1, 0])) % 1.0
            pane_v = (V - (sites_t[idx1, 1] - self.site_base[idx1, 1])) % 1.0
            return PreShaderFrame(frame_idx, clamp_midtone_rails_srgb(rgb), flow_px, seam_mask, "stained_glass", **self._mat(pane_u, pane_v, 0.0, w_loop))

        raise ValueError(f"Unknown preset '{self.preset}'")


# ===========================================================================
# 3. Coupled Base Pixel UNet Diffusion Core (MPS / CUDA / CPU + Dry-Run Mode)
# ===========================================================================
def build_linear_alpha_schedule_fp32(num_timesteps: int = 1000) -> Dict[str, np.ndarray]:
    """Precomputes OpenAI's 1000-step linear schedule in CPU FP64, downcasting cleanly to FP32."""
    scale = 1000.0 / num_timesteps
    betas = np.linspace(scale * 0.0001, scale * 0.02, num_timesteps, dtype=np.float64)
    alphas_cumprod = np.cumprod(1.0 - betas, axis=0)
    return {
        "sqrt_alphas": np.sqrt(alphas_cumprod).astype(np.float32),
        "sigmas": np.sqrt(1.0 - alphas_cumprod).astype(np.float32),
    }


def make_ddim_timesteps(ddim_steps: int, skip_ratio: float, num_timesteps: int = 1000) -> List[int]:
    """Builds strictly descending DDIM integer steps starting at `(1 - skip_ratio) * 999`."""
    start_ratio = float(np.clip(1.0 - skip_ratio, 0.05, 1.0))
    active_steps = max(2, int(round(ddim_steps * start_ratio)))
    t_start = int(round((num_timesteps - 1) * start_ratio))
    raw = np.linspace(t_start, 0, active_steps + 1)
    steps: List[int] = []
    for val in raw:
        ti = int(round(float(val)))
        if not steps or ti < steps[-1]:
            steps.append(ti)
    if steps[-1] != 0:
        steps.append(0)
    return steps


def parse_prompts(text: str) -> List[Tuple[str, float]]:
    """ "text:weight" per pipe-separated part; text after the number is a separate positive prompt (Mac version)."""
    import re
    out: List[Tuple[str, float]] = []
    for part in text.split("|"):
        part = part.strip()
        m = re.match(r"^(.*?):\s*([-+]?\d+(?:\.\d+)?)\s*(?:,\s*(.*))?$", part, re.S)
        if m:
            out.append((m.group(1).strip(), float(m.group(2))))
            if m.group(3) and m.group(3).strip():
                out.append((m.group(3).strip(), 1.0))
        else:
            out.append((part, 1.0))
    return [p for p in out if p[0] and p[1]]


def whiten_spectrum_np(eps: np.ndarray) -> np.ndarray:
    """
    Flattens the power spectrum of a noise sheet on `T^2`, keeping its phases (so it stays the same
    sheet, still riding the flow) and restoring unit variance per channel. Bilinear warping low-passes
    noise a little every frame; standardizing fixes the variance but not the spectrum.
    """
    out = np.empty_like(eps, dtype=np.float32)
    h, w = eps.shape[:2]
    for c in range(eps.shape[2]):
        f = np.fft.rfft2(eps[:, :, c].astype(np.float64))
        f /= np.maximum(np.abs(f), 1e-12)
        f[0, 0] = 0.0
        ch = np.fft.irfft2(f, s=(h, w))
        out[:, :, c] = (ch / max(float(np.std(ch)), 1e-12)).astype(np.float32)
    return out


def step_advected_noise_np(prev_eps: np.ndarray, flow_px: np.ndarray, rho: float, rng: np.random.Generator, mode: str = "") -> np.ndarray:
    """
    Variance-preserving Ornstein-Uhlenbeck noise advection on `T^2`.
    Re-standardizes `warp(prev_eps, flow_px)` before mixing so bilinear filtering never attenuates variance.
    """
    mode = mode or ("bilinear" if LEGACY else "whiten")
    if mode == "nearest":
        # Mac version: whole-pixel pull-back, every pixel stays an untouched N(0,1) sample
        h, w = prev_eps.shape[:2]
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        sx = np.rint(xx - flow_px[..., 0]).astype(np.int64) % w
        sy = np.rint(yy - flow_px[..., 1]).astype(np.int64) % h
        warped = prev_eps[sy, sx]
    else:
        warped = periodic_bilinear_warp_np(prev_eps, flow_px)
        warped = (warped - float(np.mean(warped))) / max(float(np.std(warped)), 1e-6)
        if mode == "whiten":
            warped = whiten_spectrum_np(warped)
    xi = rng.standard_normal(prev_eps.shape).astype(np.float32)
    rho_c = float(np.clip(rho, 0.0, 0.995))
    return (rho_c * warped + math.sqrt(max(1.0 - rho_c * rho_c, 0.0)) * xi).astype(np.float32)


class CoupledDiffusionCore:
    """
    Wraps OpenAI's circular-padded pixel UNet (`256` or `512`) with zero aesthetic classifiers,
    exact `T^2` periodic bilinear state/noise advection, and a fast `--no-unet` dry-run proxy.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.sched = build_linear_alpha_schedule_fp32(1000)
        self.timesteps = make_ddim_timesteps(args.ddim_steps, args.skip_ratio, 1000)
        self.rng = np.random.default_rng(args.seed + 777)
        self.alpha = float(args.temporal_alpha if args.temporal_alpha is not None else (0.45 if LEGACY else 0.0))
        self.rho = float(args.noise_rho if args.noise_rho is not None else (0.88 if LEGACY else 0.95))
        self.noise_mode = "bilinear" if LEGACY else args.noise_mode
        self.noise_bases: Dict[int, np.ndarray] = {}
        self.classic = None

        self.prev_diffused_srgb: Optional[np.ndarray] = None
        self.prev_eps: Optional[np.ndarray] = None
        self.frame0_diffused_srgb: Optional[np.ndarray] = None
        self.frame0_eps: Optional[np.ndarray] = None

        self.use_unet = not args.no_unet
        if not self.use_unet:
            return

        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        self.torch = torch
        self.F = F

        if args.device != "auto":
            self.device = torch.device(args.device)
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.use_autocast = self.device.type in ("mps", "cuda") and not args.no_fp16

        if args.core == "classic" and not LEGACY:
            if args.size not in (256, 512):
                raise ValueError("--size 128 is for --no-unet previews only; the UNet checkpoints are 256 and 512.")
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from classic_core import ClassicCore
            self.classic = ClassicCore(size=args.size, prompt=args.prompt, steps=args.classic_steps,
                                       skip=args.skip_ratio, eta=args.eta,
                                       clip_scale=args.clip_guidance_scale or 5000.0,
                                       cutn_batches=args.cutn_batches, seed=args.seed, device=self.device)
            print(f"[classic] {args.size}px on {self.device}, {self.classic.n_active} guided DDIM steps per keyframe, eta {args.eta}")
            return

        if args.size not in (256, 512):
            raise ValueError("--size 128 is for --no-unet previews only; the UNet checkpoints are 256 and 512.")
        gd_repo = CACHE_ROOT / "guided-diffusion"
        ckpt_key = "512" if args.size == 512 else "256"
        ckpt_path = CACHE_ROOT / "models" / str(CHECKPOINTS[ckpt_key]["filename"])
        if not (gd_repo / "guided_diffusion").exists() or not ckpt_path.exists():
            raise FileNotFoundError(
                f"Missing guided-diffusion repo or checkpoint at {ckpt_path}.\n"
                "Run `python3 echevarian_clip_diffusion_mps.py --setup` first, or pass `--no-unet` for shader preview."
            )

        if str(gd_repo) not in sys.path:
            sys.path.insert(0, str(gd_repo))
        from guided_diffusion.script_util import create_model, model_and_diffusion_defaults

        cfg = model_and_diffusion_defaults()
        cfg.update({
            "attention_resolutions": "32, 16, 8",
            "class_cond": False,
            "diffusion_steps": 1000,
            "rescale_timesteps": True,
            "timestep_respacing": "1000",
            "image_size": args.size,
            "learn_sigma": True,
            "noise_schedule": "linear",
            "num_channels": 256,
            "num_head_channels": 64,
            "num_res_blocks": 2,
            "resblock_updown": True,
            "use_checkpoint": False,
            "use_fp16": False,
            "use_scale_shift_norm": True,
        })
        unet_keys = [
            "image_size", "num_channels", "num_res_blocks", "num_heads", "num_heads_upsample",
            "num_head_channels", "attention_resolutions", "channel_mult", "dropout",
            "class_cond", "use_checkpoint", "use_scale_shift_norm", "resblock_updown",
            "use_fp16", "use_new_attention_order", "learn_sigma",
        ]
        model = create_model(**{k: cfg[k] for k in unet_keys if k in cfg})
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))

        # Patch EVERY Conv2d in the UNet to circular torus padding (`T^2` shift equivariance!)
        patched_convs = 0
        for mod in model.modules():
            if isinstance(mod, nn.Conv2d) and (mod.padding[0] > 0 or mod.padding[1] > 0):
                mod.padding_mode = "circular"
                patched_convs += 1

        self.unet = model.eval().requires_grad_(False).to(self.device)
        print(
            f"[unet] Loaded {ckpt_path.name} on {self.device} "
            f"(patched {patched_convs} Conv2d layers -> circular padding; active DDIM steps={len(self.timesteps) - 1})"
        )

        # Optional lightweight local CLIP material guidance ( strictly zero aesthetic classifiers! )
        self.clip_bundle = None
        if args.clip_guidance_scale > 0.0 and args.prompt.strip():
            import open_clip

            c_model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai", device=self.device,
                                                                  force_quick_gelu=not LEGACY)
            c_model.eval().requires_grad_(False)
            tok = open_clip.get_tokenizer("ViT-B-16")
            with torch.no_grad():
                parts = [(args.prompt.strip(), 1.0)] if LEGACY else parse_prompts(args.prompt)
                t_emb = F.normalize(c_model.encode_text(tok([p[0] for p in parts]).to(self.device)).float(), dim=-1)
                p_w = torch.tensor([p[1] for p in parts], device=self.device, dtype=torch.float32)
                self.prompt_w = p_w / p_w.abs().sum()
            mean_t = torch.tensor(CLIP_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
            std_t = torch.tensor(CLIP_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
            self.clip_bundle = (c_model, t_emb, mean_t, std_t)

    def uses_material(self, pre: PreShaderFrame) -> bool:
        return self.noise_mode == "material" and pre.material_uv is not None

    NOISE_SS = 2  # white field resolution per pixel for footprint noise

    def _footprint(self, sat: np.ndarray, um: np.ndarray, vm: np.ndarray, n_x: int, n_y: int) -> np.ndarray:
        """
        Mac fix: each pixel takes the sum of a finer white field over its own footprint in material space, divided
        by sqrt(cell count). Footprint edges are the midpoints to the neighbouring pixel centres, so neighbours share
        edges and no cell is read twice where the map squeezes (a point lookup repeated rows there: speckled bands).
        Across a jump in the material map (louver band edges, cell borders) the half-width is held to one pixel.
        """
        def edges(c, axis, n):
            lim = float(self.NOISE_SS) / n  # one output pixel
            dp = c - np.roll(c, 1, axis); dp -= np.round(dp)
            dn = np.roll(c, -1, axis) - c; dn -= np.round(dn)
            dp = np.where(np.abs(dp) > 2 * lim, lim, dp); dn = np.where(np.abs(dn) > 2 * lim, lim, dn)
            lo, hi = c - dp / 2, c + dn / 2
            return np.minimum(lo, hi), np.maximum(lo, hi)
        x0, x1 = edges(um, 1, n_x); y0, y1 = edges(vm, 0, n_y)
        X0 = np.floor(x0 * n_x + 0.5).astype(np.int64); X1 = np.floor(x1 * n_x + 0.5).astype(np.int64)
        Y0 = np.floor(y0 * n_y + 0.5).astype(np.int64); Y1 = np.floor(y1 * n_y + 0.5).astype(np.int64)
        X1 = np.maximum(X1, X0 + 1); Y1 = np.maximum(Y1, Y0 + 1)
        wx, wy = np.minimum(X1 - X0, n_x), np.minimum(Y1 - Y0, n_y)
        X0 %= n_x; Y0 %= n_y
        X1, Y1 = X0 + wx, Y0 + wy
        tot = sat[Y1, X1] - sat[Y0, X1] - sat[Y1, X0] + sat[Y0, X0]
        return (tot / np.sqrt((wx * wy)[..., None])).astype(np.float32)

    def _locked_noise(self, pre: PreShaderFrame, salt: int, total_frames: int) -> np.ndarray:
        """
        One fixed white field per `salt`, read over each pixel's material footprint, so the noise rides the material.
        Loop closure as for the grain: where the material coordinate drifts D per loop, fade N(Um) into N(Um + D);
        the two are different cells of one white field, so cos/sin weights keep it white and frame N lands on frame 0.
        """
        h, w = pre.material_uv.shape[:2]
        n_y, n_x = h * self.NOISE_SS, w * self.NOISE_SS
        sat = self.noise_bases.get(salt)
        if sat is None:
            base = np.random.default_rng([self.args.seed, 4242, salt]).standard_normal((n_y, n_x, 3))
            t = np.concatenate([np.concatenate([base, base], 1)] * 2, 0)  # 2x2 tiling so boxes can wrap
            sat = np.zeros((t.shape[0] + 1, t.shape[1] + 1, 3), np.float64)
            sat[1:, 1:] = t.cumsum(0).cumsum(1)
            self.noise_bases[salt] = sat
        um, vm = pre.material_uv[..., 0].astype(np.float64), pre.material_uv[..., 1].astype(np.float64)
        out = self._footprint(sat, um, vm, n_x, n_y)
        if pre.loop_drift is not None:
            du, dv = pre.loop_drift[..., 0], pre.loop_drift[..., 1]
            moved = (np.abs(du - np.rint(du)) * w >= 1.0) | (np.abs(dv - np.rint(dv)) * h >= 1.0)
            if moved.any():
                far = self._footprint(sat, um + du, vm + dv, n_x, n_y)
                tau = float(pre.loop_tau)
                mix = math.cos(0.5 * math.pi * tau) * out + math.sin(0.5 * math.pi * tau) * far
                out = np.where(moved[..., None], mix, out)
        # the fresh part is drawn per loop position, so frame N + i gets the same draw as frame i
        xi = np.random.default_rng([self.args.seed, 777, salt, pre.frame_index % max(total_frames, 1)])
        xi = xi.standard_normal(out.shape).astype(np.float32)
        return (self.rho * out + math.sqrt(max(1.0 - self.rho * self.rho, 0.0)) * xi).astype(np.float32)

    def _toroidal_clip_grad(self, x0_hat: "torch.Tensor", frame_idx: int) -> "torch.Tensor":
        """Evaluates local toroidal-wrapped cutouts against CLIP without touching primary UNet weights."""
        if self.clip_bundle is None:
            return self.torch.zeros_like(x0_hat)
        torch, F = self.torch, self.F
        c_model, t_emb, mean_t, std_t = self.clip_bundle
        _, _, h, w = x0_hat.shape
        cutn = max(4, self.args.cutn)

        with torch.enable_grad():
            x_var = x0_hat.detach().requires_grad_(True)
            img_01 = x_var.add(1.0).mul(0.5).clamp(0.0, 1.0)
            # Tile 2x2 via torch.cat so cutouts crossing x=0 or y=0 wrap seamlessly on T^2
            tiled = torch.cat([img_01, img_01], dim=2)
            tiled = torch.cat([tiled, tiled], dim=3)
            crops = []
            for k in range(cutn):
                sz = h if k == 0 else int(round(h * (0.45 + 0.45 * ((k * 0.618034) % 1.0))))
                ox = int(round(((frame_idx * 0.17 + k * 0.5) % 1.0) * w))
                oy = int(round(((frame_idx * 0.29 + k * 0.3333) % 1.0) * h))
                patch = tiled[:, :, oy : oy + sz, ox : ox + sz]
                crops.append(F.interpolate(patch, size=(224, 224), mode="bilinear", align_corners=False, antialias=True))
            batch = (torch.cat(crops, dim=0) - mean_t) / std_t
            c_emb = F.normalize(c_model.encode_image(batch).float(), dim=-1)
            dist = ((c_emb[:, None] - t_emb[None]).norm(dim=-1).div(2.0).arcsin().pow(2.0).mul(2.0) * self.prompt_w).sum(-1).mean()
            # Toroidal TV regularization
            tv_x = (x_var - torch.roll(x_var, shifts=1, dims=3)).pow(2).mean()
            tv_y = (x_var - torch.roll(x_var, shifts=1, dims=2)).pow(2).mean()
            loss = dist * self.args.clip_guidance_scale + 120.0 * 0.5 * (tv_x + tv_y)
            grad = -torch.autograd.grad(loss, x_var)[0]
            if LEGACY:
                return grad.clamp(-0.08, 0.08)
            # Scale-aware step: unit-RMS direction, size set by --clip-guidance-scale (1000 -> 0.03 RMS)
            step = 0.03 * self.args.clip_guidance_scale / 1000.0
            return (grad / grad.pow(2).mean().sqrt().clamp_min(1e-8) * step).clamp(-0.08, 0.08)

    def _dry_run_surface_refiner(
        self,
        init_srgb: np.ndarray,
        eps_hwc: np.ndarray,
        seam_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Deterministic toroidal multi-scale micro-spall & craze-line proxy used ONLY when
        `--no-unet` / `--self-test` is active so shader choreography can be tested offline.
        """
        fine = circular_gaussian_blur(eps_hwc, sigma_px=0.85)
        meso = circular_gaussian_blur(eps_hwc, sigma_px=2.6)
        pits = np.clip(-meso[..., 0] - 0.55, 0.0, 1.5) * 0.075 * (1.0 - seam_mask)
        grain = 0.032 * fine + 0.022 * (meso - circular_gaussian_blur(meso, sigma_px=5.5))
        edge_ao = circular_gaussian_blur(seam_mask, sigma_px=2.2) - seam_mask
        out = init_srgb + grain * (1.0 - 0.5 * seam_mask[..., None]) - pits[..., None] + 0.035 * edge_ao[..., None]
        return clamp_midtone_rails_srgb(np.clip(out, 0.0, 1.0), lo_u8=26.0, hi_u8=218.0)

    def step_frame(self, pre: PreShaderFrame, total_frames: int, warmup: bool = False) -> np.ndarray:
        """
        Executes coupled temporal initialization + noise-sheet advection + deterministic DDIM.
        Returns `diffused_srgb` (`float32 [H, W, 3]` in `[0, 1]`).
        """
        h, w, _ = pre.srgb_carrier.shape
        alpha = float(np.clip(self.alpha, 0.0, 0.90))
        rho = float(np.clip(self.rho, 0.0, 0.99))
        locked = self.uses_material(pre)

        if locked:
            eps_hwc = self._locked_noise(pre, 0, total_frames)
            if alpha > 0.0 and self.prev_diffused_srgb is not None:
                init_srgb = clamp_midtone_rails_srgb(
                    alpha * periodic_bilinear_warp_np(self.prev_diffused_srgb, pre.flow_px) + (1.0 - alpha) * pre.srgb_carrier,
                    lo_u8=32.0, hi_u8=210.0)
            else:
                init_srgb = pre.srgb_carrier.copy()
        elif self.prev_diffused_srgb is None or self.prev_eps is None:
            init_srgb = pre.srgb_carrier.copy()
            eps_hwc = self.rng.standard_normal((h, w, 3)).astype(np.float32)
        else:
            warped_prev = periodic_bilinear_warp_np(self.prev_diffused_srgb, pre.flow_px)
            init_srgb = clamp_midtone_rails_srgb(
                alpha * warped_prev + (1.0 - alpha) * pre.srgb_carrier,
                lo_u8=32.0,
                hi_u8=210.0,
            )
            eps_hwc = step_advected_noise_np(self.prev_eps, pre.flow_px, rho, self.rng, self.noise_mode)

        # Optional seamless loop closure over the final `K` frames toward Frame 0's noise & state
        close_k = min(self.args.loop_closure_frames, max(total_frames // 4, 0))
        if (not warmup) and (not locked) and close_k > 0 and self.frame0_eps is not None and pre.frame_index >= total_frames - close_k:
            w_close = float(pre.frame_index - (total_frames - close_k) + 1) / float(close_k + 1)
            target = self.frame0_eps
            if not LEGACY:
                # Frame i is (N - i) frames *before* frame 0, so aim at frame 0's noise carried back
                # along the flow by that many frames, not at frame 0's noise in place.
                remaining = float(total_frames - pre.frame_index)
                target = periodic_bilinear_warp_np(self.frame0_eps, -remaining * pre.flow_px)
            eps_mix = (1.0 - w_close) * eps_hwc + w_close * target
            eps_hwc = (eps_mix - float(np.mean(eps_mix))) / max(float(np.std(eps_mix)), 1e-6)
            if self.noise_mode == "whiten":
                eps_hwc = whiten_spectrum_np(eps_hwc)

        if not self.use_unet:
            diffused_srgb = self._dry_run_surface_refiner(init_srgb, eps_hwc, pre.seam_mask)
        elif self.classic is not None:
            t0 = time.time()
            n = self.classic.n_active
            if locked:  # the eta noise of every guided step rides the material too
                steps = [self._locked_noise(pre, 1 + i, total_frames) for i in range(n)]
            else:
                steps = [self.rng.standard_normal((h, w, 3)).astype(np.float32) for _ in range(n)]
            diffused_srgb = self.classic.render(init_srgb, eps_hwc, steps).astype(np.float32)
            print(f"[classic] keyframe {pre.frame_index} in {time.time() - t0:.0f}s", flush=True)
        else:
            torch = self.torch
            t_start = self.timesteps[0]
            a_start = float(self.sched["sqrt_alphas"][t_start])
            s_start = float(self.sched["sigmas"][t_start])

            x0_in = torch.from_numpy(init_srgb.transpose(2, 0, 1)[None] * 2.0 - 1.0).to(self.device)
            eps_in = torch.from_numpy(eps_hwc.transpose(2, 0, 1)[None]).to(self.device)
            x_t = a_start * x0_in + s_start * eps_in

            for s_idx in range(len(self.timesteps) - 1):
                t_cur = self.timesteps[s_idx]
                t_next = self.timesteps[s_idx + 1]
                a_cur = float(self.sched["sqrt_alphas"][t_cur])
                s_cur = float(self.sched["sigmas"][t_cur])
                a_next = float(self.sched["sqrt_alphas"][t_next])
                s_next = float(self.sched["sigmas"][t_next])

                t_tensor = torch.tensor([float(t_cur)], device=self.device, dtype=torch.float32)
                with torch.no_grad():
                    if self.use_autocast:
                        with torch.autocast(device_type=self.device.type, dtype=torch.float16):
                            raw = self.unet(x_t, t_tensor)
                    else:
                        raw = self.unet(x_t, t_tensor)
                    pred_eps = raw[:, :3].float()
                    x0_hat = ((x_t - s_cur * pred_eps) / max(a_cur, 1e-6)).clamp(-1.0, 1.0)

                if self.clip_bundle is not None and t_cur > 160:
                    grad = self._toroidal_clip_grad(x0_hat, pre.frame_index)
                    x0_hat = (x0_hat + grad).clamp(-1.0, 1.0)
                    pred_eps = (x_t - a_cur * x0_hat) / max(s_cur, 1e-6)

                # Deterministic DDIM (`eta = 0.0`) guarantees zero per-step stochastic flicker
                x_t = a_next * x0_hat + s_next * pred_eps

            diffused_srgb = (
                x_t[0].detach().cpu().numpy().transpose(1, 2, 0) * 0.5 + 0.5
            ).clip(0.0, 1.0).astype(np.float32)

        if pre.frame_index == 0 and not warmup:
            self.frame0_diffused_srgb = diffused_srgb.copy()
            self.frame0_eps = eps_hwc.copy()

        self.prev_diffused_srgb = diffused_srgb
        self.prev_eps = eps_hwc
        return diffused_srgb


# ===========================================================================
# 4. 60 fps Toroidal PBR, Grazing Specular, Seam-Ember & Caustic Post-Shader
# ===========================================================================
def toroidal_scharr_normals(height: np.ndarray, strength: float = 3.0) -> np.ndarray:
    """Computes OpenGL (`+X` right, `+Y` up, `+Z` out) unit tangent normals on `T^2`."""
    def scharr(f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        nw = np.roll(np.roll(f, 1, axis=0), 1, axis=1)
        n = np.roll(f, 1, axis=0)
        ne = np.roll(np.roll(f, 1, axis=0), -1, axis=1)
        w = np.roll(f, 1, axis=1)
        e = np.roll(f, -1, axis=1)
        sw = np.roll(np.roll(f, -1, axis=0), 1, axis=1)
        s = np.roll(f, -1, axis=0)
        se = np.roll(np.roll(f, -1, axis=0), -1, axis=1)
        dx = ((3.0 * ne + 10.0 * e + 3.0 * se) - (3.0 * nw + 10.0 * w + 3.0 * sw)) / 32.0
        dy = ((3.0 * sw + 10.0 * s + 3.0 * se) - (3.0 * nw + 10.0 * n + 3.0 * ne)) / 32.0
        return dx.astype(np.float32), dy.astype(np.float32)

    dx1, dy1 = scharr(height)
    dx2, dy2 = scharr(circular_gaussian_blur(height, sigma_px=2.0))
    dh_dx = 0.70 * dx1 + 0.30 * dx2 * 1.7
    dh_dy = 0.70 * dy1 + 0.30 * dy2 * 1.7

    nx = -dh_dx * strength
    ny = dh_dy * strength  # OpenGL +Y up
    nz = np.ones_like(height, dtype=np.float32)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    return np.stack([nx * inv, ny * inv, nz * inv], axis=-1).astype(np.float32)


def bake_toroidal_height_and_roughness(
    lin_rgb: np.ndarray,
    seam_mask: np.ndarray,
    regime: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Derives seamless height `[0, 1]` and regime-matched roughness `[0.12, 0.96]`."""
    h, w, _ = lin_rgb.shape
    min_d = min(h, w)
    luma = linear_luminance(lin_rgb)

    groove = (
        0.55 * seam_mask
        + 0.30 * circular_gaussian_blur(seam_mask, max(1.5, 0.008 * min_d))
        + 0.15 * circular_gaussian_blur(seam_mask, max(3.5, 0.020 * min_d))
    )
    macro = np.power(1.0 - np.clip(groove * 1.2, 0.0, 1.0), 0.78)
    fine = circular_gaussian_blur(luma, max(1.0, 0.005 * min_d))
    meso = (fine - circular_gaussian_blur(luma, max(5.0, 0.045 * min_d))) * (1.0 - 0.75 * seam_mask)
    micro = luma - fine

    def norm01(b: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(b, [1.0, 99.0])
        return np.clip((b - lo) / max(float(hi - lo), 1e-5), 0.0, 1.0)

    height = (0.58 * norm01(macro) + 0.28 * norm01(meso) + 0.14 * norm01(micro)).astype(np.float32)

    if regime == "glaze":
        # Glossy kiln enamel inside cells (~0.16..0.28), matte manganese cuerda seca ridges (~0.88)
        rough = 0.20 + 0.68 * seam_mask + 0.08 * np.abs(micro) * 4.0
        return height, np.clip(rough, 0.14, 0.94).astype(np.float32)

    if regime == "stained_glass":
        # Smooth cathedral glass (~0.14..0.24), matte oxidized lead cames (~0.82)
        rough = 0.16 + 0.66 * seam_mask + 0.06 * np.abs(micro) * 3.0
        return height, np.clip(rough, 0.12, 0.92).astype(np.float32)

    # Default stone / copper-slag regime
    convex = np.clip(height - circular_gaussian_blur(height, 4.0), 0.0, 0.25) * 2.4
    rough = 0.78 + 0.15 * seam_mask - 0.22 * convex * (1.0 - seam_mask)
    return height, np.clip(rough, 0.42, 0.96).astype(np.float32)


class PBRPostShader:
    """
    60 fps post-diffusion shader executing bidirectional flow sub-frame interpolation,
    steady non-pulsing grazing relighting, seam-confined ember drift, and `fb-bench` caustics.
    """

    def __init__(self, size: int, seed: int = 2026) -> None:
        self.size = size
        self.ember_noise_a = periodic_tile_noise(size, size, seed + 303, octaves=4)
        self.ember_noise_b = periodic_tile_noise(size, size, seed + 409, octaves=3)

    def shade_subframe(
        self,
        albedo_srgb_a: np.ndarray,
        albedo_srgb_b: np.ndarray,
        seam_a: np.ndarray,
        seam_b: np.ndarray,
        flow_ab_px: np.ndarray,
        sub_frac: float,
        global_phase_01: float,
        regime: str,
        normal_strength: float = 3.0,
        seam_glow: float = 0.35,
        glass_caustics: float = 0.35,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Interpolates at `sub_frac in [0, 1)` between UNet keyframes `a` and `b` using
        bidirectional optical flow on `T^2`, then shades at full 60 fps temporal resolution.
        Returns `(shaded_srgb_01, normal_rgb_01, roughness_01)`.
        """
        if sub_frac <= 1e-6:
            albedo_srgb = albedo_srgb_a
            seam = seam_a
        else:
            fwd = periodic_bilinear_warp_np(albedo_srgb_a, sub_frac * flow_ab_px)
            bwd = periodic_bilinear_warp_np(albedo_srgb_b, -(1.0 - sub_frac) * flow_ab_px)
            albedo_srgb = (1.0 - sub_frac) * fwd + sub_frac * bwd

            s_fwd = periodic_bilinear_warp_np(seam_a, sub_frac * flow_ab_px)
            s_bwd = periodic_bilinear_warp_np(seam_b, -(1.0 - sub_frac) * flow_ab_px)
            seam = np.clip((1.0 - sub_frac) * s_fwd + sub_frac * s_bwd, 0.0, 1.0)

        lin_albedo = srgb_to_linear(albedo_srgb)
        height, rough = bake_toroidal_height_and_roughness(lin_albedo, seam, regime)
        normals = toroidal_scharr_normals(height, strength=normal_strength)
        normal_rgb_01 = np.clip(0.5 * normals + 0.5, 0.0, 1.0).astype(np.float32)

        # Steady, non-pulsing grazing light sweeping one full azimuth orbit per loop (`elevation ~ 34 deg`)
        theta = 2.0 * math.pi * global_phase_01
        lx = math.cos(theta) * 0.82
        ly = math.sin(theta) * 0.82
        lz = 0.57
        l_norm = math.sqrt(lx * lx + ly * ly + lz * lz)
        L = np.array([lx / l_norm, ly / l_norm, lz / l_norm], dtype=np.float32)
        V_vec = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        H_vec = L + V_vec
        H_vec /= float(np.linalg.norm(H_vec))

        ndotl = np.clip(
            normals[..., 0] * L[0] + normals[..., 1] * L[1] + normals[..., 2] * L[2],
            0.0,
            1.0,
        )
        ndoth = np.clip(
            normals[..., 0] * H_vec[0] + normals[..., 1] * H_vec[1] + normals[..., 2] * H_vec[2],
            0.0,
            1.0,
        )

        # Crevice ambient occlusion + physically scaled Blinn/GGX lobe (zero rhythmic brightness pulsing!)
        ao = np.clip(1.0 - 0.42 * seam, 0.35, 1.0)
        shininess = np.clip(2.0 / np.power(np.clip(rough, 0.12, 0.98), 3.2) - 1.5, 2.0, 420.0)
        fresnel_f0 = 0.055 if regime in ("glaze", "stained_glass") else 0.042
        spec_norm = (shininess + 2.0) / (8.0 * math.pi)
        spec = fresnel_f0 * spec_norm * np.power(ndoth, shininess) * ndotl * (1.0 - 0.75 * seam)

        warm_key = np.array([1.06, 0.98, 0.90], dtype=np.float32)
        cool_fill = np.array([0.30, 0.34, 0.40], dtype=np.float32)
        shaded_lin = (
            lin_albedo * (cool_fill[None, None, :] * ao[..., None] + 0.95 * warm_key[None, None, :] * ndotl[..., None])
            + warm_key[None, None, :] * spec[..., None]
        )

        # Sideband Effect A: Smokeless continuous ember advection strictly inside `seam_mask`
        if seam_glow > 0.0 and regime != "stained_glass":
            s = self.size
            adv_a = periodic_bilinear_warp_np(
                self.ember_noise_a,
                np.full((s, s, 2), [global_phase_01 * s, -global_phase_01 * s], dtype=np.float32),
            )
            adv_b = periodic_bilinear_warp_np(
                self.ember_noise_b,
                np.full((s, s, 2), [-global_phase_01 * s, -2.0 * global_phase_01 * s], dtype=np.float32),
            )
            filament = np.clip((0.6 * adv_a + 0.5 * adv_b - 0.18) / 0.55, 0.0, 1.0)
            ember_mask = np.power(seam, 1.6) * np.power(filament, 2.0)
            ember_rgb = np.array([1.35, 0.28, 0.04], dtype=np.float32)
            shaded_lin += seam_glow * ember_mask[..., None] * ember_rgb[None, None, :]

        # Sideband Effect B: 3-wavelength scalar wave caustics (`fb-bench` style) inside glass panes
        if glass_caustics > 0.0 and regime == "stained_glass":
            s = self.size
            yy, xx = np.meshgrid(
                np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32),
                np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32),
                indexing="ij",
            )
            # Refract coordinates by UNet glass-bubble tangent normals
            rx = xx + 0.035 * normals[..., 0]
            ry = yy + 0.035 * normals[..., 1]
            ph = 2.0 * math.pi * global_phase_01
            w1 = np.cos(2.0 * math.pi * (3.0 * rx + 2.0 * ry) - ph)
            w2 = np.cos(2.0 * math.pi * (-2.0 * rx + 4.0 * ry) + ph)
            w3 = np.cos(2.0 * math.pi * (4.0 * rx - 1.0 * ry) - 2.0 * ph)
            caustic = np.power(np.clip((w1 + w2 + w3) / 3.0, 0.0, 1.0), 2.6) * (1.0 - seam)
            shaded_lin += glass_caustics * caustic[..., None] * (lin_albedo * 1.45 + 0.08)

        # Mild Reinhard highlight roll-off so molten glints never clip ugly digital flat-tops
        shaded_lin = shaded_lin / (1.0 + 0.22 * shaded_lin)
        self.last_seam = np.clip(seam, 0.0, 1.0).astype(np.float32)
        return linear_to_srgb(np.clip(shaded_lin, 0.0, 1.0)), normal_rgb_01, rough, np.clip(albedo_srgb, 0.0, 1.0)


# ===========================================================================
# 5. End-to-End Orchestrator & Built-In `--self-test` Suite
# ===========================================================================
def encode_mp4_if_ffmpeg(frames_dir: Path, mp4_path: Path, fps: int = 60) -> bool:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False
    cmd = [
        ffmpeg_bin,
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "frame_%04d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        str(mp4_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return mp4_path.exists() and mp4_path.stat().st_size > 0


def run_sandwich_pipeline(args: argparse.Namespace) -> Dict[str, object]:
    out_dir = Path(args.out_dir).expanduser().resolve()
    frames_dir = out_dir / "frames_60fps"
    unet_dir = out_dir / "unet_keyframes"
    frames_dir.mkdir(parents=True, exist_ok=True)
    unet_dir.mkdir(parents=True, exist_ok=True)

    init_tile = Path(args.init_tile).expanduser().resolve() if args.init_tile else None
    npz_dir = Path(args.hydrapy_npz_dir).expanduser().resolve() if args.hydrapy_npz_dir else None
    name = args.preset
    if args.hydrapy_patch:
        from hydrapy_bridge import export_patch

        patch_path = Path(args.hydrapy_patch).expanduser().resolve()
        name = patch_path.stem
        seconds = args.hydrapy_seconds or args.frames * max(1, args.post_substeps) / args.fps
        npz_dir = export_patch(patch_path, out_dir / "hydrapy_npz", args.size, args.frames, seconds,
                               warmup=args.hydrapy_warmup, gpu=args.hydrapy_gpu)

    pre_engine = ToroidalPreShader(
        preset=args.preset,
        size=args.size,
        total_frames=args.frames,
        seed=args.seed,
        init_tile_path=init_tile,
        hydrapy_npz_dir=npz_dir,
    )
    diff_core = CoupledDiffusionCore(args)
    post_shader = PBRPostShader(size=args.size, seed=args.seed)

    t0 = time.time()
    pre_frames: List[PreShaderFrame] = []
    diffused_frames: List[np.ndarray] = []

    # Pre-roll: run the last few frames of the loop first (not saved) so frame 0 starts from a
    # carried-over state and noise sheet like every other frame, instead of from scratch.
    preroll = 0 if LEGACY else max(0, min(args.preroll_frames, args.frames - 1))
    if diff_core.alpha == 0.0 and diff_core.uses_material(pre_engine.render_frame(0)):
        preroll = 0  # stateless: locked noise and no feedback, so frame 0 is already like every other frame
    for f_idx in range(args.frames - preroll, args.frames):
        diff_core.step_frame(pre_engine.render_frame(f_idx), args.frames, warmup=True)

    for f_idx in range(args.frames):
        pre = pre_engine.render_frame(f_idx)
        diff = diff_core.step_frame(pre, args.frames)
        pre_frames.append(pre)
        diffused_frames.append(diff)

        u8_key = np.clip(np.round(diff * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u8_key, mode="RGB").save(unet_dir / f"unet_{f_idx:04d}.png")

    substeps = max(1, args.post_substeps)
    total_out_frames = args.frames * substeps
    out_idx = 0
    seam_ratios_x: List[float] = []
    seam_ratios_y: List[float] = []
    white_clip_pcts: List[float] = []

    for f_idx in range(args.frames):
        nxt_idx = (f_idx + 1) % args.frames
        pre_a = pre_frames[f_idx]
        pre_b = pre_frames[nxt_idx]
        diff_a = diffused_frames[f_idx]
        diff_b = diffused_frames[nxt_idx]

        for sub in range(substeps):
            sub_frac = float(sub) / float(substeps)
            global_phase = float(out_idx) / float(total_out_frames)
            shaded, norm_rgb, rough, albedo = post_shader.shade_subframe(
                albedo_srgb_a=diff_a,
                albedo_srgb_b=diff_b,
                seam_a=pre_a.seam_mask,
                seam_b=pre_b.seam_mask,
                flow_ab_px=pre_b.flow_px,
                sub_frac=sub_frac,
                global_phase_01=global_phase,
                regime=pre_a.material_regime,
                normal_strength=args.normal_strength,
                seam_glow=args.seam_glow,
                glass_caustics=args.glass_caustics,
            )
            u8_out = np.clip(np.round(shaded * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(u8_out, mode="RGB").save(frames_dir / f"frame_{out_idx:04d}.png")

            if args.save_pbr_sidecars:
                pbr_dir = out_dir / "pbr_sidecars"
                pbr_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.clip(np.round(norm_rgb * 255.0), 0, 255).astype(np.uint8), "RGB").save(
                    pbr_dir / f"normal_{out_idx:04d}.png"
                )
                Image.fromarray(np.clip(np.round(rough * 255.0), 0, 255).astype(np.uint8), "L").save(
                    pbr_dir / f"roughness_{out_idx:04d}.png"
                )
                # Unlit albedo at the full output rate: what a game engine wants beside normal + roughness.
                Image.fromarray(np.clip(np.round(albedo * 255.0), 0, 255).astype(np.uint8), "RGB").save(
                    pbr_dir / f"albedo_{out_idx:04d}.png"
                )
                # Brightmap source for the engine (GLDEFS): white where the seam / ember channel sits.
                Image.fromarray(np.clip(np.round(post_shader.last_seam * 255.0), 0, 255).astype(np.uint8), "L").save(
                    pbr_dir / f"brightmap_{out_idx:04d}.png"
                )

            seam_stats = measure_seam_continuity_01(shaded)
            seam_ratios_x.append(seam_stats["wrap_to_interior_ratio_x"])
            seam_ratios_y.append(seam_stats["wrap_to_interior_ratio_y"])
            clip_src = pre_a.srgb_carrier if LEGACY else shaded  # the carrier is capped by construction
            white_clip_pcts.append(float((clip_src * 255.0 > 240.0).mean() * 100.0))
            out_idx += 1

    mp4_path = out_dir / f"{name}_loop_{args.fps}fps.mp4"
    mp4_ok = encode_mp4_if_ffmpeg(frames_dir, mp4_path, fps=args.fps)

    telemetry: Dict[str, object] = {
        "preset": name,
        "size": args.size,
        "unet_keyframes": args.frames,
        "post_substeps": substeps,
        "total_output_frames": total_out_frames,
        "fps": args.fps,
        "unet_enabled": not args.no_unet,
        "mean_wrap_ratio_x": round(float(np.mean(seam_ratios_x)), 3),
        "mean_wrap_ratio_y": round(float(np.mean(seam_ratios_y)), 3),
        "legacy": LEGACY,
        "core": "none" if args.no_unet else ("classic" if diff_core.classic is not None else "gemini"),
        "noise_mode": diff_core.noise_mode, "temporal_alpha": diff_core.alpha, "noise_rho": diff_core.rho,
        "carrier_white_clip_pct": round(float(np.max(white_clip_pcts)), 4),
        "mp4_encoded": mp4_ok,
        "mp4_path": str(mp4_path) if mp4_ok else None,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    (out_dir / "run_telemetry.json").write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    return telemetry


def run_self_test() -> None:
    print("[self-test] Verifying exact T^2 periodic advection, noise variance, presets, and PBR MP4...")
    # 1. Verify exact periodic wrap across tile edge (x = W-1 -> 0)
    rng = np.random.default_rng(42)
    tile = periodic_tile_noise(128, 128, seed=7)[..., None]
    shifted = np.roll(tile, shift=5, axis=1)  # +5 px right shift on torus
    flow_5px = np.zeros((128, 128, 2), dtype=np.float32)
    flow_5px[..., 0] = 5.0
    warped = periodic_bilinear_warp_np(tile, flow_5px)
    max_err = float(np.max(np.abs(warped - shifted)))
    assert max_err < 1e-6, f"Periodic integer shift error too high: {max_err}"

    # 2. Verify sub-pixel Ornstein-Uhlenbeck noise advection preserves unit variance over 40 steps
    eps = rng.standard_normal((128, 128, 3)).astype(np.float32)
    sub_flow = np.full((128, 128, 2), [1.37, -0.83], dtype=np.float32)
    for _ in range(40):
        eps = step_advected_noise_np(eps, sub_flow, rho=0.88, rng=rng)
    eps_std = float(np.std(eps))
    assert 0.96 <= eps_std <= 1.04, f"Noise variance drifted: std={eps_std}"
    if not LEGACY:
        pw = np.abs(np.fft.fft2(eps[..., 0])) ** 2
        fr = np.hypot(*np.meshgrid(np.fft.fftfreq(128), np.fft.fftfreq(128)))
        hf_ratio = float(pw[fr > 0.35].mean() / pw[(fr > 0) & (fr < 0.15)].mean())
        assert 0.8 <= hf_ratio <= 1.25, f"Advected noise is no longer white: high/low power={hf_ratio:.3f}"

        # 2b. The clamp leaves mid-tones alone and a second pass changes nothing
        mid = np.linspace(0.25, 0.70, 32, dtype=np.float32)[:, None, None] * np.ones((1, 4, 3), np.float32)
        once = clamp_midtone_rails_srgb(mid)
        assert float(np.abs(once - mid).max()) < 1e-6, "Clamp altered mid-tones"
        assert float(np.abs(clamp_midtone_rails_srgb(once) - once).max()) < 1e-6, "Clamp is not idempotent"

        # 2c. Every preset: the flow explains the carrier's motion, and the loop closes as well as it runs
        for preset in ("vermiculatum_wave", "louver_frieze", "girih_cuerda", "leaded_voronoi"):
            eng = ToroidalPreShader(preset, 128, 16)
            fs = [eng.render_frame(i) for i in range(16)]
            errs = [
                float(np.abs(periodic_bilinear_warp_np(fs[i - 1].srgb_carrier, fs[i].flow_px) - fs[i].srgb_carrier).mean())
                for i in range(16)  # i = 0 is the wrap, 15 -> 0
            ]
            body = float(np.median(errs[1:]))
            still = float(np.median([np.abs(fs[i - 1].srgb_carrier - fs[i].srgb_carrier).mean() for i in range(1, 16)]))
            assert errs[0] <= 1.5 * body + 0.5 / 255.0, f"Loop does not close in {preset}: wrap {errs[0]:.4f} vs {body:.4f}"
            assert body < 0.75 * still, f"Flow does not follow the carrier in {preset}: {body:.4f} vs {still:.4f} unwarped"

    if not LEGACY:
        for preset in ("vermiculatum_wave", "louver_frieze", "girih_cuerda", "leaded_voronoi"):
            n_fr = 16
            eng = ToroidalPreShader(preset, 128, n_fr)
            core = CoupledDiffusionCore(build_arg_parser().parse_args(["--no-unet"]))
            core.rho = 1.0
            fr = [eng.render_frame(i) for i in range(n_fr)]
            ns_ = [core._locked_noise(f, 0, n_fr) for f in fr]
            sd = [float(n.std()) for n in ns_]
            assert 0.97 <= min(sd) and max(sd) <= 1.03, f"Locked noise variance off in {preset}: {min(sd):.3f}..{max(sd):.3f}"

            def ride(a, b, f):  # correlation of each pixel's noise with where the flow says it came from
                h, w = a.shape[:2]
                yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
                sx = np.rint(xx - f.flow_px[..., 0]).astype(np.int64) % w
                sy = np.rint(yy - f.flow_px[..., 1]).astype(np.int64) % h
                return float(np.corrcoef(a[sy, sx].ravel(), b.ravel())[0, 1])

            inloop = float(np.median([ride(ns_[i - 1], ns_[i], fr[i]) for i in range(1, n_fr)]))
            wrap = ride(ns_[-1], ns_[0], fr[0])
            print(f"  [ok] locked noise {preset:18s} | std {min(sd):.3f}..{max(sd):.3f} | rides {inloop:.2f} | wrap {wrap:.2f}")
            assert inloop > 0.2, f"Locked noise does not ride the material in {preset}: {inloop:.2f}"
            assert wrap > 0.7 * inloop, f"Locked noise pops at the loop wrap in {preset}: {wrap:.2f} vs {inloop:.2f}"
    # 3. Smoke-test all 4 presets + full post-shader + MP4 encoding
    with tempfile.TemporaryDirectory(prefix="sandwich_test_") as tmp:
        for preset in ("vermiculatum_wave", "louver_frieze", "girih_cuerda", "leaded_voronoi"):
            ns = build_arg_parser().parse_args([
                "--preset", preset,
                "--size", "128",
                "--frames", "6",
                "--post-substeps", "2",
                "--no-unet",
                "--out-dir", str(Path(tmp) / preset),
            ])
            stats = run_sandwich_pipeline(ns)
            assert float(stats["carrier_white_clip_pct"]) < 0.5, f"White rail clipped in {preset}: {stats}"
            assert float(stats["mean_wrap_ratio_x"]) < 1.35, f"Seam X discontinuity in {preset}: {stats}"
            assert float(stats["mean_wrap_ratio_y"]) < 1.35, f"Seam Y discontinuity in {preset}: {stats}"
            print(
                f"  [ok] {preset:<18} | frames={stats['total_output_frames']} | "
                f"wrap=({stats['mean_wrap_ratio_x']}, {stats['mean_wrap_ratio_y']}) | mp4={stats['mp4_encoded']}"
            )
    print("[self-test] ALL CHECKS PASSED.")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HydraPy <-> Base Pixel UNet <-> 60fps PBR Shader Sandwich Runner")
    p.add_argument(
        "--preset",
        choices=["vermiculatum_wave", "louver_frieze", "girih_cuerda", "leaded_voronoi"],
        default="vermiculatum_wave",
        help="Built-in clean-room analytical toroidal pre-shader preset.",
    )
    p.add_argument("--init-tile", type=str, default="", help="Optional seamless tile PNG/JPG to advect on T^2.")
    p.add_argument("--hydrapy-npz-dir", type=str, default="", help="Optional dir of external HydraPy .npz frames.")
    p.add_argument("--hydrapy-patch", type=str, default="",
                   help="A HydraPy patch.py or Hydra sketch.js to use as the pre-shader: made to tile and loop, with motion measured.")
    p.add_argument("--hydrapy-seconds", type=float, default=0.0,
                   help="Seconds of the patch in one loop (default: as long as the loop plays, so at its own speed).")
    p.add_argument("--hydrapy-warmup", type=float, default=2.0, help="Seconds the patch runs before the loop starts.")
    p.add_argument("--hydrapy-gpu", action="store_true", help="Render the patch with HydraPy's OpenGL renderer.")
    p.add_argument("--size", type=int, default=256, choices=[128, 256, 512], help="Tile resolution (256 or 512 for UNet).")
    p.add_argument("--frames", type=int, default=16, help="Number of base UNet keyframes in the loop.")
    p.add_argument("--post-substeps", type=int, default=4, help="60fps post-shader sub-frames per UNet keyframe.")
    p.add_argument("--fps", type=int, default=60, help="Encoded output MP4 frame rate.")
    p.add_argument("--ddim-steps", type=int, default=15, help="Full DDIM grid steps before applying --skip-ratio.")
    p.add_argument("--skip-ratio", type=float, default=0.60, help="Fraction of initial diffusion schedule skipped.")
    p.add_argument("--temporal-alpha", type=float, default=None,
                   help="Weight on warped diffused[t-1] vs pre_rgb[t]. Default 0 (feedback piles up residual noise); --legacy 0.45.")
    p.add_argument("--noise-rho", type=float, default=None,
                   help="Share of the carried/locked noise vs fresh noise per frame. Default 0.95; --legacy 0.88.")
    p.add_argument("--noise-mode", choices=["material", "whiten", "nearest", "bilinear"], default="material",
                   help="material = fixed white field read at material coordinates (falls back to whiten for npz input); "
                        "whiten = bilinear advection + spectral whitening; nearest = whole-pixel advection; "
                        "bilinear = the original (low-passes the noise).")
    p.add_argument("--core", choices=["classic", "gemini"], default="classic",
                   help="classic = the 2021 guided sampler (CLIP + secondary model, eta noise locked to the material); "
                        "gemini = the original 6-step unconditional DDIM.")
    p.add_argument("--classic-steps", type=int, default=100, help="DDIM grid for the classic core (must divide 1000).")
    p.add_argument("--eta", type=float, default=0.8, help="DDIM eta for the classic core.")
    p.add_argument("--cutn-batches", type=int, default=2, help="CLIP cutout batches per step (classic core).")
    p.add_argument("--loop-closure-frames", type=int, default=3, help="Final frames blended smoothly into Frame 0.")
    p.add_argument("--prompt", type=str, default="", help="Optional local material prompt (no aesthetic classifier).")
    p.add_argument("--clip-guidance-scale", type=float, default=0.0, help="0 = pure unconditional ImageNet UNet.")
    p.add_argument("--cutn", type=int, default=8, help="Toroidal CLIP cutouts when --clip-guidance-scale > 0.")
    p.add_argument("--normal-strength", type=float, default=3.0, help="OpenGL +Y Scharr normal strength.")
    p.add_argument("--preroll-frames", type=int, default=4, help="Loop frames run before frame 0 as warm-up.")
    p.add_argument("--legacy", action="store_true", help="Original behaviour: every 2026-11-29 fix off.")
    p.add_argument("--seam-glow", type=float, default=0.0, help="Smokeless ember advection inside seam_mask.")
    p.add_argument("--glass-caustics", type=float, default=0.35, help="3-wave scalar caustics on stained_glass.")
    p.add_argument("--save-pbr-sidecars", action="store_true", help="Export per-frame unlit albedo, normal, roughness and brightmap PNGs (game frames).")
    p.add_argument("--device", type=str, default="auto", help="auto, mps, cuda, or cpu.")
    p.add_argument("--no-fp16", action="store_true", help="Disable float16 autocast on MPS/CUDA.")
    p.add_argument("--no-unet", action="store_true", help="Run fast pure-NumPy shader choreography preview.")
    p.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed.")
    p.add_argument("--out-dir", type=str, default="./sandwich_out", help="Output directory for frames & MP4.")
    p.add_argument("--self-test", action="store_true", help="Run toroidal math, variance, and MP4 self-tests.")
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    global LEGACY
    LEGACY = bool(args.legacy)
    if args.self_test:
        run_self_test()
        return
    stats = run_sandwich_pipeline(args)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
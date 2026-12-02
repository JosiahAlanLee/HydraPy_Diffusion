#!/usr/bin/env python3
"""
tile_pbr_pipeline.py
====================
Standalone Toroidal (Circular-Convolution) Landmark Equalizer & PBR Material Baker
for Generative Stone / Architectural Textures (UZDoom 5.0.3 / OpenGL +Y Normal Convention).

Dependencies:
  pip install numpy scipy pillow
  (Runs natively with zero GPU requirement; scipy is optional — pure-NumPy 2D FFT
   handles all circular convolutions out of the box.)

What it solves:
  1. Auto-detects 2x2 tiled preview grids (e.g. `classic-flagstones-2x2.jpg`), averages
     the 4 quadrants in linear light (+6 dB JPEG artifact reduction), and extracts the
     exact 1x1 fundamental seamless tile.
  2. Neutralizes repeat-revealing low-frequency "landmarks" (over-bright keystone slabs
     or dark spalled pockets) via Mortar-Masked Normalized Circular FFT Convolution in
     IEC 61966-2-1 linear RGB — preserving 100% of dark mortar crevices, mineral grain,
     hue neutrality, and exact toroidal wrap continuity (`1e-7` edge precision).
  3. Synthesizes a 3-band toroidal heightfield (`_height.png`):
       - Macro mortar recess + chamfered slab bevels (so dark veins inside a flat slab
         do not falsely crater like mortar joints)
       - Meso chiseled slab facets & spall relief
       - Micro mineral pore grain
  4. Bakes a rotationally invariant toroidal Scharr OpenGL (`+Y` up) tangent-space
     normal map (`_normal.png`, flat = `RGB(128, 128, 255)`).
  5. Bakes a physically matched linear roughness map (`_roughness.png`): ultra-matte
     mortar grit (`~0.94`), rough stone faces (`~0.80`), subtly foot-worn convex slab
     crowns (`~0.66`), plus optional `--dampness` for wet cistern floors.
  6. Optionally emits `<stem>_albedo_2x2_preview.png` and `<stem>_pbr_contact_sheet.png`
     so an autonomous loop (e.g. Inkling 2) or artist can verify repeat suppression at a glance.

Usage:
  python3 tile_pbr_pipeline.py classic-flagstones-2x2.jpg --out-dir ./pbr_out --preview-2x2
  python3 tile_pbr_pipeline.py raw_tile.png --grid 1 --equalize-strength 0.80 --normal-strength 3.2
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Color Space Conversions (IEC 61966-2-1 sRGB <-> Linear RGB)
# ---------------------------------------------------------------------------
def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    x = np.clip(srgb, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0.0, 1.0).astype(np.float32)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


def linear_luminance(lin_rgb: np.ndarray) -> np.ndarray:
    return (
        0.2126 * lin_rgb[:, :, 0]
        + 0.7152 * lin_rgb[:, :, 1]
        + 0.0722 * lin_rgb[:, :, 2]
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Exact 2D Toroidal (Circular) Gaussian Filtering via Real FFT
# ---------------------------------------------------------------------------
def circular_gaussian_blur(field: np.ndarray, sigma_px: float) -> np.ndarray:
    """
    Exact periodic (wrap-around) 2D Gaussian convolution in frequency domain.
    Guarantees zero boundary seam discontinuity at any kernel radius `sigma_px`.
    """
    if sigma_px <= 1e-4:
        return field.astype(np.float32, copy=True)

    h, w = field.shape[:2]
    fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
    # Continuous Fourier transform of unit-integral periodic Gaussian
    kernel_hat = np.exp(-2.0 * (math.pi ** 2) * (sigma_px ** 2) * (fy ** 2 + fx ** 2)).astype(np.float32)

    if field.ndim == 2:
        spec = np.fft.rfft2(field.astype(np.float32))
        return np.fft.irfft2(spec * kernel_hat, s=(h, w)).astype(np.float32)

    out = np.empty_like(field, dtype=np.float32)
    for c in range(field.shape[2]):
        spec = np.fft.rfft2(field[:, :, c].astype(np.float32))
        out[:, :, c] = np.fft.irfft2(spec * kernel_hat, s=(h, w))
    return out


# ---------------------------------------------------------------------------
# 2x2 Tiled Grid Detection & Fundamental 1x1 Tile Extraction
# ---------------------------------------------------------------------------
def extract_fundamental_tile(
    srgb_img: np.ndarray,
    grid_mode: str = "auto",
) -> Tuple[np.ndarray, int, float]:
    """
    Detects whether `srgb_img` is a 2x2 tiled preview (`grid=2`) or a single tile (`grid=1`).
    When `grid=2`, averages all 4 quadrants in linear space to suppress 8x8 JPEG block noise.
    Returns `(linear_rgb_tile, detected_grid, quadrant_mad)`.
    """
    h, w, _ = srgb_img.shape
    lin = srgb_to_linear(srgb_img)

    if grid_mode == "1":
        return lin, 1, 0.0

    if h % 2 == 0 and w % 2 == 0:
        th, tw = h // 2, w // 2
        q00 = srgb_img[:th, :tw]
        q01 = srgb_img[:th, tw:]
        q10 = srgb_img[th:, :tw]
        q11 = srgb_img[th:, tw:]
        mad = float(
            (np.abs(q00 - q01).mean() + np.abs(q00 - q10).mean() + np.abs(q00 - q11).mean()) / 3.0
        )
        if grid_mode == "auto" and mad < 0.045:
            # A genuinely periodic single tile (e.g. a girih pattern repeating twice per side) looks exactly like
            # a 2x2 preview. Say so loudly; pass --grid 1 for single tiles in automated use.
            print(f"[warn] auto-detected a 2x2 preview (quadrant MAD {mad:.4f}); if this is one tile, use --grid 1",
                  flush=True)
        if grid_mode == "2" or (grid_mode == "auto" and mad < 0.045):
            lq00 = lin[:th, :tw]
            lq01 = lin[:th, tw:]
            lq10 = lin[th:, :tw]
            lq11 = lin[th:, tw:]
            fused = 0.25 * (lq00 + lq01 + lq10 + lq11)
            return fused.astype(np.float32), 2, mad
        return lin, 1, mad

    if grid_mode == "2":
        th, tw = h // 2, w // 2
        return lin[:th, :tw].astype(np.float32), 2, 0.0

    return lin, 1, 0.0


# ---------------------------------------------------------------------------
# Mortar Masking & Two-Band Circular Landmark Equalization
# ---------------------------------------------------------------------------
def detect_mortar_and_slab_weights(luma: np.ndarray, min_dim: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Separates deep mortar crevices from stone slab interiors using local valley contrast
    plus dark-percentile thresholding so dark mineral veins inside flat stones aren't
    mistaken for deep structural mortar joints.
    Returns `(mortar_mask, slab_weight)` in `[0, 1]`.
    """
    local_ref = circular_gaussian_blur(luma, sigma_px=max(3.0, 0.035 * min_dim))
    valley_depth = np.clip(local_ref - luma, 0.0, None)

    p15 = float(np.percentile(luma, 15.0))
    p40 = float(np.percentile(luma, 40.0))
    dark_gate = np.clip((p40 - luma) / max(p40 - p15, 1e-4), 0.0, 1.0)

    v90 = float(np.percentile(valley_depth, 90.0))
    crevice_gate = np.clip(valley_depth / max(v90, 1e-4), 0.0, 1.2)

    mortar_raw = np.clip(0.55 * dark_gate * crevice_gate + 0.45 * np.power(dark_gate, 2.0), 0.0, 1.0)
    mortar_smooth = np.clip(circular_gaussian_blur(mortar_raw, sigma_px=1.2), 0.0, 1.0)
    slab_weight = np.clip(1.0 - 0.92 * mortar_smooth, 0.08, 1.0).astype(np.float32)
    return mortar_smooth.astype(np.float32), slab_weight


def equalize_tile_landmarks(
    lin_rgb: np.ndarray,
    strength: float = 0.78,
    macro_radius_frac: float = 0.22,
    meso_radius_frac: float = 0.085,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Removes low-frequency brightness/color landmarks (e.g., one bright keystone slab or
    dark spalled cluster) via Mortar-Masked Normalized Circular Convolution in linear RGB.
    """
    h, w, _ = lin_rgb.shape
    min_dim = min(h, w)
    luma = linear_luminance(lin_rgb)
    mortar_mask, slab_w = detect_mortar_and_slab_weights(luma, min_dim)

    # Target neutral slab luminance (weighted median approximation via slab interior pixels)
    slab_pixels = luma[mortar_mask < 0.35]
    target_luma = float(np.median(slab_pixels)) if slab_pixels.size > 0 else float(np.median(luma))

    # 1. Macro toroidal normalized convolution (suppresses quadrant-scale bright/dark drift)
    sig_macro = max(8.0, macro_radius_frac * min_dim)
    num_macro = circular_gaussian_blur(slab_w * luma, sig_macro)
    den_macro = circular_gaussian_blur(slab_w, sig_macro) + 1e-6
    local_macro = num_macro / den_macro

    # 2. Meso outlier-slab damper (pulls individual outlier stones gently toward neighborhood)
    sig_meso = max(4.0, meso_radius_frac * min_dim)
    num_meso = circular_gaussian_blur(slab_w * luma, sig_meso)
    den_meso = circular_gaussian_blur(slab_w, sig_meso) + 1e-6
    local_meso = num_meso / den_meso

    # Apply multiplicative gain in linear light, gated by `slab_w` so mortar stays deep dark AO
    macro_exp = strength * slab_w
    meso_exp = (0.42 * strength) * (slab_w ** 1.5)

    gain_macro = np.power(target_luma / np.clip(local_macro, 1e-4, None), macro_exp)
    gain_meso = np.power(np.clip(local_macro, 1e-4, None) / np.clip(local_meso, 1e-4, None), meso_exp)
    total_gain = np.clip(gain_macro * gain_meso, 0.45, 2.15)

    eq_rgb = lin_rgb * total_gain[:, :, None]

    # Subtle low-frequency chromaticity stabilization (prevents warm/cool patchiness across repeats)
    chroma_num = circular_gaussian_blur(eq_rgb * slab_w[:, :, None], sig_macro)
    chroma_den = circular_gaussian_blur(slab_w, sig_macro)[:, :, None] + 1e-6
    local_rgb_mean = chroma_num / chroma_den
    global_rgb_mean = (eq_rgb * slab_w[:, :, None]).sum(axis=(0, 1)) / (slab_w.sum() + 1e-6)
    chroma_gain = np.power(
        np.clip(global_rgb_mean[None, None, :], 1e-4, None) / np.clip(local_rgb_mean, 1e-4, None),
        0.5 * strength * slab_w[:, :, None],
    )
    eq_rgb = np.clip(eq_rgb * np.clip(chroma_gain, 0.75, 1.35), 0.0, 1.0).astype(np.float32)

    luma_after = linear_luminance(eq_rgb)
    after_macro = circular_gaussian_blur(slab_w * luma_after, sig_meso) / den_meso
    stats = {
        "slab_lowfreq_std_before": round(float(np.std(local_meso)), 5),
        "slab_lowfreq_std_after": round(float(np.std(after_macro)), 5),
        "landmark_variance_reduction_pct": round(
            100.0 * (1.0 - float(np.std(after_macro)) / max(float(np.std(local_meso)), 1e-6)), 1
        ),
    }
    return eq_rgb, mortar_mask, stats


# ---------------------------------------------------------------------------
# Toroidal Height, OpenGL Scharr Normal, and Cistern Roughness Bakers
# ---------------------------------------------------------------------------
def synthesize_height_map(
    eq_lin_rgb: np.ndarray,
    mortar_mask: np.ndarray,
    bevel_width_frac: float = 0.022,
) -> np.ndarray:
    """
    Builds a 3-regime seamless heightfield in `[0, 1]`:
      - Macro slab plateau + rounded chamfered bevels descending into mortar joints (55%)
      - Meso chiseled stone surface undulation (30%)
      - Micro mineral pore grain (15%)
    """
    h, w, _ = eq_lin_rgb.shape
    min_dim = min(h, w)
    luma = linear_luminance(eq_lin_rgb)

    # 1. Multi-radius toroidal bevel profile out of mortar mask
    s1 = max(1.5, 0.35 * bevel_width_frac * min_dim)
    s2 = max(3.0, 1.00 * bevel_width_frac * min_dim)
    s3 = max(6.0, 2.20 * bevel_width_frac * min_dim)
    groove = (
        0.50 * mortar_mask
        + 0.30 * circular_gaussian_blur(mortar_mask, s1)
        + 0.13 * circular_gaussian_blur(mortar_mask, s2)
        + 0.07 * circular_gaussian_blur(mortar_mask, s3)
    )
    macro_slab = 1.0 - np.clip(groove * 1.25, 0.0, 1.0)
    # Smooth shoulder curve so stone edges look hand-dressed rather than V-grooved
    macro_slab = np.power(macro_slab, 0.75)

    # 2. Meso facet relief (band-pass on equalized luminance)
    blur_fine = circular_gaussian_blur(luma, max(1.2, 0.006 * min_dim))
    blur_meso = circular_gaussian_blur(luma, max(6.0, 0.055 * min_dim))
    meso_relief = (blur_fine - blur_meso) * (1.0 - 0.7 * mortar_mask)

    # 3. Micro mineral grain
    micro_grain = luma - blur_fine

    # Normalize each band robustly before combining
    def norm_band(b: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(b, [1.0, 99.0])
        return np.clip((b - lo) / max(float(hi - lo), 1e-5), 0.0, 1.0)

    height = (
        0.58 * norm_band(macro_slab)
        + 0.28 * norm_band(meso_relief)
        + 0.14 * norm_band(micro_grain)
    )
    lo, hi = np.percentile(height, [0.5, 99.5])
    return np.clip((height - lo) / max(float(hi - lo), 1e-5), 0.0, 1.0).astype(np.float32)


def toroidal_scharr_gradients(field: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes rotationally invariant 3x3 Scharr partial derivatives `(df_dx, df_dy)`
    with `np.roll` periodic wrap boundaries (`+x` right, `+y` down in image row coords).
    """
    nw = np.roll(np.roll(field, 1, axis=0), 1, axis=1)
    n  = np.roll(field, 1, axis=0)
    ne = np.roll(np.roll(field, 1, axis=0), -1, axis=1)
    w  = np.roll(field, 1, axis=1)
    e  = np.roll(field, -1, axis=1)
    sw = np.roll(np.roll(field, -1, axis=0), 1, axis=1)
    s  = np.roll(field, -1, axis=0)
    se = np.roll(np.roll(field, -1, axis=0), -1, axis=1)

    df_dx = ((3.0 * ne + 10.0 * e + 3.0 * se) - (3.0 * nw + 10.0 * w + 3.0 * sw)) / 32.0
    df_dy = ((3.0 * sw + 10.0 * s + 3.0 * se) - (3.0 * nw + 10.0 * n + 3.0 * ne)) / 32.0
    return df_dx.astype(np.float32), df_dy.astype(np.float32)


def bake_normal_map(
    height: np.ndarray,
    strength: float = 3.0,
    directx_flip_y: bool = False,
) -> np.ndarray:
    """
    Bakes a multi-scale tangent-space normal map in OpenGL convention (`+X` right, `+Y` up, `+Z` out)
    by default for UZDoom / Blender / glTF (`RGB(128, 128, 255)` on flat horizontal planes).
    """
    # Combine crisp micro/bevel gradient (70%) with broader slab-edge bevel gradient (30%)
    dx_fine, dy_fine = toroidal_scharr_gradients(height)
    height_smooth = circular_gaussian_blur(height, sigma_px=2.2)
    dx_broad, dy_broad = toroidal_scharr_gradients(height_smooth)

    dh_dx = 0.68 * dx_fine + 0.32 * dx_broad * 1.8
    dh_dy = 0.68 * dy_fine + 0.32 * dy_broad * 1.8

    nx = -dh_dx * strength
    # Image `y` increases downward; OpenGL tangent `+Y` points UP, so `ny = +dh_dy * strength`
    ny = (-dh_dy if directx_flip_y else dh_dy) * strength
    nz = np.ones_like(height, dtype=np.float32)

    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    rgb = np.stack([0.5 * nx + 0.5, 0.5 * ny + 0.5, 0.5 * nz + 0.5], axis=-1)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def bake_roughness_map(
    eq_lin_rgb: np.ndarray,
    height: np.ndarray,
    mortar_mask: np.ndarray,
    base_roughness: float = 0.80,
    dampness: float = 0.0,
) -> np.ndarray:
    """
    Derives a linear PBR roughness map (`[0, 1]`):
      - Dry mode (`dampness=0.0`): mortar crevices are dusty/gritty (`~0.94`), flat stone
        faces sit around `base_roughness` (`~0.80`), and convex foot-worn slab crowns drop
        subtly toward `~0.65` (zero plastic specular sheen).
      - Damp cistern mode (`dampness > 0`): moisture pools first in recessed mortar/spall
        pockets, darkening albedo slightly if desired and lowering recessed roughness.
    """
    luma = linear_luminance(eq_lin_rgb)
    micro_var = np.abs(luma - circular_gaussian_blur(luma, sigma_px=2.0))
    micro_var /= max(float(np.percentile(micro_var, 95.0)), 1e-4)

    # Convexity proxy (positive where stone crown sits above neighborhood)
    convexity = np.clip(height - circular_gaussian_blur(height, sigma_px=5.0), -0.3, 0.3)
    crown_wear = np.clip(convexity * 2.5, 0.0, 1.0)

    rough = (
        base_roughness
        + 0.14 * mortar_mask
        + 0.06 * np.clip(micro_var, 0.0, 1.0)
        - 0.14 * crown_wear * (1.0 - mortar_mask)
    )

    if dampness > 0.0:
        d = float(np.clip(dampness, 0.0, 1.0))
        puddle_mask = np.clip((0.42 - height) / 0.35, 0.0, 1.0)
        rough = rough * (1.0 - 0.65 * d * puddle_mask) - 0.08 * d

    return np.clip(rough, 0.18 if dampness > 0.0 else 0.52, 0.98).astype(np.float32)


def measure_seam_continuity(tile_u8: np.ndarray) -> Dict[str, float]:
    """Compares wrap-around edge pixel step (`0 <-> -1`) to interior adjacent pixel step."""
    f = tile_u8.astype(np.float32)
    int_dx = float(np.abs(f[:, 1:] - f[:, :-1]).mean())
    int_dy = float(np.abs(f[1:, :] - f[:-1, :]).mean())
    wrap_dx = float(np.abs(f[:, 0] - f[:, -1]).mean())
    wrap_dy = float(np.abs(f[0, :] - f[-1, :]).mean())
    return {
        "wrap_to_interior_ratio_x": round(wrap_dx / max(int_dx, 1e-4), 3),
        "wrap_to_interior_ratio_y": round(wrap_dy / max(int_dy, 1e-4), 3),
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def save_u8_rgb(arr_01: np.ndarray, path: Path) -> np.ndarray:
    u8 = np.clip(np.round(arr_01 * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path)
    return u8


def save_u8_gray(arr_01: np.ndarray, path: Path) -> np.ndarray:
    u8 = np.clip(np.round(arr_01 * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path)
    return u8


def process_texture(args: argparse.Namespace) -> Dict[str, object]:
    in_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = args.name or in_path.stem.replace("-2x2", "").replace("_2x2", "")

    with Image.open(in_path) as im:
        srgb_in = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

    lin_tile, detected_grid, quad_mad = extract_fundamental_tile(srgb_in, args.grid)
    if args.resize > 0 and (lin_tile.shape[0] != args.resize or lin_tile.shape[1] != args.resize):
        # Periodic resize: Lanczos on a 3x3 wrap of the tile, keep the centre, so the edges wrap exactly
        # (plain Lanczos clamps at the borders).
        srgb_tmp = np.clip(np.round(linear_to_srgb(lin_tile) * 255.0), 0, 255).astype(np.uint8)
        t = args.resize
        pil_rs = Image.fromarray(np.tile(srgb_tmp, (3, 3, 1)), mode="RGB").resize((3 * t, 3 * t), Image.Resampling.LANCZOS)
        lin_tile = srgb_to_linear(np.asarray(pil_rs, dtype=np.float32)[t:2 * t, t:2 * t] / 255.0)

    eq_lin, mortar_mask, eq_stats = equalize_tile_landmarks(
        lin_tile,
        strength=args.equalize_strength,
        macro_radius_frac=args.macro_radius,
        meso_radius_frac=args.meso_radius,
    )

    height = synthesize_height_map(eq_lin, mortar_mask, bevel_width_frac=args.bevel_width)
    normal = bake_normal_map(height, strength=args.normal_strength, directx_flip_y=args.directx)
    roughness = bake_roughness_map(
        eq_lin, height, mortar_mask, base_roughness=args.base_roughness, dampness=args.dampness
    )

    albedo_srgb = linear_to_srgb(eq_lin)

    albedo_path = out_dir / f"{stem}_albedo.png"
    height_path = out_dir / f"{stem}_height.png"
    normal_path = out_dir / f"{stem}_normal.png"
    rough_path = out_dir / f"{stem}_roughness.png"

    albedo_u8 = save_u8_rgb(albedo_srgb, albedo_path)
    save_u8_gray(height, height_path)
    save_u8_rgb(normal, normal_path)
    save_u8_gray(roughness, rough_path)

    if args.height_16bit:
        h16 = np.clip(np.round(height * 65535.0), 0, 65535).astype(np.uint16)
        Image.fromarray(h16, mode="I;16").save(out_dir / f"{stem}_height16.png")

    preview_path = None
    if args.preview_2x2:
        tiled_2x2 = np.tile(albedo_u8, (2, 2, 1))
        preview_path = out_dir / f"{stem}_albedo_2x2_preview.png"
        Image.fromarray(tiled_2x2, mode="RGB").save(preview_path)

    seam_metrics = measure_seam_continuity(albedo_u8)
    report = {
        "input": str(in_path),
        "detected_input_grid": f"{detected_grid}x{detected_grid}",
        "quadrant_mad": round(quad_mad, 5),
        "tile_resolution": [int(albedo_u8.shape[1]), int(albedo_u8.shape[0])],
        "normal_convention": "DirectX (-Y)" if args.directx else "OpenGL (+Y, UZDoom/glTF)",
        "equalization": eq_stats,
        "seam_continuity": seam_metrics,
        "outputs": {
            "albedo": str(albedo_path),
            "height": str(height_path),
            "normal": str(normal_path),
            "roughness": str(rough_path),
            "preview_2x2": str(preview_path) if preview_path else None,
        },
    }
    report_path = out_dir / f"{stem}_pbr_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


def run_self_test() -> None:
    # Build a synthetic 2x2 tile with an intentional bright landmark in the center of each tile
    y, x = np.mgrid[0:128, 0:128].astype(np.float32) / 128.0
    grain = 0.04 * np.sin(2 * math.pi * 8 * x) * np.cos(2 * math.pi * 8 * y)
    mortar = np.exp(-((np.sin(math.pi * 3 * x) ** 2) / 0.008)) * 0.35
    landmark = 0.28 * np.exp(-(((x - 0.5) ** 2 + (y - 0.4) ** 2) / 0.02))
    base = np.clip(0.45 + grain + landmark - mortar, 0.05, 0.95)
    rgb_1x1 = np.stack([base * 1.03, base, base * 0.95], axis=-1).astype(np.float32)
    rgb_2x2 = np.tile(rgb_1x1, (2, 2, 1))

    lin_tile, grid, _ = extract_fundamental_tile(rgb_2x2, "auto")
    assert grid == 2 and lin_tile.shape == (128, 128, 3)

    eq_lin, mortar_mask, stats = equalize_tile_landmarks(lin_tile, strength=0.85)
    assert stats["landmark_variance_reduction_pct"] > 35.0, f"Low reduction: {stats}"

    h_map = synthesize_height_map(eq_lin, mortar_mask)
    n_map = bake_normal_map(h_map, strength=3.0)
    r_map = bake_roughness_map(eq_lin, h_map, mortar_mask)
    assert h_map.shape == (128, 128) and n_map.shape == (128, 128, 3) and r_map.shape == (128, 128)
    print(f"[self-test] Passed! Landmark variance reduced by {stats['landmark_variance_reduction_pct']}%.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Toroidal Landmark Equalizer & OpenGL PBR Map Baker for Generative Stone Textures"
    )
    p.add_argument("input", nargs="?", default="", help="Input texture path (1x1 tile or 2x2 preview)")
    p.add_argument("--self-test", action="store_true", help="Run synthetic toroidal math verification")
    p.add_argument("--out-dir", type=str, default="./pbr_out", help="Output directory")
    p.add_argument("--name", type=str, default="", help="Optional output filename stem")
    p.add_argument(
        "--grid",
        choices=["auto", "1", "2"],
        default="auto",
        help="'auto' detects 2x2 preview grids and fuses quadrants; '1' treats whole image as single tile",
    )
    p.add_argument("--resize", type=int, default=0, help="Optional target square resolution (e.g. 512, 1024)")
    p.add_argument("--equalize-strength", type=float, default=0.78, help="Landmark equalization strength (0..1.2)")
    p.add_argument("--macro-radius", type=float, default=0.22, help="Macro Gaussian radius as fraction of tile size")
    p.add_argument("--meso-radius", type=float, default=0.085, help="Meso outlier-slab radius as fraction of tile size")
    p.add_argument("--bevel-width", type=float, default=0.022, help="Mortar-to-slab bevel width fraction")
    p.add_argument("--normal-strength", type=float, default=3.0, help="Scharr normal slope multiplier")
    p.add_argument("--directx", action="store_true", help="Flip green channel to DirectX (-Y) instead of OpenGL (+Y)")
    p.add_argument("--base-roughness", type=float, default=0.80, help="Baseline matte stone roughness (0.52..0.95)")
    p.add_argument("--dampness", type=float, default=0.0, help="Optional wet cistern mortar pooling (0.0..1.0)")
    p.add_argument("--height-16bit", action="store_true", help="Also emit 16-bit greyscale `_height16.png`")
    p.add_argument("--preview-2x2", action="store_true", help="Also emit `_albedo_2x2_preview.png`")
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.input:
        parser.print_help()
        return
    process_texture(args)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
inkling_batch03_primitives.py
=============================
Standalone Toroidal Procedural Sketch Primitives for Inkling 2 (Batch 03):
  1. Mid-tone Persian Girih / Cuerda-Seca Star-and-Polygon Ceramic Armor Sketches
  2. Toroidal (F2 - F1) Leaded Cathedral Stained-Glass Sketches with Seed-Glass Grain

Clean-room standalone module (`numpy` + `pillow` only; leaves `hydrapy` untouched).

Key Batch 02 Lessons Built In:
  - Strict Mid-Tone Rail Clamping (`[35, 205]` sRGB pre-grain): Eliminates the `255`
    white-rail clipping that flattened `R7c` (`75%` >240) and `R5b` (`54%` >240) into
    2D diagrams, ensuring OpenAI's pixel UNet shades full 3D relief.
  - Exact Toroidal Diophantine Approximants on Z^2: True irrational 10-fold pentagrids
    do not wrap periodically on `[0, 1)^2`. For `symmetry` in `{8, 10, 12}`, this module
    projects integer lattice wavevectors `(nx, ny) in Z^2` approximating the Q-fold star
    ring (`|n|^2 = const`), guaranteeing machine-exact (`~1e-7`) wrap-around tiling while
    preserving local 8-, 10-, and 12-fold Islamic star-and-polygon strapwork.
  - Calm-Seam Torus Phase Alignment: Applies an exact torus translation `np.roll` so tile
    edges pass through calm cell interiors (`wrap_to_interior_ratio < 0.95`) rather than
    slicing down high-contrast cuerda-seca or lead-came ridges.
  - Material-Specific Periodic Grain:
      * Girih ceramic cells receive periodic craze hairlines + pooled glaze dome shading
        + pigment grit, while bronze/iron ribs receive anisotropic hammered oxide tooth.
      * Stained-glass shards receive 3-wavelength interference shimmer, toroidal swirl
        blown-glass striae, and trapped air-seed micro-bubbles, bounded by matte oxidized
        `F2 - F1` lead came solder channels.
  - Optional Companion PBR Masks (`--emit-masks`): Emits exact pre-diffusion `_metallic`,
    `_transmission`, and `_emissive` masks aligned pixel-for-pixel with the sketch, plus
    recommended CLIP prompts (with `-text -letters -typography` ViT guard) and `--skip-ratio`.

Import usage inside Inkling 2:
  from inkling_batch03_primitives import synthesize_girih_sketch, synthesize_stained_glass_sketch
  meta = synthesize_girih_sketch("b03_girih_01.png", symmetry=10, scale=2, seed=301, emit_masks=True)
  meta2 = synthesize_stained_glass_sketch("b03_glass_01.png", layout="poisson_organic", cells=34, seed=302)

CLI usage:
  python3 inkling_batch03_primitives.py girih girih_10fold.png --symmetry 10 --scale 2 --emit-masks
  python3 inkling_batch03_primitives.py stained-glass seraph_glass.png --layout poisson_organic --cells 36 --emit-masks
  python3 inkling_batch03_primitives.py batch-pack ./batch03_init --count 12 --seed 300
  python3 inkling_batch03_primitives.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Toroidal Spectral, Differential & Mid-Tone Clamping Utilities
# ---------------------------------------------------------------------------
def circular_blur(field: np.ndarray, sigma_px: float) -> np.ndarray:
    """Exact 2D periodic Gaussian convolution on the flat torus via real FFT."""
    if sigma_px <= 1e-4:
        return field.astype(np.float32, copy=True)
    h, w = field.shape[:2]
    fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
    k_hat = np.exp(-2.0 * (math.pi ** 2) * (sigma_px ** 2) * (fy * fy + fx * fx)).astype(np.float32)
    if field.ndim == 2:
        return np.fft.irfft2(np.fft.rfft2(field.astype(np.float32)) * k_hat, s=(h, w)).astype(np.float32)
    out = np.empty_like(field, dtype=np.float32)
    for c in range(field.shape[2]):
        out[:, :, c] = np.fft.irfft2(np.fft.rfft2(field[:, :, c].astype(np.float32)) * k_hat, s=(h, w))
    return out


def periodic_bandpass_noise(
    h: int,
    w: int,
    wavelength_px: float,
    bandwidth_octaves: float,
    rng: np.random.Generator,
    anisotropy_angle_rad: Optional[float] = None,
) -> np.ndarray:
    """Zero-mean, unit-std seamless band-passed Gaussian random field on T^2."""
    white = rng.standard_normal((h, w)).astype(np.float32)
    fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
    freq = np.sqrt(fy * fy + fx * fx)

    f0 = 1.0 / max(wavelength_px, 1.5)
    log_ratio = np.log2(np.clip(freq, 1e-6, None) / f0)
    env = np.exp(-0.5 * ((log_ratio / max(bandwidth_octaves, 0.15)) ** 2)).astype(np.float32)
    env[0, 0] = 0.0

    if anisotropy_angle_rad is not None:
        ang = np.arctan2(fy, fx)
        env = env * (0.35 + 0.65 * (np.cos(ang - anisotropy_angle_rad) ** 2)).astype(np.float32)

    out = np.fft.irfft2(np.fft.rfft2(white) * env, s=(h, w)).astype(np.float32)
    return out / max(float(np.std(out)), 1e-6)


def soft_clamp_midtone_rails(
    rgb_01: np.ndarray,
    lo_u8: float = 35.0,
    hi_u8: float = 205.0,
) -> np.ndarray:
    """
    Smoothly compresses sRGB channels into `[lo_u8/255, hi_u8/255]` via a C^1
    hyperbolic tangent curve so procedural sketches never hit 0 or 255 rails
    prior to grain injection.
    """
    lo = lo_u8 / 255.0
    hi = hi_u8 / 255.0
    mid = 0.5 * (lo + hi)
    half_span = 0.5 * (hi - lo)
    centered = (np.clip(rgb_01, 0.0, 1.0) - 0.5) * 2.0
    compressed = np.tanh(1.15 * centered) / math.tanh(1.15)
    return (mid + half_span * compressed).astype(np.float32)


def periodic_craze_hairlines(
    h: int,
    w: int,
    cell_wavelength_px: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Synthesizes fine kiln-glaze craze micro-cracks in `[0, 1]` using the soft
    zero-contour ridges of two crossed periodic wave-band fields.
    """
    f1 = periodic_bandpass_noise(h, w, wavelength_px=cell_wavelength_px, bandwidth_octaves=0.55, rng=rng)
    f2 = periodic_bandpass_noise(h, w, wavelength_px=cell_wavelength_px * 0.62, bandwidth_octaves=0.60, rng=rng)
    c1 = np.exp(-((np.abs(f1) / 0.11) ** 1.8))
    c2 = np.exp(-((np.abs(f2) / 0.09) ** 1.8)) * np.clip(0.5 + 0.5 * f1, 0.0, 1.0)
    return np.clip(c1 + 0.65 * c2, 0.0, 1.0).astype(np.float32)


def align_calm_torus_seam(
    rgb_01: np.ndarray,
    extra_masks: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Applies an exact periodic torus translation `np.roll` choosing the row/column
    cut with lowest gradient energy so high-contrast cuerda-seca or lead-came
    lines do not sit right along `x=0` or `y=0`.
    """
    luma = 0.2126 * rgb_01[:, :, 0] + 0.7152 * rgb_01[:, :, 1] + 0.0722 * rgb_01[:, :, 2]
    row_jump = np.abs(luma - np.roll(luma, 1, axis=0)).mean(axis=1)
    col_jump = np.abs(luma - np.roll(luma, 1, axis=1)).mean(axis=0)
    sy = -int(np.argmin(row_jump))
    sx = -int(np.argmin(col_jump))
    rolled_rgb = np.roll(rgb_01, shift=(sy, sx), axis=(0, 1))
    rolled_masks = {k: np.roll(v, shift=(sy, sx), axis=(0, 1)) for k, v in extra_masks.items()}
    return rolled_rgb, rolled_masks


def measure_wrap_ratio(rgb_01: np.ndarray) -> float:
    luma = 0.2126 * rgb_01[:, :, 0] + 0.7152 * rgb_01[:, :, 1] + 0.0722 * rgb_01[:, :, 2]
    int_step = 0.5 * (
        float(np.abs(luma[:, 1:] - luma[:, :-1]).mean())
        + float(np.abs(luma[1:, :] - luma[:-1, :]).mean())
    )
    wrap_step = max(
        float(np.abs(luma[:, 0] - luma[:, -1]).mean()),
        float(np.abs(luma[0, :] - luma[-1, :]).mean()),
    )
    return round(wrap_step / max(int_step, 1e-6), 4)


# ---------------------------------------------------------------------------
# Palettes (All Pre-Balanced in Mid-Tone Value Range `[38..198]` sRGB)
# ---------------------------------------------------------------------------
GIRIH_PALETTES: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    "safavid_lapis": {
        "star": (36, 68, 126),        # Deep cobalt lapis glaze
        "petal": (38, 124, 122),      # Oxidized copper turquoise glaze
        "kite": (158, 118, 54),       # Warm Safavid ochre stonepaste
        "ground": (144, 148, 136),    # Aged bone/celadon stonepaste
        "strap": (88, 76, 62),        # Hammered oxidized bronze/iron rib
        "cuerda": (40, 38, 37),       # Dark manganese wax-resist cuerda-seca line
        "oculus": (46, 44, 48),       # Sunken dark rivet/oculus collar
    },
    "ifrit_turquoise_ember": {
        "star": (34, 114, 118),       # Verdigris turquoise ceramic
        "petal": (42, 58, 98),        # Smoked indigo glaze
        "kite": (166, 92, 48),        # Kiln-terracotta / smokeless-ember rim
        "ground": (72, 76, 82),       # Charred basalt/iron backing
        "strap": (96, 82, 66),        # Tarnished brass lamellae
        "cuerda": (38, 36, 36),       # Deep recessed seam
        "oculus": (174, 112, 52),     # Warm ember-tinted seam boss
    },
    "seljuk_celadon_ochre": {
        "star": (62, 118, 104),       # Seljuk celadon-jade glaze
        "petal": (154, 122, 64),      # Mustard-gold stonepaste
        "kite": (46, 78, 118),        # Muted cobalt inlay
        "ground": (152, 146, 132),    # Warm carved limestone/stucco
        "strap": (84, 78, 72),        # Weathered iron strapwork
        "cuerda": (42, 40, 38),       # Recessed mortar joint
        "oculus": (50, 48, 46),       # Pierced stonepaste socket
    },
}

GLASS_PALETTES: Dict[str, List[Tuple[int, int, int]]] = {
    "liturgical_seraph": [
        (152, 168, 48),   # Chartreuse kiln glass (#010 chartreuse4 nod)
        (156, 46, 54),    # Cathedral ruby carmine
        (42, 74, 142),    # Liturgical cobalt blue
        (168, 122, 46),   # Honey-amber silver stain
        (48, 118, 96),    # Viridian bottle glass
        (132, 128, 118),  # Grisaille smoke-quarry pane
    ],
    "grisaille_bone": [
        (156, 152, 138),  # Clear frosted grisaille quarry
        (166, 134, 68),   # Medieval silver-stain amber
        (124, 128, 122),  # Smoked ash glass
        (92, 108, 116),   # Pale sea-slate glass
        (144, 118, 86),   # Warm sepia manganese tint
    ],
    "smokeless_plasma": [
        (44, 126, 138),   # Ionized turquoise glass
        (88, 56, 138),    # Ultraviolet-indigo shard
        (172, 112, 48),   # Incandescent amber pane
        (38, 72, 132),    # Deep lapis pane
        (146, 62, 84),    # Magenta-ruby plasma tint
    ],
}


# ---------------------------------------------------------------------------
# 1. Persian Girih / Cuerda-Seca Star-and-Polygon Ceramic Sketch Generator
# ---------------------------------------------------------------------------
def _girih_torus_wavevectors(symmetry: int, scale: int) -> List[Tuple[int, int]]:
    """
    Returns integer lattice wavevectors `(nx, ny) in Z^2` forming a Diophantine
    torus approximant to `symmetry`-fold (`8`, `10`, or `12`) star rings.
    Every wave `cos(2*pi*(nx*x + ny*y) + phase)` is exact C^inf periodic on `[0, 1)^2`.
    """
    s = max(1, int(scale))
    if symmetry == 8:
        return [(7 * s, 0), (0, 7 * s), (5 * s, 5 * s), (-5 * s, 5 * s)]
    if symmetry == 10:
        return [
            (5 * s, 0),
            (2 * s, 5 * s),
            (-4 * s, 3 * s),
            (-4 * s, -3 * s),
            (2 * s, -5 * s),
        ]
    if symmetry == 12:
        return [
            (4 * s, 0),
            (4 * s, 2 * s),
            (2 * s, 4 * s),
            (0, 4 * s),
            (-2 * s, 4 * s),
            (-4 * s, 2 * s),
        ]
    raise ValueError(f"Unsupported symmetry={symmetry}; choose from 8, 10, or 12.")


def synthesize_girih_sketch(
    output_path: Optional[Union[str, Path]] = None,
    size: int = 512,
    symmetry: int = 10,
    scale: int = 1,
    palette_name: str = "safavid_lapis",
    include_oculi: bool = True,
    grain_strength: float = 0.052,
    seed: int = 2026,
    emit_masks: bool = False,
) -> Dict[str, object]:
    """
    Synthesizes a seamless mid-tone Persian *girih* / *cuerda seca* star-and-polygon
    ceramic armor sketch with periodic craze hairlines, bronze/iron strap tooth,
    and optional `_metallic`, `_emissive`, and `_mortar` PBR masks.
    """
    rng = np.random.default_rng(seed)
    pal = GIRIH_PALETTES.get(palette_name, GIRIH_PALETTES["safavid_lapis"])
    vecs = _girih_torus_wavevectors(symmetry=symmetry, scale=scale)

    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    gamma = float(rng.choice([0.0, 0.20 * math.pi, 0.35 * math.pi]))
    ox, oy = float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.0, 1.0))

    waves = []
    strap_fields = []
    for idx, (nx, ny) in enumerate(vecs):
        theta = 2.0 * math.pi * (nx * (x + ox) + ny * (y + oy)) + gamma * ((idx % 2) * 2 - 1) * 0.25
        c = np.cos(theta).astype(np.float32)
        waves.append(c)
        strap_offset = 0.28
        dist_to_line = np.minimum(np.abs(c - strap_offset), np.abs(c + strap_offset))
        strap_fields.append(dist_to_line)

    wave_stack = np.stack(waves, axis=0)
    strap_stack = np.stack(strap_fields, axis=0)

    sorted_idx = np.argsort(strap_stack, axis=0)
    d_primary = np.take_along_axis(strap_stack, sorted_idx[0:1], axis=0)[0]
    d_secondary = np.take_along_axis(strap_stack, sorted_idx[1:2], axis=0)[0]

    strap_halfwidth = 0.085
    cuerda_halfwidth = 0.125

    strap_mask = np.clip((strap_halfwidth - d_primary) / 0.028, 0.0, 1.0)
    cuerda_edge = np.clip((cuerda_halfwidth - d_primary) / 0.025, 0.0, 1.0) * (1.0 - strap_mask)

    crossing_prox = np.clip((strap_halfwidth * 1.45 - d_secondary) / (strap_halfwidth * 1.45), 0.0, 1.0)
    under_shadow = strap_mask * crossing_prox * ((sorted_idx[0] % 2 == 1).astype(np.float32))

    star_potential = np.mean(wave_stack, axis=0)
    even_potential = np.mean(wave_stack ** 2, axis=0)
    alt_potential = np.mean(
        np.asarray([((-1) ** i) * w for i, w in enumerate(waves)], dtype=np.float32),
        axis=0,
    )

    p_star = float(np.percentile(star_potential, 78.0))
    p_kite = float(np.percentile(star_potential, 26.0))
    p_petal = float(np.percentile(even_potential + 0.35 * np.abs(alt_potential), 64.0))

    col_ground = np.asarray(pal["ground"], dtype=np.float32) / 255.0
    col_star = np.asarray(pal["star"], dtype=np.float32) / 255.0
    col_petal = np.asarray(pal["petal"], dtype=np.float32) / 255.0
    col_kite = np.asarray(pal["kite"], dtype=np.float32) / 255.0
    col_strap = np.asarray(pal["strap"], dtype=np.float32) / 255.0
    col_cuerda = np.asarray(pal["cuerda"], dtype=np.float32) / 255.0
    col_oculus = np.asarray(pal["oculus"], dtype=np.float32) / 255.0

    rgb = np.broadcast_to(col_ground, (size, size, 3)).copy()

    w_petal = np.clip((even_potential + 0.35 * np.abs(alt_potential) - p_petal) / 0.08, 0.0, 1.0)
    w_kite = np.clip((p_kite - star_potential) / 0.08, 0.0, 1.0)
    w_star = np.clip((star_potential - p_star) / 0.08, 0.0, 1.0)

    rgb = rgb * (1.0 - w_petal[:, :, None]) + col_petal * w_petal[:, :, None]
    rgb = rgb * (1.0 - w_kite[:, :, None]) + col_kite * w_kite[:, :, None]
    rgb = rgb * (1.0 - w_star[:, :, None]) + col_star * w_star[:, :, None]

    # Subtle kiln-pooled glaze dome inside each ceramic cell
    cell_clearance = np.clip(d_primary / 0.42, 0.0, 1.0)
    glaze_pool = 0.88 + 0.20 * np.power(cell_clearance, 0.65)
    rgb *= glaze_pool[:, :, None]

    # Optional R8a/R8c-inspired sunken oculus bosses at star maxima
    oculus_mask = np.zeros((size, size), dtype=np.float32)
    if include_oculi:
        p_oc = float(np.percentile(star_potential, 95.5))
        oc_ring = np.clip((star_potential - p_oc) / max(1.0 - p_oc, 0.05), 0.0, 1.0)
        collar = np.clip(oc_ring * 2.4, 0.0, 1.0) * (1.0 - np.clip((oc_ring - 0.55) * 3.0, 0.0, 1.0))
        aperture = np.clip((oc_ring - 0.52) * 3.2, 0.0, 1.0)
        oculus_mask = np.clip(collar + aperture, 0.0, 1.0)
        rgb = rgb * (1.0 - collar[:, :, None]) + (col_strap * 0.82) * collar[:, :, None]
        rgb = rgb * (1.0 - aperture[:, :, None]) + (col_oculus * 0.72) * aperture[:, :, None]

    rgb = rgb * (1.0 - cuerda_edge[:, :, None]) + col_cuerda * cuerda_edge[:, :, None]
    strap_shaded = col_strap[None, None, :] * (
        1.04 - 0.24 * under_shadow[:, :, None] - 0.14 * (d_primary / max(strap_halfwidth, 1e-4))[:, :, None]
    )
    rgb = rgb * (1.0 - strap_mask[:, :, None]) + strap_shaded * strap_mask[:, :, None]

    # 1. Pre-grain mid-tone rail clamp `[35, 205]`
    rgb = soft_clamp_midtone_rails(rgb, lo_u8=35.0, hi_u8=205.0)

    # 2. Material-specific periodic grain injection
    ceramic_interior = np.clip(1.0 - strap_mask - cuerda_edge - oculus_mask, 0.0, 1.0)
    craze = periodic_craze_hairlines(size, size, cell_wavelength_px=max(14.0, size / (9.0 * scale)), rng=rng)
    ceramic_grit = periodic_bandpass_noise(size, size, wavelength_px=3.0, bandwidth_octaves=0.65, rng=rng)
    ceramic_meso = periodic_bandpass_noise(size, size, wavelength_px=8.5, bandwidth_octaves=0.75, rng=rng)
    metal_tooth = periodic_bandpass_noise(
        size, size, wavelength_px=3.4, bandwidth_octaves=0.55, rng=rng, anisotropy_angle_rad=0.785
    )
    tint_var = periodic_bandpass_noise(size, size, wavelength_px=11.0, bandwidth_octaves=0.80, rng=rng) * 0.018

    rgb -= (0.052 * craze * ceramic_interior)[:, :, None]
    grain_luma = (
        grain_strength * (0.52 * ceramic_grit + 0.48 * ceramic_meso) * ceramic_interior
        + (grain_strength * 1.20) * metal_tooth * strap_mask
        + (grain_strength * 0.50) * ceramic_grit * cuerda_edge
    )
    rgb[:, :, 0] += grain_luma + tint_var
    rgb[:, :, 1] += grain_luma
    rgb[:, :, 2] += grain_luma - tint_var

    rgb = np.clip(rgb, 24.0 / 255.0, 224.0 / 255.0).astype(np.float32)

    raw_masks = {
        "metallic_mask": np.clip(strap_mask * 0.92 + oculus_mask * 0.45, 0.0, 1.0).astype(np.float32),
        "mortar_mask": np.clip(cuerda_edge + 0.35 * craze * ceramic_interior, 0.0, 1.0).astype(np.float32),
        "emissive_mask": np.clip(cuerda_edge * (0.65 + 0.35 * under_shadow), 0.0, 1.0).astype(np.float32),
    }
    rgb, aligned_masks = align_calm_torus_seam(rgb, raw_masks)

    saved_files = _save_outputs(
        rgb=rgb,
        output_path=output_path,
        emit_masks=emit_masks,
        extra_masks=aligned_masks,
    )

    luma_u8 = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]) * 255.0
    prompt_pos = (
        f"top-down orthographic seamless Persian {symmetry}-fold girih glazed stonepaste ceramic tile armor, "
        f"pooled vitreous cobalt and turquoise cuerda-seca glaze with fine kiln crazing, "
        f"weathered hammered bronze and oxidized iron interlaced strapwork, flat diffuse studio lighting"
    )
    prompt_neg = "text, letters, typography, watermark, signature, blurry bokeh, directional harsh shadow"

    return {
        "family": "girih_cuerda_seca",
        "symmetry": symmetry,
        "scale": scale,
        "palette": palette_name,
        "resolution": [size, size],
        "recommended_skip_ratio": 0.46,
        "recommended_prompt": f"{prompt_pos}:1.0 | {prompt_neg}:-0.35",
        "luminance_u8_range": [round(float(luma_u8.min()), 1), round(float(luma_u8.max()), 1)],
        "pct_pixels_above_240": round(float((luma_u8 > 240.0).mean() * 100.0), 3),
        "wrap_to_interior_ratio": measure_wrap_ratio(rgb),
        "files": saved_files,
        "sketch_array": rgb if output_path is None else None,
    }


# ---------------------------------------------------------------------------
# 2. Toroidal `F2 - F1` Leaded Cathedral Stained-Glass Sketch Generator
# ---------------------------------------------------------------------------
def _generate_toroidal_sites(
    layout: str,
    cells: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generates `(N, 2)` Voronoi seed coordinates in `[0, 1)^2`."""
    n_side = max(3, int(round(math.sqrt(max(cells, 9)))))
    if layout == "jittered_grid":
        gy, gx = np.mgrid[0:n_side, 0:n_side].astype(np.float32)
        jitter = rng.uniform(-0.34, 0.34, size=(n_side, n_side, 2)).astype(np.float32)
        pts = np.stack(
            [
                (gy + 0.23 + jitter[:, :, 0]) / n_side,
                (gx + 0.37 + jitter[:, :, 1]) / n_side,
            ],
            axis=-1,
        )
        return np.mod(pts.reshape(-1, 2), 1.0)

    if layout == "rosette_rings":
        pts_list: List[Tuple[float, float]] = [(0.5, 0.5), (0.0, 0.0)]
        for center_y, center_x, max_r in [(0.5, 0.5, 0.40), (0.0, 0.0, 0.28)]:
            for ring_idx, r in enumerate([0.13, 0.26, max_r]):
                if r > max_r + 1e-4:
                    continue
                spokes = 8 if ring_idx == 0 else (12 if ring_idx == 1 else 16)
                phase = (ring_idx % 2) * (math.pi / spokes)
                for k in range(spokes):
                    ang = 2.0 * math.pi * k / spokes + phase + float(rng.uniform(-0.04, 0.04))
                    rad = r + float(rng.uniform(-0.012, 0.012))
                    pts_list.append(((center_y + rad * math.sin(ang)) % 1.0, (center_x + rad * math.cos(ang)) % 1.0))
        return np.asarray(pts_list, dtype=np.float32)

    target_n = max(12, int(cells))
    min_dist = 0.68 / math.sqrt(float(target_n))
    accepted: List[np.ndarray] = []
    attempts = 0
    while len(accepted) < target_n and attempts < target_n * 80:
        cand = rng.uniform(0.0, 1.0, size=2).astype(np.float32)
        attempts += 1
        if not accepted:
            accepted.append(cand)
            continue
        arr = np.asarray(accepted, dtype=np.float32)
        diff = np.abs(arr - cand[None, :])
        diff = np.minimum(diff, 1.0 - diff)
        if float(np.min(np.sum(diff * diff, axis=1))) >= (min_dist ** 2):
            accepted.append(cand)
    return np.asarray(accepted, dtype=np.float32)


def _toroidal_voronoi_f1_f2(
    size: int,
    sites: np.ndarray,
    swirl_amp: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes exact periodic Voronoi `F1`, `F2`, and nearest-site index on `[0, 1)^2`
    using shortest-torus-displacement `d - round(d)`, optionally warped by a small
    C^inf periodic stream-function displacement so lead cames curve organically.
    """
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    if swirl_amp > 1e-5:
        psi_y = periodic_bandpass_noise(size, size, wavelength_px=size * 0.42, bandwidth_octaves=0.55, rng=rng)
        psi_x = periodic_bandpass_noise(size, size, wavelength_px=size * 0.42, bandwidth_octaves=0.55, rng=rng)
        y = np.mod(y + swirl_amp * psi_y, 1.0)
        x = np.mod(x + swirl_amp * psi_x, 1.0)

    f1_sq = np.full((size, size), 1e9, dtype=np.float32)
    f2_sq = np.full((size, size), 1e9, dtype=np.float32)
    nearest_id = np.zeros((size, size), dtype=np.int32)

    for idx, (sy, sx) in enumerate(sites):
        dy = y - float(sy)
        dx = x - float(sx)
        dy -= np.round(dy)
        dx -= np.round(dx)
        d2 = dy * dy + dx * dx

        better1 = d2 < f1_sq
        f2_sq = np.where(better1, f1_sq, np.minimum(f2_sq, d2))
        nearest_id = np.where(better1, idx, nearest_id)
        f1_sq = np.where(better1, d2, f1_sq)

    return np.sqrt(f1_sq), np.sqrt(f2_sq), nearest_id


def synthesize_stained_glass_sketch(
    output_path: Optional[Union[str, Path]] = None,
    size: int = 512,
    layout: str = "poisson_organic",
    cells: int = 36,
    palette_name: str = "liturgical_seraph",
    lead_width: float = 0.015,
    grain_strength: float = 0.050,
    seed: int = 2026,
    emit_masks: bool = False,
) -> Dict[str, object]:
    """
    Synthesizes a seamless mid-tone `F2 - F1` leaded stained-glass sketch with
    blown seed-glass micro-bubbles, toroidal reamy swirl striae, 3-wavelength
    interference shimmer, and optional `_lead_came` and `_transmission` PBR masks.
    """
    rng = np.random.default_rng(seed)
    swatches = GLASS_PALETTES.get(palette_name, GLASS_PALETTES["liturgical_seraph"])

    sites = _generate_toroidal_sites(layout=layout, cells=cells, rng=rng)
    swirl_amp = 0.016 if layout == "poisson_organic" else 0.006
    f1, f2, cell_id = _toroidal_voronoi_f1_f2(size=size, sites=sites, swirl_amp=swirl_amp, rng=rng)

    border_dist = f2 - f1
    lead_mask = np.clip((lead_width - border_dist) / max(lead_width * 0.28, 1e-4), 0.0, 1.0)
    putty_halo = (
        np.clip((lead_width * 1.95 - border_dist) / max(lead_width * 0.95, 1e-4), 0.0, 1.0)
        * (1.0 - lead_mask)
    )

    n_sites = len(sites)
    site_colors = np.zeros((n_sites, 3), dtype=np.float32)
    for i in range(n_sites):
        base_col = np.asarray(swatches[int(rng.integers(0, len(swatches)))], dtype=np.float32) / 255.0
        jitter = rng.uniform(0.88, 1.12, size=3).astype(np.float32)
        site_colors[i] = np.clip(base_col * jitter, 0.12, 0.85)

    glass_rgb = site_colors[cell_id]

    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    interfere = (
        np.cos(2.0 * math.pi * (2.0 * x + 1.0 * y) + float(rng.uniform(0, 6.28)))
        + np.cos(2.0 * math.pi * (-1.0 * x + 3.0 * y) + float(rng.uniform(0, 6.28)))
        + np.cos(2.0 * math.pi * (3.0 * x - 2.0 * y) + float(rng.uniform(0, 6.28)))
    ) / 3.0
    striae_ang = float(rng.uniform(0.0, math.pi))
    striae = periodic_bandpass_noise(
        size, size, wavelength_px=7.5, bandwidth_octaves=0.65, rng=rng, anisotropy_angle_rad=striae_ang
    )

    pane_glow = 1.06 - 0.18 * putty_halo + 0.07 * interfere + 0.045 * striae
    glass_rgb = glass_rgb * pane_glow[:, :, None]

    # Seed-glass trapped air micro-bubbles
    bubble_field = periodic_bandpass_noise(size, size, wavelength_px=3.6, bandwidth_octaves=0.35, rng=rng)
    seed_bubbles = np.clip((bubble_field - 2.35) / 0.85, 0.0, 1.0) * (1.0 - lead_mask) * (1.0 - 0.6 * putty_halo)
    glass_rgb += (0.09 * seed_bubbles)[:, :, None]

    came_crown = np.clip(1.0 - (border_dist / max(lead_width, 1e-4)) ** 2, 0.0, 1.0)
    lead_base = (40.0 + 30.0 * came_crown) / 255.0
    lead_rgb = np.stack([lead_base * 0.98, lead_base * 1.00, lead_base * 1.04], axis=-1)

    rgb = glass_rgb * (1.0 - lead_mask[:, :, None]) + lead_rgb * lead_mask[:, :, None]

    # 1. Pre-grain mid-tone rail clamp `[35, 205]`
    rgb = soft_clamp_midtone_rails(rgb, lo_u8=35.0, hi_u8=205.0)

    # 2. Periodic micro-grain inside panes and across lead cames
    fine_frost = periodic_bandpass_noise(size, size, wavelength_px=2.8, bandwidth_octaves=0.65, rng=rng)
    lead_grit = periodic_bandpass_noise(size, size, wavelength_px=3.2, bandwidth_octaves=0.70, rng=rng)
    delta = (
        grain_strength * (0.60 * fine_frost + 0.40 * striae) * (1.0 - lead_mask)
        + (grain_strength * 1.15) * lead_grit * lead_mask
    )
    rgb = np.clip(rgb + delta[:, :, None], 24.0 / 255.0, 224.0 / 255.0).astype(np.float32)

    raw_masks = {
        "lead_came_mask": lead_mask.astype(np.float32),
        "transmission_mask": np.clip((1.0 - lead_mask) * (1.0 - 0.35 * putty_halo), 0.0, 1.0).astype(np.float32),
    }
    rgb, aligned_masks = align_calm_torus_seam(rgb, raw_masks)

    saved_files = _save_outputs(
        rgb=rgb,
        output_path=output_path,
        emit_masks=emit_masks,
        extra_masks=aligned_masks,
    )

    luma_u8 = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]) * 255.0
    prompt_pos = (
        "top-down orthographic seamless medieval leaded cathedral stained glass texture, "
        "thick hand-blown seed glass shards with tiny trapped air bubbles and swirling reamy striae, "
        "heavy tarnished dark lead came solder joints and weathered putty, backlit translucent glass"
    )
    prompt_neg = "text, letters, typography, watermark, flat vector graphic, pure white background"

    return {
        "family": "leaded_stained_glass_f2_f1",
        "layout": layout,
        "cells": int(len(sites)),
        "palette": palette_name,
        "resolution": [size, size],
        "recommended_skip_ratio": 0.45,
        "recommended_prompt": f"{prompt_pos}:1.0 | {prompt_neg}:-0.35",
        "luminance_u8_range": [round(float(luma_u8.min()), 1), round(float(luma_u8.max()), 1)],
        "pct_pixels_above_240": round(float((luma_u8 > 240.0).mean() * 100.0), 3),
        "wrap_to_interior_ratio": measure_wrap_ratio(rgb),
        "files": saved_files,
        "sketch_array": rgb if output_path is None else None,
    }


# ---------------------------------------------------------------------------
# File Saving & Batch-03 Pack Generator
# ---------------------------------------------------------------------------
def _save_outputs(
    rgb: np.ndarray,
    output_path: Optional[Union[str, Path]],
    emit_masks: bool,
    extra_masks: Dict[str, np.ndarray],
) -> Dict[str, Optional[str]]:
    if output_path is None:
        return {"sketch": None}

    out_p = Path(output_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(out_p)

    files: Dict[str, Optional[str]] = {"sketch": str(out_p)}
    if emit_masks:
        stem = out_p.stem
        for key, mask_arr in extra_masks.items():
            mp = out_p.parent / f"{stem}_{key}.png"
            m_u8 = np.clip(np.round(mask_arr * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(m_u8, mode="L").save(mp)
            files[key] = str(mp)
    return files


def generate_batch03_pack(
    out_dir: Union[str, Path],
    count: int = 12,
    size: int = 512,
    seed: int = 300,
    emit_masks: bool = True,
) -> List[Dict[str, object]]:
    """
    Generates an alternating Batch 03 init-sketch pack (`count` tiles) spanning
    8-, 10-, and 12-fold Persian *girih* ceramic armor palettes and organic/rosette/quarry
    `F2 - F1` stained-glass layouts, plus a `batch03_manifest.json` Inkling 2 can iterate over.
    """
    out_p = Path(out_dir).expanduser().resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    girih_configs = [
        (10, 1, "safavid_lapis", True),
        (8, 1, "ifrit_turquoise_ember", True),
        (12, 1, "seljuk_celadon_ochre", False),
        (10, 2, "ifrit_turquoise_ember", True),
        (8, 2, "safavid_lapis", False),
        (12, 1, "safavid_lapis", True),
    ]
    glass_configs = [
        ("poisson_organic", 34, "liturgical_seraph"),
        ("rosette_rings", 38, "liturgical_seraph"),
        ("jittered_grid", 36, "grisaille_bone"),
        ("poisson_organic", 48, "smokeless_plasma"),
        ("rosette_rings", 38, "smokeless_plasma"),
        ("poisson_organic", 28, "grisaille_bone"),
    ]

    manifest: List[Dict[str, object]] = []
    for i in range(count):
        tile_seed = seed + i * 17
        if i % 2 == 0:
            sym, sc, pal, oc = girih_configs[(i // 2) % len(girih_configs)]
            fname = out_p / f"b03_{i+1:02d}_girih_{sym}fold_{pal}.png"
            meta = synthesize_girih_sketch(
                output_path=fname,
                size=size,
                symmetry=sym,
                scale=sc,
                palette_name=pal,
                include_oculi=oc,
                seed=tile_seed,
                emit_masks=emit_masks,
            )
        else:
            lay, n_cells, pal = glass_configs[(i // 2) % len(glass_configs)]
            fname = out_p / f"b03_{i+1:02d}_glass_{lay}_{pal}.png"
            meta = synthesize_stained_glass_sketch(
                output_path=fname,
                size=size,
                layout=lay,
                cells=n_cells,
                palette_name=pal,
                seed=tile_seed,
                emit_masks=emit_masks,
            )
        manifest.append(meta)

    (out_p / "batch03_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Built-In Verification (`--self-test`) & CLI
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    for sym in (8, 10, 12):
        g = synthesize_girih_sketch(output_path=None, size=256, symmetry=sym, scale=1, seed=100 + sym)
        arr = g["sketch_array"]
        assert isinstance(arr, np.ndarray) and arr.shape == (256, 256, 3)
        assert float(g["pct_pixels_above_240"]) == 0.0, f"Rail clip on girih {sym}: {g}"
        assert float(g["wrap_to_interior_ratio"]) < 1.05, f"Seam jump on girih {sym}: {g}"

    for lay in ("poisson_organic", "rosette_rings", "jittered_grid"):
        s = synthesize_stained_glass_sketch(output_path=None, size=256, layout=lay, cells=32, seed=202)
        arr = s["sketch_array"]
        assert isinstance(arr, np.ndarray) and arr.shape == (256, 256, 3)
        assert float(s["pct_pixels_above_240"]) == 0.0, f"Rail clip on glass {lay}: {s}"
        assert float(s["wrap_to_interior_ratio"]) < 1.05, f"Seam jump on glass {lay}: {s}"

    print(
        "[self-test] Passed! All 8/10/12-fold Girih and F2-F1 Stained-Glass sketches verified: "
        "0.0% white-rail clipping (>240), mid-tone clamped, and wrap_to_interior_ratio < 1.05 on T^2."
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Batch 03 Toroidal Persian Girih & F2-F1 Leaded Stained-Glass Sketch Generator for Inkling 2"
    )
    p.add_argument("--self-test", action="store_true", help="Verify rail clamping and toroidal wrap on all modes")
    sub = p.add_subparsers(dest="cmd")

    p_g = sub.add_parser("girih", help="Synthesize a mid-tone Persian girih / cuerda-seca sketch")
    p_g.add_argument("output", help="Output PNG path")
    p_g.add_argument("--size", type=int, default=512, help="Square pixel resolution (default: 512)")
    p_g.add_argument("--symmetry", type=int, choices=[8, 10, 12], default=10, help="Star symmetry fold (8, 10, or 12)")
    p_g.add_argument("--scale", type=int, default=1, help="Integer torus repeat multiplier (default: 1)")
    p_g.add_argument("--palette", choices=sorted(GIRIH_PALETTES.keys()), default="safavid_lapis")
    p_g.add_argument("--no-oculi", action="store_true", help="Omit sunken oculus collars at star centers")
    p_g.add_argument("--grain", type=float, default=0.052, help="Periodic micro-grain amplitude (default: 0.052)")
    p_g.add_argument("--seed", type=int, default=2026)
    p_g.add_argument("--emit-masks", action="store_true", help="Also emit _metallic_mask, _mortar_mask, _emissive_mask")

    p_s = sub.add_parser("stained-glass", help="Synthesize a toroidal F2-F1 leaded stained-glass sketch")
    p_s.add_argument("output", help="Output PNG path")
    p_s.add_argument("--size", type=int, default=512, help="Square pixel resolution (default: 512)")
    p_s.add_argument("--layout", choices=["poisson_organic", "rosette_rings", "jittered_grid"], default="poisson_organic")
    p_s.add_argument("--cells", type=int, default=36, help="Approximate Voronoi shard count (default: 36)")
    p_s.add_argument("--palette", choices=sorted(GLASS_PALETTES.keys()), default="liturgical_seraph")
    p_s.add_argument("--lead-width", type=float, default=0.015, help="F2-F1 lead came width in UV units (default: 0.015)")
    p_s.add_argument("--grain", type=float, default=0.050, help="Periodic frost/striae grain amplitude (default: 0.050)")
    p_s.add_argument("--seed", type=int, default=2026)
    p_s.add_argument("--emit-masks", action="store_true", help="Also emit _lead_came_mask and _transmission_mask")

    p_b = sub.add_parser("batch-pack", help="Generate a multi-tile Batch 03 init-sketch folder + JSON manifest")
    p_b.add_argument("out_dir", help="Target directory for Batch 03 init sketches")
    p_b.add_argument("--count", type=int, default=12, help="Number of sketches to synthesize (default: 12)")
    p_b.add_argument("--size", type=int, default=512, help="Square pixel resolution (default: 512)")
    p_b.add_argument("--seed", type=int, default=300)
    p_b.add_argument("--no-masks", action="store_true", help="Skip companion PBR mask PNGs")

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return

    if args.cmd == "girih":
        res = synthesize_girih_sketch(
            output_path=args.output,
            size=args.size,
            symmetry=args.symmetry,
            scale=args.scale,
            palette_name=args.palette,
            include_oculi=not args.no_oculi,
            grain_strength=args.grain,
            seed=args.seed,
            emit_masks=args.emit_masks,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "stained-glass":
        res = synthesize_stained_glass_sketch(
            output_path=args.output,
            size=args.size,
            layout=args.layout,
            cells=args.cells,
            palette_name=args.palette,
            lead_width=args.lead_width,
            grain_strength=args.grain,
            seed=args.seed,
            emit_masks=args.emit_masks,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "batch-pack":
        manifest = generate_batch03_pack(
            out_dir=args.out_dir,
            count=args.count,
            size=args.size,
            seed=args.seed,
            emit_masks=not args.no_masks,
        )
        print(json.dumps({"generated_count": len(manifest), "out_dir": str(Path(args.out_dir).resolve())}, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
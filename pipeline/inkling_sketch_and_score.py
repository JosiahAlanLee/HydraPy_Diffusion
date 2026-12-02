#!/usr/bin/env python3
"""
inkling_sketch_and_score.py
===========================
Compact Pre-Init Grain Seeder & Interior Micro-Texture Scorer for Inkling 2's
Procedural Material Loop (pure `numpy` + `pillow` — importable module + CLI).

Why this exists (diagnosed from `batch-01.jpg`):
  1. `seed_sketch_grain()`: OpenAI's pixel UNet misinterprets smooth math sketches
     (sine dimples like `R1b`/`R2b`, Chladni rings like `R1c`/`R2c`, or smooth
     Voronoi distance fields like `R2a`) as out-of-focus camera bokeh and keeps
     them airbrushed. Seeding periodic band-passed mineral grit + micro-scratches
     onto smooth regions *before* `--init-image` wakes up the UNet's 3x3 conv
     filters without muddying sharp stamped glyphs (`R3b`) or drain holes (`R4c`),
     and recommends an adaptive `--skip-ratio` automatically.
  2. `score_generated_tile()`: Catches VLM false positives like `R3a` (sharp black
     Voronoi lines hiding dead-flat grey interiors + a glossy droplet hallucination)
     and rescues underrated tactile tiles (`R3c`, `R4a`) by measuring crack-excluded
     interior Laplacian micro-texture, pillow blur, glare spikes, directional sun
     bias, landmark blotches, and toroidal seam continuity.

Import usage inside Inkling 2:
  from inkling_sketch_and_score import seed_sketch_grain, score_generated_tile
  prep = seed_sketch_grain("sketch_raw.png", "sketch_seeded.png")
  # -> pass `sketch_seeded.png` and `prep["recommended_skip_ratio"]` to diffusion
  grade = score_generated_tile("render_out.png")
  # -> `grade["score_10"]`, `grade["flags"]`, `grade["tuning_hint"]`

CLI usage:
  python3 inkling_sketch_and_score.py seed raw_sketch.png seeded_sketch.png
  python3 inkling_sketch_and_score.py score render.png
  python3 inkling_sketch_and_score.py rank ./batch_02_dir
  python3 inkling_sketch_and_score.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Toroidal Spectral & Differential Primitives (Pure NumPy, Zero Seam Drift)
# ---------------------------------------------------------------------------
def circular_blur(field: np.ndarray, sigma_px: float) -> np.ndarray:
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


def periodic_bandpass_grain(
    h: int,
    w: int,
    wavelength_px: float,
    bandwidth_octaves: float,
    rng: np.random.Generator,
    anisotropy_angle_rad: Optional[float] = None,
) -> np.ndarray:
    """Generates unit-variance, zero-mean seamless periodic band-passed texture grain."""
    white = rng.standard_normal((h, w)).astype(np.float32)
    fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
    freq = np.sqrt(fy * fy + fx * fx)

    f0 = 1.0 / max(wavelength_px, 1.5)
    log_ratio = np.log2(np.clip(freq, 1e-6, None) / f0)
    env = np.exp(-0.5 * ((log_ratio / max(bandwidth_octaves, 0.15)) ** 2)).astype(np.float32)
    env[0, 0] = 0.0

    if anisotropy_angle_rad is not None:
        # Subtle directional brush/hammer tooth without breaking toroidal wrap
        ang = np.arctan2(fy, fx)
        dir_weight = 0.45 + 0.55 * (np.cos(ang - anisotropy_angle_rad) ** 2)
        env = env * dir_weight.astype(np.float32)

    filtered = np.fft.irfft2(np.fft.rfft2(white) * env, s=(h, w)).astype(np.float32)
    return filtered / max(float(np.std(filtered)), 1e-6)


def toroidal_grad_and_laplacian(luma: np.ndarray) -> Dict[str, np.ndarray]:
    n = np.roll(luma, 1, axis=0)
    s = np.roll(luma, -1, axis=0)
    w = np.roll(luma, 1, axis=1)
    e = np.roll(luma, -1, axis=1)
    gx = 0.5 * (e - w)
    gy = 0.5 * (s - n)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    lap = 4.0 * luma - (n + s + w + e)
    return {"gx": gx, "gy": gy, "grad_mag": grad_mag, "lap": lap}


# ---------------------------------------------------------------------------
# 1. Pre-Init Procedural Sketch Grain Seeder
# ---------------------------------------------------------------------------
def seed_sketch_grain(
    input_sketch: Union[str, Path, np.ndarray],
    output_path: Optional[Union[str, Path]] = None,
    grain_strength: Optional[float] = None,
    seed: int = 2026,
) -> Dict[str, object]:
    """
    Injects multi-scale toroidal micro-grain onto smooth procedural sketch interiors
    while protecting crisp crack/hole/glyph edges, and recommends an optimal `--skip-ratio`.
    """
    if isinstance(input_sketch, np.ndarray):
        arr = input_sketch.astype(np.float32)
        if arr.max() > 1.5:
            arr /= 255.0
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=-1)
    else:
        with Image.open(input_sketch) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

    h, w, _ = arr.shape
    luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    ops = toroidal_grad_and_laplacian(luma)

    # Identify crisp structural boundaries (glyph stamps, Voronoi cracks, punched holes)
    g_p85 = max(float(np.percentile(ops["grad_mag"], 85.0)), 0.02)
    edge_shield = np.clip(ops["grad_mag"] / (1.5 * g_p85), 0.0, 1.0)
    edge_shield = np.clip(circular_blur(edge_shield, sigma_px=1.0), 0.0, 1.0)
    interior_mask = 1.0 - 0.78 * edge_shield  # full grain in smooth interiors, light grain on sharp edges

    # Measure existing interior high-frequency roughness to auto-scale grain injection
    existing_hf = float(np.median(np.abs(ops["lap"][edge_shield < 0.35]))) if np.any(edge_shield < 0.35) else 0.01
    smoothness_deficit = float(np.clip((0.032 - existing_hf) / 0.032, 0.0, 1.0))

    if grain_strength is None:
        # Crisp sketches get gentle 0.075 tooth; smooth sine/SDF sketches get 0.165 grit
        eff_strength = 0.075 + 0.095 * smoothness_deficit
    else:
        eff_strength = float(grain_strength)

    # Gently flatten airbrushed parabolic SDF pillows inside cells without losing structure
    local_mean = circular_blur(luma, sigma_px=max(6.0, 0.08 * min(h, w)))
    deviation = arr - local_mean[:, :, None]
    tamed_arr = local_mean[:, :, None] + np.tanh(deviation * 1.35) / np.tanh(1.35)
    arr_base = (1.0 - 0.35 * smoothness_deficit) * arr + (0.35 * smoothness_deficit) * tamed_arr

    rng = np.random.default_rng(seed)
    fine_grit = periodic_bandpass_grain(h, w, wavelength_px=2.6, bandwidth_octaves=0.65, rng=rng)
    pore_grit = periodic_bandpass_grain(h, w, wavelength_px=6.5, bandwidth_octaves=0.75, rng=rng)
    tooth = periodic_bandpass_grain(
        h, w, wavelength_px=4.0, bandwidth_octaves=0.55, rng=rng, anisotropy_angle_rad=float(rng.uniform(0, math.pi))
    )

    composite_grain = (0.52 * fine_grit + 0.30 * pore_grit + 0.18 * tooth) * interior_mask
    # Tiny subtle warm/cool mineral tint jitter (`+/- 12%` of luma grain) so CLIP sees pigment
    tint_jitter = periodic_bandpass_grain(h, w, wavelength_px=9.0, bandwidth_octaves=0.8, rng=rng) * 0.12
    rgb_delta = np.stack(
        [
            composite_grain + tint_jitter,
            composite_grain,
            composite_grain - tint_jitter,
        ],
        axis=-1,
    )

    seeded = np.clip(arr_base + eff_strength * rgb_delta, 0.0, 1.0).astype(np.float32)

    # Recommend lower skip_ratio (more diffusion steps) when input sketch was smooth sinusoidal/SDF
    rec_skip_ratio = round(float(0.49 - 0.11 * smoothness_deficit), 2)

    if output_path is not None:
        out_p = Path(output_path).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        u8 = np.clip(np.round(seeded * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u8, mode="RGB").save(out_p)
    else:
        out_p = None

    return {
        "output_path": str(out_p) if out_p else None,
        "existing_interior_hf": round(existing_hf, 5),
        "smoothness_deficit": round(smoothness_deficit, 3),
        "applied_grain_strength": round(eff_strength, 4),
        "recommended_skip_ratio": rec_skip_ratio,
        "seeded_array": seeded if output_path is None else None,
    }


# ---------------------------------------------------------------------------
# 2. Crack-Excluded Interior Micro-Texture & PBR Suitability Scorer
# ---------------------------------------------------------------------------
def score_generated_tile(image_input: Union[str, Path, np.ndarray]) -> Dict[str, object]:
    """
    Evaluates a generated tile on a `0.0 - 10.0` scale for UZDoom / PBR suitability.
    Specifically catches:
      - `flat_sketch_passthrough` (e.g. `R3a`: sharp black lines, zero interior texture)
      - `pillow_blur` (e.g. `R1b`/`R2b`/`R1c`: airbrushed sine/SDF domes lacking micro-pores)
      - `glare_or_droplet_outlier` (localized specular highlight blob on matte stone/iron)
      - `lowfreq_blotch_landmark` (e.g. `R1a`: large dark smudges revealing the 2x2 grid)
      - `baked_directional_light` (strong top-left sun shadow fighting engine normal maps)
      - `visible_tile_seam` (non-toroidal edge jump)
    """
    if isinstance(image_input, np.ndarray):
        rgb = image_input.astype(np.float32)
        if rgb.max() > 1.5:
            rgb /= 255.0
        name = "<ndarray>"
    else:
        p = Path(image_input).expanduser().resolve()
        name = p.name
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

    h, w, _ = rgb.shape
    luma = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]).astype(np.float32)
    ops = toroidal_grad_and_laplacian(luma)
    abs_lap = np.abs(ops["lap"])

    # 1. Exclude top 22% gradient edges (cracks/grooves) so sharp lines can't mask dead-flat interiors
    edge_thresh = float(np.percentile(ops["grad_mag"], 78.0))
    interior = ops["grad_mag"] <= max(edge_thresh, 1e-4)

    # Measure patchwise interior texture across 16x16 blocks (catches half-blurry or flat cells)
    bh, bw = max(1, h // 16), max(1, w // 16)
    crop_h, crop_w = bh * 16, bw * 16
    lap_blocks = abs_lap[:crop_h, :crop_w].reshape(bh, 16, bw, 16).transpose(0, 2, 1, 3).reshape(bh * bw, 256)
    int_blocks = interior[:crop_h, :crop_w].reshape(bh, 16, bw, 16).transpose(0, 2, 1, 3).reshape(bh * bw, 256)

    block_interior_hf = []
    for lb, ib in zip(lap_blocks, int_blocks):
        vals = lb[ib] if int(ib.sum()) >= 32 else lb
        block_interior_hf.append(float(np.mean(vals)))
    block_hf_arr = np.asarray(block_interior_hf, dtype=np.float32)

    interior_hf_p25 = float(np.percentile(block_hf_arr, 25.0))
    interior_hf_med = float(np.median(block_hf_arr))

    # Ratio of fine pore energy (`sigma < 1.5px`) to mid pillow energy (`2px..10px`)
    fine_band = np.abs(luma - circular_blur(luma, 1.4))
    mid_band = np.abs(circular_blur(luma, 1.8) - circular_blur(luma, 9.0))
    micro_to_pillow_ratio = float(fine_band[interior].mean() / max(float(mid_band.mean()), 1e-5))

    # 2. Low-frequency repeat landmark variance (`sigma = 0.10 * min(h, w)`)
    lowfreq_map = circular_blur(luma, max(6.0, 0.10 * min(h, w)))
    lowfreq_std = float(np.std(lowfreq_map))

    # 3. Specular / droplet outlier check (tiny bright highlight spike far above p95)
    p50, p95, p998 = [float(np.percentile(luma, q)) for q in (50.0, 95.0, 99.8)]
    glare_jump = (p998 - p95) / max(p95 - p50, 0.06)

    # 4. Directional lighting bias (signed correlation between edge normal and brightness)
    blur_small = circular_blur(luma, 2.5)
    d_ops = toroidal_grad_and_laplacian(blur_small)
    dir_bias = float(
        math.hypot(float(np.mean(np.sign(d_ops["gx"]) * (d_ops["gx"] ** 2))), float(np.mean(np.sign(d_ops["gy"]) * (d_ops["gy"] ** 2))))
        / max(float(np.mean(d_ops["grad_mag"] ** 2)), 1e-6)
    )

    # 5. Toroidal wrap seam continuity
    int_step = 0.5 * (float(np.abs(luma[:, 1:] - luma[:, :-1]).mean()) + float(np.abs(luma[1:, :] - luma[:-1, :]).mean()))
    wrap_step = max(float(np.abs(luma[:, 0] - luma[:, -1]).mean()), float(np.abs(luma[0, :] - luma[-1, :]).mean()))
    seam_ratio = wrap_step / max(int_step, 1e-5)

    # --- Compute 0..10 Material Score & Actionable Flags for Inkling 2 ---
    flags: List[str] = []
    hints: List[str] = []

    # Sweet spot for physical stone/iron interior Laplacian is ~0.018..0.065
    tex_score = 4.5 * float(np.clip((interior_hf_p25 - 0.004) / 0.022, 0.0, 1.0))
    crisp_score = 2.5 * float(np.clip((micro_to_pillow_ratio - 0.18) / 0.34, 0.0, 1.0))
    even_score = 1.5 * float(np.clip(1.0 - max(0.0, lowfreq_std - 0.055) / 0.10, 0.0, 1.0))
    seam_score = 1.5 * float(np.clip(1.0 - max(0.0, seam_ratio - 1.15) / 0.75, 0.0, 1.0))
    score = tex_score + crisp_score + even_score + seam_score

    if interior_hf_p25 < 0.009:
        flags.append("flat_sketch_passthrough")
        score -= 2.2
        hints.append("Seed stronger interior grain before --init-image and lower --skip-ratio by ~0.08.")
    elif micro_to_pillow_ratio < 0.24:
        flags.append("pillow_blur")
        score -= 1.6
        hints.append("Smooth sketch blurred the UNet; run seed_sketch_grain() and drop --tv-scale to 75.")

    if interior_hf_med > 0.14:
        flags.append("fried_highfreq_noise")
        score -= 1.5
        hints.append("High-frequency static; raise --tv-scale slightly or lower --clip-guidance-scale.")

    if glare_jump > 1.35 and p998 > 0.88:
        flags.append("glare_or_droplet_outlier")
        score -= 1.1
        hints.append("Add 'matte diffuse surface, overcast ambient light:-0.4 specular highlight' to prompt.")

    if lowfreq_std > 0.105:
        flags.append("lowfreq_blotch_landmark")
        score -= 0.9
        hints.append("Run tile_pbr_pipeline.py landmark equalization to suppress 2x2 blotch repeat.")

    if dir_bias > 0.28:
        flags.append("baked_directional_light")
        score -= 0.8
        hints.append("Strong directional shadow bias; prompt 'flat top-down diffuse albedo, crevice AO only'.")

    if seam_ratio > 1.38:
        flags.append("visible_tile_seam")
        score -= 1.4
        hints.append("Enable circular Conv2d padding or toroidal cutout rolling.")

    final_score = round(float(np.clip(score, 0.0, 10.0)), 2)
    return {
        "file": name,
        "score_10": final_score,
        "verdict": "keep" if final_score >= 7.5 and not ("flat_sketch_passthrough" in flags or "pillow_blur" in flags) else "revise",
        "flags": flags,
        "tuning_hint": " ".join(hints) if hints else "Clean tactile micro-texture and even tiling.",
        "metrics": {
            "interior_laplacian_p25": round(interior_hf_p25, 5),
            "interior_laplacian_median": round(interior_hf_med, 5),
            "micro_to_pillow_ratio": round(micro_to_pillow_ratio, 4),
            "lowfreq_landmark_std": round(lowfreq_std, 4),
            "glare_jump": round(glare_jump, 3),
            "directional_light_bias": round(dir_bias, 3),
            "seam_wrap_ratio": round(seam_ratio, 3),
        },
    }


# ---------------------------------------------------------------------------
# Built-in Verification (`--self-test`) & CLI
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:256, 0:256].astype(np.float32) / 256.0

    # Case A: Flat grey Voronoi-like cells (mimicking R3a false positive)
    voronoi_lines = np.where((np.abs(np.sin(math.pi * 6 * x)) < 0.04) | (np.abs(np.sin(math.pi * 5 * y)) < 0.04), 0.08, 0.76)
    flat_tile = np.repeat(voronoi_lines[:, :, None], 3, axis=-1).astype(np.float32)

    # Case B: Smooth sinusoidal pillow (mimicking R1b / R2b)
    pillow = 0.5 + 0.25 * np.sin(2 * math.pi * 4 * x) * np.cos(2 * math.pi * 4 * y)
    pillow_tile = np.repeat(pillow[:, :, None], 3, axis=-1).astype(np.float32)

    # Case C: Seeded crisp stone/iron tile
    prep = seed_sketch_grain(pillow_tile, output_path=None, seed=99)
    crisp_tile = np.clip(prep["seeded_array"] + 0.06 * periodic_bandpass_grain(256, 256, 2.2, 0.7, rng)[:, :, None], 0.0, 1.0)

    s_flat = score_generated_tile(flat_tile)
    s_pillow = score_generated_tile(pillow_tile)
    s_crisp = score_generated_tile(crisp_tile)

    assert "flat_sketch_passthrough" in s_flat["flags"], f"Missed flat sketch: {s_flat}"
    assert ("pillow_blur" in s_pillow["flags"]) or ("flat_sketch_passthrough" in s_pillow["flags"]), f"Missed pillow: {s_pillow}"
    assert s_crisp["score_10"] > s_flat["score_10"] + 3.0 and s_crisp["score_10"] > s_pillow["score_10"] + 2.5
    print(
        f"[self-test] Passed! Scores -> flat R3a-like: {s_flat['score_10']}/10 ({s_flat['flags']}), "
        f"pillow R2b-like: {s_pillow['score_10']}/10 ({s_pillow['flags']}), "
        f"crisp seeded: {s_crisp['score_10']}/10."
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Inkling 2 Sketch Grain Seeder & Interior Micro-Texture Scorer")
    p.add_argument("--self-test", action="store_true", help="Run synthetic R3a/R2b/crisp verification")
    sub = p.add_subparsers(dest="cmd")

    p_seed = sub.add_parser("seed", help="Seed periodic micro-grain onto a procedural sketch before --init-image")
    p_seed.add_argument("input", help="Raw sketch image path")
    p_seed.add_argument("output", help="Output seeded sketch PNG path")
    p_seed.add_argument("--strength", type=float, default=None, help="Override auto grain strength (e.g. 0.14)")
    p_seed.add_argument("--seed", type=int, default=2026, help="Random seed")

    p_score = sub.add_parser("score", help="Score a single generated tile JSON")
    p_score.add_argument("image", help="Generated tile image path")

    p_rank = sub.add_parser("rank", help="Score and rank all PNG/JPG tiles in a folder")
    p_rank.add_argument("folder", help="Folder of generated tiles")

    args = p.parse_args()
    if args.self_test:
        run_self_test()
        return

    if args.cmd == "seed":
        res = seed_sketch_grain(args.input, args.output, grain_strength=args.strength, seed=args.seed)
        print(json.dumps(res, indent=2))
    elif args.cmd == "score":
        print(json.dumps(score_generated_tile(args.image), indent=2))
    elif args.cmd == "rank":
        folder = Path(args.folder).expanduser().resolve()
        imgs = sorted(
            [f for f in folder.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg") and "_preview" not in f.name]
        )
        ranked = sorted((score_generated_tile(f) for f in imgs), key=lambda d: float(d["score_10"]), reverse=True)  # type: ignore[arg-type]
        print(json.dumps(ranked, indent=2))
    else:
        p.print_help()


if __name__ == "__main__":
    main()
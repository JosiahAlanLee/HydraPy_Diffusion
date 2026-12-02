#!/usr/bin/env python3
"""Smoldering surface: shader -> diffusion (once) -> shader, with animated emission that never pulses.

  1. Pre-shader: a seamless charcoal crust (two scales of periodic Voronoi cracks) with dim ember-orange cracks, kept
     dark (the diffusion keeps the carrier's average brightness).
  2. Diffusion, once (classic sampler, one GPU turn): a smoldering material tile.
  3. Post-shader, every frame: emission is read from the tile itself (where it glows orange) plus the cracks, then
     animated by a slow heat field made of several periodic noise layers drifting at incommensurate speeds, so it
     never repeats. Each frame's total emission is renormalised to the same amount, so heat moves around the surface
     but the whole never brightens or dims. The crust itself doesn't move. The merged PBR post-shader lights it, and
     its ember filaments crawl along the cracks.

    smolder.py OUT_DIR [--seconds 10] [--size 512] [--skip 0.55] [--prompt "..."]
Outputs: carrier.png, tile.png, shaded.mp4 (lit preview), and the game layers albedo.png (static), emissive.mp4,
normal.png (static), plus emission_stats.json.
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sandwich2 as s2  # noqa: E402  (merged shaders loader, bilinear, write_mp4)

HERE = Path(__file__).resolve().parent.parent
PROMPT = ("smoldering charcoal crust, glowing orange embers deep in the cracks, black char and grey-white ash, "
          "cooling slag, heat-cracked, seamless tiling texture, flat orthographic:1.0 | flames, fire, smoke plume, "
          "bright yellow, glossy, plastic, cartoon:-0.6 | text, letters, watermark:-0.6")


def voronoi_cracks(s, n_side, width_px, rng):
    """Periodic Voronoi F2-F1 crack mask (1 = crack) on an s x s torus with ~n_side^2 cells."""
    gy, gx = np.mgrid[0:n_side, 0:n_side].astype(np.float64)
    sites = (np.stack([gx, gy], -1).reshape(-1, 2) + 0.5 + rng.uniform(-0.38, 0.38, (n_side * n_side, 2))) / n_side
    yy, xx = (np.mgrid[0:s, 0:s].astype(np.float64) + 0.5) / s
    f1 = np.full((s, s), 9.0); f2 = np.full((s, s), 9.0)
    for sx, sy in sites % 1.0:
        dx = xx - sx; dx -= np.round(dx)
        dy = yy - sy; dy -= np.round(dy)
        d = np.hypot(dx, dy)
        f2 = np.where(d < f1, f1, np.minimum(f2, d)); f1 = np.minimum(f1, d)
    border = (f2 - f1) * s
    return np.clip(1.0 - border / width_px, 0.0, 1.0)


def carrier(s, seed):
    rng = np.random.default_rng(seed)
    big = voronoi_cracks(s, 6, 5.0, rng)
    fine = voronoi_cracks(s, 15, 2.2, rng) * 0.7
    ms = s2.load_merged()
    g = ms.periodic_tile_noise(s, s, seed + 7, octaves=5).astype(np.float64)
    char = np.array([0.15, 0.13, 0.12])[None, None] * (1 + 0.35 * g[..., None])
    ash = np.clip((g - 0.55) / 0.3, 0, 1)[..., None] * np.array([0.42, 0.40, 0.38])[None, None]
    crack = np.maximum(big, fine)
    ember = np.array([0.72, 0.24, 0.07])[None, None]
    rgb = char + ash * 0.6
    rgb = rgb * (1 - crack[..., None]) + ember * crack[..., None] * (0.6 + 0.4 * big[..., None])
    return np.clip(rgb, 0, 1), crack


def blackbody(i):
    """Ember colour for emission intensity 0..1+: deep red -> orange -> pale yellow, roughly incandescent."""
    i = np.clip(i, 0, 1.6)[..., None]
    r = np.clip(i * 1.6, 0, 1); g = np.clip((i - 0.25) * 1.1, 0, 1) * 0.75; b = np.clip((i - 0.8) * 0.9, 0, 1) * 0.45
    return np.concatenate([r, g, b], -1) * np.clip(i, 0, 1.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--skip", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--prompt", default=PROMPT)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    s, n = a.size, int(round(a.seconds * a.fps))
    ms = s2.load_merged()

    # 1. pre-shader
    rgb, crack = carrier(s, a.seed)
    Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out / "carrier.png")
    print(f"[smolder] carrier brightness {rgb.mean() * 255:.0f}", flush=True)

    # 2. diffusion, once
    tile_png = out / "tile.png"
    if not tile_png.exists():
        t0 = time.time()
        r = subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", str(HERE / "classic_disco.py"),
                            "--init-image", str(out / "carrier.png"), "--size", str(s), "--tile", "--skip", str(a.skip),
                            "--steps", "250", "--seed", str(a.seed), "--prompt", a.prompt, "--output", str(tile_png)],
                           cwd=HERE, capture_output=True, text=True)
        if not tile_png.exists():
            raise SystemExit("diffusion failed:\n" + (r.stdout + r.stderr)[-2000:])
        print(f"[smolder] tile diffused in {time.time() - t0:.0f}s", flush=True)
    tile = np.asarray(Image.open(tile_png).convert("RGB"), np.float64) / 255

    # 3. emission base: where the tile glows (warm and bright relative to its neighbourhood) plus the cracks
    R, G, B = tile[..., 0], tile[..., 1], tile[..., 2]
    warm = np.clip((R - np.maximum(G, B) - 0.08) / 0.25, 0, 1) * np.clip((R - 0.25) / 0.4, 0, 1)
    E = np.clip(np.maximum(warm, 0.55 * crack * np.clip((R - 0.12) / 0.3, 0, 1)), 0, 1)
    E = ms.circular_gaussian_blur(E.astype(np.float32), 1.2).astype(np.float64)
    E_total = E.mean()
    # unlit albedo for the game: the glowing parts are emission, so darken them to char in the albedo
    albedo = tile * (1 - 0.75 * E[..., None]) + np.array([0.10, 0.08, 0.07]) * 0.75 * E[..., None]
    Image.fromarray((np.clip(albedo, 0, 1) * 255).round().astype(np.uint8)).save(out / "albedo.png")

    # heat field: periodic noise layers drifting at incommensurate speeds (never repeats), sampled on the torus
    layers = [ms.periodic_tile_noise(s, s, a.seed + 100 + k, octaves=o).astype(np.float64) for k, o in ((0, 3), (1, 4), (2, 5))]
    vel = [(0.031, 0.017), (-0.023, 0.041), (0.053, -0.037)]   # tiles per second
    gy, gx = np.meshgrid(np.arange(s, dtype=np.float64), np.arange(s, dtype=np.float64), indexing="ij")
    post = ms.PBRPostShader(s, a.seed)
    zero = np.zeros((s, s, 2), np.float32)
    seam = np.clip(crack, 0, 1).astype(np.float32)
    alb32 = np.clip(albedo, 0, 1).astype(np.float32)
    lit, nrm, _r, *_ = post.shade_subframe(alb32, alb32, seam, seam, zero, 0.0, 0.0, "stone", normal_strength=3.0,
                                           seam_glow=0.0, glass_caustics=0.0)
    Image.fromarray((np.clip(nrm, 0, 1) * 255).round().astype(np.uint8)).save(out / "normal.png")
    shaded, emissive, totals, means = [], [], [], []
    t0 = time.time()
    for f in range(n):
        t = f / a.fps
        h = sum(w * s2.bilinear(L, gx - vx * t * s, gy - vy * t * s) for (L, (vx, vy), w) in zip(layers, vel, (1.0, 0.7, 0.45)))
        heat = 0.5 + 0.5 * np.tanh(1.6 * h)
        em = E * (0.15 + 1.7 * heat ** 1.5)
        em *= E_total / max(em.mean(), 1e-9)                 # same total emission every frame: no pulse
        col = blackbody(em * 1.25)
        # lighting: the merged post-shader with its slow light orbit and its ember filaments crawling in the cracks
        res = post.shade_subframe(alb32, alb32, seam, seam, zero, 0.0, f / n, "stone", normal_strength=3.0,
                                  seam_glow=0.25, glass_caustics=0.0)
        lin = ms.srgb_to_linear(res[0]) + col                 # add emission in linear light
        frame = ms.linear_to_srgb(np.clip(lin / (1 + 0.15 * lin), 0, 1))
        shaded.append((np.clip(frame, 0, 1) * 255).round().astype(np.uint8))
        emissive.append((np.clip(ms.linear_to_srgb(np.clip(col, 0, 1)), 0, 1) * 255).round().astype(np.uint8))
        totals.append(float(em.mean())); means.append(float(shaded[-1].mean()))
        if f % 48 == 0:
            Image.fromarray(shaded[-1]).save(out / f"shaded_{f:04d}.png")
    s2.write_mp4(shaded, out / "shaded.mp4", a.fps)
    s2.write_mp4(emissive, out / "emissive.mp4", a.fps)
    st = {"frames": n, "emission_total_std_over_time": float(np.std(totals)), "shaded_brightness_mean": float(np.mean(means)),
          "shaded_brightness_std_over_time": float(np.std(means)), "emissive_coverage": float((E > 0.2).mean()),
          "post_seconds": round(time.time() - t0)}
    (out / "emission_stats.json").write_text(json.dumps(st, indent=1))
    print(f"[smolder] {json.dumps(st)}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Djinn armour skin: shader -> diffusion (once) -> shader, with violet smokeless fire leaking through the rib slits.

  1. Pre-shader: a seamless armour band (turquoise crackle-glaze ceramic with a gold eight-point star, riveted bronze
     straps, a rib cage of bronze bars with slits between them, a cobalt lapis tesserae band). The slits are the
     emission mask.
  2. Diffusion, once: the classic sampler turns it into material.
  3. Post-shader, every frame: violet-white fire flows sideways along the slits and breathes a soft halo onto the
     bronze around them, from noise layers drifting at unrelated speeds (never repeats). Total emission is the same in
     every frame, so it can't pulse. The merged PBR post-shader lights it as glaze: glossy ceramic, matte bronze.

    djinn_armor.py OUT_DIR [--seconds 10] [--size 512] [--skip 0.55]
Outputs: carrier.png, tile.png, shaded.mp4, emissive.mp4, and static albedo.png, normal.png, roughness.png.
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sandwich2 as s2  # noqa: E402
import smolder as sm    # noqa: E402  (voronoi_cracks)

HERE = Path(__file__).resolve().parent.parent
PROMPT = ("Persian djinn armour: turquoise crackle-glazed ceramic tiles with dark crazing lines and glossy pooled kiln glaze, cobalt lapis lazuli tesserae, riveted "
          "hammered bronze strapwork and rib bars, gold eight-pointed star inlay, violet-white smokeless fire glowing "
          "through the slits between the bronze ribs, seamless tiling texture, flat orthographic:1.0 | orange flames, "
          "smoke, cartoon, plastic, toy:-0.6 | fabric, cloth, leather, suede, folds:-0.7 | text, letters, watermark:-0.6")


def star8_mask(s, cx, cy, r):
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float64) + 0.5
    dx = xx - cx; dx -= np.round(dx / s) * s
    dy = yy - cy; dy -= np.round(dy / s) * s
    sq1 = np.maximum(np.abs(dx), np.abs(dy))
    sq2 = np.maximum(np.abs(dx + dy), np.abs(dx - dy)) / math.sqrt(2)
    return np.minimum(sq1, sq2) - r   # < 0 inside


def carrier(s, seed):
    ms = s2.load_merged()
    rng = np.random.default_rng(seed)
    k = s / 512.0
    y = (np.arange(s) + 0.5)[:, None] * np.ones((1, s))
    x = np.ones((s, 1)) * (np.arange(s) + 0.5)[None, :]
    g = ms.periodic_tile_noise(s, s, seed + 3, octaves=5).astype(np.float64)
    turq = np.array([0.18, 0.60, 0.60]) * (1 + 0.10 * g[..., None])
    craze = sm.voronoi_cracks(s, 22, 2.3 * k, rng)
    pool = 1 - ms.circular_gaussian_blur(craze.astype(np.float32), 5.0 * k).astype(np.float64)  # glaze pools mid-cell
    rgb = turq * (0.88 + 0.22 * pool[..., None]) * (1 - 0.72 * craze[..., None])
    bronze = np.array([0.52, 0.38, 0.20]) * (1 + 0.18 * g[..., None])
    emit = np.zeros((s, s))
    strap = np.zeros((s, s))

    def band(y0, y1):
        return ((y >= y0 * k) & (y < y1 * k)).astype(np.float64)

    # bronze straps with rivets
    for y0, y1 in ((200, 216), (299, 315), (430, 446)):
        m = band(y0, y1)
        rgb = rgb * (1 - m[..., None]) + bronze * m[..., None]
        strap = np.maximum(strap, m)
        cy = (y0 + y1) / 2 * k
        for cx in np.arange(16, 512, 32) * k:
            d = np.hypot(x - cx, y - cy)
            riv = np.clip((5.5 * k - d) / 1.2, 0, 1)
            rgb = rgb * (1 - riv[..., None]) + np.array([0.75, 0.58, 0.32]) * riv[..., None]
            ring = np.clip(1 - np.abs(d - 6.0 * k) / 1.2, 0, 1)
            rgb = rgb * (1 - 0.6 * ring[..., None])
    # rib cage: 4 bronze bars with 3 slits
    yb = 216
    for i in range(4):
        m = band(yb, yb + 14)
        shade = 0.85 + 0.3 * np.clip((y - yb * k) / (14 * k), 0, 1)  # rounded bar
        rgb = rgb * (1 - m[..., None]) + (bronze * shade[..., None]) * m[..., None]
        strap = np.maximum(strap, m)
        yb += 14
        if i < 3:
            m = band(yb, yb + 9)
            rgb = rgb * (1 - m[..., None]) + np.array([0.42, 0.18, 0.62]) * m[..., None]
            emit = np.maximum(emit, m)
            yb += 9
    # cobalt lapis tesserae band
    m = band(315, 430)
    tx, ty = np.floor(x / (16 * k)), np.floor(y / (16 * k))
    hue = np.sin(tx * 12.9898 + ty * 78.233) * 43758.5453
    hue = hue - np.floor(hue)
    cob = np.stack([0.10 + 0.06 * hue, 0.16 + 0.08 * hue, 0.52 + 0.12 * hue], -1)
    grout = ((np.mod(x, 16 * k) < 2 * k) | (np.mod(y, 16 * k) < 2 * k)).astype(np.float64)
    cob = cob * (1 - 0.7 * grout[..., None])
    rgb = rgb * (1 - m[..., None]) + cob * m[..., None]
    # gold eight-point stars in the ceramic panel (it wraps across the tile edge: rows 446..712)
    for cx in (128 * k, 384 * k):
        d = star8_mask(s, cx, 67 * k, 34 * k)
        fill = np.clip(-d / 1.5, 0, 1)
        rgb = rgb * (1 - fill[..., None]) + np.array([0.86, 0.64, 0.20]) * fill[..., None]
        edge = np.clip(1 - np.abs(d) / 1.6, 0, 1)
        rgb = rgb * (1 - 0.7 * edge[..., None])
    return np.clip(rgb, 0, 1), emit, strap


def violet(i):
    """Smokeless fire colour by intensity: deep violet -> magenta -> pink-white core."""
    i = np.clip(i, 0, 1.6)[..., None]
    r = np.clip(0.30 + 0.45 * i, 0, 1); g = np.clip((i - 0.85) * 1.2, 0, 1) * 0.8; b = np.clip(0.62 + 0.38 * i, 0, 1)
    return np.concatenate([r, g, b], -1) * i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--skip", type=float, default=0.62)
    ap.add_argument("--seed", type=int, default=2031)
    ap.add_argument("--prompt", default=PROMPT)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    s, n = a.size, int(round(a.seconds * a.fps))
    ms = s2.load_merged()

    rgb, slit, strap = carrier(s, a.seed)
    Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out / "carrier.png")
    print(f"[djinn] carrier brightness {rgb.mean() * 255:.0f}", flush=True)

    tile_png = out / "tile.png"
    if not tile_png.exists():
        t0 = time.time()
        r = subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", str(HERE / "classic_disco.py"),
                            "--init-image", str(out / "carrier.png"), "--size", str(s), "--tile", "--skip", str(a.skip),
                            "--steps", "250", "--seed", str(a.seed), "--prompt", a.prompt, "--output", str(tile_png)],
                           cwd=HERE, capture_output=True, text=True)
        if not tile_png.exists():
            raise SystemExit("diffusion failed:\n" + (r.stdout + r.stderr)[-2000:])
        print(f"[djinn] tile diffused in {time.time() - t0:.0f}s", flush=True)
    tile = np.asarray(Image.open(tile_png).convert("RGB"), np.float64) / 255

    # emission base: the slits, plus wherever the diffusion painted violet-white glow near them
    R, G, B = tile[..., 0], tile[..., 1], tile[..., 2]
    glowy = np.clip((np.minimum(R, B) - G - 0.05) / 0.25, 0, 1) * np.clip((R + B) / 2 - 0.35, 0, 1) / 0.35
    near = ms.circular_gaussian_blur(slit.astype(np.float32), 6.0).astype(np.float64)
    E = np.clip(np.maximum(slit, glowy * np.clip(near * 4, 0, 1)), 0, 1)
    halo = ms.circular_gaussian_blur(E.astype(np.float32), 5.0).astype(np.float64)
    E_total, H_total = E.mean(), halo.mean()
    albedo = tile * (1 - 0.8 * E[..., None]) + np.array([0.10, 0.05, 0.14]) * 0.8 * E[..., None]
    Image.fromarray((np.clip(albedo, 0, 1) * 255).round().astype(np.uint8)).save(out / "albedo.png")

    post = ms.PBRPostShader(s, a.seed)
    zero = np.zeros((s, s, 2), np.float32)
    matte = np.clip(strap + slit, 0, 1).astype(np.float32)   # glaze regime: low roughness on ceramic, matte bronze
    alb32 = np.clip(albedo, 0, 1).astype(np.float32)
    _, nrm, rough, *_ = post.shade_subframe(alb32, alb32, matte, matte, zero, 0.0, 0.0, "glaze", normal_strength=3.0,
                                            seam_glow=0.0, glass_caustics=0.0)
    Image.fromarray((np.clip(nrm, 0, 1) * 255).round().astype(np.uint8)).save(out / "normal.png")
    Image.fromarray((np.clip(rough, 0, 1) * 255).round().astype(np.uint8)).save(out / "roughness.png")

    layers = [ms.periodic_tile_noise(s, s, a.seed + 200 + i, octaves=o).astype(np.float64) for i, o in ((0, 4), (1, 5), (2, 3))]
    vel = [(0.19, 0.0), (-0.11, 0.013), (0.067, -0.021)]   # mostly along the slits; tiles per second
    gy, gx = np.meshgrid(np.arange(s, dtype=np.float64), np.arange(s, dtype=np.float64), indexing="ij")
    # flame tongues: the slit smeared upward with decay (flames rise above it), gated by noise that rises over time
    up_smear = np.zeros((s, s))
    for dy in range(1, int(22 * s / 512)):
        up_smear += np.roll(E, -dy, axis=0) * 0.88 ** dy
    up_smear = np.clip(up_smear * (1 - E), 0, None)
    tongue_noise = ms.periodic_tile_noise(s, s, a.seed + 300, octaves=5).astype(np.float64)
    T_total = None
    shaded, emissive, totals, means = [], [], [], []
    t0 = time.time()
    for f in range(n):
        t = f / a.fps
        h = sum(w * s2.bilinear(L, gx - vx * t * s, gy - vy * t * s) for (L, (vx, vy), w) in zip(layers, vel, (1.0, 0.6, 0.4)))
        heat = 0.5 + 0.5 * np.tanh(1.8 * h)
        core = E * (0.08 + 1.9 * heat ** 2.4)                     # small hot cores, mostly dim violet
        core *= E_total / max(core.mean(), 1e-9)
        glow = halo * (0.3 + 1.2 * heat)
        glow *= H_total / max(glow.mean(), 1e-9)
        lick = s2.bilinear(tongue_noise, gx - 0.035 * t * s, gy + 0.23 * t * s)   # rises (screen up = -y)
        if T_total is None:
            T_total = float((up_smear * np.clip((lick + 0.05) / 0.55, 0, 1) ** 1.5).mean())
        tongues = up_smear * np.clip((lick + 0.05) / 0.55, 0, 1) ** 1.5
        tongues *= T_total / max(tongues.mean(), 1e-9)
        col = violet(core * 0.75) + 0.45 * violet(glow * 0.7) + 0.55 * violet(tongues * 0.8)
        res = post.shade_subframe(alb32, alb32, matte, matte, zero, 0.0, f / n, "glaze", normal_strength=3.0,
                                  seam_glow=0.0, glass_caustics=0.0)
        lin = ms.srgb_to_linear(res[0]) + col
        frame = ms.linear_to_srgb(np.clip(lin / (1 + 0.15 * lin), 0, 1))
        shaded.append((np.clip(frame, 0, 1) * 255).round().astype(np.uint8))
        emissive.append((np.clip(ms.linear_to_srgb(np.clip(col, 0, 1)), 0, 1) * 255).round().astype(np.uint8))
        totals.append(float(core.mean() + glow.mean() + tongues.mean())); means.append(float(shaded[-1].mean()))
        if f % 48 == 0:
            Image.fromarray(shaded[-1]).save(out / f"shaded_{f:04d}.png")
    s2.write_mp4(shaded, out / "shaded.mp4", a.fps)
    s2.write_mp4(emissive, out / "emissive.mp4", a.fps)
    st = {"frames": n, "emission_total_std_over_time": float(np.std(totals)),
          "shaded_brightness_mean": float(np.mean(means)), "shaded_brightness_std_over_time": float(np.std(means)),
          "post_seconds": round(time.time() - t0)}
    (out / "emission_stats.json").write_text(json.dumps(st, indent=1))
    print(f"[djinn] {json.dumps(st)}", flush=True)


if __name__ == "__main__":
    main()

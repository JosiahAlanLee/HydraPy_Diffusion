#!/usr/bin/env python3
"""Fit the diffusion skin to the Armored Djinn R2 draft.

The draft's 2048 atlas is a 4x4 grid of 512 material tiles; every part samples its material's tile (box projection
inside 0.05-0.95 of the tile). So the fit is: replace each material tile with a diffused one, and animate the three
violet core tiles with smokeless fire.

    djinn_fit.py tiles      diffuse the material tiles (one GPU turn each; skips tiles already made)
    djinn_fit.py atlas      compose basecolor + normal atlases from them
    djinn_fit.py emissive   write the animated emissive atlas frames (cores only; everything else black)
"""
import subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sandwich2 as s2   # noqa: E402
import smolder as sm     # noqa: E402

HERE = Path(__file__).resolve().parent.parent
MODEL = HERE / "models/djinn_r2"
FIT = MODEL / "fit"
T = 512
NAMES = ["bronze", "gold", "turquoise", "cobalt", "cloth", "dark_iron", "core", "core_light", "core_violet", "tile", "carved"]
SUFFIX = ", seamless tiling texture, flat orthographic:1.0 | glossy smooth plastic, cartoon, toy:-0.6 | text, letters, watermark:-0.6"
PROMPTS = {
    "bronze": "hammered bronze armour plate, worn green-brown patina, dents, tool marks and scratches" + SUFFIX,
    "gold": "hammered gold metal engraved with fine Persian arabesque, worn and rubbed" + SUFFIX,
    "turquoise": "turquoise crackle-glazed Persian ceramic tile with dark crazing lines and glossy pooled kiln glaze" + SUFFIX
                 + " | fabric, cloth, leather, suede, folds:-0.7",
    "cobalt": "cobalt blue enamelled steel armour lames, deep glossy lapis glaze, fine scratches and wear" + SUFFIX,
    "cloth": "dark indigo quilted padded cloth, heavy stitching, worn and dusty" + SUFFIX,
    "tile": "Persian mosaic of tiny turquoise and lapis tesserae with gold flecks and dark grout lines" + SUFFIX,
    "carved": "carved turquoise glazed ceramic architectural relief, deep muqarnas cells, crazed glaze" + SUFFIX
              + " | fabric, cloth, leather, suede, folds:-0.7",
}
SKIP = {"turquoise": 0.6, "carved": 0.55, "tile": 0.6}


def atlas_tile(im, i):
    return im.crop((i % 4 * T, i // 4 * T, i % 4 * T + T, i // 4 * T + T))


def tiles():
    (FIT / "tiles").mkdir(parents=True, exist_ok=True)
    base = Image.open(MODEL / "djinn_basecolor.png").convert("RGB")
    for name, prompt in PROMPTS.items():
        out = FIT / "tiles" / f"{name}.png"
        if out.exists():
            continue
        car = np.asarray(atlas_tile(base, NAMES.index(name)), np.float64) / 255
        if name in ("turquoise", "carved"):  # give the glaze a crackle the diffusion can hold on to
            craze = sm.voronoi_cracks(T, 20, 2.3, np.random.default_rng(7))
            car = car * (1 - 0.6 * craze[..., None])
        cp = FIT / "tiles" / f"{name}_carrier.png"
        Image.fromarray((np.clip(car, 0, 1) * 255).round().astype(np.uint8)).save(cp)
        t0 = time.time()
        subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", str(HERE / "classic_disco.py"),
                        "--init-image", str(cp), "--size", str(T), "--tile", "--skip", str(SKIP.get(name, 0.55)),
                        "--steps", "250", "--seed", str(100 + NAMES.index(name)), "--prompt", prompt, "--output", str(out)],
                       cwd=HERE, capture_output=True, text=True)
        print(f"[fit] {name}: {'ok' if out.exists() else 'FAILED'} in {time.time() - t0:.0f}s", flush=True)


def atlas():
    ms = s2.load_merged()
    base = Image.open(MODEL / "djinn_basecolor.png").convert("RGB")
    norm = Image.open(MODEL / "djinn_normal.png").convert("RGB")
    for name in PROMPTS:
        p = FIT / "tiles" / f"{name}.png"
        if not p.exists():
            continue
        tile = Image.open(p).convert("RGB")
        i = NAMES.index(name)
        pos = (i % 4 * T, i // 4 * T)
        base.paste(tile, pos)
        lum = np.asarray(tile, np.float32).mean(2) / 255
        h = ms.circular_gaussian_blur(lum, 1.0)
        n = ms.toroidal_scharr_normals(h, strength=6.0)
        norm.paste(Image.fromarray((np.clip(n * 0.5 + 0.5, 0, 1) * 255).round().astype(np.uint8)), pos)
    base.save(FIT / "fit_basecolor.png"); norm.save(FIT / "fit_normal.png")
    print("[fit] atlases written", flush=True)


def violet(i):
    i = np.clip(i, 0, 1.6)[..., None]
    r = np.clip(0.30 + 0.45 * i, 0, 1); g = np.clip((i - 0.85) * 1.2, 0, 1) * 0.8; b = np.clip(0.62 + 0.38 * i, 0, 1)
    return np.concatenate([r, g, b], -1) * i


def emissive(frames=72, fps=24):
    """Animated smokeless fire in the three core tiles: drifting heat, rising licks, constant total per tile."""
    ms = s2.load_merged()
    d = FIT / "emissive"; d.mkdir(parents=True, exist_ok=True)
    gy, gx = np.meshgrid(np.arange(T, dtype=np.float64), np.arange(T, dtype=np.float64), indexing="ij")
    layers = [ms.periodic_tile_noise(T, T, 500 + k, octaves=o).astype(np.float64) for k, o in ((0, 4), (1, 5), (2, 3))]
    vel = [(0.05, 0.31), (-0.07, 0.19), (0.03, 0.47)]   # mostly rising: +v in texture rows is downward, so pull from below
    base_level = {"core": 0.85, "core_light": 1.15, "core_violet": 0.55}
    for f in range(frames):
        t = f / fps
        h = sum(w * s2.bilinear(L, gx - vx * t * T, gy + vy * t * T) for (L, (vx, vy), w) in zip(layers, vel, (1.0, 0.6, 0.4)))
        heat = 0.5 + 0.5 * np.tanh(1.7 * h)
        canvas = np.zeros((4 * T, 4 * T, 3))
        for name, lvl in base_level.items():
            i = NAMES.index(name)
            e = lvl * (0.25 + 1.5 * heat ** 2.0)
            e *= lvl * 0.9 / max(e.mean(), 1e-9)          # same total per tile every frame
            canvas[i // 4 * T:(i // 4 + 1) * T, i % 4 * T:(i % 4 + 1) * T] = violet(e)
        Image.fromarray((np.clip(canvas, 0, 1) * 255).round().astype(np.uint8)).save(d / f"emissive_{f + 1:04d}.png")
    print(f"[fit] {frames} emissive frames", flush=True)


if __name__ == "__main__":
    {"tiles": tiles, "atlas": atlas, "emissive": emissive}[sys.argv[1]]()

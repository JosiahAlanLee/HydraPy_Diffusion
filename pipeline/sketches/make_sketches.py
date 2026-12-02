"""Two tiny tileable generative sketches (256x256) to use as diffusion init images.
Everything wraps around the edges by construction, so the sketch itself already tiles."""
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
OUT = Path(__file__).parent
rng = np.random.default_rng(7)
yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)


def tile_noise(octaves=4, seed=0):
    """Sum of sines with whole-number frequencies: periodic over the canvas, so it tiles."""
    r = np.random.default_rng(seed)
    acc = np.zeros((N, N), np.float32)
    for o in range(octaves):
        for _ in range(3):
            fx, fy = r.integers(1, 3 * 2 ** o + 1, size=2)
            ph = r.uniform(0, 2 * np.pi)
            acc += np.sin(2 * np.pi * (fx * xx + fy * yy) / N + ph) / (o + 1)
    return (acc - acc.min()) / (acc.max() - acc.min())


# A. Flagstones: Voronoi cells with wrap-around distance, dark mortar between them
pts = rng.uniform(0, N, size=(26, 2))
d = []
for px, py in pts:
    dx = np.abs(xx - px); dx = np.minimum(dx, N - dx)
    dy = np.abs(yy - py); dy = np.minimum(dy, N - dy)
    d.append(np.hypot(dx, dy))
d = np.sort(np.stack(d), axis=0)
cell = np.argmin(np.stack([np.minimum(np.abs(xx - px), N - np.abs(xx - px)) ** 2 +
                           np.minimum(np.abs(yy - py), N - np.abs(yy - py)) ** 2 for px, py in pts]), axis=0)
shade = rng.uniform(0.45, 0.75, size=len(pts))[cell]
mortar = np.clip((d[1] - d[0]) / 5.0, 0, 1)
g = (shade * (0.8 + 0.2 * tile_noise(seed=1))) * (0.25 + 0.75 * mortar)
rgb = np.stack([g * 1.05, g * 0.95, g * 0.85], -1)
Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(OUT / "flagstones.png")

# B. Riveted panels: 2x2 plates with seams, rivet rows, rust blotches
plate = 128
u, v = xx % plate, yy % plate
seam = np.minimum(np.minimum(u, plate - u), np.minimum(v, plate - v))
base = 0.55 + 0.1 * tile_noise(seed=2)
img = base * np.clip(seam / 3.0, 0.25, 1.0)
for cx in np.arange(10, plate, 18):
    for cy in (9, plate - 9):
        for (a, b) in ((cx, cy), (cy, cx)):
            du = np.minimum(np.abs(u - a), plate - np.abs(u - a))
            dv = np.minimum(np.abs(v - b), plate - np.abs(v - b))
            r = np.hypot(du, dv)
            img = np.where(r < 3.2, 0.8 - 0.12 * r, img)
rust = np.clip((tile_noise(octaves=5, seed=3) - 0.55) * 3.0, 0, 1)
rgb = np.stack([img * (1 - rust) + rust * 0.45, img * (1 - rust) + rust * 0.22, img * (1 - rust) + rust * 0.1], -1)
Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(OUT / "riveted.png")
print("wrote", OUT / "flagstones.png", OUT / "riveted.png")

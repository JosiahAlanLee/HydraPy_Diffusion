#!/bin/zsh
# The nave sandwich: glow pass (post-shader tracery on the stone) -> wait for the diffused, filtered frames ->
# composite (glow screened over them with a soft bloom) -> videos.
cd ~/clip-diffusion
for s in 0 132 264 396; do
  e=$((s+132)); [[ -f $(printf "scenes/nave/render/glow/f%04d.png" $((e-1))) ]] && continue
  .venv/bin/python scenes/nave/turn.py scenes/nave/fly.sh glow $s $e 2>&1 | grep -E "NAVE|Error|Traceback"
done
until [[ -f scenes/nave/moving/deflicker/f0527.png ]]; do sleep 60; done
.venv/bin/python - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "clip-diffusion/animation"))
import numpy as np, smooth_pass as sp
from PIL import Image, ImageFilter
N = Path.home() / "clip-diffusion/scenes/nave"
out = N / "sandwich"; out.mkdir(exist_ok=True)
K = 0.85
def blur(a, r):
    return np.asarray(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r)), np.float32) / 255
for i in range(528):
    D = sp.load(N / "moving/deflicker" / f"f{i:04d}.png")
    G = sp.load(N / "render/glow" / f"f{i:04d}.png")
    Gc = np.clip(G + 0.6 * blur(G, 3) + 0.35 * blur(G, 10), 0, 1)
    F = 1 - (1 - D) * (1 - K * Gc)                       # screen: light added on top, never darkening
    Image.fromarray((np.clip(F, 0, 1) * 255).round().astype(np.uint8)).save(out / f"f{i:04d}.png")
S = [sp.load(out / f"f{i:04d}.png") for i in range(144, 528)]
R = [sp.load(N / "render/beauty_moving" / f"f{i:04d}.png") for i in range(144, 528)]
D = [sp.load(N / "moving/deflicker" / f"f{i:04d}.png") for i in range(144, 528)]
sp.encode(N / "sandwich.mp4", S, 12, scale=1)
sp.encode(N / "sandwich_layers.mp4", [np.concatenate([r, d, s], 0) for r, d, s in zip(R, D, S)], 12, scale=1)
print("[sandwich] done: flicker-free layers composited")
PY

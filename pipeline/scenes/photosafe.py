#!/usr/bin/env python3
"""Photosensitivity check (Josiah's rule for anything leaving the machine): no flashing above 2 Hz and no luminance
step of 10% or more. Per frame pair: the step in mean relative luminance (Rec.709, linearised sRGB), globally and over
a 16x8 grid of regions; a 'flash' is a pair of opposite steps of >= 10% within one second in the same region.
    photosafe.py FRAMES_DIR [--fps 12] [--first 0]
"""
import argparse, sys
from pathlib import Path
import numpy as np
from PIL import Image

def lum(p):
    a = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255
    a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return a @ np.array([0.2126, 0.7152, 0.0722], np.float32)

ap = argparse.ArgumentParser(); ap.add_argument("frames"); ap.add_argument("--fps", type=int, default=12)
ap.add_argument("--first", type=int, default=0)
a = ap.parse_args()
files = sorted(Path(a.frames).glob("f*.png"))[a.first:]
G = []; R = []
for f in files:
    L = lum(f); H, W = L.shape
    G.append(L.mean()); R.append(L[: H // 8 * 8, : W // 16 * 16].reshape(8, H // 8, 16, W // 16).mean((1, 3)))
G, R = np.array(G), np.array(R)
dg, dr = np.diff(G), np.diff(R, axis=0)
flashes = 0
for i in range(len(dr)):
    for j in range(i + 1, min(i + a.fps, len(dr))):
        flashes += int(np.sum((np.abs(dr[i]) >= 0.10) & (np.abs(dr[j]) >= 0.10) & (np.sign(dr[i]) != np.sign(dr[j]))))
print(f"{a.frames}: {len(files)} frames | largest global luminance step {np.abs(dg).max() * 100:.2f}% | "
      f"largest regional step {np.abs(dr).max() * 100:.2f}% | regional steps >= 10%: {int((np.abs(dr) >= 0.10).sum())} | "
      f"flash pairs within 1 s: {flashes} -> {'PASS' if flashes == 0 and np.abs(dr).max() < 0.10 else 'CHECK'}")

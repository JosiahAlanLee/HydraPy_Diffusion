#!/usr/bin/env python3
"""Diffuse once, then move: animate a finished seamless diffusion tile by an exact material map.

Every frame is the same texture sampled at its material coordinates, so there is no flicker by construction, and
the loop closes exactly because the drift is a whole tile per loop. CPU only.

    warp_demo.py TILE.png OUT_DIR --motion gyre|wave [--frames 64] [--size 512]
"""
import argparse, math
from pathlib import Path

import av
import numpy as np
from PIL import Image


def sample(tex, um, vm):
    """Periodic bilinear sample of tex (HxWx3) at material coords in tile units."""
    h, w = tex.shape[:2]
    x, y = um * w - 0.5, vm * h - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    x0 %= w; y0 %= h; x1 = (x0 + 1) % w; y1 = (y0 + 1) % h
    return ((tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx) * (1 - fy) + (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy)


def material_map(motion, s, tau):
    """Where each screen pixel's material sits at loop time tau in [0, 1). Whole-tile drift per loop, so tau=1 == 0."""
    v, u = np.meshgrid((np.arange(s) + 0.5) / s, (np.arange(s) + 0.5) / s, indexing="ij")
    ph = 2 * math.pi * tau
    if motion == "gyre":  # two counter-rotating gyres churning while the whole field creeps one tile per loop
        e = 0.045
        um = u - tau - e * np.sin(2 * math.pi * u + ph) * np.cos(2 * math.pi * v)
        vm = v + e * np.cos(2 * math.pi * u + ph) * np.sin(2 * math.pi * v)
    else:  # travelling wave through the material, plus a one-tile drift
        um = u - tau
        vm = v - 0.05 * np.sin(2 * math.pi * 2 * u - ph) - 0.015 * np.sin(2 * math.pi * (3 * u + v) + ph)
    return um % 1.0, vm % 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tile"); ap.add_argument("out")
    ap.add_argument("--motion", default="gyre", choices=["gyre", "wave"])
    ap.add_argument("--frames", type=int, default=64); ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    tex = np.asarray(Image.open(a.tile).convert("RGB").resize((a.size, a.size), Image.LANCZOS), np.float32)
    out = Path(a.out); (out / "frames").mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(a.frames):
        um, vm = material_map(a.motion, a.size, i / a.frames)
        f = sample(tex, um, vm).clip(0, 255).astype(np.uint8)
        Image.fromarray(f).save(out / "frames" / f"frame_{i:04d}.png")
        frames.append(f)
    c = av.open(str(out / f"{Path(a.tile).stem}_{a.motion}.mp4"), "w")
    st = c.add_stream("libx264", rate=a.fps); st.width = st.height = a.size; st.pix_fmt = "yuv420p"; st.options = {"crf": "16"}
    for f in frames * 3:
        for p in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
            c.mux(p)
    for p in st.encode():
        c.mux(p)
    c.close()
    d = [np.abs(frames[i].astype(np.float32) - frames[i - 1]).mean() for i in range(1, len(frames))]
    print(f"{a.motion}: raw step mean {np.mean(d):.1f}, wrap {np.abs(frames[0].astype(np.float32) - frames[-1]).mean():.1f}"
          f" -> {out}/{Path(a.tile).stem}_{a.motion}.mp4")


if __name__ == "__main__":
    main()

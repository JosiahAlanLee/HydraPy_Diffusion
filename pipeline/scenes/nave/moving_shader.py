#!/usr/bin/env python3
"""The moving shader for the nave: a HydraPy patch rendered as an animated texture (CPU), to be wrapped onto the
stone in world space by the Blender render. Cold palette (no amber), slow, flowing, never pulsing.

    moving_shader.py [OUT_DIR] [--frames 528 --fps 12 --size 512]
"""
import argparse, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path.home() / "dev/hydrapy-claude"))   # the HydraPy checkout, read only
import hydrapy as hp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(Path(__file__).resolve().parent / "shader_tex"))
    ap.add_argument("--frames", type=int, default=528); ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    # drifting cells, gently warped by a slow oscillator, cobalt to ice-blue; a faint kaleidoscopic tracery on top
    cells = hp.voronoi(5, 0.06, 0.25).modulate(hp.osc(3, 0.015, 0).rotate(0, 0.008), 0.22)
    tracery = hp.osc(24, 0.01, 0).kaleid(8).rotate(0, 0.004).luma(0.55, 0.15)
    (cells.color(0.25, 0.48, 1.0).add(tracery.color(0.55, 0.75, 1.0), 0.35).contrast(1.25)).out(hp.o0)
    hp.render(hp.o0)
    t0 = time.time()
    prev, ch = None, []
    for i, f in enumerate(hp.iter_frames(seconds=a.frames / a.fps, fps=a.fps, size=(a.size, a.size))):
        Image.fromarray(f).save(out / f"f{i:04d}.png")
        x = f.astype(np.float32)
        if prev is not None:
            ch.append(float(np.abs(x - prev).mean()))
        prev = x
    print(f"[shader] {i + 1} frames in {time.time() - t0:.0f} s; its own change per frame {np.mean(ch):.2f}/255 "
          f"(limit 3); mean RGB {np.round(prev.mean((0, 1)))}")


if __name__ == "__main__":
    main()

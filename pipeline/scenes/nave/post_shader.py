#!/usr/bin/env python3
"""The TOP slice of the nave sandwich: only the tracery of the moving shader (same chain, same clock), as luminous
ice-white lines on black, to be rendered as a glow pass and screened over the diffused frames so the lines stay crisp.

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
    ap.add_argument("out", nargs="?", default=str(Path(__file__).resolve().parent / "post_tex"))
    ap.add_argument("--frames", type=int, default=528); ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    # the same tracery as the bottom slice (osc 24 / kaleid 8 / rotate 0.004), drawn as thin bright lines on black
    tracery = hp.osc(24, 0.01, 0).kaleid(8).rotate(0, 0.004).luma(0.62, 0.06)
    tracery.edge(1).color(0.8, 0.92, 1.0).contrast(1.6).out(hp.o0)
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

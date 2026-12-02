#!/usr/bin/env python3
"""Motion-compensated deflicker for the Armature fly-throughs (CPU), in the manner of temporal anti-aliasing.

    deflicker.py nave|tower [--alpha 0.75] [--out deflicker]

We know where every pixel came from: its world position, projected into the previous camera. So each output frame is
    S_t = alpha * clamp(S_{t-1} carried to t) + (1 - alpha) * D_t      where the carry is valid (same surface)
    S_t = D_t                                                         where it is not (newly revealed, off-frame)
with D_t the diffused frame. The carried colour is clamped to the 3x3 neighbourhood range of D_t (widened a little),
as TAA does, so real changes (light, new structure) pass straight through instead of leaving ghost trails, while the
frame-to-frame boil inside that range is averaged away. Flicker is measured as the mean change of each frame against
the previous frame carried through the camera, on valid pixels, before and after.
"""
import argparse, importlib.util, sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path.home() / "clip-diffusion"
sys.path.insert(0, str(HERE / "animation"))


def neighbourhood(img):
    pad = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
    H, W = img.shape[:2]
    stack = np.stack([pad[dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)])
    return stack.min(0), stack.max(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", choices=["nave", "tower"])
    ap.add_argument("--alpha", type=float, default=0.75); ap.add_argument("--margin", type=float, default=0.04)
    ap.add_argument("--out", default="deflicker")
    ap.add_argument("--src", default="diffused", help="run folder under the scene (frames/ inside it)")
    ap.add_argument("--range", type=int, nargs=2, default=None)
    a = ap.parse_args()
    path = HERE / "scenes" / a.scene / f"{a.scene}_diffuse.py"
    spec = importlib.util.spec_from_file_location(f"{a.scene}_diffuse", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    src = HERE / "scenes" / a.scene / a.src / "frames"
    out = HERE / "scenes" / a.scene / a.src / a.out; out.mkdir(exist_ok=True)
    first, n = (a.range if a.range else (0, len(list(src.glob("f*.png")))))
    before, after = [], []
    S = Dprev = None
    for t in range(first, n):
        D = mod.load_rgb(src / f"f{t:04d}.png")
        H, W = D.shape[:2]
        if t == first:
            S = D
        else:
            P = mod.load_pos(t)
            carried_S, valid = mod.carried(S, P, t, W, H)
            carried_D, _ = mod.carried(Dprev, P, t, W, H)
            lo, hi = neighbourhood(D)
            c = np.clip(carried_S, lo - a.margin, hi + a.margin)
            v = valid[..., None]
            S_new = np.where(v, a.alpha * c + (1 - a.alpha) * D, D)
            if t >= max(mod.PREROLL, first + 8):
                before.append(float(np.abs(D - carried_D)[valid].mean()) * 255)
                after.append(float(np.abs(S_new - carried_S)[valid].mean()) * 255)
            S = S_new
        Dprev = D
        Image.fromarray((np.clip(S, 0, 1) * 255).round().astype(np.uint8)).save(out / f"f{t:04d}.png")
    import smooth_pass as sp
    k0 = max(mod.PREROLL, first)
    F = [sp.load(out / f"f{i:04d}.png") for i in range(k0, n)]
    O = [sp.load(src / f"f{i:04d}.png") for i in range(k0, n)]
    sp.encode(out.parent / f"{a.scene}_{a.out}.mp4", F, mod.FPS, scale=1)
    sp.encode(out.parent / f"{a.scene}_before_after_{a.out}.mp4", [np.concatenate([o, f], 0) for o, f in zip(O, F)], mod.FPS, scale=1)
    print(f"[deflicker] {a.scene} alpha {a.alpha}: flicker (change beyond the camera motion) {np.mean(before):.2f} -> "
          f"{np.mean(after):.2f} /255; sharpness {np.mean([np.abs(np.diff(o, axis=1)).mean() for o in O[::24]]) * 255:.2f} -> "
          f"{np.mean([np.abs(np.diff(f, axis=1)).mean() for f in F[::24]]) * 255:.2f}")


if __name__ == "__main__":
    main()

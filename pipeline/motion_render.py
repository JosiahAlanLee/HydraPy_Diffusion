#!/usr/bin/env python3
"""Render one non-looping motion experiment: a finished seamless texture moved by a time-varying flow.

Runs INSIDE the sandbox (no network, writes only in the experiment folder), with Inkling's program as a module:
    motion_render.py PROGRAM.py TEXTURE.png OUT_DIR SECONDS REFRESH [SIZE] [FPS]

The program defines velocity(x, y, t) -> (vx, vy): x, y are arrays of material-free screen positions in tile units
[0, 1), t is seconds, and the result is in tiles per second. The renderer integrates a material map M by
semi-Lagrangian advection (M_new(x) = M(x - v dt)), so motion accumulates and never has to loop, and samples the
texture at M. Brightness can't pulse: frames are only ever the texture moved. With REFRESH > 0, two copies advect
with staggered resets and are blended variance-preservingly around the texture mean, so stretched material is
renewed without a contrast dip.
"""
import importlib.util, json, math, sys
from pathlib import Path

import numpy as np
from PIL import Image


def bilinear(field, px, py):
    """Periodic bilinear sample of field (HxWxC) at pixel coords px, py (float arrays)."""
    h, w = field.shape[:2]
    x0, y0 = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    fx, fy = (px - x0)[..., None], (py - y0)[..., None]
    x0 %= w; y0 %= h; x1 = (x0 + 1) % w; y1 = (y0 + 1) % h
    return ((field[y0, x0] * (1 - fx) + field[y0, x1] * fx) * (1 - fy)
            + (field[y1, x0] * (1 - fx) + field[y1, x1] * fx) * fy)


class Layer:
    """Material map as screen position + periodic displacement D (in pixels): M(x) = x + D(x)."""
    def __init__(self, h, w=None):
        self.D = np.zeros((h, w or h, 2), np.float64)

    def advect(self, vx, vy, dt, s, gx, gy):
        # M_new(x) = M(x - v dt)  =>  D_new(x) = -v dt + D(x - v dt)
        sx, sy = gx - vx * dt * s, gy - vy * dt * s
        self.D = bilinear(self.D, sx, sy) - np.stack([vx, vy], -1) * dt * s

    def sample(self, tex, gx, gy):
        return bilinear(tex, gx + self.D[..., 0], gy + self.D[..., 1])

    def stretch(self):
        """Local stretch of the material map: largest singular value of its Jacobian (1 = rigid)."""
        dxx = (np.roll(self.D[..., 0], -1, 1) - np.roll(self.D[..., 0], 1, 1)) / 2 + 1
        dxy = (np.roll(self.D[..., 0], -1, 0) - np.roll(self.D[..., 0], 1, 0)) / 2
        dyx = (np.roll(self.D[..., 1], -1, 1) - np.roll(self.D[..., 1], 1, 1)) / 2
        dyy = (np.roll(self.D[..., 1], -1, 0) - np.roll(self.D[..., 1], 1, 0)) / 2 + 1
        a, b, c, d = dxx, dxy, dyx, dyy
        t = a * a + b * b + c * c + d * d
        det = a * d - b * c
        return np.sqrt(np.maximum((t + np.sqrt(np.maximum(t * t - 4 * det * det, 0))) / 2, 0))


def main():
    prog, tex_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    seconds, refresh = float(sys.argv[4]), float(sys.argv[5])
    s = int(sys.argv[6]) if len(sys.argv) > 6 else 256
    fps = int(sys.argv[7]) if len(sys.argv) > 7 else 24
    save_maps = len(sys.argv) > 8 and sys.argv[8] == "maps"   # also write each frame's material map (layer 0)
    tiles_x = int(sys.argv[9]) if len(sys.argv) > 9 else 1      # widescreen: the canvas is tiles_x tiles wide
    H, W = s, s * tiles_x
    spec = importlib.util.spec_from_file_location("motion", prog)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    tex = np.asarray(Image.open(tex_path).convert("RGB").resize((s, s), Image.LANCZOS), np.float64)
    mean, tex_std = tex.mean((0, 1)), tex.std((0, 1))
    gy, gx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    xs, ys = (gx + 0.5) / s, (gy + 0.5) / s
    (out / "frames").mkdir(parents=True, exist_ok=True)
    layers = [Layer(H, W), Layer(H, W)] if refresh > 0 else [Layer(H, W)]
    n_frames, sub = int(round(seconds * fps)), 4
    dt = 1.0 / (fps * sub)
    stats = {"stretch_p50": [], "stretch_p95": [], "speed_px_per_frame": []}
    for f in range(n_frames):
        t = f / fps
        if refresh > 0:  # reset each layer once per refresh period, staggered by half a period
            for k, L in enumerate(layers):
                ph = (t / refresh + 0.5 * k) % 1.0
                if ph < 1.0 / (refresh * fps) + 1e-9:
                    L.D[:] = 0
        speeds = []
        for i in range(sub):
            vx, vy = m.velocity(xs, ys, t + i * dt)
            vx = np.broadcast_to(np.asarray(vx, np.float64), xs.shape)
            vy = np.broadcast_to(np.asarray(vy, np.float64), xs.shape)
            if not (np.isfinite(vx).all() and np.isfinite(vy).all()):
                raise SystemExit(f"velocity returned NaN or inf at t={t:.2f}")
            vx, vy = np.clip(vx, -2, 2), np.clip(vy, -2, 2)   # tiles per second
            for L in layers:
                L.advect(vx, vy, dt, s, gx, gy)
            speeds.append(float(np.hypot(vx, vy).mean() * s / fps))
        if refresh > 0:  # variance-preserving blend around the mean: weights cos/sin of the layer ages
            ph0 = (t / refresh) % 1.0
            w0 = math.sin(math.pi * ph0)            # layer 0: zero right at its reset, strongest mid-life
            w1 = abs(math.cos(math.pi * ph0))       # layer 1, half a period older; w0^2 + w1^2 = 1
            a = [L.sample(tex, gx, gy) - mean for L in layers]
            blend = w0 * a[0] + w1 * a[1]
            # the two copies can be correlated (slow motion, early frames), which would raise contrast: rescale the
            # blend so every frame keeps the texture's own contrast exactly
            frame = mean + blend * (tex_std / np.maximum(blend.std((0, 1)), 1e-6))
        else:
            frame = layers[0].sample(tex, gx, gy)
        Image.fromarray(np.clip(frame, 0, 255).round().astype(np.uint8)).save(out / "frames" / f"f{f:04d}.png")
        if save_maps:  # material coordinates as a fraction of the canvas, [0, 1): where each pixel's material came from
            (out / "maps").mkdir(exist_ok=True)
            mu = ((gx + layers[0].D[..., 0] + 0.5) / W) % 1.0
            mv = ((gy + layers[0].D[..., 1] + 0.5) / H) % 1.0
            np.save(out / "maps" / f"m{f:04d}.npy", np.stack([mu, mv], -1).astype(np.float32))
        st = layers[0].stretch()
        stats["stretch_p50"].append(round(float(np.median(st)), 2))
        stats["stretch_p95"].append(round(float(np.percentile(st, 95)), 2))
        stats["speed_px_per_frame"].append(round(float(np.mean(speeds)), 2))
    (out / "render_stats.json").write_text(json.dumps(stats))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The full sandwich, in the order that stays coherent: shader -> diffusion (once) -> shader (every frame).

  1. Pre-shader (the merged script's ToroidalPreShader): frame 0's carrier and seam mask, and the exact flow for
     every frame.
  2. Diffusion, once: the classic 2021 sampler turns the carrier into a seamless material tile (one GPU turn).
  3. Post-shader, every frame: the tile and its seam mask are carried along the pre-shader's flow (semi-Lagrangian
     material map, so nothing flickers), then the merged PBR post-shader adds height, normals, roughness, a steady
     grazing light and, for glass, caustics. Seam glow stays off.

    sandwich2.py PRESET OUT_DIR --prompt "..." [--skip 0.6] [--seconds 8] [--size 512] [--fps 24]
Outputs: carrier.png, tile.png, shaded.mp4 (lit preview), albedo.mp4 + normal.mp4 (game layers), frames/.
"""
import argparse, importlib.util, subprocess, sys, time
from pathlib import Path

import av
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
MERGED = Path.home() / "agent-jobs/sandwich-merged-from-4090-20261129" / ("hydrapy" + "_diffusion_sandwich.py")


def load_merged():
    spec = importlib.util.spec_from_file_location("merged_sandwich", MERGED)
    m = importlib.util.module_from_spec(spec)
    sys.modules["merged_sandwich"] = m
    spec.loader.exec_module(m)
    return m


def bilinear(field, px, py):
    h, w = field.shape[:2]
    x0, y0 = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    fx, fy = px - x0, py - y0
    if field.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    x0 %= w; y0 %= h; x1 = (x0 + 1) % w; y1 = (y0 + 1) % h
    return ((field[y0, x0] * (1 - fx) + field[y0, x1] * fx) * (1 - fy)
            + (field[y1, x0] * (1 - fx) + field[y1, x1] * fx) * fy)


def write_mp4(frames, path, fps):
    c = av.open(str(path), "w")
    s = c.add_stream("libx264", rate=fps); s.width, s.height = frames[0].shape[1], frames[0].shape[0]
    s.pix_fmt = "yuv420p"; s.options = {"crf": "17"}
    for f in frames:
        for p in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preset"); ap.add_argument("out")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--skip", type=float, default=0.6)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--contrast", type=float, default=1.0,
                    help="scale the carrier's contrast about its mean for the diffusion init only (brightness unchanged)")
    a = ap.parse_args()
    out = Path(a.out); (out / "frames").mkdir(parents=True, exist_ok=True)
    ms = load_merged()
    n = int(round(a.seconds * a.fps))
    pre = ms.ToroidalPreShader(a.preset, a.size, n, a.seed)

    # 1. pre-shader, frame 0
    f0 = pre.render_frame(0)
    c = f0.srgb_carrier.astype(np.float64)
    c = np.clip(c.mean() + (c - c.mean()) * a.contrast, 0.04, 0.96)
    Image.fromarray((c * 255).round().astype(np.uint8)).save(out / "carrier.png")
    seam0 = f0.seam_mask.astype(np.float64)

    # 2. diffusion, once, in its own GPU turn
    tile_png = out / "tile.png"
    if not tile_png.exists():
        t0 = time.time()
        r = subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", str(HERE / "classic_disco.py"),
                            "--init-image", str(out / "carrier.png"), "--size", str(a.size), "--tile", "--skip", str(a.skip),
                            "--steps", "250", "--seed", str(a.seed % 10000), "--prompt", a.prompt, "--output", str(tile_png)],
                           cwd=HERE, capture_output=True, text=True)
        if not tile_png.exists():
            raise SystemExit("diffusion failed:\n" + (r.stdout + r.stderr)[-2000:])
        print(f"[sandwich2] tile diffused in {time.time() - t0:.0f}s", flush=True)
    tile = np.asarray(Image.open(tile_png).convert("RGB"), np.float64) / 255

    # 3. post-shader, every frame: carry tile + seam along the pre-shader's flow, then light it
    post = ms.PBRPostShader(a.size, a.seed)
    s = a.size
    gy, gx = np.meshgrid(np.arange(s, dtype=np.float64), np.arange(s, dtype=np.float64), indexing="ij")
    D = np.zeros((s, s, 2))
    zero_flow = np.zeros((s, s, 2), np.float32)
    shaded, albedo, normal = [], [], []
    t0 = time.time()
    for f in range(n):
        if f > 0:
            fl = pre.render_frame(f).flow_px.astype(np.float64)   # px per frame, material velocity t-1 -> t
            D = bilinear(D, gx - fl[..., 0], gy - fl[..., 1]) - fl
        alb = bilinear(tile, gx + D[..., 0], gy + D[..., 1]).astype(np.float32)
        seam = bilinear(seam0, gx + D[..., 0], gy + D[..., 1]).astype(np.float32)
        res = post.shade_subframe(alb, alb, seam, seam, zero_flow, 0.0, f / n, f0.material_regime,
                                  normal_strength=3.0, seam_glow=0.0, glass_caustics=0.35)
        sh, nrm = res[0], res[1]
        u8 = lambda x: (np.clip(x, 0, 1) * 255).round().astype(np.uint8)
        shaded.append(u8(sh)); albedo.append(u8(alb)); normal.append(u8(nrm))
        if f % 24 == 0:
            Image.fromarray(shaded[-1]).save(out / "frames" / f"shaded_{f:04d}.png")
    print(f"[sandwich2] {n} frames post-shaded in {time.time() - t0:.0f}s", flush=True)
    write_mp4(shaded, out / "shaded.mp4", a.fps)
    write_mp4(albedo, out / "albedo.mp4", a.fps)
    write_mp4(normal, out / "normal.mp4", a.fps)
    A = [x.astype(np.float32) for x in albedo]
    print(f"[sandwich2] albedo brightness {np.mean(A[0]):.1f} -> {np.mean(A[-1]):.1f}, "
          f"contrast {np.std(A[0]):.1f} -> {np.std(A[-1]):.1f}; outputs in {out}", flush=True)


if __name__ == "__main__":
    main()

"""Render a HydraPy patch into keyframes for the sandwich runner: tiling, looping, with motion vectors.

Used by `hydrapy_diffusion_sandwich.py --hydrapy-patch`. HydraPy itself is only imported, never changed.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import List

import numpy as np

from hydrapy_diffusion_sandwich import circular_gaussian_blur, periodic_bilinear_warp_np

STEP = 1.0 / 30.0     # feedback patches advance at this rate between keyframes, however far apart those are


def render_patch(path: Path, size: int, count: int, spacing: float, warmup: float, gpu: bool) -> List[np.ndarray]:
    """`count` RGB frames `spacing` seconds apart, starting `warmup` seconds into the patch."""
    try:
        import hydrapy
        from hydrapy.cli import load_patch
    except ImportError as e:
        raise SystemExit("--hydrapy-patch needs HydraPy: pip install a checkout of github.com/JosiahAlanLee/hydrapy") from e
    if not path.is_file():
        raise SystemExit(f"--hydrapy-patch: no such file: {path}")
    patch = load_patch(str(path))
    renderer = (hydrapy.GLRenderer if gpu else hydrapy.Renderer)(patch, size=(size, size), fps=round(1.0 / STEP))
    for i in range(int(round(warmup / STEP))):
        renderer.step(i * STEP)
    substeps = max(1, int(math.ceil(spacing / STEP - 1e-6)))
    frames = []
    for f in range(count):
        for s in range(substeps):
            image = renderer.step(warmup + (f + s / substeps) * spacing)
            if s == 0:
                frames.append(np.clip(np.nan_to_num(np.asarray(image, np.float32)[..., :3]), 0.0, 1.0).copy())
    return frames


def wrap_edges(image: np.ndarray, size: int) -> np.ndarray:
    """Cut a `size` tile from a larger image, fading what lies past the far edge into the near one."""
    for axis in (0, 1):
        image = np.moveaxis(image, axis, 0)
        extra = image.shape[0] - size
        w = (np.arange(extra, dtype=np.float32) + 0.5) / extra
        w = (w * w * (3.0 - 2.0 * w)).reshape(-1, 1, 1)
        tile = image[:size].copy()
        tile[:extra] = image[size:] * (1.0 - w) + image[:extra] * w
        image = np.moveaxis(tile, 0, axis)
    return image


def close_loop(frames: List[np.ndarray], fade: int) -> List[np.ndarray]:
    """Drop the first `fade` frames, fading them into the last ones: the end then runs on into the start."""
    out = [f.copy() for f in frames[fade:]]
    for j in range(fade):
        w = (j + 1.0) / (fade + 1.0)
        k = len(out) - fade + j
        out[k] = (1.0 - w) * out[k] + w * frames[j]
    return out


def periodic_flow(prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """Pixels each point moved from `prev` to `cur`, so that periodic_bilinear_warp_np(prev, flow) ~ cur.

    Lucas-Kanade on the torus, coarse to fine. Flat areas take the motion of what surrounds them."""
    size = prev.shape[0]
    flow = np.zeros(prev.shape[:2] + (2,), np.float32)
    for sigma in (size / 16, size / 32, size / 64, size / 128):
        a, b = circular_gaussian_blur(prev, sigma), circular_gaussian_blur(cur, sigma)
        window = max(2.0, 1.5 * sigma)
        for _ in range(4):
            moved = periodic_bilinear_warp_np(a, flow)
            gx = 0.5 * (np.roll(moved, -1, 1) - np.roll(moved, 1, 1))
            gy = 0.5 * (np.roll(moved, -1, 0) - np.roll(moved, 1, 0))
            r = moved - b
            terms = np.stack([(p * q).sum(-1) for p, q in ((gx, gx), (gx, gy), (gy, gy), (gx, r), (gy, r))], -1)
            xx, xy, yy, xr, yr = np.moveaxis(circular_gaussian_blur(terms, window), -1, 0)
            damp = 0.02 * float((xx + yy).mean()) + 1e-9
            xx, yy = xx + damp, yy + damp
            det = xx * yy - xy * xy
            delta = np.stack([(yy * xr - xy * yr) / det, (xx * yr - xy * xr) / det], -1)
            flow = flow + np.clip(delta, -sigma, sigma)
        flow = circular_gaussian_blur(flow, window / 2)
    return flow.astype(np.float32)


def export_patch(path: Path, out_dir: Path, size: int, frames: int, seconds: float, warmup: float = 2.0,
                 gpu: bool = False) -> Path:
    """Write the patch as `frames` .npz keyframes that --hydrapy-npz-dir reads. Returns their folder."""
    fade = frames // 2       # long, so that the dissolve stays slower than the motion
    raw = [wrap_edges(f, size) for f in render_patch(path, size + size // 4, frames + fade, seconds / frames, warmup, gpu)]
    flow = [periodic_flow(a, b) for a, b in zip(raw, raw[1:])]
    flow = flow[:1] + flow if flow else [np.zeros((size, size, 2), np.float32)]
    out_dir.mkdir(parents=True, exist_ok=True)
    # Motion is measured before the fade: a dissolve is not a movement.
    for i, (rgb, motion) in enumerate(zip(close_loop(raw, fade), close_loop(flow, fade))):
        np.savez(out_dir / f"frame_{i:04d}.npz", rgb=rgb, velocity_px=motion)
    return out_dir

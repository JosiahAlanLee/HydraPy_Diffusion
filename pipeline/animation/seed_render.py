#!/usr/bin/env python3
"""Re-diffuse frames [start, end) of a seed-lab experiment. Run inside gpu_turn.sh (one short turn per chunk).

    seed_render.py EXP_DIR START END

EXP_DIR holds params.json (prompt, skip, steps, flow, size, source frame list), schedule.json (per frame: a list
of [seed, weight]) and, for flow, src/maps/mNNNN.npy. Each frame's noise (the starting noise and every DDIM step's
eta noise) is the weighted sum of the seeds' own white fields, weights normalised so the sum of squares is 1, which
keeps it exactly white. With flow on, each seed's fields are read through the frame's material map with footprint
sampling, so the noise rides the motion instead of sitting on the screen. Frames already written are skipped.
"""
import json, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classic_core import ClassicCore            # noqa: E402
from footprint_test import sat, edges  # noqa: E402


def footprint_rect(S, uv, ny, nx):
    """Sum of an ny x nx white field over each pixel's material footprint / sqrt(cells): white for any stretch.
    uv is material position as a fraction of the canvas; S is sat() of the field."""
    x0, x1 = edges(uv[..., 0].astype(np.float64), 1)
    y0, y1 = edges(uv[..., 1].astype(np.float64), 0)
    X0 = np.floor(x0 * nx + 0.5).astype(np.int64); X1 = np.maximum(np.floor(x1 * nx + 0.5).astype(np.int64), X0 + 1)
    Y0 = np.floor(y0 * ny + 0.5).astype(np.int64); Y1 = np.maximum(np.floor(y1 * ny + 0.5).astype(np.int64), Y0 + 1)
    wx, wy = np.minimum(X1 - X0, nx), np.minimum(Y1 - Y0, ny)
    X0 %= nx; Y0 %= ny
    tot = S[Y0 + wy, X0 + wx] - S[Y0, X0 + wx] - S[Y0 + wy, X0] + S[Y0, X0]
    return (tot / np.sqrt((wx * wy)[..., None])).astype(np.float32)


def seed_fields(seed, count, h, w, flow, uv):
    """count white fields for this seed: plain, or footprint-sampled through the material map uv."""
    g = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        if flow:
            base = g.standard_normal((2 * h, 2 * w, 3)).astype(np.float32)
            out.append(footprint_rect(sat(base), uv, 2 * h, 2 * w))
        else:
            out.append(g.standard_normal((h, w, 3)).astype(np.float32))
    return out


def main():
    exp, start, end = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    P = json.loads((exp / "params.json").read_text())
    sched = json.loads((exp / "schedule.json").read_text())
    s = P["size"]; W = P.get("width", s)
    (exp / "result").mkdir(exist_ok=True)
    todo = [i for i in range(start, min(end, len(P["frames"]))) if not (exp / "result" / f"f{i:04d}.png").exists()]
    if not todo:
        return
    core = ClassicCore(size=s, prompt=P["prompt"], steps=P["steps"], skip=P["skip"], eta=0.8,
                       cutn_batches=P.get("cutn_batches", 1), seed=7, width=W)
    n = core.n_active
    for i in todo:
        img = np.asarray(Image.open(exp / "src" / "frames" / P["frames"][i]).convert("RGB"), np.float32) / 255
        uv = np.load(exp / "src" / "maps" / P["frames"][i].replace("f", "m").replace(".png", ".npy")) if P["flow"] else None
        pairs = [(int(sd), float(w)) for sd, w in sched[i] if abs(float(w)) > 1e-6]
        norm = np.sqrt(sum(w * w for _, w in pairs)) or 1.0
        init = np.zeros((s, W, 3), np.float32)
        steps = [np.zeros((s, W, 3), np.float32) for _ in range(n)]
        for sd, w in pairs:
            f = seed_fields(sd, n + 1, s, W, P["flow"], uv)
            init += (w / norm) * f[0]
            for k in range(n):
                steps[k] += (w / norm) * f[k + 1]
        out = np.clip(core.render(img, init, steps), 0, 1)
        Image.fromarray((out * 255).round().astype(np.uint8)).save(exp / "result" / f"f{i:04d}.png")
        print(f"[seed_render] frame {i}", flush=True)


if __name__ == "__main__":
    main()

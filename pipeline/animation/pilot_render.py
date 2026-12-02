#!/usr/bin/env python3
"""Pilot mode worker: Deforum-style feedback frames [start, end) for a run. Run inside gpu_turn.sh.

    pilot_render.py RUN_DIR START END

Each frame: take the previous output (or the init image for frame 0), warp it by the camera for this frame
(zoom and rotation about the centre, then x/y translation; reflected borders), re-diffuse it with the classic
sampler at the run's skip ("strength"), then match its colour statistics to frame 0 (Deforum's colour coherence)
so brightness and contrast can't drift or pulse. The noise slides between consecutive seeds across each beat:
n = cos(a) N_k + sin(a) N_k+1, with k the beat number and a easing 0 -> pi/2 over the beat, which stays exactly
white. Camera values come from RUN_DIR/schedule.json (one entry per frame), written by pilot.py.

With config "noise_space": "camera" the noise rides the camera too (Josiah's rule: everything that steers the
diffusion moves at the movement's speed). Screen-fixed noise pulls every frame back to the same screen-fixed image and
undoes the camera. Each beat's seed field lives on the screen of the frame where that beat starts and is sampled
through the accumulated camera from there, area-correct (footprint sums on a 2x grid), so it stays white.
"""
import json, math, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classic_core import ClassicCore  # noqa: E402
from footprint_test import sat  # noqa: E402
from seed_render import footprint_rect  # noqa: E402


def warp(img, zoom, angle_deg, tx, ty):
    """Output pixel p samples the previous frame at R^-1 (p - c - t) / zoom + c, bilinear, reflected borders."""
    h, w = img.shape[:2]
    cy, cx = (h - 1) / 2, (w - 1) / 2
    gy, gx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    a = math.radians(angle_deg)
    dx, dy = gx - cx - tx, gy - cy - ty
    sx = (math.cos(a) * dx + math.sin(a) * dy) / zoom + cx
    sy = (-math.sin(a) * dx + math.cos(a) * dy) / zoom + cy

    def reflect(v, n):
        p = 2 * (n - 1)
        v = np.mod(v, p)
        return np.where(v > n - 1, p - v, v)
    sx, sy = reflect(sx, w), reflect(sy, h)
    x0, y0 = np.clip(np.floor(sx).astype(int), 0, w - 1), np.clip(np.floor(sy).astype(int), 0, h - 1)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy) + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy)


def fields(seed, count, h, w, c=3):
    g = np.random.default_rng(seed)
    return [g.standard_normal((h, w, c)).astype(np.float32) for _ in range(count)]


def sat_any(base):
    """Summed-area table of a 2x2 tiling of base, any number of channels (footprint_test.sat is RGB only)."""
    t = np.concatenate([np.concatenate([base, base], 1)] * 2, 0).astype(np.float64)
    s = np.zeros((t.shape[0] + 1, t.shape[1] + 1, t.shape[2]), np.float64)
    s[1:, 1:] = t.cumsum(0).cumsum(1)
    return s.astype(np.float32)


def camera_track(S):
    """Accumulated camera per frame: screen point p - c = A_i (w - c) + B_i (complex pixels); frame 0 is the world."""
    A, B, out = 1 + 0j, 0j, []
    for i, cam in enumerate(S):
        if i > 0:
            a = cam["zoom"] * complex(math.cos(math.radians(cam["angle"])), math.sin(math.radians(cam["angle"])))
            A, B = a * A, a * B + complex(cam["tx"], cam["ty"])
        out.append((A, B))
    return out


def locked_fields(seed, count, h, w, track, i, anchor, ch=3, cell=1):
    """The seed's noise fields, living on frame `anchor`'s screen, as seen from frame i through the camera.
    h, w, ch: the noise grid (the picture for the 2021 sampler; SD's latent grid, one cell per `cell` pixels)."""
    (Ai, Bi), (Aa, Ba) = track[i], track[anchor]
    Bi, Ba = Bi / cell, Ba / cell
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
    c = complex((w - 1) / 2, (h - 1) / 2)
    q = c + (Aa / Ai) * ((gx + 1j * gy) - c - Bi) + Ba
    uv = np.stack([(q.real + 0.5) / w, (q.imag + 0.5) / h], -1)
    g = np.random.default_rng(seed)
    return [footprint_rect(sat_any(g.standard_normal((2 * h, 2 * w, ch)).astype(np.float32)), uv, 2 * h, 2 * w)
            for _ in range(count)]


def match_colour(img, ref_mean, ref_std, amount):
    m, s = img.mean((0, 1)), img.std((0, 1)) + 1e-6
    matched = (img - m) / s * ref_std + ref_mean
    return np.clip(img * (1 - amount) + matched * amount, 0, 1)


SKETCH_CONTRAST = 0.6   # held contrast as a share of the sketch's own (run 7, the good flight, settled at about this)


def sketch_stats(run, C, S):
    """Mean and spread of the sketch over the part that is kept, per channel, 0..1."""
    pre = int(C.get("preroll_frames", 0))
    fr = [np.asarray(Image.open(run / "shader" / f"f{j:04d}.png").convert("RGB"), np.float32) / 255
          for j in range(pre, len(S), max(1, (len(S) - pre) // 16))]
    return np.mean([f.mean((0, 1)) for f in fr], 0), np.mean([f.std((0, 1)) for f in fr], 0)


def colour_step(out, ref, i, C, S, run):
    """Colour coherence for frame i: every frame is held to one reference from frame 0 on, so nothing drifts, pulses
    or runs away. With a sketch (the matching rule), brightness and tint are the kept sketch's average and contrast is
    SKETCH_CONTRAST of the sketch's own. Nothing keys off the sketch's FIRST frame: a sketch that builds on the clock
    starts empty, and runs 8-10 went dark, flat, then (contrast left free through the pre-roll) saturated."""
    if ref is None:
        if C.get("shader_mix", 0) > 0 and (run / "shader").exists():
            m, sd = sketch_stats(run, C, S)
            ref = {"mean": m.tolist(), "std": (SKETCH_CONTRAST * sd).tolist(), "source": "kept sketch average"}
        else:
            ref = {"mean": out.mean((0, 1)).tolist(), "std": out.std((0, 1)).tolist(), "source": "frame 0"}
        (run / "colour_ref.json").write_text(json.dumps(ref))
    return match_colour(out, np.array(ref["mean"]), np.array(ref["std"]), C.get("colour_coherence", 1.0)), ref


def main():
    run, start, end = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    C = json.loads((run / "config.json").read_text())
    S = json.loads((run / "schedule.json").read_text())
    h, w = C["height"], C["width"]
    (run / "frames").mkdir(exist_ok=True)
    end = min(end, len(S))
    todo = [i for i in range(start, end) if not (run / "frames" / f"f{i:04d}.png").exists()]
    if not todo:
        return
    if C.get("core", "classic") == "sd":   # Josiah's own Stable Diffusion checkpoint
        from sd_core import SDCore
        core = SDCore(C["checkpoint"], size=h, width=w, prompt=C["prompt"], steps=C.get("sd_steps", 30), skip=C["skip"],
                      eta=0.8, cfg=C.get("cfg", 7.0), vae=C.get("vae"),
                      sampler=C.get("sampler", "ddim"))
    else:
        core = ClassicCore(size=h, width=w, prompt=C["prompt"], steps=C["steps"], skip=C["skip"], eta=0.8,
                           cutn_batches=C.get("cutn_batches", 1), seed=7, tile=False)
    n = core.n_active
    nh, nw, nc = getattr(core, "noise_shape", (h, w, 3))   # SD: the latent grid (H/8, W/8, 4)
    cell = getattr(core, "noise_cell", 1)
    init = np.asarray(Image.open(run / "init.png").convert("RGB").resize((w, h), Image.LANCZOS), np.float32) / 255
    ref = json.loads((run / "colour_ref.json").read_text()) if (run / "colour_ref.json").exists() else None
    locked = C.get("noise_space", "screen") == "camera"
    if locked:
        track = camera_track(S)
        starts = {}
        for t, row in enumerate(S):
            starts.setdefault(int(math.floor(row["beat"])), t)
        anchor = lambda k: starts.get(k, len(S) - 1)
    for i in todo:
        prev = init if i == 0 else np.asarray(Image.open(run / "frames" / f"f{i - 1:04d}.png").convert("RGB"), np.float32) / 255
        cam = S[i]
        x = prev if i == 0 else warp(prev, cam["zoom"], cam["angle"], cam["tx"], cam["ty"]).astype(np.float32)
        mix = C.get("shader_mix", 0.0)
        if mix > 0:  # hybrid: blend the tempo-synced shader frame into the warped frame before re-diffusion
            sh = np.asarray(Image.open(run / "shader" / f"f{i:04d}.png").convert("RGB"), np.float32) / 255
            x = (1 - mix) * x + mix * sh
        ab = C.get("anti_blur", 0.0)
        if i > 0 and ab > 0:  # Deforum's anti-blur: unsharp-mask the warped frame so zoom smear doesn't build up
            soft = np.asarray(Image.fromarray((x * 255).round().astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0)),
                              np.float32) / 255
            x = np.clip(x + ab * (x - soft), 0, 1)
        if locked:
            k = int(math.floor(cam["beat"]))
            aa = cam.get("anchor_a", anchor(k))          # rows may name their seeds' anchor frames (half-time draws)
            ab = cam.get("anchor_b", anchor(k + 1))
            A = locked_fields(cam["seed_a"], n + 1, nh, nw, track, i, aa, nc, cell)
            B = locked_fields(cam["seed_b"], n + 1, nh, nw, track, i, ab, nc, cell)
        else:
            A, B = fields(cam["seed_a"], n + 1, nh, nw, nc), fields(cam["seed_b"], n + 1, nh, nw, nc)
        c, s = math.cos(cam["blend"]), math.sin(cam["blend"])
        out = np.clip(core.render(x, c * A[0] + s * B[0], [c * a + s * b for a, b in zip(A[1:], B[1:])]), 0, 1)
        out, ref = colour_step(out, ref, i, C, S, run)
        Image.fromarray((out * 255).round().astype(np.uint8)).save(run / "frames" / f"f{i:04d}.png")
        print(f"[pilot] frame {i}", flush=True)


if __name__ == "__main__":
    main()

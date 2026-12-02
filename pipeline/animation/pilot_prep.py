#!/usr/bin/env python3
"""Runs INSIDE the sandbox for the pilot lab: evaluates Inkling's Deforum schedules and renders its shader frames.

    pilot_prep.py RUN_DIR        (reads RUN_DIR/plan.json and RUN_DIR/shader_prog.py; writes cam.json, shader/,
                                  sketch_stats.json)

Only numbers (cam.json, sketch_stats.json) and images (shader/fNNNN.png) leave the sandbox; the lab validates them.

The sketch moves with the camera (plan "sketch_space": "camera", the default). Each frame the renderer warps the
previous frame by p - c = a (q - c) + t (a = zoom * e^(i angle), t the shift, complex pixels), so frame i sees the
world through the accumulated camera p - c = A_i (w - c) + B_i, with A_i = a_i A_(i-1) and B_i = a_i B_(i-1) + t_i.
The shader is evaluated at the world point w under each pixel, so its geometry is carried exactly as far and as fast
as the picture: sketch speed matches movement speed. "screen" keeps the old screen-fixed coordinates.
"""
import importlib.util, json, math, re, sys
from pathlib import Path

import numpy as np
from PIL import Image

SAFE = {k: getattr(math, k) for k in ("pi", "sin", "cos", "tan", "exp", "sqrt", "floor", "log", "atan2", "fmod")}
SAFE |= {"abs": abs, "min": min, "max": max}


def schedule(spec, n, fps, bpm):
    keys = [(int(m.group(1)), m.group(2)) for m in re.finditer(r"(\d+)\s*:\s*\((.*?)\)(?=\s*,\s*\d+\s*:|\s*$)", spec.strip())]
    if not keys:
        raise SystemExit(f"bad schedule: {spec!r}")

    def ev(expr, t):
        s = t / fps; b = s * bpm / 60.0
        return float(eval(expr, {"__builtins__": {}}, SAFE | {"t": t, "s": s, "b": b, "bar": b / 4}))  # noqa: S307
    out = []
    for t in range(n):
        prev = max([k for k in keys if k[0] <= t], key=lambda k: k[0], default=keys[0])
        nxt = min([k for k in keys if k[0] > t], key=lambda k: k[0], default=None)
        v = ev(prev[1], t)
        if nxt:
            u = (t - prev[0]) / (nxt[0] - prev[0])
            v = v * (1 - u) + ev(nxt[1], t) * u
        out.append(v)
    return out


FAMILIES = [("red", 345, 15), ("orange/brown", 15, 45), ("yellow/gold", 45, 70), ("green", 70, 160),
            ("teal/cyan", 160, 200), ("blue", 200, 255), ("violet/magenta", 255, 345)]


def palette(frames):
    """Share of the sketch's colour in each hue family (weighted by saturation x value), plus how dark/neutral it is."""
    px = np.concatenate([f.reshape(-1, 3) for f in frames])
    mx, mn = px.max(1), px.min(1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    d = np.maximum(mx - mn, 1e-6)
    hue = np.where(mx == r, (g - b) / d % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    wgt = sat * mx
    out = {}
    for name, lo, hi in FAMILIES:
        sel = (hue >= lo) & (hue < hi) if lo < hi else (hue >= lo) | (hue < hi)
        out[name] = float(wgt[sel].sum())
    tot = sum(out.values()) or 1.0
    fam = {k: round(v / tot, 3) for k, v in sorted(out.items(), key=lambda kv: -kv[1]) if v / tot >= 0.05}
    return {"hue_families": fam, "mean_saturation": round(float(sat.mean()), 3), "mean_value": round(float(mx.mean()), 3)}


def warp(img, zoom, angle_deg, tx, ty):
    """The renderer's camera warp (pilot_render.warp: bilinear, reflected borders), to measure the sketch's own motion."""
    h, w = img.shape[:2]
    cy, cx = (h - 1) / 2, (w - 1) / 2
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)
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
    return (img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy) + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy


def main():
    run = Path(sys.argv[1])
    P = json.loads((run / "plan.json").read_text())
    n, fps, bpm, w, h = P["frames"], P["fps"], P["bpm"], P["width"], P["height"]
    cam = {k: schedule(P[k], n, fps, bpm) for k in ("zoom", "angle", "tx", "ty")}
    def reversals(v, eps):   # direction changes, ignoring values near zero
        sg = [x for x in ((1 if u > eps else -1 if u < -eps else 0) for u in v) if x]
        return sum(1 for q, r in zip(sg, sg[1:]) if q != r)
    pre = int(P.get("preroll_frames", 0))   # comfort is judged on the part that is kept (pre-roll is cut)
    (run / "cam_stats.json").write_text(json.dumps({   # the camera as written, before clamping
        "angle_reversals": reversals(cam["angle"][pre:], 0.02), "tx_reversals": reversals(cam["tx"][pre:], 0.05),
        "ty_reversals": reversals(cam["ty"][pre:], 0.05),
        "zoom_out_frames": sum(1 for z in cam["zoom"][pre:] if z < 1.0), "frames": len(cam["zoom"][pre:])}))
    for k, (lo, hi) in P.get("clamp", {}).items():   # clamp here, so the sketch follows the camera that actually flies
        cam[k] = [min(max(v if math.isfinite(v) else (1.0 if k == "zoom" else 0.0), lo), hi) for v in cam[k]]
    (run / "cam.json").write_text(json.dumps(cam))
    if P.get("shader_mix", 0) > 0:
        spec = importlib.util.spec_from_file_location("shader_prog", run / "shader_prog.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        pc = (xx - (w - 1) / 2) + 1j * (yy - (h - 1) / 2)              # pixel offsets from the centre, complex
        A, B = 1 + 0j, 0j
        (run / "shader").mkdir(exist_ok=True)
        frames, own, total = [], [], []
        for t in range(n):
            if t > 0 and P.get("sketch_space", "camera") == "camera":
                a = cam["zoom"][t] * complex(math.cos(math.radians(cam["angle"][t])), math.sin(math.radians(cam["angle"][t])))
                A, B = a * A, a * B + complex(cam["tx"][t], cam["ty"][t])
            wc = (pc - B) / A                                          # the world point under each pixel
            x, y = wc.real / h, wc.imag / h                            # aspect-correct, centred: x about -1..1, y -0.5..0.5 at frame 0
            out = m.shader(x, y, t / fps, t / fps * bpm / 60.0)
            rgb = np.stack(out, -1) if isinstance(out, (tuple, list)) else np.asarray(out)
            rgb = np.broadcast_to(rgb, (h, w, 3)).astype(np.float64)
            if not np.isfinite(rgb).all():
                raise SystemExit(f"shader returned NaN or inf at frame {t}")
            rgb = np.clip(rgb, 0, 1)
            if t > 0:
                prev = frames[-1]
                own.append(float(np.abs(rgb - warp(prev, cam["zoom"][t], cam["angle"][t], cam["tx"][t], cam["ty"][t])).mean()))
                total.append(float(np.abs(rgb - prev).mean()))
            frames.append(rgb)
            Image.fromarray((rgb * 255).round().astype(np.uint8)).save(run / "shader" / f"f{t:04d}.png")
        # how much of the sketch's frame-to-frame change is NOT explained by the camera (0 = it rides the camera exactly)
        stats = {"sketch_space": P.get("sketch_space", "camera"),
                 "sketch_change_per_frame": round(float(np.mean(total)) * 255, 2),
                 "sketch_change_not_from_camera": round(float(np.mean(own)) * 255, 2),
                 "total_zoom": round(float(abs(A)), 2),
                 **palette(frames[:: max(1, n // 8)])}
        (run / "sketch_stats.json").write_text(json.dumps(stats))


if __name__ == "__main__":
    main()

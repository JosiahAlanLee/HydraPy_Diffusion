#!/usr/bin/env python3
"""Pilot mode: a Deforum-style feedback run with keyframed camera schedules, synced to a BPM clock.

    pilot.py RUN_DIR [--bpm 120 --fps 12 --beats 16 --init TILE.png --prompt "..." --skip 0.6] [--frames N]

Schedules use Deforum's syntax, "frame:(expression), frame:(expression)", linearly interpolated between keyframes.
Expressions can use t (frame), s (seconds), b (beats), bar (b / 4), pi, sin, cos, tan, abs, min, max, exp, sqrt,
floor. The camera values are per-frame rates (zoom factor per frame, degrees per frame, pixels per frame), so the
clock shapes how the camera moves, never how bright anything is (colour coherence holds brightness fixed).
Renders in short GPU turns, waiting while any lab runs, then writes RUN_DIR/pilot.mp4 and a sync report.
"""
import argparse, json, math, re, subprocess, sys, time
from pathlib import Path

import av
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import art_loop as al  # noqa: E402

SAFE = {k: getattr(math, k) for k in ("pi", "sin", "cos", "tan", "exp", "sqrt", "floor")} | {"abs": abs, "min": min, "max": max}
DEFAULTS = {
    "zoom": "0:(1.006 + 0.010*cos(pi*b)**2)",     # zoom speed swells on every beat, eases between
    "angle": "0:(0.6*sin(2*pi*b/8))",             # rotation sways over two bars
    "tx": "0:(1.5*sin(2*pi*b/16))",               # slow drift over four bars
    "ty": "0:(1.0*cos(2*pi*b/16))",
}


def schedule(spec, n, fps, bpm):
    keys = [(int(m.group(1)), m.group(2)) for m in re.finditer(r"(\d+)\s*:\s*\((.*?)\)(?=\s*,\s*\d+\s*:|\s*$)", spec.strip())]
    if not keys:
        raise SystemExit(f"bad schedule: {spec}")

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


def spiral_frame(w, h, arms, twist, phase):
    """Log-spiral arms around the frame centre in an ember palette, rotated by phase. Aspect-correct polar coords."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    dx, dy = (x - (w - 1) / 2) / h, (y - (h - 1) / 2) / h
    r = np.sqrt(dx * dx + dy * dy) + 1e-4
    th = np.arctan2(dy, dx)
    band = 0.5 + 0.5 * np.cos(arms * th + twist * np.log(r) - phase)
    band = band ** 2.5                                     # thin glowing arms over dark gaps
    core = np.exp(-(r / 0.08) ** 2)                        # a hot eye at the vanishing point
    dark, ember, hot = np.array([0.04, 0.03, 0.03]), np.array([0.85, 0.32, 0.07]), np.array([1.0, 0.75, 0.4])
    rgb = dark + (ember - dark) * band[..., None] + (hot - dark) * (0.6 * core)[..., None]
    return Image.fromarray((np.clip(rgb, 0, 1) * 255).round().astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--bpm", type=float, default=120); ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--beats", type=float, default=16); ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--init", default=str(HERE / "motion-rd/textures/ember_nodules.png"))
    ap.add_argument("--prompt", default="a vast underground cathedral of black obsidian and glowing ember veins, ancient carved "
                                        "stone arches descending into the depths, hellish, detailed matte painting:1.0 | "
                                        "glossy smooth plastic, cartoon, text, watermark:-0.6")
    ap.add_argument("--skip", type=float, default=0.6, help="Deforum strength: how much of the warped frame survives")
    ap.add_argument("--height", type=int, default=256); ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--seed", type=int, default=4100)
    ap.add_argument("--anti-blur", type=float, default=0.3, help="Deforum anti-blur: unsharp amount on each warped frame")
    ap.add_argument("--core", default="classic", choices=["classic", "sd"], help="sampler: 2021 CLIP-guided or Stable Diffusion")
    ap.add_argument("--checkpoint", default="", help="SD checkpoint (.safetensors/.ckpt file or diffusers folder) for --core sd")
    ap.add_argument("--vae", default="", help="optional separate VAE file for --core sd")
    ap.add_argument("--cfg", type=float, default=7.0, help="SD classifier-free guidance scale")
    ap.add_argument("--sd-steps", type=int, default=30, help="SD schedule length (skip sets how much of it runs)")
    ap.add_argument("--noise-space", default="camera", choices=["camera", "screen"],
                    help="camera: noise rides the camera (the picture follows the zoom); screen: Deforum's fixed noise")
    ap.add_argument("--shader", default="none", choices=["none", "spiral"], help="tempo-synced shader layer mixed into each frame")
    ap.add_argument("--shader-mix", type=float, default=0.3, help="share of the shader frame in each init (constant: influence, not pulse)")
    ap.add_argument("--spiral-arms", type=int, default=3)
    ap.add_argument("--spiral-twist", type=float, default=4.0, help="how tightly the arms wind (log-spiral pitch)")
    ap.add_argument("--shader-speed", default="0:(0.06 + 0.10*cos(pi*b)**2)",
                    help="spiral rotation in radians per frame; the phase is its running sum, so the beat surges it forward")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", default=v)
    a = ap.parse_args()
    run = Path(a.run).resolve(); run.mkdir(parents=True, exist_ok=True)
    n = a.frames or int(round(a.beats * 60.0 / a.bpm * a.fps))
    cam = {k: schedule(getattr(a, k), n, a.fps, a.bpm) for k in DEFAULTS}
    rows = []
    for t in range(n):
        b = t / a.fps * a.bpm / 60.0
        k, frac = int(math.floor(b)), b - math.floor(b)
        ease = frac * frac * (3 - 2 * frac)   # slide from this beat's seed to the next across the beat
        rows.append({"t": t, "beat": round(b, 4), **{k2: cam[k2][t] for k2 in DEFAULTS},
                     "seed_a": a.seed + k, "seed_b": a.seed + k + 1, "blend": ease * math.pi / 2})
    (run / "schedule.json").write_text(json.dumps(rows))
    if a.shader == "spiral":
        (run / "shader").mkdir(exist_ok=True)
        speed = schedule(a.shader_speed, n, a.fps, a.bpm)
        phase = np.cumsum([0.0] + speed[:-1])
        for t in range(n):
            spiral_frame(a.width, a.height, a.spiral_arms, a.spiral_twist, phase[t]).save(run / "shader" / f"f{t:04d}.png")
            rows[t]["shader_phase"] = float(phase[t])
        (run / "schedule.json").write_text(json.dumps(rows))
    tile = Image.open(a.init).convert("RGB")
    canvas = Image.new("RGB", (a.width, a.height))
    sq = tile.resize((a.height, a.height), Image.LANCZOS)   # seamless tile repeated across the wide frame
    for x in range(0, a.width, a.height):
        canvas.paste(sq, (x, 0))
    if not (run / "init.png").exists():
        canvas.save(run / "init.png")
    (run / "config.json").write_text(json.dumps({"height": a.height, "width": a.width, "prompt": a.prompt, "steps": 50,
                                                 "skip": a.skip, "cutn_batches": 1, "colour_coherence": 1.0, "anti_blur": a.anti_blur,
                                                 "shader_mix": a.shader_mix if a.shader != "none" else 0.0,
                                                 "bpm": a.bpm, "fps": a.fps, "noise_space": a.noise_space,
                                                 "core": a.core, "checkpoint": a.checkpoint, "vae": a.vae or None,
                                                 "cfg": a.cfg, "sd_steps": a.sd_steps,
                                                 **{k: getattr(a, k) for k in DEFAULTS}}))
    al.LOOP = run
    for start in range(0, n, 24):
        want = min(start + 24, n)
        for _ in range(60):
            if all((run / "frames" / f"f{i:04d}.png").exists() for i in range(start, want)):
                break
            while subprocess.run(["pgrep", "-f", "seed_lab.py|motion_lab.py|art_loop.py"], capture_output=True).returncode == 0:
                time.sleep(60)
            if not al.wait_turn():
                raise SystemExit("stopped")
            subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", str(HERE / "animation/pilot_render.py"),
                            str(run), str(start), str(want)], cwd=HERE, capture_output=True, text=True)
        al.log(f"pilot: frames {start}-{want - 1} done")
    F = [np.asarray(Image.open(run / "frames" / f"f{i:04d}.png").convert("RGB"), np.float32) for i in range(n)]
    c = av.open(str(run / "pilot.mp4"), "w")
    st = c.add_stream("libx264", rate=a.fps); st.width, st.height = 2 * a.width, 2 * a.height
    st.pix_fmt = "yuv420p"; st.options = {"crf": "18"}
    for f in F:
        im = Image.fromarray(f.astype(np.uint8)).resize((2 * a.width, 2 * a.height), Image.LANCZOS)
        for pk in st.encode(av.VideoFrame.from_ndarray(np.asarray(im), format="rgb24")):
            c.mux(pk)
    for pk in st.encode():
        c.mux(pk)
    c.close()
    # sync report: does change follow the beat (influence) while brightness stays flat (no pulse)?
    change = [float(np.abs(F[i] - F[i - 1]).mean()) for i in range(1, n)]
    phase = [rows[i]["beat"] % 1.0 for i in range(1, n)]
    bins = [[ch for ch, p in zip(change, phase) if q / 6 <= p < (q + 1) / 6] for q in range(6)]
    rep = {"frames": n, "brightness_mean_per_frame_std": round(float(np.std([f.mean() for f in F])), 3),
           "brightness_min_max": [round(float(min(f.mean() for f in F)), 1), round(float(max(f.mean() for f in F)), 1)],
           "change_by_beat_phase": [round(float(np.mean(x)), 2) if x else None for x in bins],
           "zoom_range": [round(min(cam["zoom"]), 4), round(max(cam["zoom"]), 4)]}
    (run / "sync_report.json").write_text(json.dumps(rep, indent=1))
    print("[pilot]", json.dumps(rep))


if __name__ == "__main__":
    main()

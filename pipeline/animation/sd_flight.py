#!/usr/bin/env python3
"""A long pilot flight with Josiah's own Stable Diffusion checkpoint, with a pre-roll that is rendered and cut.

    sd_flight.py RUN_DIR [--beats 32 --preroll-beats 12 --bpm 60 --fps 12 --width 768 --height 384]

Everything the day's work established, in one run:
- pre-roll (Josiah: feedback runs settle after ~10 s): the first bars are rendered with the same settings and cut;
  the cut lands on a bar line so the music clock in the kept part starts on a downbeat;
- the sketch rides the camera (world coordinates), so its speed matches the movement; it is a still, self-similar
  log-polar strapwork, so the camera can zoom into it forever without running out of structure;
- the noise rides the camera too (latent-grid, area-correct), so the picture really follows the zoom;
- no panning: a pan is magnified by the accumulated zoom and would carry the vanishing point off screen;
- the init texture is recoloured to the sketch, the prompt names the sketch's colours, colour is held to frame 0,
  and the SD sampler always carries the NSFW negatives.
Renders in short GPU turns (resumable), then writes flight.mp4 (kept part) and flight_with_preroll.mp4.
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "animation"))
CK = Path.home() / "agent-jobs/sd-checkpoints-20261130"

SKETCH = '''import numpy as np
def shader(x, y, t, b):
    r = np.sqrt(x * x + y * y) + 1e-9
    th = np.arctan2(y, x)
    u = 2.2 * np.log(r)                                   # log-radius bands: the same at every zoom
    cell = np.abs(np.cos(np.pi * u)) * np.abs(np.cos(5 * th + 1.5 * u))
    rib = np.clip(1 - np.abs(cell - 0.5) / 0.12, 0, 1)   # strapwork ribs
    dark, amber = np.array([0.10, 0.06, 0.03]), np.array([0.85, 0.52, 0.18])
    return dark + (amber - dark) * rib[..., None]
'''

PROMPT = ("vast ancient underground cathedral of carved bronze and dark umber stone, intricate girih strapwork tracery, "
          "amber light in the depths, dark fantasy, highly detailed oil painting:1.0 | "
          "text, watermark, signature, cartoon, blurry, jpeg artifacts, woman, person, face, figure:-0.6")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--beats", type=int, default=32); ap.add_argument("--preroll-beats", type=int, default=12)
    ap.add_argument("--bpm", type=float, default=60); ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--width", type=int, default=768); ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--checkpoint", default=str(HERE / "models/sd/KompromatDiffusion_5_8_PerfectDarkness.fp16.safetensors"))
    ap.add_argument("--vae", default=str(CK / "vae-ft-mse-840000-ema-pruned.safetensors"))
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--skip", type=float, default=0.65); ap.add_argument("--cfg", type=float, default=7.0)
    ap.add_argument("--mix", type=float, default=0.25); ap.add_argument("--seed", type=int, default=7700)
    ap.add_argument("--sampler", default="euler_a", choices=["euler_a", "ddim"], help="Josiah's Deforum runs used Euler a")
    ap.add_argument("--sd-steps", type=int, default=30)
    ap.add_argument("--texture", default="persian_mosaic")
    ap.add_argument("--zoom", default="0:(1.006 + 0.008*(0.5 + 0.5*cos(2*pi*b/4))**2)")   # swells once per bar
    ap.add_argument("--angle", default="0:(0.35*sin(2*pi*b/16))")                        # sway over four bars
    ap.add_argument("--chunk", type=int, default=48)
    a = ap.parse_args()
    run = Path(a.run).resolve(); run.mkdir(parents=True, exist_ok=True)
    fpb = a.fps * 60.0 / a.bpm
    P, N = int(round(a.preroll_beats * fpb)), int(round(a.beats * fpb))
    total = P + N
    if not (run / "schedule.json").exists():
        (run / "shader_prog.py").write_text(SKETCH)
        (run / "plan.json").write_text(json.dumps({
            "frames": total, "fps": a.fps, "bpm": a.bpm, "width": a.width, "height": a.height, "shader_mix": a.mix,
            "clamp": {"zoom": [0.96, 1.06], "angle": [-4, 4], "tx": [-10, 10], "ty": [-10, 10]}, "sketch_space": "camera",
            "zoom": a.zoom, "angle": a.angle, "tx": "0:(0)", "ty": "0:(0)"}))
        r = subprocess.run([str(HERE / ".venv/bin/python"), str(HERE / "animation/pilot_prep.py"), str(run)],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stderr[-1500:])
        cam = json.loads((run / "cam.json").read_text())
        rows = []
        for t in range(total):
            b = t / fpb
            k, frac = int(math.floor(b)), b - math.floor(b)
            rows.append({"t": t, "beat": round(b, 4), "seed_a": a.seed + k, "seed_b": a.seed + k + 1,
                         "blend": frac * frac * (3 - 2 * frac) * math.pi / 2,
                         **{key: cam[key][t] for key in ("zoom", "angle", "tx", "ty")}})
        (run / "schedule.json").write_text(json.dumps(rows))
        tile = Image.open(HERE / f"motion-rd/textures/{a.texture}.png").convert("RGB").resize((a.height, a.height), Image.LANCZOS)
        canvas = Image.new("RGB", (a.width, a.height))
        for x in range(0, a.width, a.height):
            canvas.paste(tile, (x, 0))
        c = np.asarray(canvas, np.float32) / 255
        ref = np.asarray(Image.open(run / "shader" / "f0000.png").convert("RGB"), np.float32) / 255
        c = (c - c.mean((0, 1))) / (c.std((0, 1)) + 1e-6) * ref.std((0, 1)) + ref.mean((0, 1))   # init takes the sketch's colours
        Image.fromarray((np.clip(c, 0, 1) * 255).round().astype(np.uint8)).save(run / "init.png")
        (run / "config.json").write_text(json.dumps({
            "height": a.height, "width": a.width, "prompt": a.prompt, "skip": a.skip, "steps": 50, "cutn_batches": 1,
            "colour_coherence": 1.0, "anti_blur": 0.3, "shader_mix": a.mix, "noise_space": "camera",
            "core": "sd", "checkpoint": a.checkpoint, "vae": a.vae, "cfg": a.cfg, "sd_steps": a.sd_steps,
            "sampler": a.sampler,
            "preroll_frames": P, "kept_frames": N}, indent=1))
        print(f"[flight] prepared {total} frames ({P} pre-roll + {N} kept); sketch "
              f"{json.loads((run / 'sketch_stats.json').read_text())}", flush=True)
    import art_loop as al
    import smooth_pass as sp
    al.LOOP = run
    for start in range(0, total, a.chunk):
        end = min(start + a.chunk, total)
        for _ in range(30):
            if all((run / "frames" / f"f{i:04d}.png").exists() for i in range(start, end)):
                break
            while subprocess.run(["pgrep", "-f", "seed_lab.py|motion_lab.py|art_loop.py|pilot_lab.py"],
                                 capture_output=True).returncode == 0:
                time.sleep(60)
            if not al.wait_turn():
                raise SystemExit("stopped")
            r = subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", str(HERE / "animation/pilot_render.py"),
                                str(run), str(start), str(end)], cwd=HERE, capture_output=True, text=True)
            if "Traceback" in r.stderr:
                (run / "error.log").write_text(r.stderr)
                raise SystemExit(f"render failed; see {run / 'error.log'}")
        print(f"[flight] frames {start}-{end - 1} done", flush=True)
    F = [sp.load(run / "frames" / f"f{i:04d}.png") for i in range(total)]
    sp.encode(run / "flight_with_preroll.mp4", F, a.fps, scale=1)
    sp.encode(run / "flight.mp4", F[P:], a.fps, scale=1)
    ch = [float(np.abs(F[i] - F[i - 1]).mean()) * 255 for i in range(1, total)]
    rep = {"preroll_change_per_frame": round(float(np.mean(ch[:P - 1])), 2), "kept_change_per_frame": round(float(np.mean(ch[P:])), 2),
           "brightness_kept_min_max": [round(float(min(f.mean() for f in F[P:])) * 255), round(float(max(f.mean() for f in F[P:])) * 255)]}
    (run / "report.json").write_text(json.dumps(rep, indent=1))
    print("[flight]", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()

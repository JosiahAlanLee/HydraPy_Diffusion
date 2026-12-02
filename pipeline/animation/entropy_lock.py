#!/usr/bin/env python3
"""Entropy-locked glitch sketch (HydraPy patch 19, after aebrer, CC0) with CLIP diffusion over the top.

    entropy_lock.py RUN_DIR sketch [--seconds 16 --fps 12 --rate 6 --hash oo...]   render the HydraPy sketch (CPU)
    entropy_lock.py RUN_DIR diffuse --prompt "..." [--skip 0.6]                     re-diffuse every frame (GPU turns)
    entropy_lock.py RUN_DIR --worker START END                                      (inside gpu_turn.sh)

Entropy locking: a seeded random stream that, with a small probability on each draw, falls back to its seed state,
so its values keep recurring in loops of unpredictable length. In the patch that stream steers pixel feedback
(samples of the image shredded onto itself, bands torn sideways), so the same glitches recur and the recurrence
grows a fractal texture.

The diffusion is locked to the SAME stream: each frame's noise seed is the stream's current value, so whenever the
stream falls back into an earlier sequence, the glitches and the noise replay together. That is the matching rule
(Josiah): the noise changes exactly as fast as the sketch does, and only when it does. Each output frame's colour is
matched to its own sketch frame, so the sketch's colour and brightness carry through.
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "animation"))
HASH = "ooQ2j7x9KmN3pRtVwYz5AbCdEfGhJkLmNpQrStUvWxYz1234567"   # patch 19's own hash


def sketch(run, a):
    sys.path.insert(0, str(Path.home() / "dev/hydrapy-claude"))   # the HydraPy checkout, read only
    import hydrapy as hp
    fx = hp.Fx(a.hash)
    p_lock = fx.rnd_btw(0.003, 0.02)                     # the patch's own draw, taken either way
    lock = hp.EntropyLock(a.hash, rate=a.rate, lock=a.lock if a.lock is not None else p_lock)
    hue, sides = fx.rnd_btw(0, 1), fx.rnd_int(3, 7)
    feed = hp.osc(fx.rnd_btw(10, 40), 0.1, fx.rnd_btw(0.5, 2)).kaleid(sides).hue(hue)
    o0 = hp.o0
    hp.src(o0).shred(lock, 4, fx.rnd_btw(0.15, 0.35), fx.rnd_btw(1.0, 2.0)) \
        .tear(lock * 7 + 3, 3, 0.1, fx.rnd_btw(0.1, 0.5)) \
        .tear(lock * 13 + 5, 2, 0.08, 0.2, vertical=1) \
        .blend(feed, 0.04) \
        .out(o0)
    hp.render(o0)
    n = int(round(a.seconds * a.fps))
    (run / "sketch").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, f in enumerate(hp.iter_frames(seconds=a.seconds, fps=a.fps, size=(a.width, a.height), start=a.warmup, warmup=int(a.warmup * a.fps))):
        Image.fromarray(f).save(run / "sketch" / f"f{i:04d}.png")
    steps = [int(math.floor((a.warmup + i / a.fps) * a.rate)) for i in range(n)]
    vals = [lock.values[s % len(lock.values)] for s in steps]
    (run / "lock.json").write_text(json.dumps({"hash": a.hash, "rate": a.rate, "fps": a.fps, "lock_p": lock.fx.lock,
                                               "step": steps, "value": vals}))
    draws = sorted(set(steps))
    seq = [lock.values[s % len(lock.values)] for s in draws]
    first = {}
    for k, v in enumerate(seq):
        first.setdefault(v, k)
    replays = sum(1 for k, v in enumerate(seq) if first[v] < k)
    print(f"[entropy] {n} sketch frames in {time.time() - t0:.0f} s; lock p {lock.fx.lock:.4f}; {len(draws)} draws, "
          f"{replays} of them replays of an earlier value", flush=True)


def worker(run, a):
    from classic_core import ClassicCore
    from pilot_render import fields
    C = json.loads((run / "config.json").read_text())
    L = json.loads((run / "lock.json").read_text())
    todo = [i for i in range(a.worker[0], a.worker[1]) if not (run / "frames" / f"f{i:04d}.png").exists()]
    if not todo:
        return
    (run / "frames").mkdir(exist_ok=True)
    first = np.asarray(Image.open(run / "sketch" / "f0000.png"))
    h, w = first.shape[:2]
    core = ClassicCore(size=h, width=w, prompt=C["prompt"], steps=50, skip=C["skip"], eta=0.8, cutn_batches=1,
                       seed=7, tile=False)
    n = core.n_active
    for i in todo:
        x = np.asarray(Image.open(run / "sketch" / f"f{i:04d}.png").convert("RGB"), np.float32) / 255
        seed = 9000 + int(L["value"][i] * 1_000_000)        # the locked stream's value IS the noise seed
        F = fields(seed, n + 1, h, w)
        y = np.clip(core.render(x, F[0], F[1:]), 0, 1)
        m, s = y.mean((0, 1)), y.std((0, 1)) + 1e-6
        y = np.clip((y - m) / s * x.std((0, 1)) + x.mean((0, 1)), 0, 1)   # the sketch's colour and brightness
        Image.fromarray((y * 255).round().astype(np.uint8)).save(run / "frames" / f"f{i:04d}.png")
        print(f"[entropy] frame {i}", flush=True)


def diffuse(run, a):
    import art_loop as al
    import smooth_pass as sp
    (run / "config.json").write_text(json.dumps({"prompt": a.prompt, "skip": a.skip}))
    n = len(list((run / "sketch").glob("f*.png")))
    al.LOOP = run
    for start in range(0, n, 24):
        end = min(start + 24, n)
        for _ in range(30):
            if all((run / "frames" / f"f{i:04d}.png").exists() for i in range(start, end)):
                break
            while subprocess.run(["pgrep", "-f", "seed_lab.py|motion_lab.py|art_loop.py|pilot_lab.py"],
                                 capture_output=True).returncode == 0:
                time.sleep(60)
            if not al.wait_turn():
                raise SystemExit("stopped")
            r = subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", __file__, str(run),
                                "--worker", str(start), str(end)], cwd=HERE, capture_output=True, text=True)
            if "Traceback" in r.stderr:
                (run / "error.log").write_text(r.stderr)
                raise SystemExit(f"worker failed; see {run / 'error.log'}")
        print(f"[entropy] frames {start}-{end - 1} done", flush=True)
    L = json.loads((run / "lock.json").read_text())
    S = [sp.load(run / "sketch" / f"f{i:04d}.png") for i in range(n)]
    D = [sp.load(run / "frames" / f"f{i:04d}.png") for i in range(n)]
    sp.encode(run / "diffused.mp4", D, L["fps"])
    sp.encode(run / "sketch_over_diffused.mp4", [np.concatenate([s, d], 0) for s, d in zip(S, D)], L["fps"], scale=1)
    print("[entropy] change per frame: sketch", sp.change(S), "diffused", sp.change(D))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("mode", nargs="?", default="")
    ap.add_argument("--seconds", type=float, default=16); ap.add_argument("--fps", type=float, default=12)
    ap.add_argument("--rate", type=float, default=6, help="locked draws per second (the patch uses 24)")
    ap.add_argument("--hash", default=HASH)
    ap.add_argument("--lock", type=float, default=None, help="fall-back probability per draw (patch: 0.003-0.02); "
                    "loops average about 1/lock draws")
    ap.add_argument("--warmup", type=float, default=4.0, help="seconds of feedback before the first frame")
    ap.add_argument("--width", type=int, default=512); ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--prompt", default=""); ap.add_argument("--skip", type=float, default=0.6)
    ap.add_argument("--worker", type=int, nargs=2)
    a = ap.parse_args()
    run = Path(a.run).resolve(); run.mkdir(parents=True, exist_ok=True)
    if a.worker:
        return worker(run, a)
    {"sketch": sketch, "diffuse": diffuse}[a.mode](run, a)


if __name__ == "__main__":
    main()

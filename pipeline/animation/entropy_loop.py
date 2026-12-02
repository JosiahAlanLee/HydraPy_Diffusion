#!/usr/bin/env python3
"""Diffusion INSIDE the entropy-locked glitch feedback loop (HydraPy patch 19, after aebrer, CC0).

    entropy_loop.py RUN_DIR [--seconds 16 --skip 0.62 --prompt "..."]    render in short GPU turns, then the videos
    entropy_loop.py RUN_DIR --dry                                         the same loop without diffusion (CPU only)
    entropy_loop.py RUN_DIR --worker START END                            (inside gpu_turn.sh)

Each frame: the previous DIFFUSED frame is shredded and torn by patch 19's coordinate ops (steered by the
entropy-locked stream), mixed with the plain glitch loop at --mix (the sketch: the same loop without diffusion, run
with --dry first, torn by exactly the same maps so the two stay aligned), and re-diffused. Without that anchor, pure
feedback diffusion keeps adding fine detail every pass and turns to multicoloured confetti within a few frames (the
patch's own 4% feed is far too weak; the first try did exactly that). The coordinate map comes
from HydraPy itself: a texture that holds its own coordinates goes through the same shred/tear chain, so whatever
HydraPy does to a picture we read back as a map and apply to both the picture and the noise.

The noise is torn with the picture (Josiah's matching rule: the noise moves exactly as the picture moves), and half
of it is renewed every frame from a seed made of the stream's value and the frame's place in the draw, so when the
stream falls back into its loop the renewals replay with the glitches. Carrying the noise unchanged (renewing only
on new draws) re-noises each frame with exactly the noise that made it, Deforum's fixed-seed burn-in: confetti within
four frames. Colour and brightness are held to frame 0's.
The sketch (feed and first frame) is darkened by gamma 1.6: output brightness follows the sketch's, and the plain
patch averages 125, which came out pastel.
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "animation"))
HASH = "ooQ2j7x9KmN3pRtVwYz5AbCdEfGhJkLmNpQrStUvWxYz1234567"   # patch 19's own hash
GAMMA = 1.6
PALETTES = {   # gradient maps for the sketch's brightness, dark to light
    "verdigris": [(0.02, 0.03, 0.04), (0.04, 0.17, 0.19), (0.16, 0.42, 0.38), (0.45, 0.66, 0.55), (0.88, 0.85, 0.74)],
}
RENEW = 0.5   # share of the noise renewed every frame (frame-to-frame correlation ~0.7, like the camera-locked pilot)


def build(W, H, fps, rate, lock_p):
    """Patch 19's chain, with fxhash draws in the patch's order. o0: the coordinate map; o1: the feed."""
    sys.path.insert(0, str(Path.home() / "dev/hydrapy-claude"))   # the HydraPy checkout, read only
    import hydrapy as hp
    from hydrapy.backend_np import Renderer
    from hydrapy.core import Texture

    class Coords(Texture):
        name = "coords"

        def __init__(self):
            ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
            self.arr = np.stack([(xs + 0.5) / W, (ys + 0.5) / H, np.zeros_like(xs), np.ones_like(xs)], -1)

        def dynamic_array(self, t):
            return self.arr

    fx = hp.Fx(HASH)
    fx.rnd_btw(0.003, 0.02)                                   # the patch's own lock draw (we set the lock ourselves)
    lock = hp.EntropyLock(HASH, rate=rate, lock=lock_p)
    hue, sides = fx.rnd_btw(0, 1), fx.rnd_int(3, 7)
    feed = hp.osc(fx.rnd_btw(10, 40), 0.1, fx.rnd_btw(0.5, 2)).kaleid(sides).hue(hue)
    hp.src(Coords()).shred(lock, 4, fx.rnd_btw(0.15, 0.35), fx.rnd_btw(1.0, 2.0)) \
        .tear(lock * 7 + 3, 3, 0.1, fx.rnd_btw(0.1, 0.5)) \
        .tear(lock * 13 + 5, 2, 0.08, 0.2, vertical=1) \
        .out(hp.o0)
    feed.out(hp.o1)
    hp.render(hp.o0)
    return Renderer(size=(W, H), fps=fps, filter="nearest"), lock


def maps(R, t, W, H):
    R.step(t)
    uv, feed = R.env.buffers[0], R.env.buffers[1]
    col = np.clip(np.floor(uv[..., 0] * W).astype(np.intp), 0, W - 1)
    row = np.clip(np.floor(uv[..., 1] * H).astype(np.intp), 0, H - 1)
    return row, col, np.clip(feed[..., :3], 0, 1) ** GAMMA


def stream(lock, i, a):
    step = int(math.floor((a.warmup + i / a.fps) * a.rate))
    return step, lock.values[step % len(lock.values)]


def recolour(img, C):
    """The sketch through the run's palette: brightness (stretched by fixed run-wide limits) picks a colour on the ramp."""
    stops = np.array(PALETTES[C["palette"]], np.float32)
    luma = img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114
    t = np.clip((luma - C["luma_lo"]) / (C["luma_hi"] - C["luma_lo"]), 0, 1) * (len(stops) - 1)
    i = np.minimum(np.floor(t).astype(int), len(stops) - 2)
    f = (t - i)[..., None]
    return stops[i] * (1 - f) + stops[i + 1] * f


def init_frame(a, W, H):
    """The plain patch after its warm-up (rendered by entropy_lock.py), darkened like the feed."""
    p = HERE / "animation/entropy/patch19/sketch/f0000.png"
    im = Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS)
    return (np.asarray(im, np.float32) / 255) ** GAMMA


def dry(run, a):
    W, H = a.width, a.height
    R, lock = build(W, H, a.fps, a.rate, a.lock)
    x = init_frame(a, W, H)
    (run / "dry").mkdir(parents=True, exist_ok=True)
    for i in range(int(round(a.seconds * a.fps))):
        row, col, feed = maps(R, a.warmup + i / a.fps, W, H)
        if i > 0:
            x = 0.96 * x[row, col] + 0.04 * feed
        Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8)).save(run / "dry" / f"f{i:04d}.png")
    print(f"[loop] dry run: {i + 1} frames", flush=True)


def worker(run, a):
    from classic_core import ClassicCore
    from pilot_render import fields, match_colour
    C = json.loads((run / "config.json").read_text())
    W, H = a.width, a.height
    start, end = a.worker
    if all((run / "frames" / f"f{i:04d}.png").exists() for i in range(start, end)) and (run / "state" / f"noise_{end:04d}.npy").exists():
        return
    (run / "frames").mkdir(exist_ok=True); (run / "state").mkdir(exist_ok=True)
    R, lock = build(W, H, a.fps, a.rate, a.lock)
    core = ClassicCore(size=H, width=W, prompt=C["prompt"], steps=50, skip=C["skip"], eta=0.8, cutn_batches=1, seed=7, tile=False)
    n = core.n_active
    seed_of = lambda v: 9000 + int(v * 1_000_000)             # the locked stream's value IS the noise seed
    if start == 0:
        prev, N, last = None, None, None
    else:
        prev = np.asarray(Image.open(run / "frames" / f"f{start - 1:04d}.png").convert("RGB"), np.float32) / 255
        N = list(np.load(run / "state" / f"noise_{start:04d}.npy").astype(np.float32))
        last = stream(lock, start - 1, a)[0]
        k = sum(1 for j in range(start - 1, -1, -1) if stream(lock, j, a)[0] == last) - 1
    ref = json.loads((run / "colour_ref.json").read_text()) if (run / "colour_ref.json").exists() else None
    for i in range(start, end):
        row, col, feed = maps(R, a.warmup + i / a.fps, W, H)
        step, value = stream(lock, i, a)
        if i == 0:
            x, N, k = init_frame(a, W, H), fields(seed_of(value), n + 1, H, W), 0
            if C.get("palette"):
                x = recolour(x, C)
        else:
            sk = np.asarray(Image.open(run / "dry" / f"f{i:04d}.png").convert("RGB"), np.float32) / 255
            if C.get("palette"):
                sk = recolour(sk, C)
            soft = prev
            if C.get("soften", 0) > 0:   # old detail decays a little each frame, or feedback diffusion piles it into fibres;
                soft = np.asarray(Image.fromarray((prev * 255).round().astype(np.uint8)).filter(   # softened BEFORE the
                    ImageFilter.GaussianBlur(C["soften"])), np.float32) / 255                      # tear, so new tear
            torn = soft[row, col]                                                                  # edges land crisp
            x = (1 - C["mix"]) * torn + C["mix"] * sk                          # torn diffused frame, anchored to the sketch
            k = k + 1 if step == last else 0                              # frames since this draw began
            F = fields(seed_of(value) + 7919 * k, n + 1, H, W)            # renewal, replayed when the loop replays
            # where shred magnifies, neighbouring pixels draw the same source: copied noise would come out in blocks,
            # which the model paints as rainbow confetti, so those pixels take the fresh noise whole
            src = row * W + col
            dup = ((src == np.roll(src, 1, 1)) | (src == np.roll(src, -1, 1)) |
                   (src == np.roll(src, 1, 0)) | (src == np.roll(src, -1, 0)))[..., None]
            N = [np.where(dup, q, math.sqrt(1 - RENEW) * f[row, col] + math.sqrt(RENEW) * q) for f, q in zip(N, F)]
        out = np.clip(core.render(x.astype(np.float32), N[0], N[1:]), 0, 1)
        if ref is None:
            ref = {"mean": out.mean((0, 1)).tolist(), "std": out.std((0, 1)).tolist()}
            (run / "colour_ref.json").write_text(json.dumps(ref))
        out = match_colour(out, np.array(ref["mean"]), np.array(ref["std"]), 1.0)
        Image.fromarray((out * 255).round().astype(np.uint8)).save(run / "frames" / f"f{i:04d}.png")
        prev, last = out.astype(np.float32), step
        print(f"[loop] frame {i}", flush=True)
    np.save(run / "state" / f"noise_{end:04d}.npy", np.stack(N).astype(np.float16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--seconds", type=float, default=16); ap.add_argument("--fps", type=float, default=12)
    ap.add_argument("--rate", type=float, default=3); ap.add_argument("--lock", type=float, default=0.02)
    ap.add_argument("--warmup", type=float, default=4.0)
    ap.add_argument("--width", type=int, default=512); ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--skip", type=float, default=0.72)
    ap.add_argument("--soften", type=float, default=0.8, help="Gaussian blur (px) on the torn previous frame")
    ap.add_argument("--mix", type=float, default=0.5, help="share of the plain glitch loop (the sketch) in each frame")
    ap.add_argument("--prompt", default="recursive glitch strata carved in dark iridescent crystal, torn bands of magenta "
                    "and emerald glass, shattered violet mineral circuitry, fractal, intricate, detailed matte painting:1.0 | "
                    "text, watermark, blurry, flat cartoon, orange rust:-0.6")
    ap.add_argument("--palette", default="", choices=["", *PALETTES], help="gradient-map the sketch into this palette")
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--worker", type=int, nargs=2)
    a = ap.parse_args()
    run = Path(a.run).resolve(); run.mkdir(parents=True, exist_ok=True)
    if a.worker:
        return worker(run, a)
    if a.dry:
        return dry(run, a)
    import art_loop as al
    import smooth_pass as sp
    if not (run / "dry").exists():
        dry(run, a)
    cfg = {"prompt": a.prompt, "skip": a.skip, "mix": a.mix, "soften": a.soften, "palette": a.palette}
    if a.palette:   # fixed stretch limits for the whole run, so the colours can't pulse
        L = np.concatenate([(np.asarray(Image.open(run / "dry" / f"f{i:04d}.png").convert("RGB"), np.float32) / 255
                             @ np.array([0.299, 0.587, 0.114], np.float32)).ravel() for i in range(0, 192, 8)])
        cfg["luma_lo"], cfg["luma_hi"] = float(np.percentile(L, 2)), float(np.percentile(L, 98))
    (run / "config.json").write_text(json.dumps(cfg))
    if a.palette and not (run / "colour_ref.json").exists():
        # colour and brightness held to the recoloured sketch's run-wide average (the matching rule), not to frame 0,
        # which is darker than the rest because the feedback is still filling in
        S = [recolour(np.asarray(Image.open(run / "dry" / f"f{i:04d}.png").convert("RGB"), np.float32) / 255, cfg)
             for i in range(0, 192, 8)]
        (run / "colour_ref.json").write_text(json.dumps({"mean": np.mean([x.mean((0, 1)) for x in S], 0).tolist(),
                                                         "std": np.mean([x.std((0, 1)) for x in S], 0).tolist()}))
    n = a.frames or int(round(a.seconds * a.fps))
    al.LOOP = run
    common = ["--fps", str(a.fps), "--rate", str(a.rate), "--lock", str(a.lock), "--warmup", str(a.warmup),
              "--width", str(a.width), "--height", str(a.height)]
    for start in range(0, n, 24):
        end = min(start + 24, n)
        for _ in range(30):
            if (run / "state" / f"noise_{end:04d}.npy").exists():
                break
            while subprocess.run(["pgrep", "-f", "seed_lab.py|motion_lab.py|art_loop.py|pilot_lab.py"],
                                 capture_output=True).returncode == 0:
                time.sleep(60)
            if not al.wait_turn():
                raise SystemExit("stopped")
            r = subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", __file__, str(run),
                                "--worker", str(start), str(end), *common], cwd=HERE, capture_output=True, text=True)
            if "Traceback" in r.stderr:
                (run / "error.log").write_text(r.stderr)
                raise SystemExit(f"worker failed; see {run / 'error.log'}")
        print(f"[loop] frames {start}-{end - 1} done", flush=True)
    D = [sp.load(run / "frames" / f"f{i:04d}.png") for i in range(n)]
    sp.encode(run / "loop.mp4", D, a.fps)
    if (run / "dry").exists():
        X = [sp.load(run / "dry" / f"f{i:04d}.png") for i in range(n)]
        sp.encode(run / "dry_over_loop.mp4", [np.concatenate([x, d], 0) for x, d in zip(X, D)], a.fps, scale=1)
    print("[loop] change per frame", sp.change(D))


if __name__ == "__main__":
    main()

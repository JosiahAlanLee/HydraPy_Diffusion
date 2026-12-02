#!/usr/bin/env python3
"""Re-diffuse a finished motion clip frame by frame (img2img), under three classic seed policies.

    fixed       the same noise every frame (Disco's fixed seed: detail tends to stick to the screen)
    sequential  new noise every frame, seed + i (Deforum's boil)
    oscillate   two seeds' noise blended smoothly back and forth: n = cos(a) N1 + sin(a) N2, a swinging 0 -> pi/2 -> 0
                (stays exactly unit-variance white noise at every angle, so the image breathes between two readings)
Same prompt, skip and CLIP cutouts for all three; only the noise differs. Output: a side-by-side video
(original | fixed | sequential | oscillate) and a flicker number per policy.

    rediffuse_test.py CLIP_FRAMES_DIR OUT_DIR --prompt "..." [--first 96 --step 4 --count 20]
"""
import argparse, glob, math, sys, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classic_core import ClassicCore  # noqa: E402
import sandwich2 as s2  # noqa: E402


def noise_set(seed, n_steps, s):
    g = np.random.default_rng(seed)
    return g.standard_normal((s, s, 3)).astype(np.float32), [g.standard_normal((s, s, 3)).astype(np.float32) for _ in range(n_steps)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames"); ap.add_argument("out")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--first", type=int, default=96); ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--skip", type=float, default=0.6); ap.add_argument("--steps", type=int, default=50)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    paths = sorted(glob.glob(str(Path(a.frames) / "f*.png")))[a.first::a.step][:a.count]
    src = [np.asarray(Image.open(p).convert("RGB"), np.float32) / 255 for p in paths]
    s = src[0].shape[0]
    core = ClassicCore(size=s, prompt=a.prompt, steps=a.steps, skip=a.skip, eta=0.8, cutn_batches=2, seed=7)
    n = core.n_active
    A, B = noise_set(1001, n, s), noise_set(2002, n, s)
    results = {}
    for policy in ("fixed", "sequential", "oscillate"):
        frames, t0 = [], time.time()
        for i, img in enumerate(src):
            if policy == "fixed":
                init, steps = A
            elif policy == "sequential":
                init, steps = noise_set(5000 + i, n, s)
            else:
                ang = (math.pi / 2) * (0.5 - 0.5 * math.cos(2 * math.pi * i / 10))   # swings A -> B -> A every 10 frames
                c, sn = math.cos(ang), math.sin(ang)
                init = c * A[0] + sn * B[0]
                steps = [c * x + sn * y for x, y in zip(A[1], B[1])]
            frames.append(np.clip(core.render(img, init, list(steps)), 0, 1))
        flick = float(np.mean([np.abs(frames[i] - frames[i - 1]).mean() for i in range(1, len(frames))]) * 255)
        results[policy] = (frames, flick)
        print(f"[rediffuse] {policy}: {time.time() - t0:.0f}s, mean frame-to-frame change {flick:.1f}", flush=True)
    src_flick = float(np.mean([np.abs(src[i] - src[i - 1]).mean() for i in range(1, len(src))]) * 255)
    print(f"[rediffuse] original clip: mean frame-to-frame change {src_flick:.1f}", flush=True)
    panels, labels = [src] + [results[k][0] for k in ("fixed", "sequential", "oscillate")], \
        [f"original ({src_flick:.0f})"] + [f"{k} ({results[k][1]:.0f})" for k in ("fixed", "sequential", "oscillate")]
    video = []
    for i in range(len(src)):
        im = Image.new("RGB", (4 * s, s + 16), (10, 10, 10)); d = ImageDraw.Draw(im)
        for j, (p, lab) in enumerate(zip(panels, labels)):
            im.paste(Image.fromarray((p[i] * 255).round().astype(np.uint8)), (j * s, 16))
            d.text((j * s + 4, 2), lab, fill=(235, 235, 235))
        im = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
        video.append(np.asarray(im))
        if i in (0, len(src) // 2):
            im.save(out / f"compare_{i:02d}.png")
    s2.write_mp4(video * 3, out / "seed_policies.mp4", 8)
    print(f"[rediffuse] wrote {out / 'seed_policies.mp4'}", flush=True)


if __name__ == "__main__":
    main()

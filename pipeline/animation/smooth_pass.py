#!/usr/bin/env python3
"""Second pass for pilot footage (the user's continuity trick): flow-interpolate the frames, then run every frame
through img2img again, one at a time, at very low strength.

    smooth_pass.py RUN_DIR [--factor 2] [--skip 0.86] [--out smooth]      render the pass (GPU in short turns)
    smooth_pass.py RUN_DIR --calib                                         try three strengths on two frames
    smooth_pass.py RUN_DIR --worker START END [--skip S]                   (runs inside gpu_turn.sh)

Interpolation follows estimated optical flow (coarse-to-fine Lucas-Kanade, symmetric about the in-between). Not the
flight's camera: with the shader mixed in and screen-fixed noise, flight 6's picture does not follow its camera
(frame to frame, the best-fitting zoom is 1.0), it morphs in place. The flow is kept stiff (wide window, strong
regularisation) because on held-out frames looser flow did worse than a plain cross-fade: it reads morphing as motion.

The low-strength pass treats originals and in-betweens alike, so they share one look: each frame is re-diffused on
its own from the interpolated footage at a high skip (only the last few DDIM steps run), its noise sliding between
the flight's per-beat seeds, and its colour matched to its own input so brightness stays exactly the footage's.
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "animation"))


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255


def save(a, p):
    Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8)).save(p)


def _t(a):
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)[None], dtype=np.float32))


def _np(t):
    return t[0].permute(1, 2, 0).numpy()


def sample(img, flow):
    """img 1xCxHxW sampled at x + flow (flow 1x2xHxW in pixels); bilinear, reflected borders."""
    h, w = img.shape[2:]
    gy, gx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    grid = torch.stack([(gx + flow[0, 0]) / (w - 1) * 2 - 1, (gy + flow[0, 1]) / (h - 1) * 2 - 1], -1)[None]
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="reflection", align_corners=True)


def blur(x, sigma):
    r = max(1, int(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * sigma * sigma)); k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def grads(x):
    gx = F.pad(x[..., :, 2:] - x[..., :, :-2], (1, 1, 0, 0), mode="replicate") / 2
    gy = F.pad(x[..., 2:, :] - x[..., :-2, :], (0, 0, 1, 1), mode="replicate") / 2
    return gx, gy


def sym_flow(a, b, levels=4, iters=5, sigma=10.0, lam=1e-3):
    """Symmetric dense flow v (pixels) with a(x - v/2) ~ b(x + v/2), centred on the in-between frame:
    coarse-to-fine Lucas-Kanade on luma, a Gaussian window of `sigma` px at every pyramid level."""
    luma = lambda t: (0.299 * t[:, :1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:3])
    pyr = [(luma(a), luma(b))]
    for _ in range(levels - 1):
        pyr.append((F.avg_pool2d(pyr[-1][0], 2), F.avg_pool2d(pyr[-1][1], 2)))
    v = torch.zeros(1, 2, *pyr[-1][0].shape[2:])
    for A, B in reversed(pyr):
        if v.shape[2:] != A.shape[2:]:
            v = F.interpolate(v, size=A.shape[2:], mode="bilinear", align_corners=True) * 2
        for _ in range(iters):
            Aw, Bw = sample(A, -v / 2), sample(B, v / 2)
            (ax, ay), (bx, by) = grads(Aw), grads(Bw)
            gx, gy, r = (ax + bx) / 2, (ay + by) / 2, Bw - Aw
            ixx, ixy, iyy = blur(gx * gx, sigma) + lam, blur(gx * gy, sigma), blur(gy * gy, sigma) + lam
            ex, ey = blur(gx * r, sigma), blur(gy * r, sigma)
            det = ixx * iyy - ixy * ixy
            d = torch.cat([-(iyy * ex - ixy * ey) / det, -(ixx * ey - ixy * ex) / det], 1).clamp(-1, 1)
            v = v + d
    return v


def interpolate(run, out, factor):
    """In-betweens along estimated flow: at fraction u, the earlier frame carried forward by u and the later frame
    carried back by 1 - u, cross-faded by u (for small flows the in-between's flow stands in for the source's)."""
    frames = sorted((run / "frames").glob("f*.png"))
    out.mkdir(parents=True, exist_ok=True)
    j = 0
    for i, f in enumerate(frames):
        cur = _t(load(f))
        if i > 0:
            prev = _t(load(frames[i - 1]))
            v = sym_flow(prev, cur)
            for k in range(1, factor):
                u = k / factor
                mid = (1 - u) * sample(prev, -u * v) + u * sample(cur, (1 - u) * v)
                save(_np(mid), out / f"f{j:04d}.png"); j += 1
        save(_np(cur), out / f"f{j:04d}.png"); j += 1
    return j


def match_to(img, ref):
    m, s = img.mean((0, 1)), img.std((0, 1)) + 1e-6
    return np.clip((img - m) / s * ref.std((0, 1)) + ref.mean((0, 1)), 0, 1)


def make_core(run, skip):
    from classic_core import ClassicCore
    C = json.loads((run / "config.json").read_text())
    return ClassicCore(size=C["height"], width=C["width"], prompt=C["prompt"], steps=C["steps"], skip=skip, eta=0.8,
                       cutn_batches=1, seed=7, tile=False)


def pass_frame(core, x, j, base_seed, fps_out, bpm):
    from pilot_render import fields
    h, w = x.shape[:2]
    n = core.n_active
    b = j / fps_out * bpm / 60.0
    k, fr = int(math.floor(b)), b - math.floor(b)
    e = fr * fr * (3 - 2 * fr) * math.pi / 2
    A, B = fields(base_seed + k, n + 1, h, w), fields(base_seed + k + 1, n + 1, h, w)
    c, s = math.cos(e), math.sin(e)
    out = np.clip(core.render(x, c * A[0] + s * B[0], [c * p + s * q for p, q in zip(A[1:], B[1:])]), 0, 1)
    return match_to(out, x)


def worker(run, a):
    P = json.loads((run / "plan.json").read_text())
    S = json.loads((run / "schedule.json").read_text())
    sm = run / a.out
    src = sm / "interp"
    fps_out = P["fps"] * a.factor
    if a.calib:
        core = make_core(run, 0.8)
        (sm / "calib").mkdir(exist_ok=True)
        for skip in (0.8, 0.86, 0.92):
            core.skip_steps = int(round(skip * core.steps)); core.n_active = core.steps - core.skip_steps
            for j in (100 * a.factor, 100 * a.factor + 1):
                x = load(src / f"f{j:04d}.png")
                t0 = time.time()
                y = pass_frame(core, x, j, S[0]["seed_a"], fps_out, P["bpm"])
                save(y, sm / "calib" / f"skip{skip:.2f}_f{j:04d}.png")
                print(f"[calib] skip {skip:.2f} ({core.n_active} steps) frame {j}: change {np.abs(y - x).mean() * 255:.2f}/255, "
                      f"{time.time() - t0:.1f} s", flush=True)
        return
    dst = sm / "frames"; dst.mkdir(exist_ok=True)
    todo = [j for j in range(a.worker[0], a.worker[1]) if (src / f"f{j:04d}.png").exists() and not (dst / f"f{j:04d}.png").exists()]
    if not todo:
        return
    core = make_core(run, a.skip)
    for j in todo:
        save(pass_frame(core, load(src / f"f{j:04d}.png"), j, S[0]["seed_a"], fps_out, P["bpm"]), dst / f"f{j:04d}.png")
        print(f"[smooth] frame {j}", flush=True)


def gpu(run, a, extra):
    import art_loop as al
    al.LOOP = run / a.out
    while subprocess.run(["pgrep", "-f", "seed_lab.py|motion_lab.py|art_loop.py|pilot_lab.py"], capture_output=True).returncode == 0:
        time.sleep(60)
    if not al.wait_turn():
        raise SystemExit("stopped")
    r = subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", __file__, str(run), "--out", a.out,
                        "--factor", str(a.factor), "--skip", str(a.skip), *extra], cwd=HERE, capture_output=True, text=True)
    return r.stdout + r.stderr


def encode(path, frames, fps, scale=2):
    import av
    c = av.open(str(path), "w")
    h, w = frames[0].shape[:2]
    st = c.add_stream("libx264", rate=fps); st.width, st.height = scale * w, scale * h
    st.pix_fmt = "yuv420p"; st.options = {"crf": "18"}
    for f in frames:
        im = Image.fromarray((np.clip(f, 0, 1) * 255).round().astype(np.uint8)).resize((scale * w, scale * h), Image.LANCZOS)
        for pk in st.encode(av.VideoFrame.from_ndarray(np.asarray(im), format="rgb24")):
            c.mux(pk)
    for pk in st.encode():
        c.mux(pk)
    c.close()


def jitter(F):
    """Mean |second difference| in 8-bit levels: how much frame-to-frame change itself jumps around."""
    return round(float(np.mean([np.abs(F[i + 1] - 2 * F[i] + F[i - 1]).mean() for i in range(1, len(F) - 1)]) * 255), 3)


def change(F):
    return round(float(np.mean([np.abs(F[i] - F[i - 1]).mean() for i in range(1, len(F))]) * 255), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--factor", type=int, default=2)
    ap.add_argument("--skip", type=float, default=0.86, help="share of the DDIM steps skipped: high = very low strength")
    ap.add_argument("--out", default="smooth")
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--worker", type=int, nargs=2)
    ap.add_argument("--chunk", type=int, default=48)
    ap.add_argument("--in-turn", action="store_true")
    a = ap.parse_args()
    run = Path(a.run).resolve()
    if a.worker or a.in_turn:
        return worker(run, a)
    sm = run / a.out; sm.mkdir(exist_ok=True)
    P = json.loads((run / "plan.json").read_text())
    n_out = len(list((sm / "interp").glob("f*.png"))) if (sm / "interp").exists() else 0
    if n_out == 0:
        n_out = interpolate(run, sm / "interp", a.factor)
        print(f"[smooth] interpolated {n_out} frames", flush=True)
    if a.calib:
        print(gpu(run, a, ["--calib", "--in-turn"]))
        return
    for start in range(0, n_out, a.chunk):
        end = min(start + a.chunk, n_out)
        for _ in range(30):
            if all((sm / "frames" / f"f{j:04d}.png").exists() for j in range(start, end)):
                break
            log = gpu(run, a, ["--worker", str(start), str(end)])
            if "Traceback" in log:
                (sm / "error.log").write_text(log)
                raise SystemExit(f"worker failed; see {sm / 'error.log'}")
        print(f"[smooth] frames {start}-{end - 1} done", flush=True)
    fps_out = P["fps"] * a.factor
    orig = [load(f) for f in sorted((run / "frames").glob("f*.png"))]
    interp = [load(sm / "interp" / f"f{j:04d}.png") for j in range(n_out)]
    final = [load(sm / "frames" / f"f{j:04d}.png") for j in range(n_out)]
    encode(sm / "smooth.mp4", final, fps_out)
    held = [orig[j // a.factor] for j in range(n_out)]   # the original, each frame held so all three share a clock
    encode(sm / "compare.mp4", [np.concatenate(t, 0) for t in zip(held, interp, final)], fps_out, scale=1)
    rep = {"frames_out": n_out, "fps_out": fps_out, "skip": a.skip,
           "change_per_frame": {"original_12fps": change(orig), "interpolated": change(interp), "smoothed": change(final)},
           "jitter": {"original_12fps": jitter(orig), "interpolated": jitter(interp), "smoothed": jitter(final)},
           "pass_change_from_input": round(float(np.mean([np.abs(x - y).mean() for x, y in zip(interp, final)]) * 255), 3)}
    (sm / "report.json").write_text(json.dumps(rep, indent=1))
    print("[smooth]", json.dumps(rep))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Real-ESRGAN 4x for animation, keeping the GAN's hallucinated detail but making it hold still along the motion.

    gan_video.py FRAMES_DIR OUT_DIR [--fps 12] [--persist 0.7] [--crf 20]
    gan_video.py FRAMES_DIR OUT_DIR --worker START END          (inside gpu_turn.sh: the ESRGAN pass)

Per-frame ESRGAN invents its detail afresh every frame, so the detail shimmers even where the picture holds still.
Here every frame is still upscaled by the GAN (nothing else invents detail), then split in two:
  L = the part the low-res frame already determines (the 4x result taken down to source resolution and back up),
  H = everything above the source's resolution: the GAN's hallucination band.
L passes through untouched. H is carried along the motion: the previous frame's settled band is warped to this frame
by optical flow (estimated on the low-res frames), and blended with this frame's fresh band, `persist` from the past
and the rest new, wherever the low-res frames agree after the warp. Where they don't (new content, a tear, a cut),
the fresh band is taken whole. The settled band's local strength is matched to the fresh band's, so blending never
dims the hallucinations. The source frames are tiled with reflected margins (not the texture upscaler's wrap).
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "animation"))
S = 4


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255


def save(a, p):
    Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8)).save(p)


def esrgan(a, model, dev, tile=256, margin=48):
    """a: HxWx3 in 0..1, not periodic: reflected margins at the frame edges, overlapping tiles inside."""
    import torch
    H, W, _ = a.shape
    pad = np.pad(a, ((margin, margin), (margin, margin), (0, 0)), mode="reflect")
    out = np.zeros((H * S, W * S, 3), np.float32)
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            th, tw = min(tile, H - y0), min(tile, W - x0)
            crop = pad[y0:y0 + th + 2 * margin, x0:x0 + tw + 2 * margin]
            x = torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1)[None].to(dev)
            with torch.no_grad():
                y = model(x).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
            out[y0 * S:(y0 + th) * S, x0 * S:(x0 + tw) * S] = y[margin * S:(margin + th) * S, margin * S:(margin + tw) * S]
    return out


def worker(src, out, start, end):
    import spandrel, torch
    import hpd_device
    frames = sorted(src.glob("f*.png"))[start:end]
    todo = [f for f in frames if not (out / "raw" / f.name).exists()]
    if not todo:
        return
    (out / "raw").mkdir(parents=True, exist_ok=True)
    dev = hpd_device.device()
    model = spandrel.ModelLoader().load_from_file(str(HERE / "cache/models/RealESRGAN_x4plus.pth")).model.eval().to(dev)
    for f in todo:
        save(esrgan(load(f), model, dev), out / "raw" / f.name)
        print(f"[gan] {f.name}", flush=True)


def _t(a):
    import torch
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)[None], dtype=np.float32))


def _np(t):
    return t[0].permute(1, 2, 0).numpy()


def warp(img_t, flow_t, mode="bicubic"):
    """Sample img (1xCxHxW) at x - flow (flow 1x2xHxW, pixels): the previous frame carried forward to this one."""
    import torch
    import torch.nn.functional as F
    h, w = img_t.shape[2:]
    gy, gx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    grid = torch.stack([(gx - flow_t[0, 0]) / (w - 1) * 2 - 1, (gy - flow_t[0, 1]) / (h - 1) * 2 - 1], -1)[None]
    return F.grid_sample(img_t, grid, mode=mode, padding_mode="reflection", align_corners=True)


def band_split(U, h, w):
    """L: the 4x frame taken down to source resolution (area) and back up (bicubic); H = U - L."""
    lo = Image.fromarray((np.clip(U, 0, 1) * 255).round().astype(np.uint8)).resize((w, h), Image.BOX)
    L = np.asarray(lo.resize((w * S, h * S), Image.BICUBIC), np.float32) / 255
    return L, U - L


def local_rms(x, r=8):
    from PIL import ImageFilter
    e = np.sqrt((x ** 2).mean(-1))
    im = Image.fromarray(np.clip(e * 4 * 255, 0, 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(r))
    return np.asarray(im, np.float32) / 255 / 4 + 1e-4


def stabilise(src, out, persist, tau):
    import torch
    import torch.nn.functional as F
    from smooth_pass import sym_flow
    names = [f.name for f in sorted(src.glob("f*.png"))]
    (out / "stable").mkdir(exist_ok=True)
    prev_lo = prev_band = None
    shimmer_raw, shimmer_st, energy_raw, energy_st = [], [], [], []
    prev_raw_band = None
    for name in names:
        lo = load(src / name)
        h, w = lo.shape[:2]
        U = load(out / "raw" / name)
        L, Hb = band_split(U, h, w)
        if prev_lo is None:
            band = Hb
        else:
            v = sym_flow(_t(prev_lo), _t(lo), sigma=5.0, lam=2e-4)          # motion prev -> this, on the low-res frames
            agree = np.abs(_np(warp(_t(prev_lo), v, "bilinear")) - lo).mean(-1)
            conf = np.exp(-(agree / tau) ** 2)
            conf = np.asarray(Image.fromarray((conf * 255).astype(np.uint8)).resize((w * S, h * S), Image.BILINEAR),
                              np.float32)[..., None] / 255
            V = F.interpolate(v, scale_factor=S, mode="bilinear", align_corners=True) * S
            carried = _np(warp(_t(prev_band), V))
            mixed = persist * carried + (1 - persist) * Hb
            mixed *= np.clip(local_rms(Hb) / local_rms(mixed), 1.0, 1.6)[..., None]   # keep the hallucinations' strength
            band = conf * mixed + (1 - conf) * Hb
            # shimmer: how much the detail band changes beyond the motion, where the frames agree
            m = conf[..., 0] > 0.5
            if m.any():
                shimmer_raw.append(float(np.abs(Hb - _np(warp(_t(prev_raw_band), V)))[m].mean()))
                shimmer_st.append(float(np.abs(band - carried)[m].mean()))
        energy_raw.append(float(np.abs(Hb).mean())); energy_st.append(float(np.abs(band).mean()))
        save(L + band, out / "stable" / name)
        prev_lo, prev_band, prev_raw_band = lo, band, Hb
    rep = {"frames": len(names), "persist": persist,
           "detail_shimmer_8bit": {"per_frame_esrgan": round(float(np.mean(shimmer_raw)) * 255, 2),
                                   "stabilised": round(float(np.mean(shimmer_st)) * 255, 2)},
           "detail_strength_8bit": {"per_frame_esrgan": round(float(np.mean(energy_raw)) * 255, 2),
                                    "stabilised": round(float(np.mean(energy_st)) * 255, 2)}}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print("[gan]", json.dumps(rep), flush=True)


def videos(src, out, fps, crf, send_width=0):
    import av
    names = [f.name for f in sorted(src.glob("f*.png"))]

    def enc(path, frames_of):
        first = frames_of(names[0])
        c = av.open(str(path), "w")
        st = c.add_stream("libx264", rate=fps); st.height, st.width = first.shape[:2]
        st.pix_fmt = "yuv420p"; st.options = {"crf": str(crf), "preset": "slow"}
        for n in names:
            for pk in st.encode(av.VideoFrame.from_ndarray(frames_of(n), format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)
        c.close()
    rd = lambda d: (lambda n: np.asarray(Image.open(out / d / n).convert("RGB")))
    enc(out / "gan_stable.mp4", rd("stable"))
    enc(out / "gan_per_frame.mp4", rd("raw"))

    def crop_pair(n):   # 1:1 detail: the same 512x512 crop, per-frame ESRGAN left, stabilised right
        a, b = rd("raw")(n), rd("stable")(n)
        H, W = a.shape[:2]
        y, x = H // 2 - 256, W // 2 - 256
        return np.concatenate([a[y:y + 512, x:x + 512], b[y:y + 512, x:x + 512]], 1)
    enc(out / "detail_crop_compare.mp4", crop_pair)
    if send_width:   # a copy small enough to send: the GAN detail, shown at half its full size
        def small(n):
            im = Image.open(out / "stable" / n).convert("RGB")
            return np.asarray(im.resize((send_width, round(im.height * send_width / im.width / 2) * 2), Image.LANCZOS))
        enc(out / f"gan_stable_{send_width}.mp4", small)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--fps", type=int, default=12); ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--persist", type=float, default=0.7, help="share of the settled detail carried from the last frame")
    ap.add_argument("--tau", type=float, default=0.04, help="low-res disagreement (0..1) at which the past is trusted less")
    ap.add_argument("--send-width", type=int, default=0, help="also write a copy this wide (for sending)")
    ap.add_argument("--worker", type=int, nargs=2)
    a = ap.parse_args()
    src, out = Path(a.src).resolve(), Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    if a.worker:
        return worker(src, out, *a.worker)
    import art_loop as al
    al.LOOP = out
    n = len(list(src.glob("f*.png")))
    for start in range(0, n, 48):
        end = min(start + 48, n)
        for _ in range(30):
            if all((out / "raw" / f.name).exists() for f in sorted(src.glob("f*.png"))[start:end]):
                break
            if not al.wait_turn():
                raise SystemExit("stopped")
            r = subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", __file__, str(src), str(out),
                                "--worker", str(start), str(end)], cwd=HERE, capture_output=True, text=True)
            if "Traceback" in r.stderr:
                (out / "error.log").write_text(r.stderr)
                raise SystemExit(f"worker failed; see {out / 'error.log'}")
        print(f"[gan] upscaled {start}-{end - 1}", flush=True)
    t0 = time.time()
    stabilise(src, out, a.persist, a.tau)
    print(f"[gan] stabilised in {time.time() - t0:.0f} s", flush=True)
    videos(src, out, a.fps, a.crf, a.send_width)


if __name__ == "__main__":
    main()

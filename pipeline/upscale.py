#!/usr/bin/env python3
"""Seam-safe Real-ESRGAN 4x for tiling textures.

The image is treated as a torus: it is processed in tiles, and every tile is cut with a margin that wraps around the
opposite edges, so the model always sees the true neighbours across a seam. Only each tile's centre is kept. The
result tiles exactly as the input did, with no padding left over.

    upscale.py IN.png OUT.png [--size 4096] [--cpu]
    upscale.py --out-dir DIR A.png B.png ...      -> DIR/A_x4.png ... (model loaded once)
      default: 4x (512 -> 2048, 1024 -> 4096). --size resizes the 4x result periodically to that side.
Run it inside gpu_turn.sh unless --cpu.
"""
import argparse, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import spandrel

import hpd_device

MODEL = Path(__file__).resolve().parent / "cache/models/RealESRGAN_x4plus.pth"


def wrap_crop(a, y0, x0, h, w):
    """Crop rows y0..y0+h and columns x0..x0+w, wrapping around the edges."""
    ys = np.arange(y0, y0 + h) % a.shape[0]
    xs = np.arange(x0, x0 + w) % a.shape[1]
    return a[np.ix_(ys, xs)]


def periodic_resize(img, size):
    """Lanczos resize that respects the wrap: resize a 3x3 tiling, keep the centre."""
    w = img.width
    big = Image.new("RGB", (3 * w, 3 * w))
    for r in range(3):
        for c in range(3):
            big.paste(img, (c * w, r * w))
    big = big.resize((3 * size, 3 * size), Image.LANCZOS)
    return big.crop((size, size, 2 * size, 2 * size))


def upscale(a, model, dev, tile=256, margin=48):
    """a: HxWx3 float32 0..1, periodic. Returns (4H)x(4W)x3."""
    H, W, _ = a.shape
    s = 4
    out = np.zeros((H * s, W * s, 3), np.float32)
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            th, tw = min(tile, H - y0), min(tile, W - x0)
            crop = wrap_crop(a, y0 - margin, x0 - margin, th + 2 * margin, tw + 2 * margin)
            x = torch.from_numpy(crop).permute(2, 0, 1)[None].to(dev)
            with torch.no_grad():
                y = model(x).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
            out[y0 * s:(y0 + th) * s, x0 * s:(x0 + tw) * s] = y[margin * s:(margin + th) * s, margin * s:(margin + tw) * s]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out-dir")
    ap.add_argument("--size", type=int, help="final side length (periodic Lanczos after the 4x)")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cpu") if a.cpu else hpd_device.device()
    m = spandrel.ModelLoader().load_from_file(str(MODEL))
    model = m.model.eval().to(dev)
    if a.out_dir:
        jobs = [(p, str(Path(a.out_dir) / f"{Path(p).stem}_x4.png")) for p in a.paths]
    else:
        assert len(a.paths) == 2, "give IN OUT, or --out-dir DIR with any number of inputs"
        jobs = [tuple(a.paths)]
    for inp, out in jobs:
        img = np.asarray(Image.open(inp).convert("RGB"), np.float32) / 255
        t0 = time.time()
        up = upscale(img, model, dev, tile=a.tile)
        res = Image.fromarray((up * 255).round().clip(0, 255).astype(np.uint8))
        if a.size and a.size != res.width:
            res = periodic_resize(res, a.size)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        res.save(out)
        print(f"[upscale] {inp} {img.shape[1]}px -> {res.width}px in {time.time() - t0:.0f}s: {out}", flush=True)


if __name__ == "__main__":
    main()

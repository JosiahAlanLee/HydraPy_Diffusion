#!/usr/bin/env python3
"""Painted, looping skin for a 3D mob (Armature fixture or recipe), for Josiah's UZDoom fork: shader -> light diffusion
over Armature's 6 conditioning views -> Armature reprojection into the UV atlas, one atlas per loop frame.

    mob_paint.py RUN_DIR --frames 0 1            render loop frames [0, 1) (each = 6 painted views + candidates)
    mob_paint.py RUN_DIR --worker A B            (inside gpu_turn.sh)

Per view pixel, the helmet's surface point is known exactly (Armature's own formula: sensor_origin + u*right + v*up
- depth*toward_camera). So:
- the bottom slice is a 3D shader ON the surface: the material's base colour (cold palette, no amber) lit by its
  normal, plus violet veins that flow over the armour and return exactly to their start after LOOP frames;
- the noise is pinned to the surface (integral warping: per-pixel white noise on a lattice of 4 pixel footprints,
  summed per latent cell and normalised exactly), so the same spot gets the same noise in every view and frame;
- every view's self-attention also sees the front view of the first frame (a permanent reference) and the view
  painted just before it, so the six views and the loop frames share one hand;
- the sampler is deterministic (Euler), one seed, light strength; colour follows the bottom slice.
"""
import argparse, hashlib, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path.home() / "clip-diffusion"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "animation"))
ARM = HERE / "tools/armature/target/release/armature"
VIEWS = ["front", "left", "back", "right", "top", "bottom"]
LOOP = 16                     # one 4x4 flipbook sheet of 512^2 cells at 2048^2 (the engine's cap)
PALETTE = {1: (0.2, 0.19, 0.26), 2: (0.66, 0.64, 0.6), 3: (0.1, 0.18, 0.45)}   # obsidian, bone, deep cobalt
VEIN = np.array([0.62, 0.32, 1.0])
PROMPT = ("ornate demonic war helmet of dark obsidian armour with bone inlays and deep cobalt enamel, glowing violet "
          "smouldering veins flowing through cracks in the metal, hand painted, dark fantasy oil painting, highly detailed:1.0 | "
          "text, watermark, blurry, photo, plastic, amber, orange, gold, brown, warm colours, cartoon:-0.6")


def _hash(ix, iy, iz, salt):
    x = (ix.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ (iy.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)) \
        ^ (iz.astype(np.uint64) * np.uint64(0x165667B19E3779F9)) ^ np.uint64(salt & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        x ^= x >> np.uint64(30); x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27); x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return ((x >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)


def value_noise(P, scale, salt):
    """Smooth 3D value noise in -1..1 (trilinear between hashed lattice values)."""
    u = P * scale
    i0 = np.floor(u).astype(np.int64); f = u - i0
    f = f * f * (3 - 2 * f)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * (f[..., 2] if dz else 1 - f[..., 2])
                out = out + w * (2 * _hash(i0[..., 0] + dx, i0[..., 1] + dy, i0[..., 2] + dz, salt) - 1)
    return out


def load_view(cond, v):
    W, H = v["width"], v["height"]
    depth = np.fromfile(cond / v["files"]["depth_f32_le"], "<f4").reshape(H, W).astype(np.float64)
    sil = np.asarray(Image.open(cond / v["files"]["silhouette_png"]).convert("L")) > 127
    depth = np.where(sil & np.isfinite(depth), depth, 0.0)   # background: the sensor plane (finite, distinct points)
    mat = np.asarray(Image.open(cond / v["files"]["material_id_png"]))       # RGBA: id in R, alpha 0 (so not .convert("L"))
    mat = (mat[..., 0] if mat.ndim == 3 else mat).astype(int)
    nrm = np.asarray(Image.open(cond / v["files"]["normals_png"]).convert("RGB"), np.float64) / 255 * 2 - 1
    px, py = np.meshgrid(np.arange(W), np.arange(H))
    uo = ((px + 0.5) - 0.5 * W) * v["pixel_size"]; vo = (0.5 * H - (py + 0.5)) * v["pixel_size"]
    so, r, up, tc = (np.array(v[k]) for k in ("sensor_origin", "right", "up", "toward_camera"))
    P = so + uo[..., None] * r + vo[..., None] * up - depth[..., None] * tc
    return P, nrm, sil, mat


def bottom_slice(P, nrm, sil, mat, f):
    """The shader: lit base colour + violet veins flowing over the surface, exactly periodic over LOOP frames."""
    phase = math.pi * f / LOOP          # |sin| repeats every pi: veins move one spacing per loop (half speed: flash rule)
    base = np.zeros(P.shape, np.float64)
    for mid, col in PALETTE.items():
        base[mat == mid] = col
    L = np.array([0.55, 0.45, 0.7]); L /= np.linalg.norm(L)
    lit = 0.5 + 0.7 * np.clip((nrm * L).sum(-1), 0, 1)
    warp = 2.2 * value_noise(P, 0.18, 11) + 0.9 * value_noise(P, 0.5, 23)
    band = np.abs(np.sin(1.1 * (P[..., 2] * 0.8 + P[..., 0] * 0.35) + warp - phase))
    veins = np.clip((band - 0.93) / 0.07, 0, 1) ** 1.5 * (0.6 + 0.4 * (mat == 1))   # thin smouldering cracks
    img = base * lit[..., None] + veins[..., None] * VEIN * 0.5   # dim: regional steps stay < 6%
    img[~sil] = 0.18
    return np.clip(img, 0, 1).astype(np.float32)


def pinned_noise(P, pixel_size, seed, channels=4, cell=8, k=4.0):
    """Integral noise warping on the surface: per-pixel white noise on a lattice of k pixel footprints, summed per
    latent cell, divided by the exact spread; same surface point -> same noise in every view and frame."""
    H, W = P.shape[:2]
    ic = np.floor(P / (k * pixel_size)).astype(np.int64)
    hb, wb = H // cell, W // cell
    key = _hash(ic[..., 0], ic[..., 1], ic[..., 2], seed * 7 + 12345)
    kb = key.reshape(hb, cell, wb, cell).transpose(0, 2, 1, 3).reshape(hb, wb, cell * cell)
    ks = np.sort(kb, axis=-1)
    starts = np.concatenate([np.ones(ks.shape[:-1] + (1,), bool), ks[..., 1:] != ks[..., :-1]], -1)
    idx = np.cumsum(starts, -1) - 1
    counts = np.apply_along_axis(lambda rr: np.bincount(rr, minlength=cell * cell), -1, idx).astype(np.float64)
    norm = np.sqrt((counts ** 2).sum(-1))
    out = np.zeros((hb, wb, channels), np.float32)
    for ch in range(channels):
        salt = (seed * 1_000_003 + ch * 104729) * 2654435761
        u1 = _hash(ic[..., 0], ic[..., 1], ic[..., 2], salt); u2 = _hash(ic[..., 0], ic[..., 1], ic[..., 2], salt + 0x5851F42D4C957F2D)
        g = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
        out[..., ch] = g.reshape(hb, cell, wb, cell).sum((1, 3)) / norm
    return out


def worker(run, a):
    from sd_core import SDCore
    C = json.loads((run / "config.json").read_text())
    cond = Path(C["cond"]); M = json.loads((cond / "conditioning_manifest.json").read_text())
    views = {v["view"]: v for v in M["views"]}
    core = SDCore(C["checkpoint"], size=512, width=512, prompt=C["prompt"], steps=30, skip=C["skip"], eta=0.0, cfg=7.0,
                  vae=C["vae"], sampler="euler", cross_frame=True)
    core.memory.keep_anchor = True
    n = core.n_active
    geo = {name: load_view(cond, views[name]) for name in VIEWS}
    # close the loop cheaply: warm the memory exactly as frame 0 needs it (the anchor = front of frame 0, then the
    # last view of the last frame as 'previous'), so frame 0 is painted after frame LOOP-1 like every other frame
    warm = [(0, "front"), (a.worker[1] - 1, VIEWS[-1])] if C.get("close_loop") else []
    order = [(f, name) for f in range(a.worker[0], a.worker[1]) for name in VIEWS]
    for k, (f, name) in enumerate(warm + order):
        P, nrm, sil, mat = geo[name]
        x = bottom_slice(P, nrm, sil, mat, f)
        nz = pinned_noise(P, views[name]["pixel_size"], C["seed"])
        y = np.clip(core.render(x, nz, [nz] * n), 0, 1)
        m_in = x[sil].mean(0) if sil.any() else x.mean((0, 1))
        m_out = y[sil].mean(0) if sil.any() else y.mean((0, 1))
        y = np.clip(y - m_out + m_in, 0, 1)            # colour follows the shader
        if k >= len(warm):
            out_dir = run / "views" / f"f{f:02d}"; out_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray((x * 255).round().astype(np.uint8)).save(out_dir / f"{name}_shader.png")
            Image.fromarray((y * 255).round().astype(np.uint8)).save(out_dir / f"{name}.png")
            if name == VIEWS[-1]:
                print(f"[mob] frame {f} painted", flush=True)


def reproject(run, f, cond):
    """Write candidates for loop frame f and let Armature reproject them into the UV atlas."""
    M_path = cond / "conditioning_manifest.json"
    M = json.loads(M_path.read_text())
    cdir = run / "cand" / f"f{f:02d}"; cdir.mkdir(parents=True, exist_ok=True)
    views = []
    for name in VIEWS:
        im = Image.open(run / "views" / f"f{f:02d}" / f"{name}.png").convert("RGB")
        im.save(cdir / f"{name}.ppm")
        views.append({"view": name, "image": f"{run.name}/cand/f{f:02d}/{name}.ppm", "format": "ppm", "color_space": "srgb",
                      "width": im.width, "height": im.height})
    # Armature wants the manifest beside or below the folder holding the candidates file, so the file sits next to cond/
    cj = {"schema": "armature.candidates.v0.1", "fixture": "helmet", "topology_fingerprint": M["topology_fingerprint"],
          "conditioning_manifest": "cond/conditioning_manifest.json",
          "conditioning_manifest_sha256": hashlib.sha256(M_path.read_bytes()).hexdigest(), "views": views}
    tiles = run.parent / "tiles" / "material_tiles.json"     # fill for texels no view sees (the hollow interior)
    if tiles.is_file():
        cj["material_tiles"] = json.loads(tiles.read_text())
    cfile = run.parent / f"candidates_{run.name}_f{f:02d}.json"
    cfile.write_text(json.dumps(cj, indent=1))
    surf = run / "surface" / f"f{f:02d}"
    uv_name = json.loads((run / "config.json").read_text()).get("uv", "uv")
    uv = run.parent / uv_name
    bake = run.parent / uv_name.replace("uv", "bake")          # uv512 -> bake512 (armature bake ... --uv uv512)
    cmd = [str(ARM), "reproject", "helmet", str(surf), "--uv", str(uv), "--candidates", str(cfile)]
    if bake.is_dir():
        cmd += ["--bake", str(bake)]                           # normal/ORM from the bake + painted base colour, one bundle
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=run.parent)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--frames", type=int, nargs=2, default=[0, 1]); ap.add_argument("--worker", type=int, nargs=2)
    ap.add_argument("--skip", type=float, default=0.6); ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--close-loop", action="store_true"); ap.add_argument("--reproject-only", action="store_true")
    ap.add_argument("--uv", default="uv", help="unwrap folder next to cond/ (uv512 for flipbook cells)")
    ap.add_argument("--sheet", action="store_true", help="after reprojecting, pack the frames into one 4x4 flipbook sheet")
    a = ap.parse_args()
    run = Path(a.run).resolve(); run.mkdir(parents=True, exist_ok=True)
    cond = run.parent / "cond"
    if a.worker:
        return worker(run, a)
    (run / "config.json").write_text(json.dumps({
        "cond": str(cond), "prompt": PROMPT, "skip": a.skip, "seed": a.seed, "close_loop": a.close_loop, "uv": a.uv,
        "checkpoint": str(HERE / "models/sd/KompromatDiffusion_5_8_PerfectDarkness.fp16.safetensors"),
        "vae": str(Path.home() / "agent-jobs/sd-checkpoints-20261130/vae-ft-mse-840000-ema-pruned.safetensors")}, indent=1))
    if not a.reproject_only:
        import art_loop as al
        al.LOOP = run
        for _ in range(60):
            if not al.wait_turn():
                raise SystemExit("stopped")
            r = subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", __file__, str(run),
                                "--worker", *map(str, a.frames)], cwd=HERE, capture_output=True, text=True)
            if r.returncode == 5:
                time.sleep(20); continue
            if "Traceback" in r.stderr:
                (run / "error.log").write_text(r.stderr); raise SystemExit(f"worker failed; see {run / 'error.log'}")
            break
    for f in range(*a.frames):
        r = reproject(run, f, cond)
        print(f"[mob] frame {f} reprojected: rc {r.returncode}; {(r.stdout + r.stderr).strip()[-400:]}", flush=True)
    if a.sheet:
        make_sheet(run, LOOP)


def make_sheet(run, n, cols=4):
    """Pack the loop's BaseColor atlases into one flipbook sheet (row-major, frame 0 top-left) and check the loop
    against the flash rule, including the wrap from the last frame back to the first."""
    tiles = []
    for f in range(n):
        cands = sorted((run / "surface" / f"f{f:02d}").glob("*base*color*.png")) or sorted((run / "surface" / f"f{f:02d}").glob("*.png"))
        tiles.append(Image.open(cands[0]).convert("RGB"))
    w, h = tiles[0].size
    sheet = Image.new("RGB", (cols * w, ((n + cols - 1) // cols) * h))
    for f, t in enumerate(tiles):
        sheet.paste(t, ((f % cols) * w, (f // cols) * h))
    sheet.save(run / "flipbook_basecolor.png")
    lin = lambda im: (lambda a: np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4))(np.asarray(im, np.float32) / 255) @ np.array([0.2126, 0.7152, 0.0722])
    L = [lin(t) for t in tiles]
    R = [l[: h // 8 * 8, : w // 8 * 8].reshape(8, h // 8, 8, w // 8).mean((1, 3)) for l in L]
    steps = [np.abs(R[(i + 1) % n] - R[i]).max() for i in range(n)]
    print(f"[mob] sheet {sheet.size[0]}x{sheet.size[1]} ({n} frames of {w}x{h}); largest regional luminance step around the "
          f"loop {max(steps) * 100:.2f}% (rule: under 10%)", flush=True)


if __name__ == "__main__":
    main()

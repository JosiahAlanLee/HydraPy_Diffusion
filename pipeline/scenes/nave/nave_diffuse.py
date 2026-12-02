#!/usr/bin/env python3
"""Josiah's SD model over the rendered nave flight, with the diffusion pinned to the geometry.

    nave_diffuse.py RUN_DIR [--skip 0.6 --mix 0.45 ...]      drive the whole flight in GPU turns, then the videos
    nave_diffuse.py RUN_DIR --worker START END               (inside gpu_turn.sh)
    nave_diffuse.py RUN_DIR --selfcheck                      camera model round trip on the position pass (CPU)

Inputs: render/beauty/fNNNN.png (the shaded flight: the sketch) and render/position/fNNNN.exr (world position + 10 m).
Each frame:
1. Carry the last diffused frame forward exactly: every pixel's world position is projected into the previous camera
   and the previous output is sampled there (bilinear). Where the previous camera saw something else at that spot
   (disocclusion) or it falls outside the frame, the fresh render is used instead.
2. Blend: (1 - mix) * carried + mix * render, so the render keeps steering structure and light.
3. Re-diffuse with SD (Euler a). All noise (the starting noise and every step's ancestral noise) belongs to the stone:
   each latent cell's noise is a hash of its world position on a lattice whose spacing matches the cell's footprint
   at that distance (two LOD levels blended, variance kept at 1), so a patch of wall keeps its noise as you fly at it.
   Seeds slide at half time between draws of an entropy-locked loop (2-4 bars), so textures re-read on the music.
4. Colour follows the render frame (its mean and 0.85 of its spread): the render's light, never a pulse.
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path.home() / "clip-diffusion"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "animation"))
SCENE = HERE / "scenes/nave"
POS_OFFSET = 10.0
INTEGRAL_K = 4.0   # integral noise lattice spacing in pixel footprints (coarser than a pixel so values persist)
# The camera exactly as render_nave_bpy.py sets it.
LENS, SENSOR, EULER = 20.0, 36.0, (math.radians(97.0), 0.0, math.radians(-90.0))
X0, X1, Z0, Z1 = 2.0, 70.0, 5.0, 6.4
BPM, FPS, PREROLL, FRAMES = 60.0, 12, 144, 528
CK = Path.home() / "agent-jobs/sd-checkpoints-20261130"
PROMPT = ("vast gothic cathedral nave of dark slate-grey stone at night, ribbed vault of pale bone limestone ribs, "
          "deep cobalt-blue stained glass lancet windows, great violet rose window at the far end, mortar joints glowing "
          "faint silver-blue, moonlight, dark fantasy, highly detailed oil painting:1.0 | text, watermark, signature, blurry, "
          "cartoon, flat, woman, person, face, figure, amber, orange, gold, brown, sepia, warm colours:-0.6")


def cam_pose(f):
    t = f / (FRAMES - 1)
    loc = np.array([X0 + (X1 - X0) * t, 0.0, Z0 + (Z1 - Z0) * t])
    a, b, g = EULER
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(g), -math.sin(g), 0], [math.sin(g), math.cos(g), 0], [0, 0, 1]])
    return loc, Rz @ Ry @ Rx


def project(P, f, W, H):
    """World points (..., 3) -> pixel coordinates (col, row) in frame f's camera, and view depth."""
    loc, R = cam_pose(f)
    pc = (P - loc) @ R                       # R^T (P - loc), row-vector form
    z = -pc[..., 2]
    fpx = LENS / SENSOR * W
    col = W / 2 + fpx * pc[..., 0] / np.maximum(z, 1e-6) - 0.5
    row = H / 2 - fpx * pc[..., 1] / np.maximum(z, 1e-6) - 0.5
    return col, row, z


def load_pos(f):
    import OpenEXR
    return OpenEXR.File(str(SCENE / "render/position" / f"f{f:04d}.exr")).channels()["RGBA"].pixels[..., :3].astype(np.float64) - POS_OFFSET


def load_rgb(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255


def bilinear(img, col, row):
    H, W = img.shape[:2]
    c0 = np.clip(np.floor(col).astype(int), 0, W - 1); r0 = np.clip(np.floor(row).astype(int), 0, H - 1)
    c1, r1 = np.minimum(c0 + 1, W - 1), np.minimum(r0 + 1, H - 1)
    fc, fr = np.clip(col - c0, 0, 1)[..., None], np.clip(row - r0, 0, 1)[..., None]
    return (img[r0, c0] * (1 - fc) + img[r0, c1] * fc) * (1 - fr) + (img[r1, c0] * (1 - fc) + img[r1, c1] * fc) * fr


def carried(prev_out, P, f, W, H):
    """The previous output seen from frame f, and where that is valid."""
    col, row, z = project(P, f - 1, W, H)
    inside = (col >= 0) & (col <= W - 1) & (row >= 0) & (row <= H - 1) & (z > 0)
    Pprev = load_pos(f - 1)
    near = Pprev[np.clip(np.round(row).astype(int), 0, H - 1), np.clip(np.round(col).astype(int), 0, W - 1)]
    loc, _ = cam_pose(f)
    tol = 0.02 * np.linalg.norm(P - loc, axis=-1) + 0.05     # same surface point (within ~2% of the distance)
    valid = inside & (np.linalg.norm(near - P, axis=-1) < tol)
    return bilinear(prev_out, col, row), valid


def _hash(ix, iy, iz, salt):
    """Vectorised 64-bit integer hash of lattice cells -> uniform (0, 1)."""
    x = (ix.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ (iy.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)) \
        ^ (iz.astype(np.uint64) * np.uint64(0x165667B19E3779F9)) ^ np.uint64(salt & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        x ^= x >> np.uint64(30); x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27); x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return ((x >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)


def world_noise(Pc, footprint, seed, field, channels=4):
    """Gaussian noise attached to world positions Pc (..., 3): lattice spacing follows each cell's footprint (LOD)."""
    L = np.log2(np.maximum(0.7 * footprint, 1e-4) / 0.01)
    l0 = np.floor(L); fr = L - l0
    out = np.zeros(Pc.shape[:-1] + (channels,))
    for lvl, w in ((l0, 1 - fr), (l0 + 1, fr)):
        sp = 0.01 * np.exp2(lvl)
        cell = np.floor(Pc / sp[..., None]).astype(np.int64)
        for ch in range(channels):
            salt = (seed * 1_000_003 + field * 7919 + ch * 104729) * 2654435761
            u1 = _hash(cell[..., 0] + (lvl.astype(np.int64) << 40), cell[..., 1], cell[..., 2], salt)
            u2 = _hash(cell[..., 0] + (lvl.astype(np.int64) << 40), cell[..., 1], cell[..., 2], salt + 0x5851F42D4C957F2D)
            out[..., ch] += w * np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
    return (out / np.sqrt((1 - fr) ** 2 + fr ** 2)[..., None]).astype(np.float32)


def world_noise_smooth(Pc, footprint, seed, field, channels=4):
    """Like world_noise, but trilinear between lattice points (spacing = the cell's footprint), renormalised to unit
    variance per sample: continuous in position, so a patch of stone keeps nearly the same noise as it moves on screen."""
    L = np.log2(np.maximum(footprint, 1e-4) / 0.01)
    l0 = np.floor(L); fr = L - l0
    out = np.zeros(Pc.shape[:-1] + (channels,))
    for lvl, wl in ((l0, 1 - fr), (l0 + 1, fr)):
        sp = 0.01 * np.exp2(lvl)
        u = Pc / sp[..., None]
        i0 = np.floor(u).astype(np.int64); f = u - i0
        acc = np.zeros(Pc.shape[:-1] + (channels,)); wsq = np.zeros(Pc.shape[:-1])
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * (f[..., 2] if dz else 1 - f[..., 2])
                    wsq += w * w
                    for ch in range(channels):
                        salt = (seed * 1_000_003 + field * 7919 + ch * 104729) * 2654435761
                        cx = i0[..., 0] + dx + (lvl.astype(np.int64) << 40)
                        u1 = _hash(cx, i0[..., 1] + dy, i0[..., 2] + dz, salt)
                        u2 = _hash(cx, i0[..., 1] + dy, i0[..., 2] + dz, salt + 0x5851F42D4C957F2D)
                        acc[..., ch] += w * np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
        out += wl[..., None] * acc / np.sqrt(wsq)[..., None]
    return (out / np.sqrt((1 - fr) ** 2 + fr ** 2)[..., None]).astype(np.float32)


def world_noise_integral(P, f, seed, field, channels=4, cell=8):
    """Integral noise warping, pinned to the stone: every PIXEL gets white noise from a fine world lattice (spacing
    about half its footprint), and each latent cell's noise is the sum of its 8x8 pixels divided by the exact spread
    (sqrt of the sum of squared counts of pixels sharing a lattice cell), so it is exactly unit normal, independent of
    its neighbours (white), and as the camera moves it keeps every pixel value that stays on the same patch of stone."""
    H, W = P.shape[:2]
    loc, _ = cam_pose(f)
    d = np.linalg.norm(P - loc, axis=-1)
    foot = d / (LENS / SENSOR * W)
    lvl = np.floor(np.log2(np.maximum(INTEGRAL_K * foot, 1e-5) / 0.0005)).astype(np.int64)
    sp = 0.0005 * np.exp2(lvl.astype(np.float64))
    ic = np.floor(P / sp[..., None]).astype(np.int64)
    ix = ic[..., 0] + (lvl << 40)
    hb, wb = H // cell, W // cell
    key = _hash(ix, ic[..., 1], ic[..., 2], seed * 7 + 12345)          # one id per lattice cell (for the counts)
    kb = key.reshape(hb, cell, wb, cell).transpose(0, 2, 1, 3).reshape(hb, wb, cell * cell)
    ks = np.sort(kb, axis=-1)
    starts = np.concatenate([np.ones(ks.shape[:-1] + (1,), bool), ks[..., 1:] != ks[..., :-1]], -1)
    idx = np.cumsum(starts, -1) - 1
    counts = np.zeros(ks.shape, np.float64)
    np.put_along_axis(counts, idx, 0, -1)
    counts = np.apply_along_axis(lambda r: np.bincount(r, minlength=cell * cell), -1, idx).astype(np.float64)
    norm = np.sqrt((counts ** 2).sum(-1))
    out = np.zeros((hb, wb, channels), np.float32)
    for ch in range(channels):
        salt = (seed * 1_000_003 + field * 7919 + ch * 104729) * 2654435761
        u1 = _hash(ix, ic[..., 1], ic[..., 2], salt); u2 = _hash(ix, ic[..., 1], ic[..., 2], salt + 0x5851F42D4C957F2D)
        g = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
        out[..., ch] = g.reshape(hb, cell, wb, cell).sum((1, 3)) / norm
    return out


def latent_positions(P, f, W, H, cell=8):
    """World position and footprint (world size of one latent cell) at each latent cell centre."""
    rows = np.arange(H // cell) * cell + cell // 2; cols = np.arange(W // cell) * cell + cell // 2
    Pc = P[rows][:, cols]
    loc, _ = cam_pose(f)
    d = np.linalg.norm(Pc - loc, axis=-1)
    return Pc, d * cell / (LENS / SENSOR * W)


def worker(run, a):
    from sd_core import SDCore
    C = json.loads((run / "config.json").read_text())
    todo = [i for i in range(a.worker[0], a.worker[1]) if not (run / "frames" / f"f{i:04d}.png").exists()]
    if not todo:
        return
    (run / "frames").mkdir(exist_ok=True)
    W, H = C["width"], C["height"]
    core = SDCore(C["checkpoint"], size=H, width=W, prompt=C["prompt"], steps=C["sd_steps"], skip=C["skip"], eta=0.8,
                  cfg=C["cfg"], vae=C["vae"], sampler=C.get("sampler", "euler_a"), cross_frame=C.get("cross_frame", False))
    n = core.n_active
    S = C["seeds"]
    noise_fn = world_noise_smooth if C.get("noise") == "smooth" else world_noise
    start = C.get("start", 0)

    def frame_noises(i, Pc, foot):
        if C.get("noise") == "integral":   # deterministic samplers use only the first field; the rest are cheap stand-ins
            first = world_noise_integral(load_pos(i), i, S[0], 0)
            return [first] + [world_noise(Pc, foot, S[0], k) for k in range(1, n + 1)]
        if C.get("seed_policy") == "fixed":
            return [noise_fn(Pc, foot, S[0], k) for k in range(n + 1)]
        b = i / FPS * BPM / 60.0
        d = int(math.floor(b / 2)); frac = b / 2 - d
        e = frac * frac * (3 - 2 * frac) * math.pi / 2
        return [math.cos(e) * noise_fn(Pc, foot, S[d], k) + math.sin(e) * noise_fn(Pc, foot, S[d + 1], k) for k in range(n + 1)]

    first = todo[0]
    if core.memory is not None and first > start and (run / "frames" / f"f{first - 1:04d}.png").exists():
        # a new GPU turn has no attention memory yet: prime it from the frame before this range
        Pm = load_pos(first - 1); Pcm, footm = latent_positions(Pm, first - 1, W, H)
        nm = frame_noises(first - 1, Pcm, footm)
        core.render(load_rgb(run / "frames" / f"f{first - 1:04d}.png"), nm[0], nm[1:])
    for i in todo:
        beauty = load_rgb(SCENE / C.get("beauty_dir", "render/beauty") / f"f{i:04d}.png")
        P = load_pos(i)
        if i == start or not (run / "frames" / f"f{i - 1:04d}.png").exists():
            x = beauty
        else:
            prev = load_rgb(run / "frames" / f"f{i - 1:04d}.png")
            warped, valid = carried(prev, P, i, W, H)
            v = valid[..., None].astype(np.float32)
            x = v * ((1 - C["mix"]) * warped + C["mix"] * beauty) + (1 - v) * beauty
        Pc, foot = latent_positions(P, i, W, H)
        noises = frame_noises(i, Pc, foot)
        out = np.clip(core.render(x.astype(np.float32), noises[0], noises[1:]), 0, 1)
        m, s = out.mean((0, 1)), out.std((0, 1)) + 1e-6
        out = np.clip((out - m) / s * (0.85 * beauty.std((0, 1))) + beauty.mean((0, 1)), 0, 1)
        Image.fromarray((out * 255).round().astype(np.uint8)).save(run / "frames" / f"f{i:04d}.png")
        print(f"[nave] frame {i}", flush=True)


def flicker(run, s, e, skip_first=8):
    """Mean change of each frame against the previous one carried through the camera (valid pixels), /255."""
    vals = []
    for t in range(s + skip_first, e):
        if not (run / "frames" / f"f{t - 1:04d}.png").exists():
            continue
        D, Dp = load_rgb(run / "frames" / f"f{t:04d}.png"), load_rgb(run / "frames" / f"f{t - 1:04d}.png")
        c, v = carried(Dp, load_pos(t), t, D.shape[1], D.shape[0])
        vals.append(float(np.abs(D - c)[v].mean()) * 255)
    return round(float(np.mean(vals)), 2)


def selfcheck():
    P = load_pos(300)
    H, W = P.shape[:2]
    col, row, _ = project(P, 300, W, H)
    gc, gr = np.meshgrid(np.arange(W), np.arange(H))
    err = np.hypot(col - gc, row - gr)
    Pc, foot = latent_positions(P, 300, W, H)
    nz = world_noise(Pc, foot, 1, 0)
    print(f"camera round trip on frame 300: median {np.median(err):.3f} px, 99th pct {np.percentile(err, 99):.3f} px")
    print(f"world noise: std {nz.std():.3f}, neighbour corr {np.corrcoef(nz[:, :-1, 0].ravel(), nz[:, 1:, 0].ravel())[0, 1]:.3f}, "
          f"footprint {foot.min():.3f}-{foot.max():.3f} m")
    P2 = load_pos(301)
    Pc2, foot2 = latent_positions(P2, 301, W, H)
    nz2 = world_noise(Pc2, foot2, 1, 0)
    print(f"same seed, next frame: corr {np.corrcoef(nz.ravel(), nz2.ravel())[0, 1]:.3f} (the noise travels with the stone)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default=str(SCENE / "diffused"))
    ap.add_argument("--skip", type=float, default=0.6); ap.add_argument("--mix", type=float, default=0.45)
    ap.add_argument("--cfg", type=float, default=7.0); ap.add_argument("--sd-steps", type=int, default=30)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--worker", type=int, nargs=2); ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--chunk", type=int, default=48)
    ap.add_argument("--sampler", default="euler_a", choices=["euler_a", "euler"])
    ap.add_argument("--noise", default="cell", choices=["cell", "smooth", "integral"])
    ap.add_argument("--seed-policy", default="halftime", choices=["halftime", "fixed"])
    ap.add_argument("--cross-frame", action="store_true")
    ap.add_argument("--beauty-dir", default="render/beauty", help="the render to diffuse over, under the scene folder")
    ap.add_argument("--range", type=int, nargs=2, default=[0, FRAMES], help="frames to fly (tests)")
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck()
    run = Path(a.run).resolve(); run.mkdir(parents=True, exist_ok=True)
    if a.worker:
        return worker(run, a)
    if not (run / "config.json").exists():
        import pilot_lab as pl
        ent = pl.entropy_draws(2026)
        (run / "config.json").write_text(json.dumps({
            "width": 768, "height": 384, "skip": a.skip, "mix": a.mix, "cfg": a.cfg, "sd_steps": a.sd_steps, "prompt": a.prompt,
            "checkpoint": str(HERE / "models/sd/KompromatDiffusion_5_8_PerfectDarkness.fp16.safetensors"),
            "vae": str(CK / "vae-ft-mse-840000-ema-pruned.safetensors"), "entropy": {k: ent[k] for k in ("hash", "lock", "loop_draws")},
            "seeds": [9000 + int(v * 1_000_000) for v in ent["values"]], "sampler": a.sampler, "noise": a.noise,
            "seed_policy": a.seed_policy, "cross_frame": a.cross_frame, "start": a.range[0], "beauty_dir": a.beauty_dir}, indent=1))
    import art_loop as al
    al.LOOP = run
    for start in range(a.range[0], a.range[1], a.chunk):
        end = min(start + a.chunk, a.range[1])
        for _ in range(60):
            if all((run / "frames" / f"f{i:04d}.png").exists() for i in range(start, end)):
                break
            if not al.wait_turn():
                raise SystemExit("stopped")
            r = subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", __file__, str(run),
                                "--worker", str(start), str(end)], cwd=HERE, capture_output=True, text=True)
            if "Traceback" in r.stderr:
                (run / "error.log").write_text(r.stderr)
                raise SystemExit(f"worker failed; see {run / 'error.log'}")
            if r.returncode == 5:
                time.sleep(20)
        print(f"[nave] frames {start}-{end - 1} done", flush=True)
    import smooth_pass as sp
    if a.range != [0, FRAMES]:
        print("[nave] range done; flicker:", flicker(run, *a.range))
        return
    D = [sp.load(run / "frames" / f"f{i:04d}.png") for i in range(FRAMES)]
    B = [sp.load(SCENE / json.loads((run / "config.json").read_text()).get("beauty_dir", "render/beauty") / f"f{i:04d}.png") for i in range(FRAMES)]
    sp.encode(run / "nave.mp4", D[PREROLL:], FPS, scale=1)
    sp.encode(run / "nave_with_preroll.mp4", D, FPS, scale=1)
    sp.encode(run / "render_over_diffused.mp4", [np.concatenate([b, d], 0) for b, d in zip(B[PREROLL:], D[PREROLL:])], FPS, scale=1)
    sp.encode(run / "render_only.mp4", B[PREROLL:], FPS, scale=1)
    print("[nave] change per frame: render", sp.change(B[PREROLL:]), "diffused", sp.change(D[PREROLL:]))


if __name__ == "__main__":
    main()

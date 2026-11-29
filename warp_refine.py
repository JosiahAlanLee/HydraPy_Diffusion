"""Claude 11-29: the Mac's proposal. Diffuse one tile, warp it through the material map, optionally refine each frame
at high skip with footprint-locked noise. usage: warp_refine.py <tile.png> <preset> <outdir> [skip ...]"""
import sys, os, time, subprocess, numpy as np
from PIL import Image
import hydrapy_diffusion_sandwich as ds

tile_p, preset, out = sys.argv[1:4]; skips = [float(s) for s in sys.argv[4:]]
os.makedirs(out, exist_ok=True)
T = np.asarray(Image.open(tile_p).convert("RGB"), np.float32) / 255
N = T.shape[0]
P_TXT = ("opus vermiculatum, wavy courses of dark basalt tesserae, soot-black mortar, ochre pyrite nodules, hellish "
         "industrial stone, seamless tiling texture, flat orthographic:1.0 | glossy smooth plastic, clean, new, cartoon:-0.6"
         " | text, letters, watermark:-0.6")


def sample(um, vm):  # periodic bilinear read of the tile at material coordinates (pixel centres on whole numbers)
    x, y = um * N, vm * N
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    g = lambda yy, xx: T[yy % N, xx % N]
    return (g(y0, x0) * (1 - fx) + g(y0, x0 + 1) * fx) * (1 - fy) + (g(y0 + 1, x0) * (1 - fx) + g(y0 + 1, x0 + 1) * fx) * fy


def warp_frames(n):
    eng = ds.ToroidalPreShader(preset, N, n, 2026); pres, fr = [], []
    for i in range(n):
        p = eng.render_frame(i); um, vm = p.material_uv[..., 0].astype(np.float64), p.material_uv[..., 1].astype(np.float64)
        a = sample(um, vm)
        if p.loop_drift is not None:  # drift is not a whole tile per loop: fade T(Um) into T(Um + D) so frame n = frame 0
            du, dv = p.loop_drift[..., 0], p.loop_drift[..., 1]
            moved = (np.abs(du - np.rint(du)) * N >= 1.0) | (np.abs(dv - np.rint(dv)) * N >= 1.0)
            a = np.where(moved[..., None], (1 - p.loop_tau) * a + p.loop_tau * sample(um + du, vm + dv), a)
        pres.append(p); fr.append(a.astype(np.float32))
    return pres, fr


def score(name, pres, fr, ref=None):
    n = len(fr)
    mc = [np.abs(ds.periodic_bilinear_warp_np(fr[i - 1], pres[i].flow_px) - fr[i]).mean() * 255 for i in range(1, n)]
    wr = np.abs(ds.periodic_bilinear_warp_np(fr[-1], pres[0].flow_px) - fr[0]).mean() * 255
    lap = np.mean([np.abs(4 * f - np.roll(f, 1, 0) - np.roll(f, -1, 0) - np.roll(f, 1, 1) - np.roll(f, -1, 1)).mean() * 255 for f in fr])
    d = "" if ref is None else " | differs from plain warp by %.1f" % np.mean([np.abs(a - b).mean() * 255 for a, b in zip(fr, ref)])
    sd = [f.std() * 255 for f in fr]
    print("%-14s motion-compensated %.1f (worst %.1f, wrap %.1f) | contrast %.1f..%.1f | fine detail %.1f%s" % (name, np.mean(mc), max(mc), wr, min(sd), max(sd), lap, d), flush=True)


def save(name, fr):
    os.makedirs(f"{out}/{name}", exist_ok=True)
    for i, f in enumerate(fr): Image.fromarray((np.clip(f, 0, 1) * 255).round().astype(np.uint8)).save(f"{out}/{name}/{i:03d}.png")


pres64, w64 = warp_frames(64); save("warp64", w64); score("warp, 64 fr", pres64, w64)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-stream_loop", "2", "-framerate", "16", "-i", f"{out}/warp64/%03d.png", "-vf", "scale=512:512:flags=lanczos", "-pix_fmt", "yuv420p", f"{out}/warp64.mp4"])
pres, w16 = warp_frames(16); save("warp16", w16); score("warp, 16 fr", pres, w16)
if skips:
    a = ds.build_arg_parser().parse_args(["--core", "classic", "--preset", preset, "--size", str(N), "--frames", "16", "--seed", "2026", "--classic-steps", "100",
                                          "--skip-ratio", "0.8", "--cutn-batches", "2", "--eta", "0.8", "--device", "cuda", "--prompt", P_TXT, "--out-dir", out + "/x"])
    core = ds.CoupledDiffusionCore(a); cl = core.classic
    for sk in skips:
        cl.skip_steps = int(round(sk * cl.steps)); cl.n_active = cl.steps - cl.skip_steps; t0 = time.time(); fr = []
        for p, init in zip(pres, w16):
            fr.append(cl.render(np.clip(init, 0, 1), core._locked_noise(p, 0, 16), [core._locked_noise(p, 1 + i, 16) for i in range(cl.n_active)]).astype(np.float32))
        nm = "refine%02d" % round(sk * 100); save(nm, fr); score(nm, pres, fr, w16); print("   %.1f s per frame, %d steps" % ((time.time() - t0) / 16, cl.n_active), flush=True)

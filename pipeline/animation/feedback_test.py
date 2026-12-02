"""Feedback test: 8 keyframes of the stone loop where each keyframe starts from the previous one, moved along the
motion (Disco video style), with material-locked 4x "integral" noise. Scored by motion-compensated error.
    C: alpha 0.6, skip 0.65, eta 0.8        D: alpha 0.6, skip 0.65, eta 0
The init blend skips the script's tone curve (it flattens contrast a little more on every pass).
"""
import sys, time, numpy as np
sys.path.insert(0, "animation")
import diffusion_sandwich as ds
from PIL import Image

N_KF, SS, ALPHA, SKIP = 8, 4, 0.6, 0.65
P_TXT = ("opus vermiculatum, wavy courses of dark basalt tesserae, soot-black mortar, ochre pyrite nodules, hellish "
         "industrial stone, seamless tiling texture, flat orthographic:1.0 | glossy smooth plastic, clean, new, cartoon:-0.6"
         " | text, letters, watermark:-0.6")
a = ds.build_arg_parser().parse_args(["--core", "classic", "--preset", "vermiculatum_wave", "--size", "256", "--frames", "16",
                                      "--classic-steps", "100", "--skip-ratio", str(SKIP), "--cutn-batches", "2",
                                      "--prompt", P_TXT, "--out-dir", "/tmp/x"])
pre = ds.ToroidalPreShader(a.preset, a.size, a.frames, a.seed)
P = [pre.render_frame(i) for i in range(N_KF)]
core = ds.CoupledDiffusionCore(a)
cl = core.classic
n = 256 * SS
g = np.random.default_rng(a.seed + 9090)
step_bases = [g.standard_normal((n, n, 3)).astype(np.float32) for _ in range(cl.n_active)]
init_base = np.random.default_rng(a.seed + 4242).standard_normal((n, n, 3)).astype(np.float32)


def lock(base, pf):
    h, w = pf.material_uv.shape[:2]
    bx = np.floor(pf.material_uv[..., 0] * w * SS).astype(np.int64)
    by = np.floor(pf.material_uv[..., 1] * h * SS).astype(np.int64)
    acc = np.zeros((h, w, 3), np.float32)
    for i in range(SS):
        for j in range(SS):
            acc += base[(by - SS // 2 + i) % n, (bx - SS // 2 + j) % n]
    return acc / SS


def mc(frames):
    return [float(np.abs(ds.periodic_bilinear_warp_np(frames[i - 1], P[i].flow_px) - frames[i]).mean() * 255)
            for i in range(1, len(frames))]


def run(name, eta):
    cl.eta = eta
    out, t0 = [], time.time()
    for f in range(N_KF):
        carrier = P[f].srgb_carrier
        init = carrier if not out else ALPHA * ds.periodic_bilinear_warp_np(out[-1], P[f].flow_px) + (1 - ALPHA) * carrier
        out.append(cl.render(np.clip(init, 0, 1), lock(init_base, P[f]), [lock(b, P[f]) for b in step_bases]).astype(np.float32))
    e = mc(out)
    print(f"{name}: motion-compensated error {np.mean(e):.1f} (first {e[0]:.1f}, last {e[-1]:.1f})  "
          f"std {[round(float(o.std() * 255), 1) for o in out]}  mean {[round(float(o.mean() * 255)) for o in out[::3]]}  "
          f"{time.time() - t0:.0f}s", flush=True)
    Image.fromarray((np.concatenate([out[0], out[3], out[7]], 1) * 255).round().astype(np.uint8)).save(f"animation/feedback_{name}.png")


print(f"[feedback] {cl.n_active} guided steps per keyframe, alpha {ALPHA}, skip {SKIP}", flush=True)
run("C_eta0.8", 0.8)
run("D_eta0", 0.0)

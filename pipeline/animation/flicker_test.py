"""Quick flicker test: first 5 keyframes of the stone loop under noise variants, scored by motion-compensated error.
    A: rho 1.0, floor-sampled locked noise.   B: rho 1.0, 4x supersampled ("integral") locked noise.
"""
import sys, time, numpy as np
sys.path.insert(0, "animation")
import diffusion_sandwich as ds
from PIL import Image

P_TXT = ("opus vermiculatum, wavy courses of dark basalt tesserae, soot-black mortar, ochre pyrite nodules, hellish "
         "industrial stone, seamless tiling texture, flat orthographic:1.0 | glossy smooth plastic, clean, new, cartoon:-0.6"
         " | text, letters, watermark:-0.6")
a = ds.build_arg_parser().parse_args(["--core", "classic", "--preset", "vermiculatum_wave", "--size", "256", "--frames", "16",
                                      "--classic-steps", "100", "--skip-ratio", "0.55", "--cutn-batches", "2",
                                      "--temporal-alpha", "0", "--prompt", P_TXT, "--out-dir", "/tmp/x"])
pre = ds.ToroidalPreShader(a.preset, a.size, a.frames, a.seed)
P = [pre.render_frame(i) for i in range(5)]
core = ds.CoupledDiffusionCore(a)
SS = 4


def lock_integral(self, base, pre_f, rho):
    """Average the 4x4 sub-cells of a 4x-resolution white field under each pixel's material footprint (times 4 = unit std)."""
    h, w = pre_f.material_uv.shape[:2]
    if base.shape[0] != h * SS:
        raise ValueError
    bx = np.floor(pre_f.material_uv[..., 0] * w * SS).astype(np.int64)
    by = np.floor(pre_f.material_uv[..., 1] * h * SS).astype(np.int64)
    acc = np.zeros((h, w, 3), np.float32)
    for i in range(SS):
        for j in range(SS):
            acc += base[(by - SS // 2 + i) % (h * SS), (bx - SS // 2 + j) % (w * SS)]
    return acc / SS


def run(variant):
    n = 256 * (SS if variant == "B" else 1)
    core.rng = np.random.default_rng(a.seed + 777)
    g = np.random.default_rng(a.seed + 9090)
    step_bases = [g.standard_normal((n, n, 3)).astype(np.float32) for _ in range(core.classic.n_active)]
    init_base = np.random.default_rng(a.seed + 4242).standard_normal((n, n, 3)).astype(np.float32)
    lock = lock_integral.__get__(core) if variant == "B" else core._lock
    out = []
    for f in range(5):
        init = P[f].srgb_carrier
        eps = lock(init_base, P[f], 1.0)
        steps = [lock(b, P[f], 1.0) for b in step_bases]
        out.append(core.classic.render(init, eps, steps).astype(np.float32))
    e = [np.abs(ds.periodic_bilinear_warp_np(out[i - 1], P[i].flow_px) - out[i]).mean() * 255 for i in range(1, 5)]
    print(f"variant {variant}: motion-compensated error {np.mean(e):.1f}  (per step {[round(x, 1) for x in e]})", flush=True)
    Image.fromarray((np.concatenate(out[:3], 1) * 255).round().astype(np.uint8)).save(f"animation/flicker_{variant}.png")


t = time.time()
for v in ("A", "B"):
    run(v)
print(f"{time.time() - t:.0f}s")

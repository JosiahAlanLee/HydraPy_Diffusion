"""Footprint ("integral") noise test. Each pixel's noise = the sum of a 2x-resolution white field over that pixel's
footprint in material space, divided by sqrt(cell count). Footprint edges are midpoints between neighbouring pixel
centres, so neighbours share edges and footprints never overlap: the result stays exactly white however the material
stretches or squeezes (the floor lookup reused rows wherever the wave compressed, which made speckled bands).
    E: no feedback, skip 0.55, eta 0.8 (compare: 23.5 / first-5 22-25)
    F: feedback alpha 0.6, skip 0.65, eta 0.8 (compare: 28.2 with the old lookup)
"""
import sys, time, numpy as np
sys.path.insert(0, "animation")
import diffusion_sandwich as ds
from PIL import Image

SS = 2
P_TXT = ("opus vermiculatum, wavy courses of dark basalt tesserae, soot-black mortar, ochre pyrite nodules, hellish "
         "industrial stone, seamless tiling texture, flat orthographic:1.0 | glossy smooth plastic, clean, new, cartoon:-0.6"
         " | text, letters, watermark:-0.6")


def sat(base):
    """Summed-area table of a 2x2 tiling of base (so boxes can wrap)."""
    t = np.concatenate([np.concatenate([base, base], 1)] * 2, 0).astype(np.float64)
    s = np.zeros((t.shape[0] + 1, t.shape[1] + 1, 3), np.float64)
    s[1:, 1:] = t.cumsum(0).cumsum(1)
    return s.astype(np.float32)


def edges(c, axis):
    """Material-space edges of each pixel along axis: midpoints to the neighbours (unwrapped on the torus)."""
    d_prev = c - np.roll(c, 1, axis); d_prev -= np.round(d_prev)
    d_next = np.roll(c, -1, axis) - c; d_next -= np.round(d_next)
    return c - d_prev / 2, c + d_next / 2


def footprint_noise(S, uv, n):
    x0, x1 = edges(uv[..., 0].astype(np.float64), 1)
    y0, y1 = edges(uv[..., 1].astype(np.float64), 0)
    X0 = np.floor(x0 * n + 0.5).astype(np.int64); X1 = np.floor(x1 * n + 0.5).astype(np.int64)
    Y0 = np.floor(y0 * n + 0.5).astype(np.int64); Y1 = np.floor(y1 * n + 0.5).astype(np.int64)
    X1 = np.maximum(X1, X0 + 1); Y1 = np.maximum(Y1, Y0 + 1)
    wx, wy = np.minimum(X1 - X0, n), np.minimum(Y1 - Y0, n)
    X0 %= n; Y0 %= n
    X1, Y1 = X0 + wx, Y0 + wy
    tot = S[Y1, X1] - S[Y0, X1] - S[Y1, X0] + S[Y0, X0]
    return (tot / np.sqrt((wx * wy)[..., None])).astype(np.float32)


def main():
    pre = ds.ToroidalPreShader("vermiculatum_wave", 256, 16, 2026)
    P = [pre.render_frame(i) for i in range(8)]
    n = 256 * SS
    # whiteness check on CPU first: correlation between vertically adjacent pixels, old floor lookup vs footprint
    base = np.random.default_rng(1).standard_normal((n, n, 3)).astype(np.float32)
    S = sat(base)
    for f in (0, 3):
        uv = P[f].material_uv
        old = base[(np.floor(uv[..., 1] * n).astype(int)) % n, (np.floor(uv[..., 0] * n).astype(int)) % n]
        new = footprint_noise(S, uv, n)
        for nm, z in (("floor lookup", old), ("footprint", new)):
            cy = np.mean(z[1:] * z[:-1]) / z.var(); cx = np.mean(z[:, 1:] * z[:, :-1]) / z.var()
            print(f"frame {f} {nm:12s}: std {z.std():.3f}  neighbour corr y {cy:+.3f} x {cx:+.3f}", flush=True)
    if "--cpu-only" in sys.argv:
        return
    a = ds.build_arg_parser().parse_args(["--core", "classic", "--preset", "vermiculatum_wave", "--size", "256", "--frames", "16",
                                          "--classic-steps", "100", "--skip-ratio", "0.55", "--cutn-batches", "2",
                                          "--prompt", P_TXT, "--out-dir", "/tmp/x"])
    core = ds.CoupledDiffusionCore(a)
    cl = core.classic
    g = np.random.default_rng(a.seed + 9090)
    step_S = [sat(g.standard_normal((n, n, 3)).astype(np.float32)) for _ in range(45)]
    init_S = sat(np.random.default_rng(a.seed + 4242).standard_normal((n, n, 3)).astype(np.float32))

    def run(name, frames, alpha, skip):
        cl.skip_steps = int(round(skip * cl.steps)); cl.n_active = cl.steps - cl.skip_steps
        out, t0 = [], time.time()
        for f in range(frames):
            carrier = P[f].srgb_carrier
            init = carrier if (not out or alpha == 0) else alpha * ds.periodic_bilinear_warp_np(out[-1], P[f].flow_px) + (1 - alpha) * carrier
            uv = P[f].material_uv
            noises = [footprint_noise(s, uv, n) for s in step_S[:cl.n_active]]
            out.append(cl.render(np.clip(init, 0, 1), footprint_noise(init_S, uv, n), noises).astype(np.float32))
        e = [float(np.abs(ds.periodic_bilinear_warp_np(out[i - 1], P[i].flow_px) - out[i]).mean() * 255) for i in range(1, frames)]
        print(f"{name}: motion-compensated error {np.mean(e):.1f} (first {e[0]:.1f}, last {e[-1]:.1f})  "
              f"std {[round(float(o.std() * 255), 1) for o in out]}  {time.time() - t0:.0f}s", flush=True)
        Image.fromarray((np.concatenate([out[0], out[min(3, frames - 1)], out[-1]], 1) * 255).round().astype(np.uint8)).save(
            f"animation/footprint_{name}.png")

    run("E_nofeedback", 5, 0.0, 0.55)
    run("F_feedback", 8, 0.6, 0.65)


if __name__ == "__main__":
    main()

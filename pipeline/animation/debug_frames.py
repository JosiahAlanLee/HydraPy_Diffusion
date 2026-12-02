import sys, numpy as np, torch
sys.path.insert(0, "animation")
import diffusion_sandwich as ds
a = ds.build_arg_parser().parse_args(["--preset", "vermiculatum_wave", "--size", "256", "--frames", "16", "--out-dir", "/tmp/x"])
pre = ds.ToroidalPreShader(a.preset, a.size, a.frames, a.seed)
core = ds.CoupledDiffusionCore(a)
print("timesteps", core.timesteps)
orig_unet = core.unet
calls = []
def spy(x, t):
    out = orig_unet(x, t); calls.append((float(t[0]), float(x.std()), float(out[:, :3].float().std()), bool(torch.isfinite(out).all()))); return out
core.unet = spy
for f in range(3):
    calls.clear()
    p = pre.render_frame(f)
    d = core.step_frame(p, a.frames)
    print(f"frame {f}: out mean {d.mean():.3f} std {d.std():.3f}")
    for c in calls: print("   t=%4.0f x_t std %.3f  eps_pred std %.3f  finite %s" % c)

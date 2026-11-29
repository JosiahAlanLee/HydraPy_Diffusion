"""neighbour correlation + repeated-row share of the locked noise. usage: whitecheck.py <script.py>"""
import sys, importlib.util, numpy as np
sp = importlib.util.spec_from_file_location("ds", sys.argv[1]); ds = importlib.util.module_from_spec(sp); sys.modules["ds"] = ds; sp.loader.exec_module(ds)
for preset in ("vermiculatum_wave", "louver_frieze", "girih_cuerda", "leaded_voronoi"):
    eng = ds.ToroidalPreShader(preset, 256, 16, 2026)
    core = ds.CoupledDiffusionCore(ds.build_arg_parser().parse_args(["--no-unet"])); core.rho = 1.0
    r = []
    for f in (0, 3, 9):
        z = core._locked_noise(eng.render_frame(f), 0, 16)
        r.append((z.std(), np.mean(z[1:] * z[:-1]) / z.var(), np.mean(z[:, 1:] * z[:, :-1]) / z.var(),
                  100 * np.mean(np.all(z[1:, :-1] == z[:-1, :-1], -1) | np.all(z[:-1, 1:] == z[:-1, :-1], -1))))
    r = np.array(r)
    print("%-18s std %.3f-%.3f | corr y %+.3f..%+.3f x %+.3f..%+.3f | identical neighbours %.1f%%" % (preset, r[:,0].min(), r[:,0].max(), r[:,1].min(), r[:,1].max(), r[:,2].min(), r[:,2].max(), r[:,3].max()))

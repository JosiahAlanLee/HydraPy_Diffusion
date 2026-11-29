"""raw and motion-compensated keyframe error. usage: mc.py <script.py> <preset> <run dir>..."""
import sys, glob, importlib.util, numpy as np
from PIL import Image
sp = importlib.util.spec_from_file_location("ds", sys.argv[1]); ds = importlib.util.module_from_spec(sp); sys.modules["ds"] = ds; sp.loader.exec_module(ds)
for d in sys.argv[3:]:
    im = [np.asarray(Image.open(f).convert("RGB"), np.float32) / 255 for f in sorted(glob.glob(d + "/unet_keyframes/*.png"))]
    n = len(im); eng = ds.ToroidalPreShader(sys.argv[2], im[0].shape[0], n, 2026); fr = [eng.render_frame(i) for i in range(n)]
    raw = [np.abs(im[i] - im[i - 1]).mean() * 255 for i in range(1, n)]
    mc = [np.abs(ds.periodic_bilinear_warp_np(im[i - 1], fr[i].flow_px) - im[i]).mean() * 255 for i in range(1, n)]
    wr = np.abs(ds.periodic_bilinear_warp_np(im[-1], fr[0].flow_px) - im[0]).mean() * 255
    car = np.mean([np.abs(ds.periodic_bilinear_warp_np(fr[i - 1].srgb_carrier, fr[i].flow_px) - fr[i].srgb_carrier).mean() * 255 for i in range(1, n)])
    print("%-28s std %.1f..%.1f | raw step %.1f | motion-compensated %.1f (wrap %.1f) | carrier itself %.1f" % (d.split("/")[-1], min(x.std() for x in im) * 255, max(x.std() for x in im) * 255, np.mean(raw), np.mean(mc), wr, car))

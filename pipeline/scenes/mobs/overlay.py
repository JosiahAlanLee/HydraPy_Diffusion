#!/usr/bin/env python3
"""Shader sandwich in UV space: painted loop frames x the shader's MOVING darkness, so the motion reads exactly.

    overlay.py MOB RUN_DIR [--amount 1.0]     -> RUN_DIR/atlas_overlay/fNN.png + flipbook_basecolor_overlay.png

Per texel: m_f = lum(shader_f) / mean over the loop of lum(shader_f) (only the moving part; the static shading is
already in the paint), final_f = painted_f * m_f ** amount, inside the UV islands, then the usual edge padding.
"""
import argparse, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.argv_saved = list(sys.argv); sys.path.insert(0, str(Path(__file__).parent))
import mesh_core as mc
import mob_skin as ms

ap = argparse.ArgumentParser(); ap.add_argument("mob"); ap.add_argument("run"); ap.add_argument("--amount", type=float, default=1.0)
a = ap.parse_args()
run = Path(a.run); C = ms.MOBS[a.mob]
mesh, cams, geo, bake, scale = ms.prep(a.mob, run)
P, N, mask = bake["P"], bake["N"], bake["mask"]
S = [ms.lum(ms.shader(C["kind"], P, N, bake["A"], f, scale, C.get("push", 1.0))) for f in range(ms.LOOP)]
mean = np.mean(S, 0)
out = run / "atlas_overlay"; out.mkdir(exist_ok=True)
for f in range(ms.LOOP):
    m = np.clip(S[f] / np.maximum(mean, 1e-4), 0.25, 1.6) ** a.amount
    at = np.asarray(Image.open(run / "atlas" / f"f{f:02d}.png").convert("RGB"), np.float64) / 255
    o = np.where(mask[..., None], np.clip(at * m[..., None], 0, 1), 0)
    o, _ = mc.dilate(o, mask, 6)
    Image.fromarray((np.clip(o, 0, 1) * 255).round().astype(np.uint8)).save(out / f"f{f:02d}.png")
tiles = [Image.open(out / f"f{f:02d}.png") for f in range(ms.LOOP)]
sheet = Image.new("RGB", (2048, 2048))
for f, t in enumerate(tiles):
    sheet.paste(t, ((f % 4) * 512, (f // 4) * 512))
sheet.save(run / "flipbook_basecolor_overlay.png")
A = [np.asarray(t, np.float64) / 255 for t in tiles]
d = [np.abs(A[(f + 1) % 16] - A[f])[mask].mean() * 255 for f in range(16)]
print(f"[overlay] {a.mob}: per-step change on texels {np.median(d[:-1]):.2f}/255 (seam {d[-1]:.2f}); "
      f"darkness moving part spans {np.percentile(S[0] / np.maximum(mean, 1e-4), 5):.2f}..{np.percentile(S[0] / np.maximum(mean, 1e-4), 95):.2f}")

import sys, json; sys.path.insert(0, "animation")
import numpy as np
from PIL import Image
import seed_render as sr
from classic_core import ClassicCore
P = json.load(open("seed-lab/round-001/a/params.json")); f = P["frames"][5]
img = np.asarray(Image.open(f"seed-lab/round-001/a/src/frames/{f}").convert("RGB"), np.float32) / 255
uv = np.load(f"seed-lab/round-001/a/src/maps/{f.replace('f', 'm').replace('.png', '.npy')}")
good = "molten obsidian veins, glowing ember fissures, marbled swirl texture:1.0 | glossy smooth plastic, cartoon, text:-0.6"
out = {}
for name, prompt, flow in (("inkling_prompt_noflow", P["prompt"], False), ("fixed_prompt_flow", good, True)):
    core = ClassicCore(size=256, prompt=prompt, steps=50, skip=P["skip"], eta=0.8, cutn_batches=1, seed=7)
    fl = sr.seed_fields(101, core.n_active + 1, 256, 256, flow, uv)
    out[name] = np.clip(core.render(img, fl[0], fl[1:]), 0, 1)
    Image.fromarray((out[name] * 255).round().astype(np.uint8)).save(f"animation/wide_test/{name}.png")
def speck(a):
    c = a * 255 - (a * 255).mean(2, keepdims=True)
    return float(np.abs(c[1:-1, 1:-1] - (c[:-2, 1:-1] + c[2:, 1:-1] + c[1:-1, :-2] + c[1:-1, 2:]) / 4).mean())
for k, v in out.items():
    print(f"[speckle] {k}: {speck(v):.2f}")

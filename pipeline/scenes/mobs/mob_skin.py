#!/usr/bin/env python3
"""Painted, looping skins for existing game mobs (any OBJ with engine UVs + its albedo.png), for Josiah's UZDoom fork.

    mob_skin.py MOB RUN_DIR --frames 0 16 [--close-loop] [--sheet]    paint + reproject + pack
    mob_skin.py MOB RUN_DIR --worker A B                               (inside gpu_turn.sh)

Per mob: the current albedo is recoloured and animated by a slow, exactly periodic 3D shader on the rest-pose surface
(LOOP frames); six orthographic views of it (mildly lit, exposure-normalised so SD sees form, not black) are lightly
diffused with surface-pinned noise, a deterministic sampler, one seed and cross-view attention (every view also sees
the first front view); the painted views are de-lit, then reprojected into the engine's UV layout (visible + facing,
facing^4 weights); texels no view sees keep the shader's own albedo. Cells are 512^2; 16 cells -> one 2048^2 sheet.
"""
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path.home() / "clip-diffusion"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "animation")); sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(HERE / "scenes/mob_djinn"))
import mesh_core as mc
from mob_paint import value_noise, pinned_noise, _hash

SRC = Path(os.environ.get("MOB_SRC", str(Path.home() / "agent-jobs/mobs")))   # <mob>/<mob>.obj + <mob>/albedo.png
LOOP = 16
CELL = int(os.environ.get("MOB_CELL", "512"))   # 2048 = one full-resolution frame for finely charted UVs (doc 11)
NEG = ("text, watermark, blurry, photo, plastic, glow, glowing, neon, bright, sparkle, shiny, chrome, gold, amber, "
       "orange, rust, copper, warm colours, cartoon, anime, face paint, eyes, blood, gore")
# Per-mob settings. The real game mobs' configs (names, looks, prompts) are kept out of this public repository;
# these two examples show the shape. facing: the model's front (Z up); view: (H, W) of the six painted views;
# kind: the moving shader ("rd" creeping darkness, "seep" cracks + shadow tide under matte plates, "fur" a faint stir).
MOBS = {
    "humanoid_example": dict(facing=(0, -1, 0), view=(640, 384), kind="seep", push=1.0, prompt=(
        "a hulking brute carved out of solid black rock, matte shadow body with heavy rounded muscles, dull battered "
        "metal armour plates, deep cracks seeping darkness, stone grain, hand painted, dark fantasy oil painting, "
        "highly detailed")),
    "glass_example": dict(facing=(1, 0, 0), view=(576, 576), kind="glass", push=1.0,
        neg=("text, watermark, blurry, photo, plastic, neon, sparkle, chrome, cartoon, anime, face paint, eyes, blood, gore, "
             "teal, cyan, blue"),   # per-mob negative: warm glass needs amber/copper allowed, unlike the darkness mobs
        prompt=("a tall figure of crazed stained cathedral glass and blackened forged iron, leaded panes in deep ember, honey, rose "
                "and ivory, black lead came lines, soot gradients, seen in clear daylight, hand painted, dark fantasy oil painting, "
                "highly detailed")),
    "quadruped_example": dict(facing=(1, 0, 0), view=(512, 512), kind="fur", prompt=(
        "a low quiet animal with matted black fur like felt, dusty grit caught in the fur, natural, hand painted, "
        "dark fantasy oil painting, highly detailed")),
}


STYLE = "hand painted, dark fantasy oil painting, highly detailed"
# paint by numbers: per mob, region prompts + a mask function of the view's current albedo A (soft, 0..1 per region)
def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
REGIONS = {
    "humanoid_example": [("dull battered dark iron armour plates, matte, scratched, riveted",
                          lambda A: _smooth(A.max(-1) - A.min(-1), 0.035, 0.075)),     # plates = the coloured parts
                         ("body of matte black rock, carved stone, deep cracks seeping darkness, heavy rounded muscles", None)],
}


CN_DIR = HERE / "models/controlnet"
CN_NAMES = {"depth": "control_v11f1p_sd15_depth", "lineart": "control_v11p_sd15_lineart",
            "softedge": "control_v11p_sd15_softedge", "normalbae": "control_v11p_sd15_normalbae", "seg": "control_v11p_sd15_seg"}


def parse_control(spec):
    """'depth:0.8,lineart:0.5' -> [(name, scale), ...]"""
    out = []
    for part in (spec or "").split(","):
        if part.strip():
            n, _, sc = part.partition(":"); out.append((n.strip(), float(sc or 1.0)))
    return out


def control_image(name, g):
    """Control images straight from the mesh (nothing estimated)."""
    sil = g["sil"]; H, W = sil.shape
    if name == "depth":                     # near = bright, as the A1111 depth preprocessors draw it
        d = g["depth"]; dn, dx = d[sil].min(), d[sil].max()
        v = np.where(sil, 0.15 + 0.85 * (dx - d) / max(dx - dn, 1e-6), 0.0)
        return np.repeat(v[..., None], 3, -1)
    if name in ("lineart", "softedge"):     # white lines on black: silhouette, depth breaks, creases, skin edges
        def grad(a):
            gx = np.zeros_like(a); gy = np.zeros_like(a)
            gx[:, 1:-1] = a[:, 2:] - a[:, :-2]; gy[1:-1] = a[2:] - a[:-2]
            return np.sqrt(gx * gx + gy * gy)
        d = np.where(sil, g["depth"], g["depth"][sil].max() + 5)
        e_depth = np.clip(grad(d) / (6 * np.median(grad(d)[sil]) + 1e-6), 0, 1)
        n = g["N"]; e_norm = np.clip(sum(grad(n[..., k]) for k in range(3)) / 0.6, 0, 1)
        la = lum(g["A"]); e_alb = np.clip(grad(la) / (4 * np.median(grad(la)[sil]) + 1e-6) - 0.5, 0, 1)
        e_sil = grad(sil.astype(np.float64)) > 0
        e = np.maximum.reduce([e_depth, 0.8 * e_norm, 0.6 * e_alb, e_sil.astype(np.float64)])
        e = np.where(e > 0.35, e, 0.0) if name == "lineart" else e
        return np.repeat(e[..., None], 3, -1)
    raise ValueError(name)


def region_masks(mob, A, sil):
    """Per region a soft mask; the last region takes the rest (and the background)."""
    R = REGIONS[mob]; ms = []
    rest = np.ones(A.shape[:2])
    k = 4                                                   # judge regions on a blurred albedo: texture grain is not a region
    Ab = np.where(sil[..., None], A, 0); wb = sil.astype(np.float64)
    for ax in (0, 1):
        Ab = sum(np.roll(Ab, d, ax) for d in range(-k, k + 1)); wb = sum(np.roll(wb, d, ax) for d in range(-k, k + 1))
    Ab = Ab / np.maximum(wb, 1e-6)[..., None]
    for prompt, fn in R[:-1]:
        m = np.where(sil, fn(Ab), 0.0); ms.append(m); rest = rest - m
    ms.append(np.clip(rest, 0, 1))
    return ms


def view_hw(C):
    v = os.environ.get("MOB_VIEW")
    return tuple(int(x) for x in v.split(",")) if v else tuple(C["view"])


def cams_for(V, facing, hw):
    f = np.array(facing, np.float64); z = np.array([0.0, 0, 1])
    left = np.cross(z, f)
    dirs = {"front": (f, z), "left": (left, z), "back": (-f, z), "right": (-left, z), "top": (z, f), "bottom": (-z, -f)}
    H, W = hw
    out = {}
    for name, (tc, up) in dirs.items():
        right = np.cross(up, tc)
        centre = (V.min(0) + V.max(0)) / 2
        er = np.abs((V - centre) @ right).max(); eu = np.abs((V - centre) @ up).max()
        pixel = max(2 * er / W, 2 * eu / H) * 1.06
        out[name] = {"view": name, "toward_camera": tc, "up": up, "right": right, "centre": centre, "pixel_size": pixel,
                     "size": (H, W)}
    return out


def project(cam, X):
    d = X - cam["centre"]; H, W = cam["size"]
    return (d @ cam["right"]) / cam["pixel_size"] + W / 2, H / 2 - (d @ cam["up"]) / cam["pixel_size"], -(d @ cam["toward_camera"])


def render_view(mesh, cam, alb):
    H, W = cam["size"]
    x, y, d = project(cam, mesh["V"])
    tri, bary = mc.raster(np.stack([x, y], 1)[mesh["Fv"]], d[mesh["Fv"]], W, H)
    sil = tri >= 0
    P = mc.interp(mesh["V"], mesh["Fv"], tri, bary)
    N = mc.interp(mesh["N"], mesh["Fv"], tri, bary); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12
    uv = mc.interp(mesh["T"], mesh["Ft"], tri, bary)
    A = mc.sample_bilinear(alb, uv)
    # background: distinct points on the sensor plane, so the pinned noise there is ordinary white noise
    px, py = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    bg = cam["centre"] + ((px - W / 2) * cam["pixel_size"])[..., None] * cam["right"] + \
        ((H / 2 - py) * cam["pixel_size"])[..., None] * cam["up"] + 1e3 * cam["toward_camera"]
    P = np.where(sil[..., None], P, bg)
    depth = np.where(sil, -((P - cam["centre"]) @ cam["toward_camera"]), np.inf)
    return {"P": P, "N": N, "A": A, "sil": sil, "depth": depth}


def circle(f, r, k=1):
    th = 2 * math.pi * k * f / LOOP
    return np.array([r * math.cos(th), r * math.sin(th), 0.0])


def lum(x):
    return x @ np.array([0.2126, 0.7152, 0.0722])


def shader(kind, P, N, A, f, scale, push=1.0):
    """Albedo of loop frame f at surface points P (rest pose, model units), normals N, current albedo A.
    Exactly periodic: frame LOOP == frame 0. Only darkens or recolours; never adds glow."""
    s = scale                                                     # ~ model height / 70
    if kind == "rd":
        # cold, desaturated base; a labyrinth of deeper darkness (reaction-diffusion read) slowly re-forming
        L = lum(A)[..., None]
        base = 0.25 * A + 0.75 * L * np.array([0.82, 0.9, 1.05])     # mostly cold luminance: warm albedo turned maroon
        q = P / s
        # a warped field drifting on circles (period = the loop); broad soft bands of it = shadow eating the light
        w = 1.6 * value_noise(q + circle(f, 2.2), 0.11, 5) + 0.8 * value_noise(q - circle(f, 1.2, 1), 0.23, 9)
        field = value_noise(q + 3.0 * np.stack([w, -w, 0.5 * w], -1) + circle(f, 1.6), 0.16, 17)
        t = np.sin(4.5 * field)
        lab = np.clip((t + 0.35) / 0.95, 0, 1); lab = lab * lab * (3 - 2 * lab)      # ~half the body, soft fog edges
        return np.clip(1.3 * base * (1 - 0.78 * lab)[..., None], 0, 1)     # lifted cold mid-tones for the dark to eat
    if kind == "seep":
        chroma = A.max(-1) - A.min(-1)
        plate = np.clip((chroma - 0.035) / 0.04, 0, 1)                    # the tan/brown plates; body is near-grey
        q = P / s
        w = value_noise(q + circle(f, 2.0), 0.09, 31)
        r = np.abs(value_noise(q + 2.2 * w[..., None], 0.2, 37) + 0.5 * value_noise(q - circle(f, 0.9, 1), 0.45, 41))
        crack = np.clip(1 - r / 0.3, 0, 1) ** 2.2                         # ridged network, shadow seeping out of it
        tide = np.clip(0.5 + 1.1 * value_noise(q + circle(f, 4.0), 0.06, 43), 0, 1)   # slow shadow tide
        body_dark = 1 - push * (0.6 * crack + 0.4 * tide * (0.3 + 0.7 * crack))
        dull = A * (1 - 0.15 * push) + 0.15 * push * lum(A)[..., None]        # matte, less saturated plates
        body = A * np.clip(body_dark, 0.15, 1)[..., None]
        return np.clip(plate[..., None] * dull + (1 - plate[..., None]) * body, 0, 1)
    if kind == "glass":
        # daylight stained glass: hue and a thin soot veil drift slowly over the panes; luminance is held per point (doc 11)
        q = P / s
        L0 = lum(A)[..., None] + 1e-6
        w = value_noise(q + circle(f, 1.8), 0.08, 61)
        hue = value_noise(q + 2.0 * np.stack([w, -w, w], -1) + circle(f, 1.1, 1), 0.14, 67)
        t = np.clip(0.5 + 0.5 * hue, 0, 1)[..., None]
        tint = t * np.array([1.08, 0.97, 0.88]) + (1 - t) * np.array([0.94, 0.99, 1.06])
        C2 = A * (1 + 0.35 * push * (tint - 1))
        C2 = C2 * (L0 / (lum(C2)[..., None] + 1e-6))
        soot = np.clip(0.5 + 0.9 * value_noise(q + circle(f, 3.0), 0.05, 71), 0, 1)
        return np.clip(C2 * (1 - 0.06 * push * soot)[..., None], 0, 1)
    if kind == "fur":
        q = P / s
        stir = value_noise(q * np.array([1.0, 1.0, 2.5]) + circle(f, 0.35), 0.7, 53)
        return np.clip(A * (1 + 0.1 * stir)[..., None], 0, 1)
    raise ValueError(kind)


def light(N):
    Ld = np.array([0.45, -0.35, 0.82]); Ld /= np.linalg.norm(Ld)
    return 0.78 + 0.3 * np.clip((N * Ld).sum(-1), 0, 1)


def prep(mob, run):
    """CPU: geometry of the six views and the UV bake, cached for the worker and the reprojection."""
    C = MOBS[mob]
    mesh = mc.load_mesh(next((SRC / mob).glob("*.obj")))
    alb_full = Image.open(SRC / mob / "albedo.png").convert("RGB")
    alb = np.asarray(alb_full.resize((CELL, CELL), Image.BOX), np.float64) / 255     # the cell's own resolution
    cams = cams_for(mesh["V"], C["facing"], view_hw(C))
    scale = (mesh["V"].max(0) - mesh["V"].min(0)).max() / 70.0
    geo = {}
    for name, cam in cams.items():
        rv = render_view(mesh, cam, alb)
        geo[name] = rv
    bake = mc.uv_bake(mesh, CELL)
    bake["A"] = alb
    return mesh, cams, geo, bake, scale


def worker(mob, run, a):
    from sd_core import SDCore
    C = MOBS[mob]; R = json.loads((run / "config.json").read_text())
    mesh, cams, geo, bake, scale = prep(mob, run)
    H, W = view_hw(C)
    use_regions = R.get("regions") and mob in REGIONS
    core = SDCore(R["checkpoint"], size=H, width=W, prompt=f"{C['prompt']}:1.0 | {C.get('neg', NEG)}:-0.6", steps=30, skip=R["skip"],
                  eta=0.0, cfg=7.0, vae=R["vae"], sampler="euler", cross_frame=True,
                  region_prompts=[f"{p}, {STYLE}" for p, _ in REGIONS[mob]] if use_regions else None,
                  controlnets=[(CN_DIR / CN_NAMES[nm], sc) for nm, sc in parse_control(R.get("control"))] or None)
    controls = [nm for nm, _ in parse_control(R.get("control"))]
    core.memory.keep_anchor = True
    n = core.n_active
    names = list(cams)
    order = [(f, v) for f in range(a.worker[0], a.worker[1]) for v in names]
    if R.get("close_loop"):
        # warm the memory exactly as frame 0 will need it: the anchor (front of frame 0), then the last view of the
        # last frame as 'previous'; then frame 0 is painted after frame LOOP-1, like every other frame
        warm = [(0, "front"), (a.worker[1] - 1, names[-1])]
    else:
        warm = []
    stats = {}
    for k, (f, v) in enumerate(warm + order):
        g = geo[v]; sil = g["sil"]
        alb_f = shader(C["kind"], g["P"], g["N"], g["A"], f, scale, C.get("push", 1.0))
        lit = light(g["N"])
        shaded = np.clip(alb_f * lit[..., None], 1e-4, 1)
        gain = float(np.clip(math.log(max(lum(shaded[sil]).mean(), 1e-3)) / math.log(0.3), 1.0, 3.0))   # gamma
        x = np.where(sil[..., None], shaded ** (1 / gain), 0.12).astype(np.float32)
        nz = pinned_noise(g["P"], cams[v]["pixel_size"], R["seed"])
        rm = region_masks(mob, g["A"], sil) if mob in REGIONS else None
        if use_regions:
            core.set_region_masks(rm)
        if controls:
            core.set_control([control_image(nm, g) for nm in controls])
        y = np.clip(core.render(x, nz, [nz] * n), 0, 1)
        if rm is not None:                                         # colour follows the shader, region by region
            for m in rm:
                sel = sil & (m > 0.5)
                if sel.sum() > 50:
                    y[sel] = y[sel] - y[sel].mean(0) + x[sel].mean(0)
            y = np.clip(y, 0, 1)
        else:
            y = np.clip(y - y[sil].mean(0) + x[sil].mean(0), 0, 1)
        if k >= len(warm):
            out = run / "views" / f"f{f:02d}"; out.mkdir(parents=True, exist_ok=True)
            Image.fromarray((x * 255).round().astype(np.uint8)).save(out / f"{v}_shader.png")
            Image.fromarray((y * 255).round().astype(np.uint8)).save(out / f"{v}.png")
            stats[v] = gain
            if v == names[-1]:
                print(f"[skin] {mob} frame {f} painted", flush=True)
    (run / "gains.json").write_text(json.dumps(stats))


def reproject_frame(mob, run, f, cams, geo, bake, scale):
    C = MOBS[mob]
    gains = json.loads((run / "gains.json").read_text())
    painted = {}
    views = {}
    for v, cam in cams.items():
        y = np.asarray(Image.open(run / "views" / f"f{f:02d}" / f"{v}.png").convert("RGB"), np.float64) / 255
        g = geo[v]
        de = np.clip(y, 0, 1) ** gains[v] / light(g["N"])[..., None]   # back to albedo: undo the gamma lift + view light
        painted[v] = np.where(g["sil"][..., None], de, 0)
        views[v] = (cam, g)
    # project texels into each view (non-square views: project() handles H, W)
    P, Nn, mask = bake["P"], bake["N"], bake["mask"]
    col = np.zeros(P.shape); wsum = np.zeros(mask.shape)
    for v, (cam, g) in views.items():
        H, W = cam["size"]
        x, y, d = project(cam, P.reshape(-1, 3))
        x = x.reshape(mask.shape); y = y.reshape(mask.shape); d = d.reshape(mask.shape)
        xi = np.clip(np.floor(x).astype(int), 0, W - 1); yi = np.clip(np.floor(y).astype(int), 0, H - 1)
        vis = mask & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        vis &= np.abs(d - g["depth"][yi, xi]) < 2.5 * cam["pixel_size"]
        w = np.where(vis, np.abs((Nn * cam["toward_camera"]).sum(-1)) ** 4, 0.0)   # depth test = visibility
        c = mc.sample_bilinear(painted[v], np.stack([x / W, y / H], -1))
        col += w[..., None] * c; wsum += w
    fall = shader(C["kind"], P, Nn, bake["A"], f, scale, C.get("push", 1.0))
    k = 0.05
    atlas = (col + k * fall) / (wsum + k)[..., None]
    atlas = np.where(mask[..., None], atlas, 0)
    atlas, _ = mc.dilate(atlas, mask, 6)
    atlas = np.clip(atlas, 0, 1)
    out = run / "atlas"; out.mkdir(exist_ok=True)
    Image.fromarray((atlas * 255).round().astype(np.uint8)).save(out / f"f{f:02d}.png")
    return float((wsum[mask] > 0.05).mean())


def make_sheet(run, n=LOOP, cols=4):
    tiles = [Image.open(run / "atlas" / f"f{f:02d}.png").convert("RGB") for f in range(n)]
    w, h = tiles[0].size
    sheet = Image.new("RGB", (cols * w, ((n + cols - 1) // cols) * h))
    for f, t in enumerate(tiles):
        sheet.paste(t, ((f % cols) * w, (f // cols) * h))
    sheet.save(run / "flipbook_basecolor.png")
    lin = lambda im: (lambda q: np.where(q <= 0.04045, q / 12.92, ((q + 0.055) / 1.055) ** 2.4))(np.asarray(im, np.float32) / 255) @ np.array([0.2126, 0.7152, 0.0722])
    L = [lin(t) for t in tiles]
    R = [l.reshape(8, h // 8, 8, w // 8).mean((1, 3)) for l in L]
    steps = [np.abs(R[(i + 1) % n] - R[i]).max() for i in range(n)]
    glob = [abs(L[(i + 1) % n].mean() - L[i].mean()) for i in range(n)]
    seam = steps[-1]; normal = float(np.median(steps[:-1]))
    print(f"[skin] sheet {sheet.size[0]}x{sheet.size[1]}; largest regional luminance step {max(steps) * 100:.2f}% "
          f"(rule <10%), whole-frame {max(glob) * 100:.3f}%; loop seam {seam * 100:.2f}% vs a normal step {normal * 100:.2f}%",
          flush=True)
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mob", choices=list(MOBS)); ap.add_argument("run")
    ap.add_argument("--frames", type=int, nargs=2, default=[0, 1]); ap.add_argument("--worker", type=int, nargs=2)
    ap.add_argument("--skip", type=float, default=0.5); ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--close-loop", action="store_true"); ap.add_argument("--reproject-only", action="store_true")
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--regions", action="store_true", help="paint by numbers: per-region prompts from the albedo")
    ap.add_argument("--control", default="", help="ControlNets from the mesh, e.g. depth:0.8,lineart:0.5")
    a = ap.parse_args()
    run = Path(a.run).resolve(); run.mkdir(parents=True, exist_ok=True)
    if a.worker:
        return worker(a.mob, run, a)
    (run / "config.json").write_text(json.dumps({
        "mob": a.mob, "skip": a.skip, "seed": a.seed, "close_loop": a.close_loop, "regions": a.regions, "control": a.control,
        "checkpoint": str(HERE / "models/sd/KompromatDiffusion_5_8_PerfectDarkness.fp16.safetensors"),
        "vae": str(Path.home() / "agent-jobs/sd-checkpoints-20261130/vae-ft-mse-840000-ema-pruned.safetensors")}, indent=1))
    if not a.reproject_only:
        import art_loop as al
        al.LOOP = run
        for _ in range(200):
            if not al.wait_turn():
                raise SystemExit("stopped")
            r = subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", __file__, a.mob, str(run),
                                "--worker", *map(str, a.frames)], cwd=HERE, capture_output=True, text=True)
            if r.returncode == 5:
                time.sleep(20); continue
            if "Traceback" in r.stderr or r.returncode != 0:
                (run / "error.log").write_text(r.stdout[-3000:] + r.stderr); raise SystemExit(f"worker failed; see {run / 'error.log'}")
            print(r.stdout.strip()[-600:], flush=True)
            break
    mesh, cams, geo, bake, scale = prep(a.mob, run)
    for f in range(*a.frames):
        cov = reproject_frame(a.mob, run, f, cams, geo, bake, scale)
        print(f"[skin] {a.mob} frame {f} reprojected; {cov * 100:.1f}% of texels seen by a view", flush=True)
    if a.sheet:
        make_sheet(run, a.frames[1] - a.frames[0])


if __name__ == "__main__":
    main()

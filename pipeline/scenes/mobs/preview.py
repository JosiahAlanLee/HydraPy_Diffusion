#!/usr/bin/env python3
"""Preview a looping painted skin on its model (CPU): [current skin | painted loop, still | painted loop, turning].

    preview.py MESH(.obj|.glb) ATLAS_DIR OUT.mp4 [--orig albedo.png] [--facing 0 -1 0] [--seconds 8] [--exposure 2]

ATLAS_DIR holds f00.png .. f15.png (or a flipbook_basecolor.png 4x4 sheet is split). The loop plays at 12 fps, as in
the engine; the turning panel goes once round in the clip. Lighting is one soft key light plus ambient, with a fixed
exposure (the darkness mobs are near-black; the exposure is the same for every frame, so it adds no flicker).
Also writes the frames to OUT_frames/ for the photosensitivity check.
"""
import argparse, json, math, struct, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path.home() / "clip-diffusion/animation"))
import mesh_core as mc


def load_glb(path):
    b = Path(path).read_bytes()
    assert b[:4] == b"glTF"
    jl = struct.unpack_from("<I", b, 12)[0]
    J = json.loads(b[20:20 + jl]); off = 20 + jl
    bl = struct.unpack_from("<I", b, off)[0]; BIN = b[off + 8: off + 8 + bl]
    comp = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def acc(i):
        a = J["accessors"][i]; bv = J["bufferViews"][a["bufferView"]]
        dt = np.dtype(comp[a["componentType"]]); k = ncomp[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", 0) or dt.itemsize * k
        raw = np.frombuffer(BIN, np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * k, offset=start)
        idx = (np.arange(a["count"])[:, None] * stride + np.arange(dt.itemsize * k)[None]).reshape(-1)
        return raw[idx].view(dt).reshape(a["count"], k).astype(np.float64)

    def mat(n):
        if "matrix" in n:
            return np.array(n["matrix"], np.float64).reshape(4, 4).T
        T = np.eye(4); T[:3, 3] = n.get("translation", [0, 0, 0])
        x, y, z, w = n.get("rotation", [0, 0, 0, 1])
        R = np.eye(4); R[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        S = np.diag(list(n.get("scale", [1, 1, 1])) + [1])
        return T @ R @ S

    Vs, Ts, Fs = [], [], []; base = 0

    def walk(ni, M):
        nonlocal base
        n = J["nodes"][ni]; M = M @ mat(n)
        if "mesh" in n:
            for pr in J["meshes"][n["mesh"]]["primitives"]:
                if "TEXCOORD_0" not in pr["attributes"]:
                    continue
                P = acc(pr["attributes"]["POSITION"]); UV = acc(pr["attributes"]["TEXCOORD_0"])
                I = acc(pr["indices"]).reshape(-1, 3).astype(np.int64)
                P = (np.c_[P, np.ones(len(P))] @ M.T)[:, :3]
                Vs.append(P); Ts.append(UV); Fs.append(I + base); base += len(P)
        for c in n.get("children", []):
            walk(c, M)

    for r in J["scenes"][J.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    V = np.concatenate(Vs); T = np.concatenate(Ts); F = np.concatenate(Fs)
    V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)               # glTF Y up -> Z up
    return V, T, F, F.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh"); ap.add_argument("atlas"); ap.add_argument("out")
    ap.add_argument("--orig"); ap.add_argument("--facing", type=float, nargs=3, default=[0, -1, 0])
    ap.add_argument("--seconds", type=float, default=8); ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--exposure", type=float, default=2.0); ap.add_argument("--hw", type=int, nargs=2, default=[640, 384])
    a = ap.parse_args()
    if a.mesh.endswith(".glb"):
        V, T, Fv, Ft = load_glb(a.mesh)
        N, _ = mc.vertex_normals(V, Fv); mesh = {"V": V, "T": T, "Fv": Fv, "Ft": Ft, "N": N}
    else:
        mesh = mc.load_mesh(a.mesh)
    A = Path(a.atlas)
    if A.is_file():
        sh = np.asarray(Image.open(A).convert("RGB"), np.float64) / 255; c = sh.shape[0] // 4
        frames = [sh[(i // 4) * c:(i // 4 + 1) * c, (i % 4) * c:(i % 4 + 1) * c] for i in range(16)]
    else:
        frames = [np.asarray(Image.open(p).convert("RGB"), np.float64) / 255 for p in sorted(A.glob("f*.png"))]
    orig = np.asarray(Image.open(a.orig).convert("RGB"), np.float64) / 255 if a.orig else None
    H, W = a.hw
    V = mesh["V"]; centre = (V.min(0) + V.max(0)) / 2
    rad = np.linalg.norm((V - centre)[:, :2], axis=1).max(); hz = (V[:, 2].max() - V[:, 2].min()) / 2
    pixel = max(2 * rad / W, 2 * hz / H) * 1.08
    f0 = np.array(a.facing, np.float64); f0 /= np.linalg.norm(f0)
    Ld = np.array([0.4, 0.0, 0.85]); Ld /= np.linalg.norm(Ld)
    n_out = int(round(a.seconds * a.fps))

    def cam(yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        tc = np.array([c * f0[0] - s * f0[1], s * f0[0] + c * f0[1], 0.0]); tc = (tc + np.array([0, 0, 0.18]))
        tc /= np.linalg.norm(tc)
        up = np.array([0, 0, 1.0]); up = up - tc * (up @ tc); up /= np.linalg.norm(up)
        return {"toward_camera": tc, "up": up, "right": np.cross(up, tc), "centre": centre, "pixel_size": pixel}

    def geom(cm):
        d = V - cm["centre"]
        x = (d @ cm["right"]) / pixel + W / 2; y = H / 2 - (d @ cm["up"]) / pixel; z = -(d @ cm["toward_camera"])
        tri, bary = mc.raster(np.stack([x, y], 1)[mesh["Fv"]], z[mesh["Fv"]], W, H)
        n = mc.interp(mesh["N"], mesh["Fv"], tri, bary); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
        uv = mc.interp(mesh["T"], mesh["Ft"], tri, bary)
        # key light follows the camera a little (from upper left of the view), plus ambient
        key = Ld[2] * cm["up"] + 0.55 * (-cm["right"]) + 0.6 * cm["toward_camera"]; key /= np.linalg.norm(key)
        shade = 0.32 + 0.85 * np.clip((n * key).sum(-1), 0, 1)
        return tri >= 0, uv, shade

    def shade_img(g, alb):
        sil, uv, s = g
        img = mc.sample_bilinear(alb, uv) * (s * a.exposure)[..., None]
        bgc = np.array([0.075, 0.08, 0.09])
        return np.where(sil[..., None], np.clip(img, 0, 1), bgc)

    still = geom(cam(0.0))
    frames_dir = Path(str(a.out).replace(".mp4", "_frames")); frames_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(n_out):
        k = i % len(frames)
        turn = geom(cam(2 * math.pi * i / n_out))
        panels = []
        if orig is not None:
            panels.append(shade_img(still, orig))
        panels += [shade_img(still, frames[k]), shade_img(turn, frames[k])]
        fr = np.concatenate(panels, 1)
        Image.fromarray((fr * 255).round().astype(np.uint8)).save(frames_dir / f"f{i:04d}.png")
        out.append(fr.astype(np.float32))
    import smooth_pass as sp
    sp.encode(a.out, out, a.fps, scale=1)
    print(f"[preview] {a.out}: {n_out} frames, {out[0].shape[1]}x{out[0].shape[0]}", flush=True)


if __name__ == "__main__":
    main()

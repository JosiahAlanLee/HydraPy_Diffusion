#!/usr/bin/env python3
"""Mesh-agnostic core for painted mob skins (any OBJ with engine UVs; no Armature fixture needed). CPU only.

- load_obj: positions, image-space UVs (row 0 at the top: the OBJ stores vt = (u, 1 - v_engine)), triangles.
- raster: vectorised z-buffer triangle rasteriser -> per-pixel triangle id + barycentrics (closest surface wins).
- render_view: an orthographic view of the mesh (depth, normal, world position, current albedo, silhouette).
- uv_bake: per atlas texel, its 3D rest position and normal (the UV layout rasterised), plus the island mask.
- reproject: painted views -> atlas, per texel: visible in a view (depth test) and facing it -> weighted blend.
"""
import math
from pathlib import Path

import numpy as np
from PIL import Image


def load_obj(path):
    V, T, F = [], [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                T.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("f "):
                idx = [p.split("/") for p in line.split()[1:]]
                vi = [int(p[0]) - 1 for p in idx]; ti = [int(p[1]) - 1 for p in idx]
                for k in range(1, len(vi) - 1):              # fan-triangulate (these files are already triangles)
                    F.append((vi[0], vi[k], vi[k + 1], ti[0], ti[k], ti[k + 1]))
    V = np.array(V, np.float64); T = np.array(T, np.float64); F = np.array(F, np.int64)
    T = np.stack([T[:, 0], 1.0 - T[:, 1]], 1)               # image space: u right, v down from the top row
    return V, T, F[:, :3], F[:, 3:]


def vertex_normals(V, Fv):
    a, b, c = V[Fv[:, 0]], V[Fv[:, 1]], V[Fv[:, 2]]
    fn = np.cross(b - a, c - a)                              # area-weighted
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, Fv[:, k], fn)
    # the OBJ splits vertices at UV seams: weld normals across vertices at the same position, so seams don't shade
    key = np.round(V / (np.abs(V).max() * 1e-6 + 1e-12)).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    acc = np.zeros((inv.max() + 1, 3)); np.add.at(acc, inv, N)
    N = acc[inv]
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12), fn


def raster(xy, z, W, H, small=12):
    """xy (m,3,2) pixel coords (x right, y down, pixel centres at +0.5), z (m,3) depth (smaller = nearer).
    Returns tri (H,W) int (-1 = empty) and bary (H,W,3)."""
    m = len(xy)
    x0 = np.floor(xy[..., 0].min(1) - 0.5).astype(np.int64); x1 = np.ceil(xy[..., 0].max(1) - 0.5).astype(np.int64)
    y0 = np.floor(xy[..., 1].min(1) - 0.5).astype(np.int64); y1 = np.ceil(xy[..., 1].max(1) - 0.5).astype(np.int64)
    x0 = np.clip(x0, 0, W - 1); x1 = np.clip(x1, 0, W - 1); y0 = np.clip(y0, 0, H - 1); y1 = np.clip(y1, 0, H - 1)
    a, b, c = xy[:, 0], xy[:, 1], xy[:, 2]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(den) > 1e-12
    pix, tid, w0s, w1s, zs = [], [], [], [], []

    def emit(ids, px, py):
        ids = ids.reshape(-1); px = px.reshape(-1).astype(np.float64); py = py.reshape(-1).astype(np.float64)
        cx, cy = px + 0.5, py + 0.5
        d = den[ids]
        w0 = ((b[ids, 1] - c[ids, 1]) * (cx - c[ids, 0]) + (c[ids, 0] - b[ids, 0]) * (cy - c[ids, 1])) / d
        w1 = ((c[ids, 1] - a[ids, 1]) * (cx - c[ids, 0]) + (a[ids, 0] - c[ids, 0]) * (cy - c[ids, 1])) / d
        w2 = 1 - w0 - w1
        e = -1e-6
        inside = (w0 >= e) & (w1 >= e) & (w2 >= e)
        ids, w0, w1, w2 = ids[inside], w0[inside], w1[inside], w2[inside]
        p = (py[inside].astype(np.int64) * W + px[inside].astype(np.int64))
        pix.append(p); tid.append(ids); w0s.append(w0); w1s.append(w1)
        zs.append(w0 * z[ids, 0] + w1 * z[ids, 1] + w2 * z[ids, 2])

    bw = x1 - x0 + 1; bh = y1 - y0 + 1
    sel = ok & (bw <= small) & (bh <= small)
    ids = np.nonzero(sel)[0]
    for start in range(0, len(ids), 20000):
        chunk = ids[start:start + 20000]
        gx, gy = np.meshgrid(np.arange(small), np.arange(small))
        px = x0[chunk, None] + gx.reshape(1, -1); py = y0[chunk, None] + gy.reshape(1, -1)
        keep = (px <= x1[chunk, None]) & (py <= y1[chunk, None])
        cid = np.broadcast_to(chunk[:, None], px.shape)
        emit(cid[keep], px[keep], py[keep])
    for t in np.nonzero(ok & ~sel)[0]:                        # the few big triangles, one at a time
        gx, gy = np.meshgrid(np.arange(x0[t], x1[t] + 1), np.arange(y0[t], y1[t] + 1))
        emit(np.full(gx.size, t), gx, gy)
    pix = np.concatenate(pix); tid = np.concatenate(tid); w0 = np.concatenate(w0s); w1 = np.concatenate(w1s)
    zz = np.concatenate(zs)
    order = np.lexsort((zz, pix))                             # per pixel, nearest first
    pix, tid, w0, w1 = pix[order], tid[order], w0[order], w1[order]
    first = np.ones(len(pix), bool); first[1:] = pix[1:] != pix[:-1]
    tri = np.full(H * W, -1, np.int64); bary = np.zeros((H * W, 3))
    tri[pix[first]] = tid[first]
    bary[pix[first], 0] = w0[first]; bary[pix[first], 1] = w1[first]; bary[pix[first], 2] = 1 - w0[first] - w1[first]
    return tri.reshape(H, W), bary.reshape(H, W, 3)


def interp(attr, F, tri, bary):
    """Interpolate per-vertex attr (n,k) over the raster."""
    t = np.where(tri >= 0, tri, 0)
    out = (bary[..., 0:1] * attr[F[t, 0]] + bary[..., 1:2] * attr[F[t, 1]] + bary[..., 2:3] * attr[F[t, 2]])
    out[tri < 0] = 0
    return out


VIEW_DIRS = {   # toward the camera, and the camera's up (Z up models)
    "front": ((1, 0, 0), (0, 0, 1)), "left": ((0, 1, 0), (0, 0, 1)), "back": ((-1, 0, 0), (0, 0, 1)),
    "right": ((0, -1, 0), (0, 0, 1)), "top": ((0, 0, 1), (-1, 0, 0)), "bottom": ((0, 0, -1), (1, 0, 0)),
}


def view_camera(V, name, size, margin=0.06):
    tc, up = (np.array(x, np.float64) for x in VIEW_DIRS[name])
    right = np.cross(up, tc)                                   # camera right = up x toward_camera
    centre = (V.min(0) + V.max(0)) / 2
    ext = max(np.abs((V - centre) @ right).max(), np.abs((V - centre) @ up).max())
    pixel = 2 * ext * (1 + margin) / size
    return {"view": name, "toward_camera": tc, "up": up, "right": right, "centre": centre, "pixel_size": pixel,
            "size": size}


def project(cam, X):
    d = X - cam["centre"]; s = cam["size"]
    x = (d @ cam["right"]) / cam["pixel_size"] + s / 2
    y = s / 2 - (d @ cam["up"]) / cam["pixel_size"]
    depth = -(d @ cam["toward_camera"])                       # smaller = nearer the camera
    return x, y, depth


def sample_bilinear(img, uv):
    """img (h,w,c) float; uv (...,2) image space in 0..1 (u right, v down)."""
    h, w = img.shape[:2]
    x = np.clip(uv[..., 0] * w - 0.5, 0, w - 1); y = np.clip(uv[..., 1] * h - 0.5, 0, h - 1)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); x1 = np.minimum(x0 + 1, w - 1); y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy) + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy)


def render_view(mesh, cam, albedo):
    V, T, Fv, Ft, N = mesh["V"], mesh["T"], mesh["Fv"], mesh["Ft"], mesh["N"]
    s = cam["size"]
    x, y, d = project(cam, V)
    xy = np.stack([x, y], 1)[Fv]; z = d[Fv]
    tri, bary = raster(xy, z, s, s)
    sil = tri >= 0
    P = interp(V, Fv, tri, bary)
    nrm = interp(N, Fv, tri, bary); nrm /= (np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-12)
    uv = interp(T, Ft, tri, bary)
    alb = sample_bilinear(albedo, uv); alb[~sil] = 0
    depth = np.where(sil, (P - cam["centre"]) @ -cam["toward_camera"], np.inf)
    return {"P": P, "N": nrm, "uv": uv, "albedo": alb, "sil": sil, "depth": depth, "tri": tri}


def uv_bake(mesh, size, pad=4):
    """Rasterise the UV layout: per texel its 3D rest position and normal; mask; plus dilation indices for padding."""
    V, T, Fv, Ft, N = mesh["V"], mesh["T"], mesh["Fv"], mesh["Ft"], mesh["N"]
    xy = (T * size)[Ft]; z = np.zeros((len(Ft), 3))
    tri, bary = raster(xy, z, size, size)
    mask = tri >= 0
    P = interp(V, Fv, tri, bary)
    nrm = interp(N, Fv, tri, bary); nrm /= (np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-12)
    return {"P": P, "N": nrm, "mask": mask, "tri": tri, "size": size}


def dilate(img, mask, steps):
    """Push island colours outward into empty texels (edge padding for mip/bilinear sampling)."""
    img = img.copy(); m = mask.copy()
    for _ in range(steps):
        acc = np.zeros_like(img); cnt = np.zeros(m.shape)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            sh = np.roll(np.roll(img * m[..., None], dy, 0), dx, 1); sm = np.roll(np.roll(m, dy, 0), dx, 1)
            acc += sh; cnt += sm
        new = (~m) & (cnt > 0)
        img[new] = acc[new] / cnt[new][:, None]; m = m | new
    return img, m


def reproject(bake, views, painted, power=4.0, depth_tol=2.5):
    """For each texel: in each view, visible (its depth matches the view's nearest surface) and facing it ->
    colour weighted by facing^power. Returns colour, weight sum (0 = seen by no view)."""
    P, Nn, mask = bake["P"], bake["N"], bake["mask"]
    col = np.zeros(P.shape); wsum = np.zeros(P.shape[:2])
    for name, (cam, rv) in views.items():
        s = cam["size"]
        x, y, d = project(cam, P.reshape(-1, 3))
        x = x.reshape(mask.shape); y = y.reshape(mask.shape); d = d.reshape(mask.shape)
        xi = np.clip(np.floor(x).astype(int), 0, s - 1); yi = np.clip(np.floor(y).astype(int), 0, s - 1)
        vis = mask & (x >= 0) & (x < s) & (y >= 0) & (y < s)
        dv = rv["depth"][yi, xi]
        vis &= np.abs(d - dv) < depth_tol * cam["pixel_size"]
        facing = np.abs((Nn * cam["toward_camera"]).sum(-1))   # the depth test decides visibility
        w = np.where(vis, facing ** power, 0.0)
        c = sample_bilinear(painted[name], np.stack([x / s, y / s], -1))
        col += w[..., None] * c; wsum += w
    out = col / np.maximum(wsum, 1e-8)[..., None]
    return out, wsum


def load_mesh(obj):
    V, T, Fv, Ft = load_obj(obj)
    a, b, c = V[Fv[:, 0]] - V.mean(0), V[Fv[:, 1]] - V.mean(0), V[Fv[:, 2]] - V.mean(0)
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:      # wound inside out (clockwise): flip, so normals face out
        Fv = Fv[:, [0, 2, 1]]; Ft = Ft[:, [0, 2, 1]]
    N, _ = vertex_normals(V, Fv)
    return {"V": V, "T": T, "Fv": Fv, "Ft": Ft, "N": N}


def load_albedo(path):
    return np.asarray(Image.open(path).convert("RGB"), np.float64) / 255

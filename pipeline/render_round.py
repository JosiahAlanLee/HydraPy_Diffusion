#!/usr/bin/env python3
"""Render one art-loop round on the GPU, then score it. Run inside gpu_turn.sh (the GPU must be free).

    render_round.py ROUND_DIR

Reads ROUND_DIR/jobs.json: [{"id", "init", "prompt", "clip_scale", "skip", "seed", "steps", "parent"?}, ...]
Writes ROUND_DIR/<id>.png per job and ROUND_DIR/metrics.json. Keeps loop/archive.npz (CLIP embeddings of
everything made so far) for novelty.
"""
import json, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch, torch.nn.functional as F
import open_clip
import hpd_device
import run_manifest
from PIL import Image

HERE = Path(__file__).resolve().parent
PY = str(HERE / ".venv/bin/python")


def render(job, rd):
    out = rd / f"{job['id']}.png"
    if out.exists():
        return True, 0.0
    cmd = [PY, "-u", str(HERE / "classic_disco.py"), "--prompt", job["prompt"], "--init-image", job["init"],
           "--skip", str(job["skip"]), "--clip-scale", str(job["clip_scale"]), "--seed", str(job["seed"]),
           "--steps", str(job.get("steps", 250)), "--size", "512", "--tile", "--output", str(out)]
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()),
                                                                 "PYTHONWARNINGS": "ignore", "HF_HUB_DISABLE_TELEMETRY": "1"})
    if r.returncode != 0 or not out.exists():
        (rd / f"{job['id']}.error.txt").write_text(r.stdout[-3000:] + r.stderr[-3000:])
        return False, time.time() - t
    return True, time.time() - t


def gray(path, size):
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.LANCZOS), np.float32) / 255.0


def edges(g):
    gx = np.roll(g, -1, 1) - np.roll(g, 1, 1)
    gy = np.roll(g, -1, 0) - np.roll(g, 1, 0)
    return np.hypot(gx, gy)


def basic_metrics(path):
    a = np.asarray(Image.open(path).convert("RGB"), np.float32)
    detail = float(np.abs(np.diff(a, axis=1)).mean())
    seam = float((np.abs(a[:, 0] - a[:, -1]).mean() + np.abs(a[0] - a[-1]).mean()) / 2)
    return {"detail": round(detail, 2), "contrast": round(float(a.std()), 1),
            "seam_vs_detail": round(seam / max(detail, 1e-3), 2)}


def survival(sketch, out):
    """How much of the sketch's structure is still there (edge-map correlation at 64 px), 0..1."""
    a, b = edges(gray(sketch, 64)).ravel(), edges(gray(out, 64)).ravel()
    if a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    return round(float(max(np.corrcoef(a, b)[0, 1], 0.0)), 3)


def main():
    rd = Path(sys.argv[1]).resolve()
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    ARCHIVE = rd.parent / "archive.npz"  # one archive per lab folder
    jobs = json.loads((rd / "jobs.json").read_text())
    run_manifest.write_manifest(rd, jobs, "running")
    tfile = rd / "timings.json"
    timings = json.loads(tfile.read_text()) if tfile.exists() else {}
    for job in jobs if "--score" not in sys.argv else []:
        if only and job["id"] != only:
            continue
        ok, secs = render(job, rd)
        timings[job["id"]] = round(secs, 1)
        print(f"[render_round] {job['id']}: {'ok' if ok else 'FAILED'} in {secs:.0f}s", flush=True)
    tfile.write_text(json.dumps(timings))
    if only:
        run_manifest.update_manifest(rd, "partial")
        return
    done = [j for j in jobs if (rd / f"{j['id']}.png").exists()]
    dev = hpd_device.device()
    cm, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device=dev, force_quick_gelu=True)
    cm.eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    arch = dict(np.load(ARCHIVE, allow_pickle=False)) if ARCHIVE.exists() else {"emb": np.zeros((0, 512), np.float32),
                                                                                 "paths": np.array([], dtype="U300")}
    metrics = {}
    new_emb, new_paths = [], []
    with torch.no_grad():  # script score: CLIP's "this has writing on it" minus "this is a plain surface"
        t_script = F.normalize(cm.encode_text(tok(["text, letters and writing, an inscription"]).to(dev)).float(), dim=-1)[0]
        t_plain = F.normalize(cm.encode_text(tok(["a plain surface texture with no writing"]).to(dev)).float(), dim=-1)[0]
    with torch.no_grad():
        for j in done:
            p = rd / f"{j['id']}.png"
            e = F.normalize(cm.encode_image(pre(Image.open(p).convert("RGB"))[None].to(dev)).float(), dim=-1)[0]
            pos = j["prompt"].split("|")[0].rsplit(":", 1)[0].strip()
            te = F.normalize(cm.encode_text(tok([pos]).to(dev)).float(), dim=-1)[0]
            en = e.cpu().numpy()
            novelty = float(1 - (arch["emb"] @ en).max()) if len(arch["emb"]) else None
            lum_o, lum_s = gray(p, 128) * 255, (gray(j["init"], 128) * 255 if j.get("init") else None)
            m = {**basic_metrics(p), "brightness": round(float(lum_o.mean())),
                 "sketch_brightness": None if lum_s is None else round(float(lum_s.mean())),
                 "sketch_white_pct": None if lum_s is None else round(float((lum_s > 240).mean() * 100), 1),
                 "sketch_survival": survival(j["init"], p),
                 "prompt_match": round(float(e @ te), 3),
                 "script": round(float(e @ t_script - e @ t_plain), 3),
                 "novelty": None if novelty is None else round(novelty, 3), "render_s": timings.get(j["id"])}
            if j.get("parent"):
                pe = F.normalize(cm.encode_image(pre(Image.open(j["parent"]).convert("RGB"))[None].to(dev)).float(), dim=-1)[0]
                m["change_from_parent"] = round(float(1 - e @ pe), 3)
            metrics[j["id"]] = m
            new_emb.append(en)
            new_paths.append(str(p))
    if new_emb:
        np.savez(ARCHIVE, emb=np.concatenate([arch["emb"], np.stack(new_emb)]).astype(np.float32),
                 paths=np.concatenate([arch["paths"], np.array(new_paths, dtype="U300")]))
    (rd / "metrics.json").write_text(json.dumps(metrics, indent=1))
    status = "completed_with_errors" if list(rd.glob("*.error.txt")) else "completed"
    run_manifest.update_manifest(rd, status)
    print(f"[render_round] scored {len(metrics)} images", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Re-render a seed-lab experiment in 2:1 widescreen: same motion, seed policy, prompt and skip, on a canvas two
tiles wide (512x256 from 256 tiles), so the motion and the tiling stay exactly seamless and the noise spans the
whole frame (the two halves diverge instead of repeating). Uses the same short GPU turns as the lab.

    wide_redo.py SEED_LAB_EXP_DIR OUT_DIR [--frames N]
"""
import argparse, json, shutil, subprocess, sys, time
from pathlib import Path

import av
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import seed_lab as sl  # noqa: E402  (sandbox, paths, JOBS_PY, CHUNK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp"); ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=0, help="limit the frame count (0 = same as the original)")
    ap.add_argument("--fps", type=int, default=0)
    a = ap.parse_args()
    src_exp, out = Path(a.exp).resolve(), Path(a.out).resolve()
    (out / "src").mkdir(parents=True, exist_ok=True)
    P = json.loads((src_exp / "params.json").read_text())
    rnd = int(src_exp.parent.name.split("-")[1])
    st_f = src_exp.parent.parent / "state.json"
    hist = json.loads(st_f.read_text())["history"] if st_f.exists() else []
    e = next((x for r in hist if r["round"] == rnd for x in r["experiments"] if x["id"] == src_exp.name), None)
    if e is None:  # round still running: read Inkling's plan directly
        e = next(x for x in sl.parse_plan((src_exp.parent / "plan.md").read_text()) if x["id"] == src_exp.name)
    n = len(P["frames"]) if not a.frames else min(a.frames, len(P["frames"]))
    stride = (int(P["frames"][1][1:5]) - int(P["frames"][0][1:5])) if len(P["frames"]) > 1 else 1
    seconds = max(float(e.get("seconds") or 0), ((n - 1) * stride + 1) / 24.0)
    shutil.copy(src_exp / "src" / "velocity.py", out / "src" / "velocity.py")
    lib = {x["id"].lower(): x for x in sl.library()}
    texture = e["texture"] or lib.get(e["source"].lower(), {}).get("texture")
    refresh = lib.get(e["source"].lower(), {}).get("refresh", 0) if e["source"].lower() in lib else 0
    tex = sl.MOTION / "textures" / f"{texture}.png"
    err = sl.sandbox([str(sl.al.JOBS_PY), "-E", "-s", str(sl.RENDER), "velocity.py", str(tex), str(out / "src"), str(seconds),
                      str(refresh), str(sl.SIZE), "24", "maps", "2"], out / "src", 600)
    if err:
        raise SystemExit("motion render failed: " + err)
    frames = sorted(p.name for p in (out / "src" / "frames").glob("f*.png"))[::stride][:n]
    sched = json.loads((src_exp / "schedule.json").read_text())[:n]
    (out / "schedule.json").write_text(json.dumps(sched))
    (out / "params.json").write_text(json.dumps({**P, "frames": frames, "width": 2 * sl.SIZE}))
    for start in range(0, n, sl.CHUNK):
        want = min(start + sl.CHUNK, n)
        for _ in range(60):  # wait our turn (the lab or a PC render may hold the GPU), then retry until the chunk is done
            if all((out / "result" / f"f{i:04d}.png").exists() for i in range(start, want)):
                break
            while subprocess.run(["pgrep", "-f", "seed_lab.py|motion_lab.py|art_loop.py"], capture_output=True).returncode == 0:
                time.sleep(60)  # a lab talks to Inkling between its GPU turns; a GPU turn here would unload Inkling mid-request
            if not sl.al.wait_turn():
                raise SystemExit("stopped")
            subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", str(sl.WORKER), str(out),
                            str(start), str(want)], cwd=HERE, capture_output=True, text=True)
    got = len(list((out / "result").glob("f*.png")))
    fps = a.fps or e.get("fps", 12)
    c = av.open(str(out / "wide.mp4"), "w")
    st = c.add_stream("libx264", rate=fps); st.width, st.height = 1024, 1024; st.pix_fmt = "yuv420p"; st.options = {"crf": "19"}
    for i in range(got):
        s_im = Image.open(out / "src" / "frames" / frames[i]).convert("RGB")
        r_im = Image.open(out / "result" / f"f{i:04d}.png").convert("RGB")
        im = Image.new("RGB", (512, 512)); im.paste(s_im, (0, 0)); im.paste(r_im, (0, 256))
        for pk in st.encode(av.VideoFrame.from_ndarray(np.asarray(im.resize((1024, 1024), Image.LANCZOS)), format="rgb24")):
            c.mux(pk)
    for pk in st.encode():
        c.mux(pk)
    c.close()
    print(f"[wide] {got}/{n} frames -> {out / 'wide.mp4'}")


if __name__ == "__main__":
    main()

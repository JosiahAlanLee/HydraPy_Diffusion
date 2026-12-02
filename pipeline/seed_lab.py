#!/usr/bin/env python3
"""Seed lab: Inkling plays with seed policies on longer re-diffused motion clips.

Each round Inkling plans 2 experiments. Each takes a motion clip (one of the motion lab's best, or a new velocity
field it writes), a prompt and skip, and a SEED POLICY it writes as code: schedule(i, n) returns, for frame i of n,
a list of (seed, weight) pairs. The frame's noise is the weighted blend of those seeds' white fields (normalised so
it stays white). Optional flow mode makes the noise ride the clip's motion. Frames are re-diffused with the classic
sampler in short GPU turns; Inkling then watches source and result filmstrips and writes what it learned.

    seed_lab.py --rounds 4          stop with: touch ~/clip-diffusion/seed-lab/STOP
"""
import argparse, base64, io, json, os, re, shutil, subprocess, time
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

import art_loop as al

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("SEED_LAB_DIR", HERE / "seed-lab")).expanduser().resolve()
MOTION = HERE / "motion-rd"
RENDER = HERE / "motion_render.py"
WORKER = HERE / "animation/seed_render.py"
al.LOOP = LAB
IDS = ["a", "b"]
SIZE, CHUNK, MAX_FRAMES = 256, 24, 72

SYSTEM = ("You run a seed-policy laboratory for Null Run, an experimental generative art lab. You re-diffuse moving "
          "textures frame by frame with a 2021 CLIP-guided diffusion model, and you compose how the random seeds change "
          "over time. You are playful, inventive, specific and honest about what you see.")

RULES = """How the instrument works:
- Source: a motion clip, either one from the library (by id) or a new one you write as velocity(x, y, t) exactly as in
  the motion lab (numpy; periodic in x and y via sin/cos of 2*pi*(integer*x + integer*y); tiles per second; stream
  functions keep brightness steady).
- Each chosen source frame is re-diffused at skip S (0.45 to 0.8): higher keeps more of the source, lower lets the
  model reinvent more. The prompt steers the material. The output keeps the source frame's overall brightness.
- The seed policy is YOUR CODE: def schedule(i, n) -> list of (seed, weight). Frame i's noise = blend of those seeds'
  noise (weights are renormalised so the blend stays pure noise). Seeds are integers 0..999999. Up to 6 seeds per frame.
  Known behaviours: one fixed seed = calm, detail half-sticks to the screen; a new seed every frame = Deforum boil;
  smoothly swinging between two seeds = breathing between two readings of the material. Everything else is yours:
  ladders, rhythms, random walks through seed space, slow drifts, sudden events, decays, conversations between worlds,
  seeds that depend on the frame in strange ways.
- Flow: yes makes the noise ride the clip's motion (detail travels with the material); no keeps it fixed on screen.
- Frames: up to 72 per experiment, taken every Stride frames (1 to 4) from the 24 fps source, played back at FPS.
  Longer clips show how a policy evolves; that is the point of this session."""

PLAN_FORMAT = """Write exactly 2 experiments, ids a and b, in exactly this format (omit Texture/Seconds/Refresh and the
velocity block when Source is a library id):

### Experiment a
Hypothesis: <what the seed policy should do to the image over time, and why it's interesting>
Source: <library id like R12b, or new>
Texture: <only for new: one texture name>
Seconds: <only for new: 4 to 12>
Refresh: <only for new: 0 or 1-6>
Frames: <24 to 72>
Stride: <1 to 4>
FPS: <6 to 24>
Prompt: <text:weight | negative:-weight ...>
Skip: <0.45 to 0.8>
Flow: <yes or no>
```python
def velocity(x, y, t):   # only for new
    ...
```
```python
def schedule(i, n):
    ...
    return [(seed, weight), ...]
```"""

REVIEW_FORMAT = """Reply in exactly this format:
Observations: <one line per experiment: what the seed policy actually did over time, start to end>
Interest: a=<0-10>, b=<0-10>
Ranking: <ids, best first>
Findings: <what you learned about seed policies; name any new kind you discovered so it can be reused>
Next: <what to try next round>"""


def library():
    st = json.loads((MOTION / "state.json").read_text())
    rows = []
    for r in st["history"]:
        sc = re.search(r"^Interest:\s*(.+)$", r["review"], re.M)
        scores = {k: float(v) for k, v in re.findall(r"\b([a-z])\s*=\s*([0-9.]+)", sc.group(1))} if sc else {}
        for e in r["experiments"]:
            if scores.get(e["id"], 0) >= 7:
                rows.append({"id": f"R{r['round']}{e['id']}", "round": r["round"], "exp": e["id"], "texture": e["texture"],
                             "seconds": e["seconds"], "refresh": e["refresh"], "score": scores[e["id"]],
                             "about": e.get("hypothesis", "")[:160]})
    return sorted(rows, key=lambda x: -x["score"])


def sandbox(cmd, cwd, timeout):
    profile = ('(version 1)(allow default)(deny network*)(deny file-write*)'
               f'(allow file-write* (subpath "{cwd}") (subpath "/private/var/folders") (literal "/dev/null"))')
    r = subprocess.run(["/usr/bin/sandbox-exec", "-p", profile] + cmd, cwd=cwd, capture_output=True, text=True,
                       timeout=timeout, env={"PATH": "/usr/bin:/bin", "HOME": str(cwd), "PYTHONDONTWRITEBYTECODE": "1"})
    return None if r.returncode == 0 else (r.stdout + r.stderr)[-1500:]


def parse_plan(text):
    exps = []
    for block in re.split(r"^#{2,4}\s*Experiment\s+", text, flags=re.M | re.I)[1:]:
        def field(label, default=""):
            m = re.search(rf"^\**{label}:?\**:?\s*(.+)$", block, re.M | re.I)
            return m.group(1).strip().strip("`*\"'") if m else default

        def num(label, lo, hi, default):
            try:
                return min(max(float(re.match(r"[0-9.]+", field(label, str(default))).group(0)), lo), hi)
            except (AttributeError, ValueError):
                return default
        codes = re.findall(r"```(?:python)?\s*\n(.*?)```", block, re.S)
        vel = next((c for c in codes if "def velocity" in c), None)
        sch = next((c for c in codes if "def schedule" in c), None)
        if not sch:
            continue
        exps.append({"hypothesis": field("Hypothesis"), "source": field("Source", "new").split()[0],
                     "texture": (field("Texture").split() or [""])[0], "seconds": num("Seconds", 4, 12, 8),
                     "refresh": num("Refresh", 0, 6, 0), "frames": int(num("Frames", 24, MAX_FRAMES, 48)),
                     "stride": int(num("Stride", 1, 4, 2)), "fps": int(num("FPS", 6, 24, 12)),
                     "prompt": field("Prompt"), "skip": num("Skip", 0.45, 0.8, 0.6),
                     "flow": field("Flow", "no").lower().startswith("y"), "velocity": vel, "schedule": sch})
    for e, i in zip(exps, IDS):
        e["id"] = i
    return exps[:2]


def prepare(rd, e, lib):
    """Render the source clip with material maps, pick frames, run the schedule. Returns an error string or None."""
    exp = rd / e["id"]
    (exp / "src").mkdir(parents=True, exist_ok=True)
    src = next((x for x in lib if x["id"].lower() == e["source"].lower()), None)
    if src:
        shutil.copy(MOTION / f"round-{src['round']:03d}" / src["exp"] / "velocity.py", exp / "src" / "velocity.py")
        e.update(texture=src["texture"], seconds=src["seconds"], refresh=src["refresh"])
    else:
        if not e["velocity"]:
            return "Source is new but there is no velocity block"
        (exp / "src" / "velocity.py").write_text(e["velocity"])
    tex = MOTION / "textures" / f"{e['texture']}.png"
    if not tex.exists():
        return f"unknown texture {e['texture']}"
    need = (e["frames"] - 1) * e["stride"] + 1
    e["seconds"] = max(e["seconds"], need / 24.0)
    err = sandbox([str(al.JOBS_PY), "-E", "-s", str(RENDER), "velocity.py", str(tex), str(exp / "src"), str(e["seconds"]),
                   str(e["refresh"]), str(SIZE), "24", "maps"], exp / "src", 300)
    if err:
        return "motion render failed: " + err
    frames = sorted(p.name for p in (exp / "src" / "frames").glob("f*.png"))[::e["stride"]][:e["frames"]]
    (exp / "schedule.py").write_text(e["schedule"] + "\n\nif __name__ == '__main__':\n    import json, sys\n"
                                     f"    n = {len(frames)}\n    json.dump([[list(p) for p in schedule(i, n)] for i in range(n)], "
                                     "open('schedule.json', 'w'))\n")
    err = sandbox([str(al.JOBS_PY), "-E", "-s", "schedule.py"], exp, 60)
    if err:
        return "schedule failed: " + err
    try:
        sched = json.loads((exp / "schedule.json").read_text())
        assert len(sched) == len(frames)
        for row in sched:
            assert 1 <= len(row) <= 6
            for sd, w in row:
                assert 0 <= int(sd) <= 999999 and np.isfinite(float(w))
            assert sum(float(w) ** 2 for _, w in row) > 1e-8
    except Exception as ex:  # noqa: BLE001
        return f"schedule output invalid: {ex}"
    (exp / "params.json").write_text(json.dumps({"size": SIZE, "prompt": e["prompt"], "skip": e["skip"], "steps": 50,
                                                 "flow": e["flow"], "frames": frames, "cutn_batches": 1}))
    return None


def render(exp, n):
    for start in range(0, n, CHUNK):
        if not al.wait_turn():
            return False
        subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u", str(WORKER), str(exp), str(start),
                        str(start + CHUNK)], cwd=HERE, capture_output=True, text=True)
    return len(list((exp / "result").glob("f*.png"))) == n


def measure_and_media(exp, e):
    P = json.loads((exp / "params.json").read_text())
    S = [np.asarray(Image.open(exp / "src" / "frames" / f).convert("RGB"), np.float32) for f in P["frames"]]
    R = [np.asarray(Image.open(exp / "result" / f"f{i:04d}.png").convert("RGB"), np.float32) for i in range(len(S))]
    ds = [np.abs(S[i] - S[i - 1]).mean(2) for i in range(1, len(S))]
    dr = [np.abs(R[i] - R[i - 1]).mean(2) for i in range(1, len(R))]
    follow = float(np.mean([np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(ds, dr)]))
    g = lambda x: x.mean(2) - x.mean()
    reinvent = float(np.mean([1 - (g(a) * g(b)).sum() / np.sqrt((g(a) ** 2).sum() * (g(b) ** 2).sum()) for a, b in zip(S, R)]))
    m = {"frames": len(R), "result_change_per_frame": round(float(np.mean([d.mean() for d in dr])), 2),
         "source_change_per_frame": round(float(np.mean([d.mean() for d in ds])), 2),
         "follows_source_motion": round(follow, 3), "reinvention_vs_source": round(reinvent, 3),
         "brightness_drift": round(float(np.std([r.mean() for r in R])), 2)}
    c = av.open(str(exp / "side_by_side.mp4"), "w")
    st = c.add_stream("libx264", rate=e["fps"]); st.width, st.height = 2 * SIZE * 2, SIZE * 2
    st.pix_fmt = "yuv420p"; st.options = {"crf": "20"}
    for a, b in zip(S, R):
        im = Image.fromarray(np.concatenate([a, b], 1).astype(np.uint8)).resize((4 * SIZE, 2 * SIZE), Image.LANCZOS)
        for pk in st.encode(av.VideoFrame.from_ndarray(np.asarray(im), format="rgb24")):
            c.mux(pk)
    for pk in st.encode():
        c.mux(pk)
    c.close()
    idx = np.linspace(0, len(R) - 1, 8).round().astype(int)
    return m, [S[i] for i in idx], [R[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    a = ap.parse_args()
    LAB.mkdir(parents=True, exist_ok=True)
    state_f = LAB / "state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {"history": []}
    lib = library()
    lib_txt = "\n".join(f"- {x['id']} ({x['texture']}, {x['seconds']}s, Inkling {x['score']}/10): {x['about']}" for x in lib)
    textures = ", ".join(sorted(p.stem for p in (MOTION / "textures").glob("*.png")))
    for _ in range(a.rounds):
        if not al.wait_turn():
            break
        n = len(state["history"]) + 1
        rd = LAB / f"round-{n:03d}"; rd.mkdir(exist_ok=True)
        goals = (LAB / "GOALS.md").read_text()
        notebook = (LAB / "NOTEBOOK.md").read_text()[-6000:] if (LAB / "NOTEBOOK.md").exists() else "(empty)"
        last = state["history"][-1] if state["history"] else None
        last_txt = ("Last round:\n" + "\n".join(f"- {e['id']}: source {e['source']}, {e['frames']} frames, flow {e['flow']} | "
                                                f"{e['hypothesis']} | metrics {json.dumps(last['metrics'].get(e['id'], 'failed'))}"
                                                for e in last["experiments"]) + "\nYour review:\n" + last["review"]) if last else "First round."
        al.log(f"seed round {n}: Inkling is planning")
        plan = al.inkling([{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": f"{goals}\n\n{RULES}\n\nMotion library:\n{lib_txt}\n\nTextures for new "
                                                       f"motion: {textures}\n\nNotebook:\n{notebook}\n\n{last_txt}\n\n{PLAN_FORMAT}"}])
        (rd / "plan.md").write_text(plan)
        exps = parse_plan(plan)
        metrics, rows, errors = {}, [], {}
        for e in exps:
            err = prepare(rd, e, lib)
            if err:
                errors[e["id"]] = err; al.log(f"seed round {n} {e['id']}: {err[:200]}"); continue
            al.log(f"seed round {n} {e['id']}: re-diffusing {e['frames']} frames, flow {e['flow']}")
            if not render(rd / e["id"], e["frames"]):
                errors[e["id"]] = "render incomplete"; continue
            m, s8, r8 = measure_and_media(rd / e["id"], e)
            metrics[e["id"]] = m
            rows.append((f"{e['id']}: source {e['source']} (top) vs re-diffused (bottom), flow {e['flow']}", s8, r8))
        (rd / "metrics.json").write_text(json.dumps(metrics, indent=1)); (rd / "errors.json").write_text(json.dumps(errors, indent=1))
        review = "Nothing rendered: " + json.dumps(errors)[:800]
        if rows:
            t = 150
            sheet = Image.new("RGB", (8 * t, len(rows) * (2 * t + 16)), (14, 14, 14)); d = ImageDraw.Draw(sheet)
            for k, (label, s8, r8) in enumerate(rows):
                y = k * (2 * t + 16); d.text((4, y + 2), label, fill=(235, 235, 235))
                for j in range(8):
                    sheet.paste(Image.fromarray(s8[j].astype(np.uint8)).resize((t, t)), (j * t, y + 16))
                    sheet.paste(Image.fromarray(r8[j].astype(np.uint8)).resize((t, t)), (j * t, y + 16 + t))
            sheet.save(rd / "filmstrips.jpg", quality=88)
            buf = io.BytesIO(); sheet.save(buf, "JPEG", quality=85)
            desc = "\n".join(f"- {e['id']}: {e['hypothesis']} | source {e['source']}, {e['frames']} frames at stride "
                             f"{e['stride']}, flow {e['flow']}, skip {e['skip']} | metrics: "
                             f"{json.dumps(metrics.get(e['id'], 'failed: ' + str(errors.get(e['id']))[:300]))}" for e in exps)
            al.log(f"seed round {n}: Inkling is watching")
            review = al.inkling([{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
                {"type": "text", "text": f"{goals}\n\nRound {n}. For each experiment, the top row is the source clip and the "
                 f"bottom row the re-diffused result, 8 frames from start (left) to end (right). Judge what you SEE first; "
                 f"numbers only explain it.\n{desc}\n\nMetric notes: change per frame is mean 8-bit change; follows_source_"
                 f"motion is how much the result changes where the source changes (1 = only there); reinvention_vs_source: "
                 f"0 = same image, 1 = unrelated.\n\n{REVIEW_FORMAT}"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}]}],
                max_tokens=8000)
        (rd / "review.md").write_text(review)
        fm = re.search(r"^Findings:\s*(.+?)(?=^Next:|\Z)", review, re.M | re.S)
        with open(LAB / "NOTEBOOK.md", "a") as nb:
            nb.write(f"\n## Round {n}\n{fm.group(1).strip() if fm else review[:800]}\n")
        state["history"].append({"round": n, "experiments": [{k: e[k] for k in ("id", "source", "texture", "frames", "stride",
                                 "fps", "prompt", "skip", "flow", "hypothesis")} for e in exps], "metrics": metrics, "review": review})
        state_f.write_text(json.dumps(state, indent=1))
        al.log(f"seed round {n} done: {len(rows)} rendered")


if __name__ == "__main__":
    main()

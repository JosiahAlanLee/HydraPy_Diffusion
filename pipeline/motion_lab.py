#!/usr/bin/env python3
"""Motion lab: Inkling directs non-looping animations of finished diffusion textures.

Each round:
  1. Inkling reads motion/GOALS.md, its notebook and last round's results, and writes 3 experiments: a texture from
     the library, a duration, an optional refresh period, and a Python velocity field velocity(x, y, t).
  2. Each runs sandboxed (no network, writes only in its own folder) through motion_render.py: the field is
     integrated into a material map that moves the texture. Frames can't pulse in brightness or contrast.
  3. The lab measures each one (activity, stretch, transformation, seams, drift) and makes a filmstrip and an MP4.
  4. Inkling watches the filmstrips, ranks them and writes what it learned.
CPU only, apart from Inkling's own thinking; it yields to queue jobs and GPU renders like the art lab.

    motion_lab.py --rounds 3          or     motion_lab.py --until 12:00
Stop with: touch ~/clip-diffusion/motion/STOP
"""
import argparse, base64, datetime as dt, io, json, os, random, re, subprocess, time
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

import art_loop as al

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("MOTION_LAB_DIR", HERE / "motion")).expanduser().resolve()
TEX = LAB / "textures"
RENDER = HERE / "motion_render.py"
al.LOOP = LAB  # art_loop's busy check looks for LAB/STOP
IDS = ["a", "b", "c"]
SIZE, FPS = 256, 24

SYSTEM = ("You direct an experimental animation lab for Null Run, a game that is really a generative art lab. You make "
          "motion, not pictures: each experiment moves an existing seamless diffusion texture by a velocity field you "
          "write. You are inventive, specific and honest about what you see.")

RULES = """How the instrument works:
- You write a Python function velocity(x, y, t) using numpy only. x and y are arrays of screen positions in tile units
  [0, 1); t is time in seconds. Return (vx, vy) in tiles per second (arrays, or scalars). The renderer integrates it:
  material at x now came from x - v*dt, so motion accumulates. It is not a loop; nothing has to repeat.
- The texture tiles, so the field must too: build it from sin/cos of 2*pi*(integer*x + integer*y) plus anything that
  depends only on t. Never use raw x or y outside sin/cos, and avoid abs/floor/mod of position unless you want a tear.
- Useful speeds: 0.02 to 0.4 tiles per second. Above about 0.5 it smears.
- Stretch is only a description, never a goal: the lab reports it (1 = rigid; 10 = long filaments) so you can explain
  what you saw. Long filaments can be the most beautiful thing in a clip; so can a rigid crawl. Don't steer toward a
  number. Refresh (seconds, 0 = off) renews the material by blending two copies that reset half a period apart, with no
  change in contrast; use it when you want the material to keep renewing itself.
- Brightness: frames are only ever the texture moved, so brightness can only drift if the flow COMPRESSES material
  (piles bright or dark regions together; a velocity with divergence). Correction to round 1's rules, which said it
  couldn't change at all: experiment c's peristaltic wave did exactly that (drift 4.56). To keep brightness steady,
  build the motion from a stream function psi(x, y, t) and return vx = d(psi)/dy, vy = -d(psi)/dx (differentiate
  by hand; for psi = A*sin(2*pi*(m*x + n*y) + phase): vx = 2*pi*n*A*cos(...), vy = -2*pi*m*A*cos(...)). That flow
  is area-preserving: no brightness drift, no shocks. Add compressible parts only on purpose.
- Life has to come from the motion, not from light.
- Ideas, not rules: vortices that wander, merge or split; shear layers that roll up; peristalsis; crawling; tearing
  along a line; slow accelerations; one-time events at a chosen second; incommensurate frequencies so it never repeats;
  fields that respond to their own history through t; several scales at once."""

PLAN_FORMAT = """Write exactly 3 experiments with ids a, b, c. Experiment c is the wild one: something you have never tried, a
risk that might fail spectacularly (a different kind of field, an event, a structure, a scale, a rhythm). Use the
textures assigned below, one per experiment. Exactly this format:

### Experiment a
Hypothesis: <what you expect to see and why it will be interesting>
Texture: <one name from the library>
Seconds: <4 to 10>
Refresh: <0, or a period in seconds from 1 to 6>
```python
import numpy as np
def velocity(x, y, t):
    ...
    return vx, vy
```"""

REVIEW_FORMAT = """Reply in exactly this format:
Observations: <one line per experiment: what actually happens on screen, frame by frame>
Interest: a=<0-10>, b=<0-10>, c=<0-10>
Ranking: <ids, best first>
Findings: <what you learned about motion on these textures; be specific and honest>
Next: <what to try next round>"""


def parse_plan(text):
    exps = []
    for block in re.split(r"^#{2,4}\s*Experiment\s+", text, flags=re.M | re.I)[1:]:
        code = re.search(r"```(?:python)?\s*\n(.*?)```", block, re.S)
        if not code:
            continue

        def field(label, default=""):
            m = re.search(rf"^\**{label}:?\**:?\s*(.+)$", block, re.M | re.I)
            return m.group(1).strip().strip("`*\"'") if m else default

        def num(label, lo, hi, default):
            try:
                return min(max(float(re.match(r"[0-9.]+", field(label, str(default))).group(0)), lo), hi)
            except (AttributeError, ValueError):
                return default
        exps.append({"hypothesis": field("Hypothesis"), "texture": field("Texture").split()[0] if field("Texture") else "",
                     "seconds": num("Seconds", 4, 10, 8), "refresh": num("Refresh", 0, 6, 0), "code": code.group(1)})
    for e, i in zip(exps, IDS):
        e["id"] = i
    return exps[:3]


def run_one(rd, e):
    out = rd / e["id"]
    out.mkdir(exist_ok=True)
    prog = out / "velocity.py"
    prog.write_text(e["code"])
    names = {p.stem for p in TEX.glob("*.png")}
    tex = e["texture"] if e["texture"] in names else sorted(names)[0]
    e["texture"] = tex
    profile = ('(version 1)(allow default)(deny network*)(deny file-write*)'
               f'(allow file-write* (subpath "{out}") (subpath "/private/var/folders") (literal "/dev/null"))')
    try:
        r = subprocess.run(["/usr/bin/sandbox-exec", "-p", profile, str(al.JOBS_PY), "-E", "-s", str(RENDER), str(prog),
                            str(TEX / f"{tex}.png"), str(out), str(e["seconds"]), str(e["refresh"]), str(SIZE), str(FPS)],
                           cwd=out, capture_output=True, text=True, timeout=300,
                           env={"PATH": "/usr/bin:/bin", "HOME": str(out), "PYTHONDONTWRITEBYTECODE": "1"})
        if r.returncode:
            return (r.stdout + r.stderr)[-1500:]
    except subprocess.TimeoutExpired:
        return "timed out after 300 s (the velocity function is too slow; vectorise it with numpy)"
    return None if (out / "render_stats.json").exists() else "the renderer wrote no frames"


def measure(out):
    paths = sorted((out / "frames").glob("f*.png"))
    F = [np.asarray(Image.open(p).convert("RGB"), np.float32) for p in paths]
    g = [f.mean(2) for f in F]
    act = [float(np.abs(F[i] - F[i - 1]).mean()) for i in range(1, len(F))]
    c0, c1 = g[0] - g[0].mean(), g[-1] - g[-1].mean()
    last = g[-1]
    seam = max(np.abs(last[:, 0] - last[:, -1]).mean() / max(np.abs(np.diff(last, axis=1)).mean(), 1e-3),
               np.abs(last[0] - last[-1]).mean() / max(np.abs(np.diff(last, axis=0)).mean(), 1e-3))
    st = json.loads((out / "render_stats.json").read_text())
    n = len(st["stretch_p95"])
    return {"frames": len(F), "activity_per_frame": round(float(np.mean(act)), 2),
            "activity_trend": [round(float(np.mean(act[i:i + max(1, len(act) // 4)])), 2) for i in range(0, len(act), max(1, len(act) // 4))][:4],
            "transformation_first_to_last": round(float(1 - (c0 * c1).sum() / np.sqrt((c0 ** 2).sum() * (c1 ** 2).sum())), 3),
            "stretch_p95_at_start_mid_end": [st["stretch_p95"][min(1, n - 1)], st["stretch_p95"][n // 2], st["stretch_p95"][-1]],
            "speed_px_per_frame_mean": round(float(np.mean(st["speed_px_per_frame"])), 2),
            "seam_last_frame": round(float(seam), 2),
            "brightness_drift": round(float(np.std([f.mean() for f in F])), 2)}


def media(out):
    paths = sorted((out / "frames").glob("f*.png"))
    c = av.open(str(out / "motion.mp4"), "w")
    s = c.add_stream("libx264", rate=FPS); s.width = s.height = SIZE; s.pix_fmt = "yuv420p"; s.options = {"crf": "18"}
    for p in paths:
        for pk in s.encode(av.VideoFrame.from_ndarray(np.asarray(Image.open(p).convert("RGB")), format="rgb24")):
            c.mux(pk)
    for pk in s.encode():
        c.mux(pk)
    c.close()
    idx = np.linspace(0, len(paths) - 1, 8).round().astype(int)
    return [paths[i] for i in idx]


def filmstrips(rd, rows):
    t = 150
    sheet = Image.new("RGB", (8 * t, len(rows) * (t + 16)), (16, 16, 16))
    d = ImageDraw.Draw(sheet)
    for r, (label, frames) in enumerate(rows):
        y = r * (t + 16)
        d.text((4, y + 2), label, fill=(235, 235, 235))
        for j, p in enumerate(frames):
            sheet.paste(Image.open(p).convert("RGB").resize((t, t), Image.LANCZOS), (j * t, y + 16))
    sheet.save(rd / "filmstrips.jpg", quality=88)
    buf = io.BytesIO(); sheet.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--until", default="")
    a = ap.parse_args()
    state_f = LAB / "state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {"history": []}
    done = 0
    while True:
        if a.rounds and done >= a.rounds:
            break
        if a.until and dt.datetime.now().strftime("%H:%M") >= a.until:
            break
        if not al.wait_turn():
            break
        n = len(state["history"]) + 1
        rd = LAB / f"round-{n:03d}"; rd.mkdir(parents=True, exist_ok=True)
        goals = (LAB / "GOALS.md").read_text()
        notebook = (LAB / "NOTEBOOK.md").read_text()[-6000:] if (LAB / "NOTEBOOK.md").exists() else "(empty)"
        names = sorted(p.stem for p in TEX.glob("*.png"))
        used = {t: 0 for t in names}
        for r in state["history"]:
            for e in r["experiments"]:
                used[e["texture"]] = used.get(e["texture"], 0) + 1
        pool = sorted(names, key=lambda t: (used.get(t, 0), random.random()))
        assigned = dict(zip(IDS, pool[:3]))
        library = (", ".join(names) + "\n\nThis round's textures (required): "
                   + ", ".join(f"{i} uses {t}" for i, t in assigned.items()))
        last = state["history"][-1] if state["history"] else None
        last_txt = ("Last round:\n" + "\n".join(f"- {e['id']}: {e['texture']}, {e['seconds']}s, refresh {e['refresh']} | "
                                                f"{e.get('hypothesis', '')} | metrics {json.dumps(last['metrics'].get(e['id'], 'failed'))}"
                                                for e in last["experiments"]) + "\nYour review:\n" + last["review"]) if last else "First round."
        al.log(f"motion round {n}: Inkling is planning")
        plan = al.inkling([{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": f"{goals}\n\n{RULES}\n\nTexture library: {library}\n\n"
                                                       f"Notebook so far:\n{notebook}\n\n{last_txt}\n\n{PLAN_FORMAT}"}])
        (rd / "plan.md").write_text(plan)
        exps = parse_plan(plan)
        for e in exps:
            e["texture"] = assigned.get(e["id"], e["texture"])
        errors = {e["id"]: run_one(rd, e) for e in exps}
        bad = [e for e in exps if errors[e["id"]]]
        if bad:  # one repair attempt for programs that failed
            al.log(f"motion round {n}: {len(bad)} failed, asking for fixes")
            fix = al.inkling([{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": RULES + "\n\nThese velocity programs failed. Rewrite only them, "
                               "same format and ids:\n\n" + "\n\n".join(f"### Experiment {e['id']}\nHypothesis: {e['hypothesis']}\n"
                               f"Texture: {e['texture']}\nSeconds: {e['seconds']}\nRefresh: {e['refresh']}\n```python\n{e['code']}```\n"
                               f"Error:\n{errors[e['id']]}" for e in bad) + "\n\n" + PLAN_FORMAT}])
            (rd / "plan-fix.md").write_text(fix)
            for f in parse_plan(fix):
                for e in bad:
                    if e["id"] == f.get("id") or (len(bad) == 1):
                        e.update({k: f[k] for k in ("code", "texture", "seconds", "refresh")})
                        errors[e["id"]] = run_one(rd, e)
                        break
        metrics, rows = {}, []
        for e in exps:
            if errors[e["id"]]:
                continue
            metrics[e["id"]] = measure(rd / e["id"])
            rows.append((f"{e['id']}: {e['texture']}, {e['seconds']}s, refresh {e['refresh']}  (8 frames, start to end)",
                         media(rd / e["id"])))
        (rd / "metrics.json").write_text(json.dumps(metrics, indent=1))
        (rd / "errors.json").write_text(json.dumps(errors, indent=1))
        review = "No experiment rendered."
        if rows:
            sheet = filmstrips(rd, rows)
            al.log(f"motion round {n}: Inkling is watching")
            desc = "\n".join(f"- {e['id']}: {e['hypothesis']} | texture {e['texture']}, {e['seconds']}s, refresh {e['refresh']} | "
                             f"metrics: {json.dumps(metrics.get(e['id'], 'failed: ' + str(errors[e['id']])[:300]))}" for e in exps)
            review = al.inkling([{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
                {"type": "text", "text": f"{goals}\n\nRound {n}. Each row of the image is one experiment: 8 frames "
                 f"from start (left) to end (right). Look at the filmstrips first and judge what you SEE: is it alive, "
                 f"strange, beautiful, never-seen? Score by that. Use the numbers only to explain what you saw, never "
                 f"as the score.\n{desc}\n\nMetric notes: activity = mean change per frame (8-bit); "
                 "transformation = how different the last frame is from the first (0 same, 1 unrelated); stretch 1 = "
                 "rigid, 10+ = long filaments; seam above about 1.5 means the field broke the tiling.\n\n" + REVIEW_FORMAT},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + sheet}}]}], max_tokens=8000)
        (rd / "review.md").write_text(review)
        with open(LAB / "NOTEBOOK.md", "a") as nb:
            fm = re.search(r"^Findings:\s*(.+?)(?=^Next:|\Z)", review, re.M | re.S)
            nb.write(f"\n## Round {n}\n{fm.group(1).strip() if fm else review[:800]}\n")
        state["history"].append({"round": n, "experiments": [{k: e[k] for k in ("id", "texture", "seconds", "refresh", "hypothesis")}
                                                              for e in exps], "metrics": metrics, "review": review})
        state_f.write_text(json.dumps(state, indent=1))
        al.log(f"motion round {n} done: {len(rows)} rendered")
        done += 1


if __name__ == "__main__":
    main()

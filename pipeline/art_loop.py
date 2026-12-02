#!/usr/bin/env python3
"""Overnight art lab. Each round:
  1. Inkling reads loop/GOALS.md and its own NOTEBOOK.md, then writes N experiments: a small tileable sketch
     program, a diffusion prompt, settings and the emergent property it is testing.
  2. The sketch programs run sandboxed (no network, writes only inside the round folder).
  3. GPU turn (gpu_turn.sh: queue held, Inkling unloaded, render lock taken): the classic 2021 sampler renders
     each sketch as a seamless 512 texture, plus one feedback image (the lineage's latest image fed back at
     "0.45 strength": 45% re-noised, 55% kept). Then every image is scored.
  4. Inkling looks at a contact sheet and the scores, ranks the round, notes what emerged, and decides the lineage.
  5. loop/index.html is rebuilt so the whole night can be browsed.

    art_loop.py [--rounds 40] [--until 07:30] [--per-round 3] [--steps 250]
    Stop at any time: touch ~/clip-diffusion/loop/STOP   (the current round finishes first)

Yields the GPU: waits while an Inkling queue job runs, a Null Run job folder is waiting, or a render holds the lock.
"""
import argparse, base64, datetime as dt, fcntl, html, io, json, os, random, re, subprocess, time, urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
LOOP = Path(os.environ.get("ART_LOOP_DIR", HERE / "loop")).expanduser().resolve()
OMLX = "http://127.0.0.1:11434"
MODEL = "Inkling-2-Mini-oQ4e-mtp"
JOBS_PY = Path.home() / "inkling-search/jobs/.venv/bin/python"   # numpy + Pillow, used for sketch programs
AGENT_JOBS = Path.home() / "agent-jobs"
STATE, NOTEBOOK = LOOP / "state.json", LOOP / "NOTEBOOK.md"
FEEDBACK_SKIP = 0.55   # "0.45 strength": re-noise 45%, keep 55%
MAX_GENERATIONS = 10

SYSTEM = ("You run an overnight experimental art lab on a Mac. You work through two instruments: generative sketches "
          "you write as small Python programs, and a 2021-style CLIP-guided diffusion model (OpenAI's 512px "
          "unconditional ImageNet diffusion, steered by CLIP ViT-B/32 and ViT-B/16 toward a text prompt). The diffusion "
          "starts from your sketch, keeps part of it, and grows material and texture from the prompt. Every image is a "
          "seamless tiling texture. Be specific and honest: say what you actually see, including failures.")

RULES = """Sketch programs:
- Python 3 using only numpy, PIL, math and random. Write a 256x256 RGB PNG to the path given in sys.argv[1]. No other
  files, no network, finish in under 30 seconds, under 60 lines.
- It must tile seamlessly: periodic functions with whole-number frequencies over the 256 canvas, modulo arithmetic,
  wrap-around distances (min(d, 256 - d)).
- Grey or muted colour is fine: the diffusion supplies material and colour. Structure is what you control.
Diffusion settings:
- Prompt: "what you want:1.0 | what to avoid:-0.3" (pipe-separated, weights optional). Describe material, surface and
  mood; end the positive part with "seamless tiling texture, flat orthographic". No text or letters.
- Clip scale 2000-15000 (default 5000; higher = the prompt dominates). Skip 0.30-0.70 (default 0.45; higher = more of
  the sketch survives).
The feedback image is rendered automatically every round; do not spend an experiment on it. Every experiment needs a
new sketch program. Sketches whose edges don't wrap are sent back to you."""

PLAN_FORMAT = """Write exactly {n} experiments with ids {ids}, in exactly this format:

### Experiment <id>
Hypothesis: <one sentence: the emergent property you are testing>
Prompt: <prompt>
Clip scale: <number>
Skip: <number>
```python
<program>
```"""

REVIEW_FORMAT = """Reply in exactly this format:

Observations:
- <id>: <what came from the sketch, what the diffusion invented, and anything neither had alone>
Interest: <id>=<1-10>, <id>=<1-10>, ...
Ranking: <ids, most interesting first>
Emergent findings: <what you learned this round, or "none">
Lineage: continue | restart <id> | stop
Next: <what to try next round, and why>"""


def log(msg):
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def busy_reason():
    if (LOOP / "STOP").exists():
        return "stop"
    if subprocess.run(["pgrep", "-f", "run_job.py"], capture_output=True).returncode == 0:
        return "an Inkling queue job is running"
    waiting = [d.name for d in AGENT_JOBS.glob("inkling-*") if (d / "BRIEF.md").exists() and not (d / "STATUS.json").exists()]
    if waiting:
        return f"Null Run job waiting ({waiting[0]})"
    fresh = time.time() - 12 * 3600
    for d in list(AGENT_JOBS.glob("render-*")) + list(AGENT_JOBS.glob("hydra-*")):
        if d.is_dir() and d.stat().st_mtime > fresh and not any(
                (d / m).exists() for m in ("DONE", "FAILED", "RUNNING.json", "render.log", "hydra.log", "checks")):
            return f"a PC render is waiting ({d.name})"
    try:
        cutoff = (dt.datetime.now() - dt.timedelta(minutes=45)).strftime("%Y-%m-%d %H:%M:%S")
        for line in (AGENT_JOBS / "gate.log").read_text().splitlines()[-200:]:
            if line[:19] >= cutoff and " REFUSED " in line and ("'render" in line or "'hydra" in line):
                return "the gate refused a PC render in the last 45 minutes; giving the PC the GPU"
    except OSError:
        pass
    try:
        with open(AGENT_JOBS / ".render.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_UN)
    except BlockingIOError:
        return "a render holds the GPU lock"
    return None


def wait_turn():
    said = None
    while True:
        r = busy_reason()
        if r is None:
            return True
        if r == "stop":
            log("STOP file found; ending")
            return False
        if r != said:
            log(f"yielding the GPU: {r}")
            said = r
        time.sleep(60)


def inkling(messages, max_tokens=14000):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "reasoning_effort": 0.6,
            "thinking_budget": 6000, "stream": False}
    req = urllib.request.Request(f"{OMLX}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["choices"][0]["message"].get("content") or ""


def parse_plan(text, ids):
    exps = []
    for block in re.split(r"^#{2,4}\s*Experiment\s+", text, flags=re.M | re.I)[1:]:
        code = re.search(r"```(?:python)?\s*\n(.*?)```", block, re.S)
        prompt = re.search(r"^\**Prompt:?\**:?\s*(.+)$", block, re.M | re.I)
        if not (code and prompt):
            continue

        def num(label, lo, hi, default):
            m = re.search(rf"^\**{label}:?\**:?\s*([0-9.]+)", block, re.M | re.I)
            try:
                return min(max(float(m.group(1)), lo), hi) if m else default
            except ValueError:
                return default

        hyp = re.search(r"^\**Hypothesis:?\**:?\s*(.+)$", block, re.M | re.I)
        exps.append({"hypothesis": hyp.group(1).strip() if hyp else "", "prompt": prompt.group(1).strip().strip('"`'),
                     "clip_scale": num("Clip scale", 2000, 15000, 5000), "skip": num("Skip", 0.3, 0.7, 0.45),
                     "code": code.group(1)})
    for e, i in zip(exps, ids):
        e["id"] = i
    return exps[:len(ids)]


def run_sketch(rd, e):
    src, png = rd / f"{e['id']}_sketch.py", rd / f"{e['id']}_sketch.png"
    src.write_text(e["code"])
    png.unlink(missing_ok=True)
    profile = ('(version 1)(allow default)(deny network*)(deny file-write*)'
               f'(allow file-write* (subpath "{rd}") (subpath "/private/var/folders") (literal "/dev/null"))')
    try:
        r = subprocess.run(["/usr/bin/sandbox-exec", "-p", profile, str(JOBS_PY), "-E", "-s", str(src), str(png)],
                           cwd=rd, capture_output=True, text=True, timeout=60,
                           env={"PATH": "/usr/bin:/bin", "HOME": str(rd), "PYTHONDONTWRITEBYTECODE": "1"})
        err = (r.stdout + r.stderr)[-1500:] if r.returncode else ""
    except subprocess.TimeoutExpired:
        err = "timed out after 60 s"
    if not png.exists():
        return err or "the program ran but wrote no PNG"
    try:
        im = Image.open(png).convert("RGB")
        if im.size != (256, 256):
            im = im.resize((256, 256), Image.LANCZOS)
        im.save(png)
    except Exception as ex:  # noqa: BLE001
        return f"unreadable PNG: {ex}"
    a = np.asarray(im, np.float32)
    detail = np.abs(np.diff(a, axis=1)).mean()
    seam = (np.abs(a[:, 0] - a[:, -1]).mean() + np.abs(a[0] - a[-1]).mean()) / 2
    if seam > 1.5 * max(detail, 1.0):
        return (f"the sketch does not tile: the step across its wrap-around edges is {seam / max(detail, 1.0):.1f}x the "
                "average step inside it. Use whole-number frequencies over 256, modulo, and wrap-around distances so "
                "column 255 continues into column 0 and row 255 into row 0.")
    return None


def contact_sheet(rd, rows):
    """rows: [(label, left_png, right_png)]: left 256, right 256, then the right image tiled 2x2 at 256."""
    w, h = 256 * 3, 272
    sheet = Image.new("RGB", (w, h * len(rows)), (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    for k, (label, left, right) in enumerate(rows):
        y = k * h
        for col, p in enumerate((left, right)):
            if p and Path(p).exists():
                sheet.paste(Image.open(p).convert("RGB").resize((256, 256), Image.LANCZOS), (col * 256, y + 16))
        if right and Path(right).exists():
            im = Image.open(right).convert("RGB").resize((128, 128), Image.LANCZOS)
            for dx in (0, 128):
                for dy in (0, 128):
                    sheet.paste(im, (512 + dx, y + 16 + dy))
        d.text((4, y + 2), label, fill=(255, 255, 255))
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=85)
    sheet.save(rd / "contact.jpg", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"round": 0, "lineage": None, "history": []}


def notebook_tail(chars=6000):
    return NOTEBOOK.read_text()[-chars:] if NOTEBOOK.exists() else "(empty: this is the first round)"


def last_round_summary(state):
    if not state["history"]:
        return "(no previous round)"
    last = state["history"][-1]
    lines = [f"Round {last['round']}:"]
    for e in last["experiments"]:
        lines.append(f"- {e['id']}: {e.get('hypothesis', '')} | prompt: {e['prompt']} | clip {e['clip_scale']}, "
                     f"skip {e['skip']} | metrics {json.dumps(last['metrics'].get(e['id'], {}))}")
    return "\n".join(lines)


def build_gallery(state):
    parts = ["<!doctype html><meta charset=utf-8><title>Art lab</title><style>body{background:#151515;color:#ddd;"
             "font:14px system-ui;margin:16px}img{width:256px;height:256px;margin:2px}.r{border-top:1px solid #444;"
             "padding:12px 0}pre{white-space:pre-wrap;color:#bbb}.m{color:#8a8;font-size:12px}</style>",
             "<h1>Art lab</h1><p>Newest round first. Left: sketch. Right: diffusion texture. "
             "Feedback rows: parent then child.</p>"]
    lin = state.get("lineage")
    if lin:
        parts.append("<h2>Current lineage</h2><div>" + "".join(
            f"<img src='{html.escape(str(Path(p).relative_to(LOOP)))}' title='gen {i}'>"
            for i, p in enumerate(lin["history"])) + "</div>")
    for r in reversed(state["history"]):
        parts.append(f"<div class=r><h2>Round {r['round']} <span class=m>{r['when']}</span></h2>")
        for e in r["experiments"]:
            rel = f"round-{r['round']:03d}"
            m = r["metrics"].get(e["id"], {})
            left = e.get("init_rel") or f"{rel}/{e['id']}_sketch.png"
            parts.append(f"<div><b>{e['id']}</b> {html.escape(e.get('hypothesis', ''))}<br>"
                         f"<img src='{left}'><img src='{rel}/{e['id']}.png'>"
                         f"<div class=m>{html.escape(e['prompt'])} | clip {e['clip_scale']} skip {e['skip']} | "
                         f"{html.escape(json.dumps(m))}</div></div>")
        parts.append(f"<pre>{html.escape(r.get('review', ''))}</pre></div>")
    (LOOP / "index.html").write_text("\n".join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--until", help="stop starting new rounds after this time, HH:MM")
    ap.add_argument("--per-round", type=int, default=3)
    ap.add_argument("--steps", type=int, default=250, help="must divide 1000: 125, 200, 250")
    a = ap.parse_args()
    deadline = None
    if a.until:
        hh, mm = map(int, a.until.split(":"))
        now = dt.datetime.now()
        deadline = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if deadline <= now:
            deadline += dt.timedelta(days=1)
    LOOP.mkdir(exist_ok=True)
    state = load_state()
    for _ in range(a.rounds):
        if deadline and dt.datetime.now() >= deadline:
            log("deadline reached")
            break
        if not wait_turn():
            break
        state["round"] += 1
        rn = state["round"]
        rd = LOOP / f"round-{rn:03d}"
        rd.mkdir(exist_ok=True)
        ids = [chr(ord("a") + i) for i in range(a.per_round)]
        lin = state.get("lineage")
        lin_txt = (f"Feedback lineage: generation {lin['generation']} of a chain started from {lin['origin_label']}, "
                   f"prompt '{lin['prompt']}'. This round its latest image is fed back once more." if lin else
                   "No feedback lineage yet: after this round, choose one result to start it.")
        # 1. plan
        goals = (LOOP / "GOALS.md").read_text()
        plan_msg = (f"{goals}\n\n## Your notebook so far (most recent last)\n{notebook_tail()}\n\n"
                    f"## Last round\n{last_round_summary(state)}\n\n{lin_txt}\n\n{RULES}\n\n"
                    + PLAN_FORMAT.format(n=a.per_round, ids=", ".join(ids)))
        log(f"round {rn}: Inkling is planning {a.per_round} experiments")
        plan = inkling([{"role": "system", "content": SYSTEM}, {"role": "user", "content": plan_msg}])
        (rd / "plan.md").write_text(plan)
        exps = parse_plan(plan, ids)
        if not exps:
            log("plan had no usable experiments; asking once more for the exact format")
            plan = inkling([{"role": "system", "content": SYSTEM}, {"role": "user", "content": plan_msg},
                            {"role": "assistant", "content": plan},
                            {"role": "user", "content": "That did not follow the format. "
                             + PLAN_FORMAT.format(n=a.per_round, ids=", ".join(ids))}])
            (rd / "plan-retry.md").write_text(plan)
            exps = parse_plan(plan, ids)
        # 2. sketches (one repair attempt for failures)
        errors = {e["id"]: run_sketch(rd, e) for e in exps}
        failed = {k: v for k, v in errors.items() if v}
        if failed:
            log(f"sketch errors in {', '.join(failed)}; asking Inkling to fix them once")
            fix = inkling([{"role": "system", "content": SYSTEM}, {"role": "user", "content": plan_msg},
                           {"role": "assistant", "content": plan},
                           {"role": "user", "content": "These sketch programs failed:\n" + "\n".join(
                               f"{k}: {v}" for k, v in failed.items()) + "\n\nRewrite only those experiments, same format."}])
            (rd / "plan-fix.md").write_text(fix)
            for f in parse_plan(fix, list(failed)):
                for k, e in enumerate(exps):
                    if e["id"] == f["id"]:
                        exps[k] = f
                        errors[f["id"]] = run_sketch(rd, f)
        (rd / "sketch-errors.json").write_text(json.dumps(errors, indent=1))
        exps = [e for e in exps if not errors.get(e["id"])]
        jobs = [{"id": e["id"], "init": str(rd / f"{e['id']}_sketch.png"), "prompt": e["prompt"],
                 "clip_scale": e["clip_scale"], "skip": e["skip"], "seed": random.randrange(1 << 31), "steps": a.steps}
                for e in exps]
        if lin and lin["generation"] < MAX_GENERATIONS:
            jobs.append({"id": "fb", "init": lin["current"], "prompt": lin["prompt"], "clip_scale": lin["clip_scale"],
                         "skip": FEEDBACK_SKIP, "seed": random.randrange(1 << 31), "steps": a.steps,
                         "parent": lin["current"]})
        if not jobs:
            log("nothing to render this round")
            state["history"].append({"round": rn, "when": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "experiments": [],
                                     "metrics": {}, "review": "No usable experiments: " + json.dumps(errors)})
            STATE.write_text(json.dumps(state, indent=1))
            continue
        (rd / "jobs.json").write_text(json.dumps(jobs, indent=1))
        # 3. GPU turn
        if not wait_turn():
            break
        log(f"round {rn}: rendering {len(jobs)} images, one GPU turn each")
        turn = [str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), str(HERE / "render_round.py"), str(rd)]
        stopping = False
        for j in jobs:
            if not wait_turn():
                stopping = True
                break
            subprocess.run(turn + ["--only", j["id"]], cwd=HERE)
        if stopping or not wait_turn():
            break
        subprocess.run(turn + ["--score"], cwd=HERE)
        metrics = json.loads((rd / "metrics.json").read_text()) if (rd / "metrics.json").exists() else {}
        # 4. review
        rows = [(f"{e['id']}: sketch | result | result tiled 2x2", str(rd / f"{e['id']}_sketch.png"), str(rd / f"{e['id']}.png"))
                for e in exps]
        if any(j["id"] == "fb" for j in jobs):
            rows.append((f"fb: feedback generation {lin['generation'] + 1}: parent | child | child tiled",
                         lin["current"], str(rd / "fb.png")))
        sheet = contact_sheet(rd, rows)
        desc = "\n".join(f"- {e['id']}: hypothesis: {e['hypothesis']} | prompt: {e['prompt']} | clip {e['clip_scale']}, "
                         f"skip {e['skip']} | metrics: {json.dumps(metrics.get(e['id'], 'render failed'))}" for e in exps)
        if "fb" in metrics:
            desc += f"\n- fb: feedback of the lineage | metrics: {json.dumps(metrics['fb'])}"
        review_msg = (f"Round {rn} results. One row per experiment: left = sketch (or parent for fb), middle = diffusion "
                      f"result, right = the result tiled 2x2 so you can check seams.\nMetrics: detail (fine detail, "
                      f"higher = crisper), sketch_survival (0-1, how much sketch structure remains), prompt_match "
                      f"(CLIP), novelty (0-1, distance from everything made before), change_from_parent (fb only), "
                      f"seam_vs_detail (near or below 1 = seamless).\n{desc}\n\nGoals:\n{goals}\n\n{REVIEW_FORMAT}")
        log(f"round {rn}: Inkling is reviewing")
        review = inkling([{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
            {"type": "text", "text": review_msg},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + sheet}}]}], max_tokens=8000)
        (rd / "review.md").write_text(review)
        # 5. lineage, notebook, gallery
        made = [e["id"] for e in exps if (rd / f"{e['id']}.png").exists()]
        rank = re.search(r"^\**Ranking:?\**:?\s*(.+)$", review, re.M | re.I)
        ranking = [x for x in re.findall(r"\b(fb|[a-z])\b", rank.group(1)) if x in made + ["fb"]] if rank else []
        lm = re.search(r"^\**Lineage:?\**:?\s*(continue|restart\s+(fb|[a-z])|stop)", review, re.M | re.I)
        decision = lm.group(1).lower() if lm else ("continue" if lin else "restart")
        fb_png = rd / "fb.png"
        if decision.startswith("continue") and lin and fb_png.exists():
            lin.update(current=str(fb_png), generation=lin["generation"] + 1)
            lin["history"].append(str(fb_png))
        elif decision.startswith("stop"):
            state["lineage"] = lin = None
        else:
            pick = (lm.group(2) if lm and lm.group(2) else None) or next((r for r in ranking if r != "fb"), None) \
                or (made[0] if made else None)
            e = next((x for x in exps if x["id"] == pick), None)
            if e and (rd / f"{pick}.png").exists():
                state["lineage"] = lin = {"current": str(rd / f"{pick}.png"), "generation": 0, "prompt": e["prompt"],
                                          "clip_scale": e["clip_scale"], "origin_label": f"round {rn} {pick}",
                                          "history": [str(rd / f"{pick}.png")]}
        if lin and lin["generation"] >= MAX_GENERATIONS:
            log("lineage reached its generation cap; Inkling will start a new one next round")
            state["lineage"] = None
        with NOTEBOOK.open("a") as nb:
            nb.write(f"\n\n## Round {rn} ({dt.datetime.now():%Y-%m-%d %H:%M})\n{desc}\n\n{review.strip()}\n")
        state["history"].append({"round": rn, "when": f"{dt.datetime.now():%Y-%m-%d %H:%M}",
                                 "experiments": [{k: v for k, v in e.items() if k != "code"} for e in exps]
                                 + ([{"id": "fb", "hypothesis": "feedback generation", "prompt": jobs[-1]["prompt"],
                                      "clip_scale": jobs[-1]["clip_scale"], "skip": FEEDBACK_SKIP,
                                      "init_rel": str(Path(jobs[-1]["init"]).relative_to(LOOP))}]
                                    if jobs[-1]["id"] == "fb" else []),
                                 "metrics": metrics, "review": review, "ranking": ranking})
        STATE.write_text(json.dumps(state, indent=1))
        build_gallery(state)
        log(f"round {rn} done: ranking {ranking}, lineage {decision}")
    build_gallery(state)


if __name__ == "__main__":
    main()

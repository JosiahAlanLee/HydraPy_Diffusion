#!/usr/bin/env python3
"""Pilot lab: Inkling flies Deforum-style runs on a 120 bpm clock, with its own camera schedules and its own shader.

Each round Inkling writes one run: init texture, prompt, strength (skip), Deforum schedules for zoom/angle/tx/ty, and
a shader(x, y, t, b) function blended into every warped frame at a fixed mix. Schedules and shader run sandboxed
(animation/pilot_prep.py); only numbers and images come out, which are validated and clamped. Frames render through
animation/pilot_render.py in short GPU turns. Inkling then watches filmstrips of the result and the shader and writes
what it learned.        pilot_lab.py --rounds 3        stop: touch ~/clip-diffusion/pilot-lab/STOP
"""
import argparse, base64, io, json, math, os, re, subprocess, time
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

import art_loop as al
import seed_lab as sl  # sandbox()

HERE = Path(__file__).resolve().parent
LAB = Path(os.environ.get("PILOT_LAB_DIR", HERE / "pilot-lab")).expanduser().resolve()
TEX = HERE / "motion-rd/textures"
al.LOOP = LAB
BPM, FPS, BEATS, PREROLL_BEATS, W, H = 60.0, 12, 32, 12, 768, 384   # session 4: Josiah's SD model, 8 bars kept
FPB = FPS * 60 / BPM
P, KEPT = int(round(PREROLL_BEATS * FPB)), int(round(BEATS * FPB))   # pre-roll (rendered, cut on a bar line) + kept
N = P + KEPT
CLAMP = {"zoom": (1.0, 1.06), "angle": (-4.0, 4.0), "tx": (-2.0, 2.0), "ty": (-2.0, 2.0)}   # zoom only pushes in; pans
SEED_POLICY = "halftime_entropy"   # Josiah: half-time entropy locking with a slow zoom (one noise draw per 2 beats)
MAX_REVERSALS = 2   # per kept flight: rotation/pan may change direction at most twice in 32 beats (Josiah: no ratcheting)
SD = {"core": "sd", "checkpoint": str(HERE / "models/sd/KompromatDiffusion_5_8_PerfectDarkness.fp16.safetensors"),
      "vae": str(Path.home() / "agent-jobs/sd-checkpoints-20261130/vae-ft-mse-840000-ema-pruned.safetensors"),
      "cfg": 7.0, "sd_steps": 30, "sampler": "euler_a"}
FIGURE_NEGATIVE = "woman, girl, man, person, face, figure, character"   # environment work; NSFW negatives are in sd_core

SYSTEM = ("You are a Deforum pilot for Null Run, an experimental generative art lab. You fly feedback animations made "
          "with Josiah's own Stable Diffusion model (a finetune on his generative art), synced to a music clock, and you write the shaders that steer them. "
          "Inventive, specific, honest about what you see.")

RULES = f"""How a run works ({PREROLL_BEATS} beats of pre-roll, rendered and cut, then {BEATS} beats kept, at {BPM:.0f} bpm:
{N} frames rendered, {KEPT} kept, {FPS} fps, {W}x{H} widescreen):
- The model is Josiah's own Stable Diffusion 1.5 finetune, Kompromat 5.8 PerfectDarkness, trained on his generative
  art. No trigger words: the style is in the weights. Dark by nature (carved bronze, umber, glowing jewel-toned glass).
  It follows its input far more literally than the 2021 model: at a 25% sketch mix it just redraws the sketch, at 12%
  it builds its own material onto the scaffold. Prompts describe scenes and materials; figure and NSFW negatives are
  added automatically.
- Frame 0 is your init texture re-diffused. Every later frame = the previous frame warped by the camera (zoom and
  rotation about the centre, then a small x/y shift), blended with your sketch at the fixed Mix, lightly sharpened,
  then re-diffused with Euler a at strength Skip (0.55-0.75; Josiah's own Deforum runs used 0.65; higher keeps more
  of the warped frame). Colour is matched to frame 0 every frame, so brightness never drifts or pulses.
- The pre-roll lets the feedback settle (Josiah: runs settle after about ten seconds); only the kept part is shown
  to you and to him.
- Comfort rule (Josiah: "That ratcheting twisting motion is going to make people seasick. Back and forth like
  that."): the beat shapes SPEED, never DIRECTION. Rotation turns one way through the flight (it may swell and ease
  with the beat, and change direction at most {MAX_REVERSALS} times in the kept {BEATS} beats, slowly, never on the
  beat). Zoom only pushes in: it is clamped to 1.0 or more, so a schedule that dips below 1.0 stalls instead of
  pulling back; let (zoom - 1) swell on the downbeat but stay above about 0.003 so the flight never stops.
  Pans: none, or one slow drift. Write rates like 0.25 + 0.15*cos(2*pi*b)**2 (always positive), not sin(2*pi*b)
  (flips sign twice a beat). Runs that reverse direction more than {MAX_REVERSALS} times are sent back before rendering.
- Camera: TX/TY are clamped to +-2 px per frame. A pan is multiplied by every later zoom, so it carries the vanishing
  point (and your sketch's centre) off screen; fly with zoom and rotation.
- Camera schedules use Deforum syntax: "frame:(expression), frame:(expression)", linearly interpolated between
  keyframes. Variables: t (frame), s (seconds), b (beats), bar (b/4); functions pi sin cos tan exp sqrt floor log atan2
  fmod abs min max. Values are PER FRAME rates: Zoom is a factor per frame (1.0 still, 1.02 strong push in; clamped
  {CLAMP['zoom']}), Angle degrees per frame (clamped {CLAMP['angle']}), TX/TY pixels per frame (clamped {CLAMP['tx']}).
- The clock rule (Josiah): the beat is an influence, not a pulse. Let b shape rates and phases (speeds that swell on
  the beat, sways over bars, drifts over phrases), not on/off flashes.
- Your shader is the sketch: def shader(x, y, t, b) with numpy, returning (r, g, bl) arrays or an HxWx3 array in
  0..1; t seconds; b beats. Mix (0-0.25, start near 0.12) is how much of the sketch enters each frame.
- x, y are WORLD coordinates that ride the camera: at frame 0 they are aspect-correct and centred (x about -1..1,
  y -0.5..0.5), and every frame after they are carried by the same zoom, rotation and pan as the picture. So the
  sketch moves exactly as fast as the movement without you animating it. Over a run the camera zooms in by the
  product of the per-frame zooms (1.01 per frame over {N} frames is {1.01 ** N:.1f}x), so the view ends up deep inside
  your geometry: draw structure at every scale (log-radius bands, self-similar nesting, Droste) or the centre
  becomes one blown-up blob.
- Matching rule (Josiah): the sketch's speed must match the movement, and its colour must match the prompt.
  Speed: any motion the shader adds on its own (through t or b) must stay slow, under 3 (mean 8-bit change per frame
  beyond what the camera carries); the picture itself only moves about 1.5-5 per frame, so a faster sketch reads as
  flicker the diffusion cannot follow. Fine moire rings turn tiny phase shifts into large changes: avoid them.
  Colour: name the sketch's colours in the prompt, and do not ask for colours the sketch does not have. The init
  texture is recoloured to your sketch's palette automatically, so sketch, init and prompt agree.
  Each run is checked before it renders; a mismatch sends it back to you once.
- The noise re-reads the material at HALF TIME: one draw every two beats, sliding smoothly from one seed to the next.
  The seeds come from an entropy-locked stream (after aebrer): it falls back into a loop of 4, 6 or 8 draws (2, 3 or 4 bars), so
  textures recur like deja vu while the camera carries you deeper, and each recurrence lands somewhere new. The noise
  rides the camera like the sketch does. You are told the loop length for your run."""

PLAN_FORMAT = """Write exactly one run in exactly this format:

### Run
Hypothesis: <what you expect to see and why it will be striking>
Texture: <one name from the texture library>
Prompt: <positive text:1.0 | the things to avoid:-0.6>
Skip: <0.45 to 0.75>
Mix: <0 to 0.5>
Zoom: <schedule>
Angle: <schedule>
TX: <schedule>
TY: <schedule>
```python
import numpy as np
def shader(x, y, t, b):
    ...
    return r, g, bl
```"""

REVIEW_FORMAT = """Reply in exactly this format:
Observations: <what actually happened over the run, start to end, and how the beat showed up>
Interest: <0-10>
Findings: <what you learned about flying this instrument; name any technique worth reusing>
Next: <what to fly next round>"""


def parse(text):
    def field(label, default=""):
        m = re.search(rf"^\**{label}:?\**:?\s*(.+)$", text, re.M | re.I)
        return m.group(1).strip().strip("`*\"'") if m else default

    def num(label, lo, hi, default):
        try:
            return min(max(float(re.match(r"[0-9.]+", field(label, str(default))).group(0)), lo), hi)
        except (AttributeError, ValueError):
            return default
    code = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return {"hypothesis": field("Hypothesis"), "texture": (field("Texture").split() or [""])[0], "prompt": field("Prompt"),
            "skip": num("Skip", 0.55, 0.75, 0.65), "shader_mix": num("Mix", 0, 0.25, 0.12),
            "zoom": field("Zoom", "0:(1.01)"), "angle": field("Angle", "0:(0)"), "tx": field("TX", "0:(0)"),
            "ty": field("TY", "0:(0)"), "shader": code.group(1) if code else None}


def entropy_draws(n_round):
    """Half-time noise seeds from an entropy-locked stream (aebrer's locking, HydraPy's Fx port): the stream falls back
    to its seed state and then loops exactly, so seeds recur every L draws. Pick a hash and lock probability whose
    loop is 4, 6 or 8 draws (2, 3 or 4 bars at half time)."""
    import sys
    sys.path.insert(0, str(Path.home() / "dev/hydrapy-claude"))
    import hydrapy as hp

    def loop_len(v):
        return next((k for k in range(1, len(v) - 3) if v[k:k + 3] == v[0:3]), None)
    for salt in range(64):
        h = f"null-run-pilot-{n_round}-{salt}"
        for i in range(1, 60):
            v = hp.EntropyLock(h, rate=1, lock=i * 0.005, steps=256).values
            L = loop_len(v)
            if L in (4, 6, 8):   # 2, 3 or 4 bars at half time, so the loop lands on a bar line
                return {"hash": h, "lock": round(i * 0.005, 3), "loop_draws": L, "values": v}
    return {"hash": None, "lock": 0, "loop_draws": None, "values": [((n_round * 7919 + k) % 9973) / 9973 for k in range(256)]}


def prepare(run, e, n_round=0):
    run.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in TEX.glob("*.png"))
    if e["texture"] not in names:
        e["texture"] = "ember_nodules"
    if not e["shader"]:
        e["shader_mix"] = 0.0
    (run / "shader_prog.py").write_text(e["shader"] or "def shader(x, y, t, b):\n    return 0 * x, 0 * x, 0 * x\n")
    (run / "plan.json").write_text(json.dumps({"frames": N, "fps": FPS, "bpm": BPM, "width": W, "height": H, "preroll_frames": P,
                                               "shader_mix": e["shader_mix"], "clamp": CLAMP, "sketch_space": "camera",
                                               **{k: e[k] for k in CLAMP}}))
    for old in ("sketch_stats.json", "colour_ref.json", "cam_stats.json"):
        (run / old).unlink(missing_ok=True)
    err = sl.sandbox([str(al.JOBS_PY), "-E", "-s", str(HERE / "animation/pilot_prep.py"), str(run)], run, 1800)
    if err:
        return err
    cam = json.loads((run / "cam.json").read_text())
    rows = []
    ent = entropy_draws(n_round) if SEED_POLICY == "halftime_entropy" else None
    if ent:
        (run / "entropy.json").write_text(json.dumps({k: ent[k] for k in ("hash", "lock", "loop_draws")}))
    for t in range(N):
        b = t / FPS * BPM / 60.0
        if ent:   # one draw per two beats, sliding from this draw's seed to the next across the two beats
            d = int(math.floor(b / 2)); frac = b / 2 - d
            row = {"t": t, "beat": round(b, 4), "draw": d,
                   "seed_a": 9000 + int(ent["values"][d] * 1_000_000), "seed_b": 9000 + int(ent["values"][d + 1] * 1_000_000),
                   "anchor_a": min(N - 1, math.ceil(2 * d * FPB - 1e-9)), "anchor_b": min(N - 1, math.ceil((2 * d + 2) * FPB - 1e-9)),
                   "blend": frac * frac * (3 - 2 * frac) * math.pi / 2}
        else:
            k, frac = int(math.floor(b)), b - math.floor(b)
            row = {"t": t, "beat": round(b, 4), "seed_a": 5200 + 97 * n_round + k, "seed_b": 5201 + 97 * n_round + k,
                   "blend": frac * frac * (3 - 2 * frac) * math.pi / 2}
        for key, (lo, hi) in CLAMP.items():
            v = float(cam[key][t])
            row[key] = min(max(v if math.isfinite(v) else (1.0 if key == "zoom" else 0.0), lo), hi)
        rows.append(row)
    (run / "schedule.json").write_text(json.dumps(rows))
    tile = Image.open(TEX / f"{e['texture']}.png").convert("RGB").resize((H, H), Image.LANCZOS)
    canvas = Image.new("RGB", (W, H))
    for x in range(0, W, H):
        canvas.paste(tile, (x, 0))
    if e["shader_mix"] > 0 and (run / "shader" / "f0000.png").exists():
        # colour match: the init texture keeps its structure but takes the colours of the sketch's KEPT part (mean, and
        # the same share of its spread the renderer holds); not frame 0, which is empty when the sketch builds on the clock
        c = np.asarray(canvas, np.float32) / 255
        fr = [np.asarray(Image.open(run / "shader" / f"f{j:04d}.png").convert("RGB"), np.float32) / 255
              for j in range(P, N, max(1, KEPT // 16))]
        m, sd = np.mean([f.mean((0, 1)) for f in fr], 0), np.mean([f.std((0, 1)) for f in fr], 0)
        c = (c - c.mean((0, 1))) / (c.std((0, 1)) + 1e-6) * (0.6 * sd) + m
        canvas = Image.fromarray((np.clip(c, 0, 1) * 255).round().astype(np.uint8))
    canvas.save(run / "init.png")
    (run / "config.json").write_text(json.dumps({"height": H, "width": W, "prompt": f"{e['prompt']} | {FIGURE_NEGATIVE}:-0.6",
                                                 "steps": 50, "skip": e["skip"], "cutn_batches": 1, "colour_coherence": 1.0,
                                                 "anti_blur": 0.3, "shader_mix": e["shader_mix"],
                                                 "noise_space": "camera", "preroll_frames": P, **SD}))
    return None


COLOUR_WORDS = {
    "red": "red crimson scarlet blood ruby carmine vermilion cinnabar maroon garnet",
    "orange/brown": "orange amber ember embers rust rusty copper bronze umber brown sienna terracotta tawny ochre sepia "
                    "mahogany chestnut cinnamon tan",
    "yellow/gold": "yellow gold golden ochre brass saffron honey straw lemon gilt gilded",
    "green": "green lime olive jade emerald moss mossy verdigris malachite viridian chartreuse",
    "teal/cyan": "teal cyan turquoise aqua verdigris celadon aquamarine patina",
    "blue": "blue azure cobalt sapphire indigo navy ultramarine lapis cerulean",
    "violet/magenta": "violet purple magenta amethyst mauve lilac plum indigo fuchsia orchid lavender",
}
OWN_MOTION_MAX = 3.0


def positive_prompt(prompt):
    keep = []
    for part in prompt.split("|"):
        wf = re.match(r"^\s*([-+]?\d+(?:\.\d+)?)\s*:(.*)$", part, re.S)
        tw = re.match(r"^(.*?):\s*([-+]?\d+(?:\.\d+)?)\s*$", part, re.S)
        weight, text = (float(wf.group(1)), wf.group(2)) if wf else (float(tw.group(2)), tw.group(1)) if tw else (1.0, part)
        if weight > 0:
            keep.append(text)
    return " ".join(keep).lower()


def preflight(run, e):
    """What does not match: camera comfort, the sketch's own speed against the movement, its colours against the prompt."""
    issues = []
    cf = run / "cam_stats.json"
    if cf.exists():
        cs = json.loads(cf.read_text())
        bad = {k.split("_")[0]: cs[k] for k in ("angle_reversals", "tx_reversals", "ty_reversals") if cs[k] > MAX_REVERSALS}
        if bad:
            issues.append("Comfort: your camera reverses direction " + ", ".join(f"{k} {v} times" for k, v in bad.items()) +
                          f" in the kept {BEATS} beats (limit {MAX_REVERSALS}). Josiah: \"That ratcheting twisting motion is "
                          f"going to make people seasick. Back and forth like that.\" Let the beat change speed, not direction: "
                          f"use always-positive rates such as 0.25 + 0.15*cos(2*pi*b)**2, not sin(2*pi*b).")
        if cs["zoom_out_frames"] > 0:
            issues.append(f"Comfort: your zoom drops below 1.0 on {cs['zoom_out_frames']} of {cs['frames']} kept frames "
                          f"(pulling back out, then in again). Zoom is clamped to 1.0 or more, so those frames would stall; "
                          f"keep (zoom - 1) above about 0.003 and let it swell on the downbeat instead.")
    f = run / "sketch_stats.json"
    if e["shader_mix"] <= 0 or not f.exists():
        return issues, {}
    st = json.loads(f.read_text())
    own = st.get("sketch_change_not_from_camera", 0)
    if own > OWN_MOTION_MAX:
        issues.append(f"Speed: your sketch changes {own}/255 per frame on its own, beyond what the camera carries (limit "
                      f"{OWN_MOTION_MAX}; the picture moves about 1.5-5). Slow its own animation, or let the camera do "
                      f"the moving.")
    fam = st.get("hue_families", {})
    if st.get("mean_saturation", 0) >= 0.15 and fam:
        words = set(re.findall(r"[a-z]+", positive_prompt(e["prompt"])))
        named = {k for k, v in COLOUR_WORDS.items() if words & set(v.split())}
        top = max(fam, key=fam.get)
        sketch_txt = ", ".join(f"{k} {round(v * 100)}%" for k, v in fam.items())
        if top not in named:
            issues.append(f"Colour: your sketch is {sketch_txt}, but the prompt does not name {top} (it names "
                          f"{', '.join(sorted(named)) or 'no colours'}).")
        stray = sorted(k for k in named if fam.get(k, 0) < 0.05 and k != top)
        if stray:
            issues.append(f"Colour: the prompt asks for {', '.join(stray)}, which the sketch ({sketch_txt}) does not have.")
    return issues, st


def render(run):
    for start in range(0, N, 24):
        want = min(start + 24, N)
        for _ in range(60):
            if all((run / "frames" / f"f{i:04d}.png").exists() for i in range(start, want)):
                break
            if not al.wait_turn():
                return False
            subprocess.run([str(HERE / "gpu_turn.sh"), str(HERE / ".venv/bin/python"), "-u",
                            str(HERE / "animation/pilot_render.py"), str(run), str(start), str(want)],
                           cwd=HERE, capture_output=True, text=True)
    return all((run / "frames" / f"f{i:04d}.png").exists() for i in range(N))


def media(run):
    ALL = [np.asarray(Image.open(run / "frames" / f"f{i:04d}.png").convert("RGB"), np.float32) for i in range(N)]
    for name, frames in (("run.mp4", ALL[P:]), ("run_with_preroll.mp4", ALL)):   # the kept part is what counts
        c = av.open(str(run / name), "w")
        st = c.add_stream("libx264", rate=FPS); st.width, st.height = W, H; st.pix_fmt = "yuv420p"; st.options = {"crf": "18"}
        for f in frames:
            for pk in st.encode(av.VideoFrame.from_ndarray(f.astype(np.uint8), format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)
        c.close()
    rows = json.loads((run / "schedule.json").read_text())[P:]
    F = ALL[P:]
    change = [float(np.abs(F[i] - F[i - 1]).mean()) for i in range(1, KEPT)]
    phase = [rows[i]["beat"] % 1.0 for i in range(1, KEPT)]
    m = {"brightness_std_over_frames": round(float(np.std([f.mean() for f in F])), 3),
         "change_by_beat_phase_sixths": [round(float(np.mean([c_ for c_, p in zip(change, phase) if q / 6 <= p < (q + 1) / 6])), 2)
                                         for q in range(6)],
         "mean_change_per_frame": round(float(np.mean(change)), 2)}
    idx = np.linspace(0, KEPT - 1, 8).round().astype(int)
    t = 150
    sheet = Image.new("RGB", (8 * 2 * t, 2 * t + 32), (12, 12, 12)); d = ImageDraw.Draw(sheet)
    d.text((4, 2), "result, 8 frames start to end", fill=(230, 230, 230))
    for j, i in enumerate(idx):
        sheet.paste(Image.fromarray(F[i].astype(np.uint8)).resize((2 * t, t)), (j * 2 * t, 16))
    if (run / "shader").exists():
        d.text((4, t + 18), "your shader at the same frames", fill=(230, 230, 230))
        for j, i in enumerate(idx):
            sheet.paste(Image.open(run / "shader" / f"f{P + i:04d}.png").convert("RGB").resize((2 * t, t)), (j * 2 * t, t + 32))
    sheet.save(run / "filmstrip.jpg", quality=88)
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    LAB.mkdir(parents=True, exist_ok=True)
    state_f = LAB / "state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {"history": []}
    textures = ", ".join(sorted(p.stem for p in TEX.glob("*.png")))
    for _ in range(a.rounds):
        while subprocess.run(["pgrep", "-f", "seed_lab.py|motion_lab.py|art_loop.py|animation/pilot.py"],
                             capture_output=True).returncode == 0:
            time.sleep(60)
        if not al.wait_turn():
            break
        n = len(state["history"]) + 1
        run = LAB / f"round-{n:03d}"; run.mkdir(exist_ok=True)
        goals = (LAB / "GOALS.md").read_text()
        notebook = (LAB / "NOTEBOOK.md").read_text()[-5000:] if (LAB / "NOTEBOOK.md").exists() else "(empty)"
        last = state["history"][-1] if state["history"] else None
        last_txt = (f"Last run: {json.dumps(last['plan'])[:1500]}\nmetrics {json.dumps(last['metrics'])}\nYour review:\n"
                    f"{last['review']}") if last else "First run."
        ent = entropy_draws(n)
        noise_note = (f"\n\nThis run's noise: half-time entropy loop of {ent['loop_draws']} draws, so the textures recur every "
                      f"{2 * ent['loop_draws']} beats ({ent['loop_draws'] / 2:g} bars).") if ent["loop_draws"] else ""
        al.log(f"pilot round {n}: Inkling is planning")
        text = al.inkling([{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": f"{goals}\n\n{RULES}\n\nTexture library: {textures}\n\nNotebook:\n"
                                                       f"{notebook}\n\n{last_txt}{noise_note}\n\n{PLAN_FORMAT}"}])
        (run / "plan.md").write_text(text)
        e = parse(text)
        err = prepare(run, e, n)
        if err:  # one repair attempt
            al.log(f"pilot round {n}: prep failed, asking for a fix")
            text = al.inkling([{"role": "system", "content": SYSTEM}, {"role": "user", "content":
                               f"{RULES}\n\nThis run failed to prepare:\n{text}\n\nError:\n{err}\n\nRewrite it.\n\n{PLAN_FORMAT}"}])
            (run / "plan-fix.md").write_text(text); e = parse(text); err = prepare(run, e, n)
        sketch = {}
        if not err:
            issues, sketch = preflight(run, e)
            if issues:
                al.log(f"pilot round {n}: preflight sent it back: {' | '.join(issues)[:300]}")
                (run / "preflight.md").write_text("\n".join(issues))
                fixed = al.inkling([{"role": "system", "content": SYSTEM}, {"role": "user", "content":
                                    f"{RULES}\n\nYour run:\n{text}\n\nThe preflight check found:\n- " + "\n- ".join(issues) +
                                    f"\n\nRewrite the run so the camera is comfortable, sketch speed matches the movement and "
                                    f"sketch colour matches the prompt. Keep what was good.\n\n{PLAN_FORMAT}"}])
                e2 = parse(fixed)
                (run / "plan-preflight.md").write_text(fixed)
                err2 = prepare(run, e2, n)
                if err2:  # the rewrite broke; fly the original
                    al.log(f"pilot round {n}: rewrite failed to prepare; flying the original")
                    err = prepare(run, e, n)
                else:
                    text, e = fixed, e2
                    issues, sketch = preflight(run, e)
                    if issues:
                        al.log(f"pilot round {n}: still mismatched after the rewrite; flying it anyway")
        metrics, review = {}, f"Run failed: {err}"
        if not err:
            al.log(f"pilot round {n}: rendering {N} frames, texture {e['texture']}, mix {e['shader_mix']}")
            if render(run):
                metrics = media(run)
                al.log(f"pilot round {n}: Inkling is watching")
                buf = base64.b64encode((run / "filmstrip.jpg").read_bytes()).decode()
                review = al.inkling([{"role": "system", "content": SYSTEM}, {"role": "user", "content": [
                    {"type": "text", "text": f"{goals}\n\nRun {n}: {e['hypothesis']}\nSchedules: zoom {e['zoom']} | angle "
                     f"{e['angle']} | tx {e['tx']} | ty {e['ty']}; skip {e['skip']}, mix {e['shader_mix']}, texture "
                     f"{e['texture']}, prompt {e['prompt']}\nSketch check: {json.dumps(sketch)} (sketch_change_not_from_"
                     f"camera is the sketch's own motion per frame beyond the camera; limit {OWN_MOTION_MAX})\n"
                     f"Metrics: {json.dumps(metrics)} (change_by_beat_phase: mean "
                     f"frame change in each sixth of the beat, on-beat first; brightness_std near 0 means no pulsing). "
                     f"Judge what you SEE in the filmstrip first.\n\n{REVIEW_FORMAT}"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + buf}}]}], max_tokens=6000)
            else:
                review = "Render incomplete."
        (run / "review.md").write_text(review)
        fm = re.search(r"^Findings:\s*(.+?)(?=^Next:|\Z)", review, re.M | re.S)
        with open(LAB / "NOTEBOOK.md", "a") as nb:
            nb.write(f"\n## Run {n}\n{fm.group(1).strip() if fm else review[:600]}\n")
        state["history"].append({"round": n, "plan": {k: e[k] for k in ("hypothesis", "texture", "prompt", "skip",
                                 "shader_mix", "zoom", "angle", "tx", "ty")}, "metrics": metrics, "sketch": sketch,
                                 "review": review})
        state_f.write_text(json.dumps(state, indent=1))
        al.log(f"pilot round {n} done")


if __name__ == "__main__":
    main()

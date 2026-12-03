#!/usr/bin/env python3
"""Inkling listens to its own Leviathan renders through the trained ears adapter.

    listen.py LISTEN_DIR ADAPTER_DIR      (inside gpu_turn.sh, oMLX python)

LISTEN_DIR: X_renders.npy [N, 8, 1024] + renders.jsonl ({row, track, version, window, wav}) from the PC's MERT recipe.
For each track's middle 30 s: every question, with its audio and with no audio (the placeholders as text) as the control.
For each track's consecutive 30 s windows: one description each, to hear how it changes through the piece.
Writes LISTEN_DIR/heard.md + heard.jsonl.
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adapter import END, Prompter, embed_with_audio, make_adapter

QUESTIONS = ["Describe this music in one sentence.", "What instruments do you hear?", "What is the mood of this music?",
             "Is the tempo slow, medium or fast?", "Is anything in this music harsh or unpleasant to listen to?",
             "What would you change to make this track better?"]


def main():
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler
    import ears_core as ec
    L, A = Path(sys.argv[1]), Path(sys.argv[2])
    X = np.load(L / "X_renders.npy"); meta = [json.loads(l) for l in open(L / "renders.jsonl")]
    z = np.load(A / "mert_norm.npz"); mu, sd = z["mu"], z["sd"]
    model, tok = ec.load(); P = Prompter(tok)
    ad = make_adapter(); ad.load_weights(str(A / "adapter.safetensors"))
    sampler = make_sampler(temp=0.0)

    def ask(q, row):
        ids, _, s = P.ids(q)
        h = None
        if row is not None:
            x = mx.array(((X[row].astype(np.float32) - mu) / sd)[None])
            h = embed_with_audio(model, mx.array(ids)[None], [s], ad(x))[0]
        out = []
        for t, _ in generate_step(mx.array(ids), model, max_tokens=80, sampler=sampler, input_embeddings=h):
            if int(t) in P.end:
                break
            out.append(int(t))
        return tok.decode(out).split(END)[0].strip()

    res, t0 = [], time.time()
    none = {q: ask(q, None) for q in QUESTIONS}
    tracks = {}
    for m in meta:
        tracks.setdefault((m["track"], m["version"]), []).append(m)
    for (track, ver), ms in tracks.items():
        mid = [m for m in ms if m["window"] == "mid"]
        if mid:
            for q in QUESTIONS:
                res.append({"track": track, "version": ver, "window": "mid", "question": q, "audio": ask(q, mid[0]["row"])})
        for m in sorted([m for m in ms if m["window"] != "mid"], key=lambda m: float(m["window"])):
            res.append({"track": track, "version": ver, "window": m["window"], "question": QUESTIONS[0], "audio": ask(QUESTIONS[0], m["row"])})
        print(f"[listen] {track} {ver} ({time.time() - t0:.0f} s)", flush=True)
    with open(L / "heard.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in res)
    out = ["# What Inkling heard", "", "Trained ears adapter, greedy decoding. Control (no audio, placeholders as text):", ""]
    out += [f"- *{q}* {none[q]}" for q in QUESTIONS]
    for (track, ver) in tracks:
        out += ["", f"## {track} ({ver})", ""]
        out += [f"- **{r['question']}** {r['audio']}" for r in res if (r["track"], r["version"]) == (track, ver) and r["window"] == "mid"]
        win = [r for r in res if (r["track"], r["version"]) == (track, ver) and r["window"] != "mid"]
        if win:
            out += ["", "Through the track:", ""] + [f"- {float(r['window']):.0f} s: {r['audio']}" for r in win]
    (L / "heard.md").write_text("\n".join(out) + "\n"); print("\n".join(out))


if __name__ == "__main__":
    main()

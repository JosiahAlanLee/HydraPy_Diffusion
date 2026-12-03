#!/usr/bin/env python3
"""Evaluate the Inkling ears on held-out Song Describer.

    ears_eval.py FIT_DIR OUT_DIR [--n 60]      (inside gpu_turn.sh, oMLX's python)

1. Retrieval (no generation): cosine of W.x against every held-out human caption's pooled prelude states,
   R@1 / R@5 / median rank, against a shuffled-audio control.
2. Generation, for n clips and 4 questions: audio injected (W.x, norm-matched per slot) | shuffled audio (another clip's
   W.x) | no audio (placeholders left as text). Scored against the human captions by content-word overlap and by a
   music vocabulary hit rate (instruments, genres, moods, tempo words). Writes report.md + examples.jsonl.
"""
import argparse, json, os, random, re, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ears_fit import prompt_parts, predict

QUESTIONS = ["Describe this music in one sentence.", "What instruments do you hear?",
             "What is the mood of this music?", "Is the tempo slow, medium or fast?"]
VOCAB = set("""piano guitar acoustic electric bass drums drum kit percussion synth synthesizer strings violin cello viola
orchestra orchestral brass trumpet trombone horn saxophone sax flute clarinet organ harp choir vocals vocal voice male
female singer singing rap rapping beat beats kick snare hi-hat cymbal bells pad pads keyboard keys banjo ukulele accordion
harmonica mandolin sitar tabla rock pop jazz blues classical electronic techno house trance ambient folk country metal
punk hip-hop hiphop reggae funk soul disco dubstep edm lofi lo-fi cinematic soundtrack indie latin world opera
happy sad melancholic melancholy calm relaxing peaceful energetic upbeat dark mellow dreamy romantic aggressive tense
uplifting nostalgic emotional epic playful soft loud intense gentle groovy chill slow fast medium tempo""".split())
STOP = set("""the a an and or of to in on with this that is are it its music song track piece sounds sound like
there some has have by for as at from very be which""".split())
PLACEHOLDER = " sound"


def words(s):
    return [w for w in re.findall(r"[a-z][a-z\-]+", s.lower()) if w not in STOP]


def overlap(pred, refs):
    p = set(words(pred)); r = set(w for t in refs for w in words(t))
    if not p or not r:
        return 0.0
    hit = len(p & r); prec, rec = hit / len(p), hit / len(r)
    return 0.0 if hit == 0 else 2 * prec * rec / (prec + rec)


def vocab_hits(pred, refs):
    r = set(w for t in refs for w in words(t)) & VOCAB
    p = set(words(pred)) & VOCAB
    return (len(p & r) / len(r)) if r else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("fit"); ap.add_argument("out"); ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    fit, out = Path(a.fit), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    st = json.load(open(fit / "stats.json")); K = st["k"]
    variant = st["variant"]; W = np.load(fit / f"W_{variant}.npy"); Ft = np.load(fit / "F_test.npy"); Yt = np.load(fit / "Y_test.npy")
    caps = [json.loads(l) for l in open(fit / "captions_test.jsonl")]
    # group captions by clip (Song Describer has ~1-2 captions per clip)
    clips = {}
    for i, c in enumerate(caps):
        clips.setdefault(c["id"], []).append(i)
    ids = list(clips)
    P = predict(W, Ft.astype(np.float64), variant, K)                         # predicted prelude states [n, K, 2304]
    # 1. retrieval: clip prediction vs every clip's (first) caption target
    first = np.array([clips[i][0] for i in ids])
    A = P[first].reshape(len(ids), -1); B = Yt[first].reshape(len(ids), -1)
    A = A / np.linalg.norm(A, axis=1, keepdims=True); B = B / np.linalg.norm(B, axis=1, keepdims=True)
    S = A @ B.T
    ranks = np.array([(S[i] > S[i, i]).sum() + 1 for i in range(len(ids))])
    rng = np.random.default_rng(0); perm = rng.permutation(len(ids))
    ranks_shuf = np.array([(S[perm[i]] > S[perm[i], i]).sum() + 1 for i in range(len(ids))])
    retr = {"clips": len(ids), "R@1": float((ranks <= 1).mean()), "R@5": float((ranks <= 5).mean()),
            "median_rank": float(np.median(ranks)), "shuffled_R@5": float((ranks_shuf <= 5).mean()),
            "chance_R@5": 5 / len(ids)}
    print("[eval] retrieval", retr, flush=True)
    # 2. generation
    import mlx.core as mx
    import ears_core as ec
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler
    ec.K = K
    model, tok = ec.load(); inj = ec.install(model)
    emb = np.load(fit / "emb_mean.npy") if (fit / "emb_mean.npy").exists() else None
    norms = np.array(st["slot_norms"])
    sampler = make_sampler(temp=0.0)
    sel = ids[:a.n]; others = {c: ids[(j + len(ids) // 2) % len(ids)] for j, c in enumerate(sel)}
    ph = tok.encode(PLACEHOLDER, add_special_tokens=False)
    rows, t0 = [], time.time()
    for q in QUESTIONS:
        pre, post = prompt_parts(tok, q)
        prompt = pre + ph * K + post
        pos = list(range(len(pre), len(pre) + K * len(ph), len(ph)))
        for cid in sel:
            refs = [caps[i]["text"] for i in clips[cid]]
            res = {"id": cid, "question": q, "refs": refs}
            for cond in ("audio", "shuffled", "none"):
                if cond == "none":
                    inj.positions = None
                else:
                    src = cid if cond == "audio" else others[cid]
                    v = P[clips[src][0]]
                    v = v / np.linalg.norm(v, axis=1, keepdims=True) * norms[:, None]       # norm-matched per slot
                    inj.positions, inj.vectors = pos, mx.array(v.astype(np.float32))
                    inj.emb = mx.array(emb) if emb is not None else None
                text = generate(model, tok, prompt=prompt, max_tokens=60, sampler=sampler, verbose=False)
                res[cond] = text.split("<|end_message|>")[0].strip()
            rows.append(res)
        print(f"[eval] {q} done ({time.time() - t0:.0f} s)", flush=True)
    inj.positions = None
    with open(out / "examples.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    lines = ["# Inkling ears: evaluation on held-out Song Describer", "",
             f"Fit: {st['n_train_captions']} training captions, K={K}, variant {variant} (a: clip mean + slot, b: joint 8x1024 -> 8 slots, c: segment k -> slot k), lambda {st['lambda'][variant]}.", "",
             "Validation R@5 by variant at its best lambda: " + "; ".join(f"{x}: {st['curves'][x][str(st['lambda'][x])]['val_R@5']:.3f}" for x in st['curves'] if st['curves'][x]), "",
             "## Retrieval (W.x vs each clip's human-caption prelude states)", "",
             f"{retr['clips']} clips: R@1 {retr['R@1']:.3f}, R@5 {retr['R@5']:.3f}, median rank {retr['median_rank']:.0f} "
             f"(shuffled R@5 {retr['shuffled_R@5']:.3f}, chance {retr['chance_R@5']:.3f})", "",
             "## Generation vs human captions", "", "| question | cond | content-word F1 | music-vocab recall |", "|---|---|---|---|"]
    for q in QUESTIONS:
        for cond in ("audio", "shuffled", "none"):
            rs = [r for r in rows if r["question"] == q]
            f1 = np.mean([overlap(r[cond], r["refs"]) for r in rs])
            vh = [vocab_hits(r[cond], r["refs"]) for r in rs]; vh = [v for v in vh if v is not None]
            lines.append(f"| {q} | {cond} | {f1:.3f} | {np.mean(vh) if vh else float('nan'):.3f} |")
    lines += ["", "## Examples", ""]
    for r in [r for r in rows if r["question"] == QUESTIONS[0]][:8]:
        lines += [f"- **human:** {r['refs'][0]}", f"  - audio: {r['audio']}", f"  - shuffled: {r['shuffled']}", f"  - none: {r['none']}"]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()

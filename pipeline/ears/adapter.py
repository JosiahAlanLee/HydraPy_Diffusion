#!/usr/bin/env python3
"""Inkling ears v2: a trained audio adapter (LLaVA-style projector), Inkling frozen.

    adapter.py train DATA_DIR OUT_DIR [--hours 1] [--max-steps N] [--batch 4] [--smoke]   (in gpu_turn.sh, oMLX python)
    adapter.py eval  DATA_DIR OUT_DIR [--n 60]

MERT [8 segments x 1024] -> MLP -> 32 audio tokens (4 per segment) written into Inkling's INPUT embeddings at 32
placeholder positions in the user turn. Inkling is never changed; only the adapter (~21M params) learns, from the
ordinary next-token loss on the clip's caption as the model's answer. So it is taught by whether Inkling then says the
right thing, not by matching hidden states (v1's ridge fit, which collapsed every clip to the mean).

Training needs gradients through Inkling's forward. oMLX's Metal kernels have none, but each has a plain-MLX path it
takes off the GPU: the kernel modules are shown a CPU default device (`plain_mlx()`), so the plain path runs, on the
GPU, and is differentiable. Generation in `eval` uses the normal fast path.

Training resumes from OUT_DIR/adapter.safetensors + state.json, so it runs in GPU turns of --hours each.
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
N_TOK, PER_SEG = 32, 4
PLACEHOLDER = " sound"
QUESTIONS_TRAIN = ["Describe this music in one sentence.", "Describe this music.", "What does this music sound like?",
                   "Describe what you hear.", "Tell me about this track."]
END = "<|end_message|>"


def plain_mlx():
    """Make oMLX's Inkling kernel modules take their plain-MLX branches (differentiable), still on the GPU."""
    import importlib
    import mlx.core as real

    class _Proxy:
        def __getattr__(self, k):
            return getattr(real, k)

        @staticmethod
        def default_device():
            return real.cpu
    for name in ("kernels", "fused", "expert_mma", "verify_experts", "verify_attention"):
        try:
            m = importlib.import_module(f"omlx.patches.inkling2.{name}")
            m.mx = _Proxy()
        except ImportError:
            pass
    k = importlib.import_module("omlx.patches.inkling2.kernels")

    def route_topk(logits, bias, top_k, route_scale):          # the plain path, with the expert choice held constant
        scores = real.sigmoid(logits)
        inds = real.stop_gradient(real.argpartition(-(real.stop_gradient(scores) + bias), kth=top_k - 1, axis=-1)[..., :top_k])
        w = real.take_along_axis(scores, inds, axis=-1)
        return inds, w / (real.sum(w, axis=-1, keepdims=True) + 1e-20) * route_scale
    k.route_topk = route_topk


def make_adapter():
    import mlx.core as mx
    import mlx.nn as nn

    class Adapter(nn.Module):
        def __init__(self, H=2304):
            super().__init__()
            self.seg_pos = mx.zeros((8, 1024))
            self.norm_in = nn.LayerNorm(2048)
            self.fc1 = nn.Linear(2048, 2048)
            self.fc2 = nn.Linear(2048, PER_SEG * H)
            self.tok_pos = mx.zeros((N_TOK, H))
            self.gain = mx.ones((H,))
            self.H = H

        def __call__(self, x):                                   # x [B, 8, 1024], standardised MERT
            B = x.shape[0]
            g = mx.broadcast_to(x.mean(1, keepdims=True), x.shape)
            z = self.norm_in(mx.concatenate([x + self.seg_pos, g], -1))
            z = self.fc2(nn.gelu(self.fc1(z))).reshape(B, N_TOK, self.H) + self.tok_pos
            z = z * mx.rsqrt((z * z).mean(-1, keepdims=True) + 1e-6)   # unit RMS, then the embedding scale
            return z * self.gain
    return Adapter()


class Data:
    def __init__(self, data_dir, split):
        d = Path(data_dir)
        self.X = {p.stem[2:]: np.load(p, mmap_mode="r") for p in d.glob("X_*.npy")}
        self.caps = [c for c in (json.loads(l) for l in open(d / "captions.jsonl")) if c["split"] == split]

    def feats(self, cs, mu, sd):
        return np.stack([(np.asarray(self.X[c["source"]][c["row"]], np.float32) - mu) / sd for c in cs])


def mert_stats(data_dir, out):
    p = out / "mert_norm.npz"
    if p.exists():
        z = np.load(p); return z["mu"], z["sd"]
    X = np.load(Path(data_dir) / "X_mtt.npy", mmap_mode="r")
    s = np.asarray(X[::7], np.float64).reshape(-1, X.shape[-1])
    mu, sd = s.mean(0).astype(np.float32), (s.std(0) + 1e-3).astype(np.float32)
    np.savez(p, mu=mu, sd=sd); return mu, sd


class Prompter:
    def __init__(self, tok):
        from ears_fit import prompt_parts
        self.tok, self.pp = tok, prompt_parts
        self.ph = tok.encode(PLACEHOLDER, add_special_tokens=False)
        assert len(self.ph) == 1, self.ph
        self.end = tok.encode(END, add_special_tokens=False)
        self.cache = {}

    def parts(self, q):
        if q not in self.cache:
            self.cache[q] = self.pp(self.tok, q)
        return self.cache[q]

    def ids(self, q, answer=None):
        pre, post = self.parts(q)
        ids = pre + self.ph * N_TOK + post
        tgt = []
        if answer is not None:
            tgt = self.tok.encode(answer.strip(), add_special_tokens=False)[:80] + self.end
        return ids, tgt, len(pre)


def embed_with_audio(model, ids, starts, audio):
    """ids [B, L] int; audio [B, N_TOK, H] -> input embeddings with the audio tokens in place."""
    import mlx.core as mx
    m = model.model if hasattr(model, "model") else model
    E = m.embed_norm(m.embed(ids))
    s = starts[0]
    assert all(x == s for x in starts)
    return mx.concatenate([E[:, :s], audio.astype(E.dtype), E[:, s + N_TOK:]], 1)


def batch_tensors(P, cs, rng):
    rows, tmask, starts = [], [], []
    for c in cs:
        ids, tgt, s = P.ids(rng.choice(QUESTIONS_TRAIN), c["text"])
        rows.append(ids + tgt); tmask.append([0] * len(ids) + [1] * len(tgt)); starts.append(s)
    L = max(map(len, rows))
    pad = P.end[0]
    ids = np.full((len(rows), L), pad, np.int32); m = np.zeros((len(rows), L), np.float32)
    for i, (r, t) in enumerate(zip(rows, tmask)):
        ids[i, :len(r)] = r; m[i, :len(t)] = t
    return ids, m, starts


def train(a):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    import ears_core as ec
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model, tok = ec.load(); model.freeze()
    plain_mlx()
    P = Prompter(tok)
    mu, sd = mert_stats(a.data, out)
    tr, va = Data(a.data, "train"), Data(a.data, "valid")
    rng = random.Random(0); order = list(range(len(tr.caps))); rng.shuffle(order)
    vsel = random.Random(1).sample(va.caps, 96)
    ad = make_adapter()
    st = {"step": 0, "seen": 0, "log": []}
    if (out / "adapter.safetensors").exists():
        ad.load_weights(str(out / "adapter.safetensors")); st = json.load(open(out / "state.json"))
    else:   # start the output scale at the real token embeddings' scale
        m = ec.inner(model)
        ad.gain = m.embed_norm.weight.astype(mx.float32) * 1.0
    mx.eval(ad.parameters())
    total = a.max_steps or (len(order) // a.batch)
    sched = optim.join_schedules([optim.linear_schedule(1e-6, a.lr, 200), optim.cosine_decay(a.lr, max(total - 200, 1), a.lr * 0.05)], [200])
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.01)
    if (out / "opt.safetensors").exists():
        from mlx.utils import tree_unflatten
        opt.state = tree_unflatten(list(mx.load(str(out / "opt.safetensors")).items()))
    m_inner = ec.inner(model)

    def loss_fn(ad, x, ids, mask, starts):
        h = embed_with_audio(model, ids, starts, ad(x))
        hid = m_inner(ids, None, h, capture={})                    # [B, L, H]
        hp = hid[:, :-1]; tgt = ids[:, 1:]; mk = mask[:, 1:]
        logits = model.logits_from_hidden(hp).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
        return (ce * mk).sum() / mk.sum()
    vg = nn.value_and_grad(ad, loss_fn)

    def val_loss():
        ls = []
        for i in range(0, len(vsel), a.batch):
            cs = vsel[i:i + a.batch]; ids, m, s = batch_tensors(P, cs, random.Random(i))
            ls.append(loss_fn(ad, mx.array(va.feats(cs, mu, sd)), mx.array(ids), mx.array(m), s).item())
        return float(np.mean(ls))

    def save():
        ad.save_weights(str(out / "adapter.safetensors"))
        mx.save_safetensors(str(out / "opt.safetensors"), dict(tree_flatten(opt.state)))
        json.dump(st, open(out / "state.json", "w"), indent=1)

    t0 = time.time(); run_loss = []
    if st["step"] == 0:
        v = val_loss(); st["log"].append({"step": 0, "val": v}); print(f"[adapter] step 0 val {v:.4f}", flush=True)
    while st["step"] < total and time.time() - t0 < a.hours * 3600:
        k = st["seen"] % len(order)
        cs = [tr.caps[order[(k + j) % len(order)]] for j in range(a.batch)]
        ids, m, s = batch_tensors(P, cs, random.Random(st["step"]))
        loss, g = vg(ad, mx.array(tr.feats(cs, mu, sd)), mx.array(ids), mx.array(m), s)
        g, _ = optim.clip_grad_norm(g, 1.0)
        opt.update(ad, g); mx.eval(ad.parameters(), opt.state, loss)
        st["step"] += 1; st["seen"] += a.batch; run_loss.append(loss.item())
        if st["step"] % 25 == 0 or a.smoke:
            print(f"[adapter] step {st['step']}/{total} loss {np.mean(run_loss[-25:]):.4f} "
                  f"{(time.time() - t0) / max(len(run_loss), 1):.2f} s/step mem {mx.get_peak_memory() / 2**30:.1f} GB", flush=True)
        if a.smoke and st["step"] >= 3:
            return
        if st["step"] % 250 == 0:
            v = val_loss(); st["log"].append({"step": st["step"], "train": float(np.mean(run_loss[-250:])), "val": v})
            print(f"[adapter] step {st['step']} val {v:.4f}", flush=True); save()
    save()
    if st["step"] >= total:
        (out / "TRAINED").write_text(json.dumps(st["log"][-1]))
    print(f"[adapter] turn done at step {st['step']}/{total}", flush=True)


def evaluate(a):
    """Generation on held-out Song Describer: audio | shuffled audio (another clip) | no audio (placeholders as text)."""
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler
    from ears_eval import QUESTIONS, overlap, vocab_hits
    import ears_core as ec
    out = Path(a.out); fit = out / "eval"; fit.mkdir(exist_ok=True)
    model, tok = ec.load(); P = Prompter(tok)
    mu, sd = mert_stats(a.data, out)
    ad = make_adapter(); ad.load_weights(str(out / "adapter.safetensors"))
    te = Data(a.data, "test")
    clips = {}
    for c in te.caps:
        clips.setdefault(c["row"], []).append(c)                 # group by clip (row), not caption
    rows_ = list(clips)[:a.n]; other = {r: rows_[(j + len(rows_) // 2) % len(rows_)] for j, r in enumerate(rows_)}
    sampler = make_sampler(temp=0.0)

    def gen(q, row):
        ids, _, s = P.ids(q)
        ids_a = mx.array(ids)[None]
        if row is None:
            h = None
        else:
            x = mx.array(te.feats([clips[row][0]], mu, sd))
            h = embed_with_audio(model, ids_a, [s], ad(x))[0]
        toks = []
        for t, _ in generate_step(mx.array(ids), model, max_tokens=60, sampler=sampler, input_embeddings=h):
            t = int(t)
            if t in P.end:
                break
            toks.append(t)
        return tok.decode(toks).split(END)[0].strip()
    res, t0 = [], time.time()
    for q in QUESTIONS:
        for r in rows_:
            refs = [c["text"] for c in clips[r]]
            res.append({"row": r, "question": q, "refs": refs, "audio": gen(q, r), "shuffled": gen(q, other[r]), "none": gen(q, None)})
        print(f"[adapter-eval] {q} ({time.time() - t0:.0f} s)", flush=True)
    with open(fit / "examples.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in res)
    st = json.load(open(out / "state.json"))
    L = ["# Inkling ears v2 (trained adapter): held-out Song Describer", "",
         f"Adapter after {st['step']} steps ({st['seen']} captions). Validation loss: " +
         ", ".join(f"{x['step']}: {x['val']:.3f}" for x in st["log"]), "",
         f"{len(rows_)} clips x {len(QUESTIONS)} questions; greedy decoding.", "",
         "| question | cond | content-word F1 | music-vocab recall | distinct answers |", "|---|---|---|---|---|"]
    for q in QUESTIONS:
        rs = [r for r in res if r["question"] == q]
        for cond in ("audio", "shuffled", "none"):
            f1 = np.mean([overlap(r[cond], r["refs"]) for r in rs])
            vh = [v for v in (vocab_hits(r[cond], r["refs"]) for r in rs) if v is not None]
            L.append(f"| {q} | {cond} | {f1:.3f} | {np.mean(vh) if vh else float('nan'):.3f} | {len(set(r[cond] for r in rs))}/{len(rs)} |")
    L += ["", "## Examples", ""]
    for r in [r for r in res if r["question"] == QUESTIONS[0]][:10]:
        L += [f"- **human:** {r['refs'][0]}", f"  - audio: {r['audio']}", f"  - shuffled: {r['shuffled']}", f"  - none: {r['none']}"]
    (fit / "report.md").write_text("\n".join(L) + "\n"); print("\n".join(L[:30]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"]); ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--hours", type=float, default=1.0); ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()

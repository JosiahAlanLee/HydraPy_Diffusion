#!/usr/bin/env python3
"""Fit the Inkling ears: one closed-form Ridge from MERT segments to Inkling's prelude output (layer-6 input).

    ears_fit.py DATA_DIR OUT_DIR [--k 8] [--limit N]      (run inside gpu_turn.sh with oMLX's python)

DATA_DIR: X_<source>.npy [N, 8, 1024] fp16 (8 time-ordered MERT segments per clip) + captions.jsonl
{id, source, split, text, row}. For every caption: render it inside the injection prompt's user turn, run the prelude
only, take the caption tokens' states [T, 2304] and average-pool them into K slots. Training rows stream into
X^T X and X^T Y (X = segment features + one-hot slot, 1032 dims; Y = 2304), so no L5 tensors are stored. Validation
(MTT valid) and test (Song Describer) targets are kept to choose lambda and to evaluate. Writes W_<lambda>.npy for the
best lambda, plus stats.json (per-slot mean target norms for norm matching, lambda curve).
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PREFIX_SENTINEL = "§AUDIO§"
SYSTEM = ("You can hear. Music in the user's message reaches you directly as sound, and you listen to it. "
          "Answer from what you hear, briefly and concretely.")


def prompt_parts(tok, question):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Listen to this music: {PREFIX_SENTINEL}\n\n{question}"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="none")
    pre, post = text.split(PREFIX_SENTINEL)
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    # the template has no generation prompt: open the model turn in plain text (no thinking channel)
    return enc(pre), enc(post + "<|message_model|><|content_text|>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import mlx.core as mx
    import ears_core as ec
    ec.K = a.k
    data, out = Path(a.data), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X = {p.stem[2:]: np.load(p, mmap_mode="r") for p in data.glob("X_*.npy")}
    caps = [json.loads(l) for l in open(data / "captions.jsonl")]
    if a.limit:
        caps = caps[:a.limit]
    model, tok = ec.load()
    pre, _ = prompt_parts(tok, "Describe this music in one sentence.")
    H, K = 2304, a.k
    # three input designs, accumulated in the same pass (the targets are the expensive part):
    #  a: clip-mean MERT + one-hot slot -> slot k      c: segment k + one-hot slot -> slot k (re-pooled to K)
    #  b: all 8 segments concatenated (+ bias) -> all K slots jointly
    G = {"a": np.zeros((1024 + K, 1024 + K)), "c": np.zeros((1024 + K, 1024 + K)), "b": np.zeros((8193, 8193))}
    R = {"a": np.zeros((1024 + K, H)), "c": np.zeros((1024 + K, H)), "b": np.zeros((8193, K * H))}
    n_train = 0; norms = np.zeros(K); held = {"valid": ([], [], []), "test": ([], [], [])}

    emb_sum, emb_n = np.zeros(H), 0
    bx, by = [], []
    def flush_b():
        if bx:
            A, B = np.stack(bx), np.stack(by); G["b"] += A.T @ A; R["b"] += A.T @ B; bx.clear(); by.clear()
    t0 = time.time()
    for i, c in enumerate(caps):
        ids = pre + tok.encode(" " + c["text"].strip(), add_special_tokens=False)[:96]
        s = ec.prelude_states(model, ids)[len(pre):]
        if emb_n < 200000 and c.get("split", "train") == "train":
            m_ = ec.inner(model); e_ = m_.embed_norm(m_.embed(mx.array(ids[len(pre):])[None]))[0]
            emb_sum += np.array(e_.astype(mx.float32)).sum(0); emb_n += e_.shape[0]
        y = np.array(ec.pool8(s), dtype=np.float64)                    # [K, 2304]
        f = np.asarray(X[c["source"]][c["row"]], dtype=np.float64)    # [8, 1024]
        split = c.get("split", "train")
        if split in held:
            held[split][0].append(f.astype(np.float32)); held[split][1].append(y.astype(np.float32)); held[split][2].append(c)
        else:
            for v in "ac":
                x = design(f, v, K); G[v] += x.T @ x; R[v] += x.T @ y
            bx.append(design(f, "b", K)); by.append(y.reshape(-1))     # variant b: batched (a per-row outer is ~0.8 s)
            if len(bx) == 256:
                flush_b()
            n_train += 1; norms += np.linalg.norm(y, axis=1)
        if i % 2000 == 0:
            print(f"[ears] {i}/{len(caps)} captions, {time.time() - t0:.0f} s", flush=True)
    flush_b()
    norms /= max(n_train, 1)
    for sp, (fs, ys, cs) in held.items():
        if fs:
            np.save(out / f"F_{sp}.npy", np.stack(fs)); np.save(out / f"Y_{sp}.npy", np.stack(ys))
            with open(out / f"captions_{sp}.jsonl", "w") as fh:
                fh.writelines(json.dumps(c) + "\n" for c in cs)
    curves, best = {}, {}
    Fv = np.stack(held["valid"][0]).astype(np.float64) if held["valid"][0] else None
    Yv = np.stack(held["valid"][1]).astype(np.float64) if held["valid"][1] else None
    for v in "acb":
        D = G[v].shape[0]; pen = np.ones(D)
        if v in "ac":
            pen[1024:] = 1e-6
        else:
            pen[-1] = 1e-6
        scale = np.trace(G[v]) / D; curves[v] = {}
        for lam in [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]:
            Wv = np.linalg.solve(G[v] + lam * scale * np.diag(pen), R[v])
            if Fv is None:
                continue
            P = predict(Wv, Fv, v, K)
            curves[v][lam] = {"val_mse": float(((P - Yv) ** 2).mean()), "val_R@5": recall_at(P, Yv, 5)}
        lam = max(curves[v], key=lambda l: (curves[v][l]["val_R@5"], -curves[v][l]["val_mse"])) if curves[v] else 1e-2
        best[v] = lam
        np.save(out / f"W_{v}.npy", np.linalg.solve(G[v] + lam * scale * np.diag(pen), R[v]).astype(np.float32))
        print(f"[ears] variant {v}: lambda {lam} -> {curves[v].get(lam)}", flush=True)
    chosen = max(best, key=lambda v: curves[v][best[v]]["val_R@5"]) if Fv is not None else "a"
    np.save(out / "emb_mean.npy", (emb_sum / max(emb_n, 1)).astype(np.float32))
    json.dump({"k": K, "n_train_captions": n_train, "variant": chosen, "lambda": best, "curves": curves,
               "slot_norms": (norms / max(n_train, 1)).tolist(), "prefix_tokens": len(pre),
               "minutes": (time.time() - t0) / 60}, open(out / "stats.json", "w"), indent=1)
    print(f"[ears] fitted on {n_train} captions; chosen variant {chosen}", flush=True)


def design(f, v, K):
    """f: [8, 1024] MERT segments -> design rows for variant v."""
    eye = np.eye(K)
    if v == "a":
        return np.concatenate([np.repeat(f.mean(0)[None], K, 0), eye], 1)
    if v == "c":
        idx = np.linspace(0, f.shape[0], K + 1)
        g = np.stack([f[int(idx[i]):max(int(idx[i + 1]), int(idx[i]) + 1)].mean(0) for i in range(K)])
        return np.concatenate([g, eye], 1)
    return np.concatenate([f.reshape(-1), [1.0]])


def predict(W, F, v, K):
    """F: [n, 8, 1024] -> predicted prelude states [n, K, 2304]."""
    if v == "b":
        Xb = np.concatenate([F.reshape(len(F), -1), np.ones((len(F), 1))], 1)
        return (Xb @ W).reshape(len(F), K, -1)
    return np.stack([design(f, v, K) @ W for f in F])


def recall_at(P, Y, k):
    A = P.reshape(len(P), -1); B = Y.reshape(len(Y), -1)
    A = A / np.linalg.norm(A, axis=1, keepdims=True); B = B / np.linalg.norm(B, axis=1, keepdims=True)
    S = A @ B.T
    return float(np.mean([(S[i] > S[i, i]).sum() < k for i in range(len(P))]))


if __name__ == "__main__":
    main()

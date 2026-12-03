"""Inkling ears: shared pieces. Run with oMLX's Python (its patched Inkling 2 model, the same code oMLX serves):

    /opt/homebrew/Cellar/omlx/0.8.4/libexec/bin/python3.11

- load(): Inkling 2 Mini (4-bit MLX) + tokenizer, through oMLX's own loader and patches.
- prelude_states(ids): the prelude only (layers 0-5); returns h as it enters layer 6, i.e. the looped core's input
  (identical to the model's capture of visit 6): [T, 2304].
- pool8(states): average-pool T token states into 8 chunks -> [8, 2304].
- install(model): wraps layer 5 so that, during the prompt pass, its output at 8 placeholder positions is replaced by
  given vectors. The looped core (3 passes over layers 6-17) restarts from that prelude state every pass, so every
  pass sees the audio. Decode steps (one token) pass through untouched.
"""
from pathlib import Path

import mlx.core as mx
import numpy as np

MODEL = Path.home() / ".omlx/models/Inkling-2-Mini-oQ4e-mtp"
CORE_START = 6
K = 8


def load():
    from omlx.utils import model_loading as ml
    ml.maybe_apply_pre_load_patches(str(MODEL))
    if hasattr(ml, "_patch_mlx_lm_load_config"):
        ml._patch_mlx_lm_load_config()
    model, tok = ml.lm_load_compat(str(MODEL))
    return model, tok


def inner(model):
    return model.model if hasattr(model, "model") else model


def prelude_states(model, ids):
    m = inner(model)
    h = m.embed_norm(m.embed(mx.array(ids)[None]))
    blocks, tau = [], None
    for idx in range(CORE_START):
        layer = m.layers[idx]
        if not layer.sliding and tau is None:
            tau = layer.attn.log_tau(None, h.shape[1])
        h = layer(h, blocks, cache=None, bank=None, tau=None if layer.sliding else tau)
    return h[0]


def pool8(states):
    T = states.shape[0]
    edges = np.linspace(0, T, K + 1)
    out = []
    for k in range(K):
        a = int(np.floor(edges[k])); b = max(int(np.ceil(edges[k + 1])), a + 1)
        out.append(states[a:min(b, T)].astype(mx.float32).mean(0))
    return mx.stack(out)


class Injector:
    """Wraps a layer object; forwards attributes (sliding, attn, ...) to it."""
    def __init__(self, layer):
        object.__setattr__(self, "_layer", layer)
        object.__setattr__(self, "positions", None)
        object.__setattr__(self, "vectors", None)
        object.__setattr__(self, "emb", None)          # [2304]: written into the embedding block at the slots

    def __getattr__(self, name):
        return getattr(self._layer, name)

    def __setattr__(self, name, value):
        if name in ("positions", "vectors", "emb"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._layer, name, value)

    def __call__(self, h, blocks, **kw):
        out = self._layer(h, blocks, **kw)
        if self.positions is not None and out.shape[1] > max(self.positions):
            idx = mx.array(self.positions)
            out[:, idx, :] = self.vectors.astype(out.dtype)[None]
            if self.emb is not None and blocks:
                # Inkling's attention residuals keep the layer-0 embeddings as their own block, which every later layer
                # mixes in: replace the placeholder words' embeddings there too
                blocks[0][:, idx, :] = self.emb.astype(blocks[0].dtype)[None, None]
        return out


def install(model):
    m = inner(model)
    if not isinstance(m.layers[CORE_START - 1], Injector):
        m.layers[CORE_START - 1] = Injector(m.layers[CORE_START - 1])
    return m.layers[CORE_START - 1]

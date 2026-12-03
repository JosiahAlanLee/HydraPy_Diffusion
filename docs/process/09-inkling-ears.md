# 09 Inkling's ears: teaching a frozen language model to hear music

Inkling 2 Mini composes for the game through Leviathan, but until 3 December 2026 it composed blind. It wrote project
files, a render farm scored them (taste, comfort, spectrum), and it revised from the numbers. This doc records how it
was given hearing: what failed, what worked, the numbers, and how to run it again. The code is in
[`pipeline/ears/`](../../pipeline/ears/).

The short version: **a linear map into the model's hidden states failed; a small trained adapter into its input
embeddings works.** Inkling itself was never changed.

## Pieces

| Piece | What | Where |
|---|---|---|
| Listener | Inkling 2 Mini, 4-bit MLX (oQ4e), served by oMLX 0.8.4; prelude L0-5, looped core L6-17 x3, coda L18-23, hidden 2304, MoE 128 experts top 8 | Mac, `~/.omlx/models/Inkling-2-Mini-oQ4e-mtp` |
| Audio encoder | MERT-v1-330M, fp16: middle 30 s at 24 kHz mono, mean of hidden layers 6..18, frames pooled into 8 time segments -> `[8, 1024]` per clip | PC 4090: [`caption_feats_pc.py`](../../pipeline/ears/caption_feats_pc.py), [`listen_feats_pc.py`](../../pipeline/ears/listen_feats_pc.py) |
| Training data | MagnaTagATune audio (21,639 clips with captions) + LP-MusicCaps-MTT captions: 62,503 train, 24,052 valid | PC download; features copied to the Mac |
| Held-out test | Song Describer: 706 clips, 1,106 human captions, never trained on | same |

Audio never left Josiah's machines; the Mac only ever saw features.

## Attempt 1: ridge regression into the prelude (failed)

**Idea.** The looped core restarts from the prelude's output on every pass, so a vector written there is seen by all
three passes. For every caption, run the prelude over the caption text, pool its token states into 8 slots
`[8, 2304]`, and fit one closed-form ridge regression from the clip's MERT features to those states. At inference,
write the predicted 8 vectors over 8 placeholder tokens at the layer-5 output.

Code: [`ears_core.py`](../../pipeline/ears/ears_core.py) (prelude, pooling, the layer-5 injector),
[`ears_fit.py`](../../pipeline/ears/ears_fit.py), [`ears_eval.py`](../../pipeline/ears/ears_eval.py),
[`run_all.sh`](../../pipeline/ears/run_all.sh).

Things the wiring needed:
- **oMLX's own loader.** Plain `mlx_lm.load` does not build Inkling's patched model; `ears_core.load()` goes through
  `omlx.utils.model_loading` the same way the server does.
- **A generation prompt.** Inkling's chat template has none; the prompt ends with `<|message_model|><|content_text|>`
  by hand, with a system turn ("You can hear. Music in the user's message reaches you directly as sound...").
- **The embedding block.** Inkling's attention residuals keep the layer-0 embeddings as `blocks[0]`, which every later
  layer mixes back in. Overwriting only the layer-5 output let the placeholder word leak through; the injector
  overwrites `blocks[0]` at the slots too (with the mean caption-token embedding). Placeholder: `" sound"`, one token.
- **Batch the big accumulation.** Variant b's normal equations are `8193 x 8193` and `8193 x 18432`. A per-row outer
  product costs ~0.76 s, which would have been about 13 h for 62.5k captions; summing 256 rows at once with one matmul
  is ~500x faster. The caption pass then ran at ~40 captions/s (37 min).

**Result.** Three input designs were fitted (a: clip mean, b: all 8 segments jointly, c: segment k -> slot k); b won
on validation. On held-out Song Describer:

| measure | real audio | another clip's audio | no audio |
|---|---|---|---|
| retrieval R@5 (chance 0.005) | 0.005 | 0.005 | |
| instruments: music-vocab recall | 0.18 | 0.09 | 0.04 |
| mood: music-vocab recall | 0.01 | 0.00 | 0.01 |

Validation R@5 was 6-7x chance but tiny (0.14%). With audio injected Inkling mostly said it heard "a repetitive,
chant-like sequence of syllables, da, ta, na, la".

**Why it failed.** Ridge regression predicts the conditional mean: every clip got nearly the same 8 vectors, and the
model read 8 near-identical slots as one word repeated. Matching hidden states is also mostly matching a caption's
*wording*, not the music it describes.

## Attempt 2: a trained adapter into the input embeddings (works)

**Idea** (the LLaVA-style projector). A small MLP turns MERT's 8 segments into **32 audio tokens** (4 per segment),
written into Inkling's *input* embeddings at 32 placeholder positions in the user turn. Inkling stays frozen; only the
adapter trains, on the ordinary next-token loss of the clip's caption as Inkling's answer. It is taught by whether
Inkling then says the right thing.

Code: [`adapter.py`](../../pipeline/ears/adapter.py) (`train`, `eval`),
[`run_adapter.sh`](../../pipeline/ears/run_adapter.sh).

- **Adapter** (~21M params): per segment, `[segment + learned segment position, clip mean]` (2048) -> LayerNorm ->
  Linear 2048 -> GELU -> Linear `4 x 2304`, plus a learned per-token position; unit RMS, then a learned gain
  initialised to Inkling's `embed_norm` weight, so the audio tokens start at the scale of real words. MERT features are
  standardised per dimension (`mert_norm.npz`).
- **Prompt.** The same system turn; the user turn is `Listen to this music: <32 audio tokens>\n\n<question>`; the
  question is drawn from five "describe it" phrasings during training. Loss only on the answer tokens (caption, cut to
  80 tokens, plus `<|end_message|>`).
- **Training.** AdamW, lr 2e-4 (200-step warmup, cosine to 5%), weight decay 0.01, grad clip 1.0, batch 2, 6,000 steps
  (12,000 captions, about a fifth of an epoch), ~1.4 s/step, peak memory 26.5 GB. Batch 4 peaked at 32.6 GB, too
  close to the Mac's 36 GB. Run in resumable 1-hour GPU turns so queued Inkling jobs get the GPU in between; about
  2.5 h in all.

### Gradients through oMLX's kernels

oMLX runs Inkling on custom Metal kernels (`mx.fast.metal_kernel`), which have no backward pass. Every one of them,
though, has a plain-MLX branch it takes when `mx.default_device()` is not the GPU. `adapter.plain_mlx()` swaps the
`mx` name inside oMLX's kernel modules (`kernels`, `fused`, `expert_mma`, `verify_experts`, `verify_attention`) for a
proxy whose `default_device()` says CPU and forwards everything else to real MLX. The plain branches then run, still
on the GPU, and are differentiable. One more patch: the MoE router's top-k gather fails MLX's VJP ("Cannot calculate
VJP with respect to indices"), so the expert choice is held constant with `stop_gradient` (the routing weights still
get gradients). Nothing in the oMLX install changes; generation uses the normal fast kernels.

### Result

Validation loss (held-out MTT captions): 3.27 at step 0, 1.74 at 250 (mostly learning the captions' house style),
then a slow decline to 1.52 by 5,500, flat after.

Held-out Song Describer, 60 clips, greedy decoding, scored against the human captions (music-vocab recall: the share
of the human caption's instrument/genre/mood/tempo words that the answer uses):

| question | real audio | another clip's audio | no audio | distinct answers (audio) |
|---|---|---|---|---|
| Describe this music in one sentence. | **0.191** | 0.076 | 0.004 | 51/60 |
| What instruments do you hear? | **0.195** | 0.068 | 0.023 | 52/60 |
| What is the mood of this music? | **0.111** | 0.039 | 0.038 | 53/60 |
| Is the tempo slow, medium or fast? | **0.128** | 0.078 | 0.027 | 33/60 |

Real audio beats another clip's audio 2-3x on every question, including mood and tempo, which it was never trained to
answer. Examples (human caption -> Inkling with the real audio):
- indie song, acoustic guitar and a female voice -> "a female vocalist singing with a guitar accompaniment"
- jazz, solo sax intro -> "a blend of jazz and blues, with a captivating saxophone solo"
- grungy late-90s indie rock -> "a rock anthem... powerful male vocalist... driving guitar riff"
- house music -> "a pulsating techno beat, hypnotic synth melodies"

Limits:
- It writes in LP-MusicCaps' gushing style ("mesmerizing", "captivating"); those captions were written by an LLM
  from MTT tags.
- It falls back on "male vocalist with guitar" too often.
- It hears genre, instrument family, voice and broad mood, not rhythm, harmony or mix balance.
- 60 clips shows the effect is real, not its exact size.

## Listening to Leviathan renders

On 3 December the PC computed features for twelve of Inkling's own renders: Rust Gantry r1 and r2b, Iron Weir,
Salt Furnace, and Cold Relay and Ash Signal at four revisions each (the middle 30 s, plus consecutive 30 s windows).
[`listen.py`](../../pipeline/ears/listen.py) asked six questions per track, with a no-audio control. Full output
stays with the job (`heard.md`); what it showed:

**What it gets right: the broad category.** Every track came back as instrumental, dark electronic: "electronic
beats and ambient sounds", "haunting synth melodies", "no vocals", slow tempo. That is a fair one-line read of
Leviathan's industrial tracker music, from a model whose training set was mostly mainstream recordings. The no-audio
control is still the same "dull thuds or clicks" answer every time, so this is the audio talking.

**It tells some tracks apart, a little.**
- Ash Signal is the only one where it names percussion ("a mesmerizing drum beat") and leans "melancholic ballad".
- Salt Furnace gets "haunting synth melodies, futuristic", and two of its windows (30 s, 150 s) come back
  "fast-paced electronic track with a catchy beat".
- Cold Relay, Iron Weir and Rust Gantry are mostly the same stock sentence.

**What it cannot do yet:**
- **It no longer answers the question.** Asked "is anything harsh or unpleasant?" or "what would you change?", it
  replies with a caption ("a mesmerizing blend... hypnotic and serene"). Every training answer was a caption, so with
  audio present it is in caption mode. Without audio it still follows the question (the control, asked about
  harshness, talks about harshness). This is the adapter overriding the instruction, not Inkling losing the skill.
- **Revisions sound the same to it.** Rust Gantry r1 and r2b, and the four Cold Relay / Ash Signal revisions, get near
  identical answers. Its vocabulary is MTT's tags; the differences between revisions (clank brightness, sub level,
  width) have no words there.
- **It does not hear the clanks.** Rust Gantry r2b carries a comfort WARN for clanks at 4-10 kHz; Inkling calls it
  "serene".

So Inkling can hear *what kind of music* it made, but not yet *what is wrong with it*.

## How to run it again

On the Mac (Inkling unloaded through `gpu_turn.sh`, which every script below uses):

```bash
# features from the PC: X_<source>.npy [N, 8, 1024] fp16 + captions.jsonl {id, clip, source, split, text, row}
cat features/captions_mtt.jsonl features/captions_sdd.jsonl > features/captions.jsonl
pipeline/ears/run_adapter.sh ~/agent-jobs/inkling-ears-20261202/features ears/adapter_run   # train, then eval
pipeline/ears/run_all.sh ~/agent-jobs/inkling-ears-20261202/features                       # attempt 1, for comparison
```

To listen to new renders: have the PC run `listen_feats_pc.py` (same MERT recipe; middle 30 s plus consecutive 30 s
windows), then:

```bash
./gpu_turn.sh /opt/homebrew/Cellar/omlx/0.8.4/libexec/bin/python3.11 -u ears/listen.py LISTEN_DIR ears/adapter_run
```

Not in the repository: the audio, the features (2.9 GB of audio and ~360 MB of features stay on Josiah's machines),
and the trained adapter (`~/clip-diffusion/ears/adapter_run/`: 88 MB of weights, 177 MB of optimiser state).

## What to try next

- **Keep it answering questions.** Mix instruction data into training: the same clips with question-specific answers
  (instruments, mood, tempo, from MTT's tags) and some text-only turns, so audio does not force caption mode.
- **Train on music like Inkling's.** MTT is mostly mainstream recordings; Leviathan's industrial tracker music is far
  from it. Captioned renders (Inkling's own, with Josiah's notes and the render farm's measurements as captions)
  would teach it the words that matter for revision: harsh, muddy, too wide, clanks, sub.
- **More time resolution.** 8 segments per 30 s is ~4 s each; rhythm and attacks need more.
- **A full epoch** (~16 h at batch 2) and a check of whether validation loss keeps falling.
- **Close the loop**: render, listen, revise, inside one compose job.

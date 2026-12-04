# 10 Hearing mix problems: labelled data for Inkling's ears

[Doc 09](09-inkling-ears.md) ended with Inkling hearing *what kind of music* it had made but not *what was wrong with it*.
It called Rust Gantry "serene" despite the clanks, gave near-identical answers for four revisions of the same track, and
answered every question with a caption. MagnaTagATune's vocabulary has no words for mix problems, so it never learned them.

This doc records the next step, done on 3 December 2026: rendering Inkling's own tracks the game's way and handing it
their features, then building a labelled dataset of mix problems for it to learn from. Josiah's brief: "have it write some
new music and see what it thinks? See if we can get a feedback loop and then train it to be an audio engineer?"

Everything here runs on the PC (4090); the Mac writes captions and trains. Audio never leaves Josiah's machines: only
MERT features and measurements cross to the Mac. Code: [`pipeline/ears/`](../../pipeline/ears/)
(`listen_feats_pc.py`, `mix_feats_pc.py`, `wild_feats_pc.py`).

## 1. The render-listen loop

| Step | What | Where |
|---|---|---|
| Compose | Inkling writes a Leviathan project (`*.leviathan.json`) in a Mac job folder | Mac queue |
| Render | Leviathan `--export-heavy` -> hvcc -> score plugin (`nr_score_import.py`, -21.5 LUFS) -> `nr_heavy_render`, the game's own audio path; length = the chain's length | PC (`loop_test.sh`) |
| Score | comfort check (Josiah's hearing rules), taste model (his archive), spectral profile | PC |
| Features | MERT, same recipe as training: the middle 30 s, plus consecutive 30 s windows from 0 s (a last partial window is kept only if >= 10 s) so it can hear sections | PC (`listen_feats_pc.py`) |
| Listen | the adapter answers questions about the track | Mac (`listen.py`) |

Song length from a project is exact: `sum over chain entries of length / 4 / rate * 60 / bpm`, with rate Quarter 0.25,
Half 0.5, OneX 1, TwoX 2, FourX 4, EightX 8 (checked against a Carbon track: 300.43 s computed vs 300.43 s reported).

First listen set: 12 of Inkling's renders (Rust Gantry r1 and r2b, Iron Weir, Salt Furnace, Cold Relay and Ash Signal
at four revisions each), 72 windows. Then the first composition made to be listened to, "Cistern" (186 s, 7 windows):
taste 66.3 (nearest Unit Moebius on Bunker), comfort WARN for sharp high-band transients 47 dB over the median (Rust
Gantry r1 was 33, r2b 44).

## 2. The mix-variant dataset (synthetic problems, exact labels)

**Sources.** More sources beat more variants: 37 tracks, 193 windows.
- Inkling's 12 renders (60 windows).
- The 18 example tracks Neon wrote for Inkling's composer guide (6 tracks x 3 rounds, 72 windows).
- 7 of Carbon's Leviathan tracks: Breakvault r1-r3 and four Musika + RAVE tracks (61 windows).

**Variants.** Each 30 s window is kept as is, plus 12 processed copies, each with 1-3 distinct treatments drawn at
random. The seed is `zlib.crc32("source|version|start")`, so every variant can be rebuilt from its row. Processing is
stereo at 48 kHz. No processed audio is written: the parameters are the record.

| Treatment | Parameters |
|---|---|
| high shelf | 4 kHz, -9 / -5 / +5 / +9 dB |
| resonant peak (fake clank harshness) | +8 to +14 dB, Q 6, centre 2.5-9 kHz (log-uniform) |
| low shelf | 90 Hz, -9 / -5 / +5 / +9 dB |
| mid EQ | peak, Q 1, 300 Hz-2 kHz, -8 to +6 dB |
| width | mono, side x0.5, side x1.8 |
| crush | look-ahead peak compressor (+-5 ms), 10:1, threshold 20-30 dB under peak, release 60 ms, make-up to the original peak |
| soft clip | tanh, drive 6-18 dB, RMS matched |
| low-pass | 4th-order Butterworth, 3-6 kHz |

**Labels per row** (`mix.jsonl`): source, version, window, the treatments with exact parameters, and measurements of the
processed stereo window:
- band energy (dB relative to the total) for sub < 60 Hz, low 60-250, lowmid 250-800, mid 800-3k, high 3-8k, air > 8k;
- spectral centroid, crest factor, integrated loudness (BS.1770 with an approximate K-weighting), side/mid energy;
- the comfort checker's "steady high tone" seconds (a narrow peak >= 15 dB over its neighbourhood, above 3 kHz).

**Result:** 2,509 rows: 193 originals + 2,316 variants (774 with one treatment, 790 with two, 752 with three).

**Do the labels mean what they say?** Median change against the window's original, single-treatment variants only:

| Treatment | n | sub | low | mid | high | air | centroid (Hz) | crest | LUFS | side/mid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| high shelf -9 | 25 | 0.0 | 0.0 | -0.1 | -3.4 | -8.7 | -1.7 | 0.0 | 0.0 | 0.0 |
| high shelf +9 | 19 | 0.0 | 0.0 | +0.2 | +3.8 | +8.7 | +4.0 | 0.0 | 0.0 | 0.0 |
| low shelf -9 | 17 | -3.7 | +2.5 | +4.6 | +4.6 | +4.6 | +101 | +3.2 | -4.0 | +3.8 |
| low shelf +9 | 24 | +1.4 | -2.7 | -6.9 | -6.9 | -6.9 | -82 | +0.2 | +6.4 | -5.4 |
| resonant peak | 85 | 0.0 | 0.0 | 0.0 | +2.2 | +0.1 | +1.1 | 0.0 | 0.0 | 0.0 |
| low-pass | 123 | 0.0 | 0.0 | 0.0 | -0.9 | -26.9 | -0.2 | 0.0 | 0.0 | 0.0 |
| crush | 109 | -0.5 | +0.4 | +0.6 | +0.6 | +11.3 | +10.7 | -3.6 | +3.9 | +1.3 |
| soft clip | 89 | -0.1 | 0.0 | +0.1 | +0.4 | +0.9 | +2.0 | -2.7 | 0.0 | 0.0 |
| width side x1.8 | 25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0.2 | +5.1 |
| width mono | 36 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | -0.1 | (floor) |

Bands are relative to the total, so a low-shelf cut raises every other band. Two findings worth keeping:
- **Crushing adds air.** Heavy, fast compression adds about 11 dB in the band above 8 kHz: distortion products from the
  gain changes. A listener trained on this will hear crushed dynamics partly as brightness, which is how engineers hear
  it too.
- **MERT is blind to width.** It takes 24 kHz mono, so the width treatments change only the side/mid measurement, never
  the features. Label width from the measurements; do not ask Inkling to hear it until the encoder gets stereo.

## 3. The wild set (real problems, measured)

Josiah: "If we need examples of badly mastered audio, I have made tons of it." His raw live recordings from the Mac
Studio archive (Ableton "Live Recordings"; 59 takes, 8.5 h, 48 kHz, 38 mono track recordings and 21 stereo) are cut into
30 s windows. Each window gets the same features and measurements with no synthetic treatment, plus peak level, the
fraction of clipped samples (|x| >= 0.999) and DC offset; silent windows (under -50 LUFS) are skipped. He described the
material as "a very rich dataset on bad atonal techno": exactly the idiom Inkling writes in, so its mistakes are the
ones it is most likely to make. File: `wild.jsonl` + `X_wild.npy`.

**What the measurements say** (891 windows from all 59 takes, 144 silent windows skipped): the problems are not clipping.
No window has a clipped sample. The takes are **quiet and uneven**: median peak -17.5 dBFS, median loudness -27.9 LUFS,
spanning -41.3 to -19.3 LUFS (10th to 90th percentile), median crest 11.1 dB. **34 windows hold a steady high tone for
more than 2 s**, the comfort checker's "grates on tinnitus" case. So the real-world lessons for Inkling are gain staging,
level consistency and whining oscillators, which the synthetic set does not cover.

## 4. Pitfalls hit on the way

| Pitfall | Fix |
|---|---|
| A 3 ms attack compressor let transients through: crest went UP (18 -> 20.7 dB) instead of down | look-ahead envelope (max over +-5 ms, then release): crest 18 -> 13.5 dB, +3.5 LUFS |
| Python's `hash()` is randomised per process, so per-window seeds would not reproduce | seed with `zlib.crc32` of a string |
| Measuring took ~2 s per variant (the steady-tone measure): 2,500 variants = 80 min | process pool for treatment + measurement (10 workers), the GPU runs MERT in order: ~10 min |
| `python -P` keeps a stray `profile.py` in the scripts folder from shadowing the standard library, but then sibling scripts cannot be imported | append the folder to `sys.path` (never insert it first) |
| Two cross-machine jobs waiting on one marker file | write each data file first and the `*-DONE` marker last, so the Mac never reads a half-copied set |

## 5. How to run it again (PC)

```bash
cd ~/dev/shared/claude/audio-taste      # conda env audio-taste, HF_HOME=models/hf, MERT-v1-330M cached offline
HF_HOME=$PWD/models/hf flock ~/dev/shared/GPU-HEAVY.lock python -P -u mix_feats.py  OUT_MIX     # X_mix.npy, mix.jsonl
HF_HOME=$PWD/models/hf flock ~/dev/shared/GPU-HEAVY.lock python -P -u wild_feats.py OUT_WILD    # X_wild.npy, wild.jsonl
# listen features for new renders: listen_feats.py with TRACKS set to the render list
```

All three wait while a playtest is in progress or the game is running (the GPU rule in doc 08). On the Mac the outputs land
in `~/agent-jobs/inkling-ears-20261202/{listen,listen-cistern,mix,mix-wild}/`.

## 6. Next

- Captions and question/answer pairs from the labels (Mac): "the top end is dull", "a harsh resonance near 5 kHz",
  "crushed dynamics", "too much sub", each tied to measured amounts so answers can be graded.
- Retrain the adapter on MTT + the mix set + the wild set; test on held-out sources, not held-out windows of seen tracks.
- Close the loop inside one compose job: compose, render, listen, revise. The first test is whether it can now tell two
  revisions of the same track apart.

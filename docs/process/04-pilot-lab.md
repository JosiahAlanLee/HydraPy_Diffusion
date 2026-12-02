# 04: The pilot lab (feedback flights on a music clock)

[`pipeline/pilot_lab.py`](../../pipeline/pilot_lab.py), with [`animation/pilot_prep.py`](../../pipeline/animation/pilot_prep.py)
and [`animation/pilot_render.py`](../../pipeline/animation/pilot_render.py). This is a Deforum-style feedback lab:
- An art director writes each run: Inkling 2 Mini, a local multimodal model served by oMLX.
- The run is rendered in GPU turns.
- The director then watches filmstrips of the result and writes what it learned.

It started on the 2021 CLIP-guided diffusion core and moved to SD 1.5 (the author's own finetune). The author's old
music-video flights were made this way; this lab rebuilt the method and fixed what made them hard.

## A run
The director writes: init texture, prompt, Skip (strength = 1 - Skip), Mix, Deforum camera schedules (`zoom`,
`angle`, `tx`, `ty` as `frame:(expr)` with `t`, `s`, `b` (beats) and `bar`), and a sketch shader
`def shader(x, y, t, b)`. Schedules and shader run sandboxed; only numbers and images come out, and they are
validated and clamped.

Per frame:
1. warp the previous frame by the camera;
2. blend in the sketch at Mix;
3. sharpen lightly;
4. re-diffuse (Euler a, our own pinned noise);
5. hold the colour (see below).

| Setting | Value |
|---|---|
| Clock | 60 bpm, 12 fps |
| Run length | 12 beats of pre-roll (rendered, cut on a bar line) + 32 beats kept: 528 frames, 384 kept |
| Frame size | 768x384 |

## Rules the author set, and how they are enforced
- **Comfort rule.** His note: "That ratcheting twisting motion is going to make people seasick. Back and forth like
  that." The beat shapes **speed, never direction**.
  - Zoom is clamped to [1.0, 1.06] per frame: it only pushes in.
  - Pans are limited to ±2 px per frame.
  - A run may reverse rotation or pan at most **2 times** in the kept flight; a preflight counts reversals in the
    clamped schedules and sends the run back.
  - Write rates like `0.25 + 0.15*cos(2*pi*b)**2` (always positive), never `sin(2*pi*b)`.
- **Clock rule:** "the beat is an influence, not a pulse". Speeds swell with the beat; brightness never flashes.
- **Matching rule:** "the sketch's speed must match the movement, and its colour must match the prompt".
  - Sketch coordinates are **camera-world coordinates**: x, y ride the same accumulated zoom, rotation and pan as the
    picture (`A_i = a_i A_{i-1}`, `B_i = a_i B_{i-1} + t_i`, `wc = (pc - B) / A`). The sketch moves exactly with the
    flight without animating it.
  - Motion the sketch adds itself must stay under 3/255 per frame.
  - The prompt names the sketch's colours, and the init texture is recoloured to the sketch's palette.
- **Pre-roll:** "I usually had to cut the first 10 seconds of animation and then it would settle down." So 12 s are
  rendered and cut.

## Noise: camera-locked, entropy-locked, half time
- Noise is sampled in camera-world coordinates, so it rides the camera like the sketch (doc 02). Screen-fixed noise
  pinned the picture: 0-50% of the zoom carried through. Camera-locked noise carries 100%.
- **Entropy locking** (Aebrer's technique, CC0; HydraPy `EntropyLock`): a seed stream that, with probability p per
  draw, falls back to its starting seed. Once it falls back, it loops exactly, so textures recur like déjà vu while the
  camera carries you somewhere new each time.
- **Half time** (the author's suggestion for matching tempo without pulsing): one noise draw per **2 beats**, sliding
  smoothly between seeds. The stream loops after 4, 6 or 8 draws, i.e. 2, 3 or 4 bars.

## Colour control (three failed attempts, then the fix)
| Attempt | Result |
|---|---|
| Match every frame to frame 0 | The flight stayed dark (31/255). |
| Take contrast from frame 0 | Crushed (std 0.005). |
| Leave contrast free in the pre-roll | It ran away (0.33). |
| **Hold the mean to the kept sketch's average mean, the std to 0.6 x the sketch's std, from frame 0; recolour the init the same way** | Steady, readable, matches the prompt. |

## The "secret sauce": smoothing by low-strength re-diffusion
The author's method from his own animation work: "run the same footage again a frame at a time but after using flow
motion to interpolate frames and you run it on a very low strength. It helps with continuity."
[`animation/smooth_pass.py`](../../pipeline/animation/smooth_pass.py):
- Symmetric optical flow: coarse-to-fine Lucas-Kanade, sigma 10, lambda 1e-3.
- Flow-interpolated in-between frames.
- Each frame re-diffused at very low strength, so SD harmonises what the interpolation smeared.

Camera-derived flow was wrong for one flight, whose picture did not follow its camera (best-fit zoom 1.0), so the
estimated flow is used, kept stiff.

## Entropy-lock sketches with diffusion over and inside the loop
[`animation/entropy_lock.py`](../../pipeline/animation/entropy_lock.py) and
[`entropy_loop.py`](../../pipeline/animation/entropy_loop.py) render HydraPy patch 19 (an entropy-locked tear/shred
pattern), with diffusion over it and inside the feedback loop. Palettes are swappable (`PALETTES["verdigris"]`,
`recolour()`).

What failed:
- **Unchanged noise across a tear:** burn-in confetti. Fix: renew half the noise per frame.
- **Duplicated noise where `shred` magnifies:** blocky confetti. Fix: fresh noise there.
- **Detail piling into fibres.** Fix: a 50% sketch anchor and softening before the tear.

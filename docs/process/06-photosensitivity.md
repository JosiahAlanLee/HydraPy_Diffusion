# 06: Photosensitivity

**The rule:** for anything that leaves the machine, no flashing above 2 Hz, and no frame-to-frame luminance step of 10%
or more. This is the author's rule; it applies to every video, every loop and every texture that plays in the game.

## Two checkers
- **[`scenes/photosafe.py`](../../pipeline/scenes/photosafe.py)** (on the Mac): the conservative guard.
  - Relative luminance from linearised sRGB (Rec. 709 weights).
  - For each frame pair, the step in mean luminance over the whole frame **and over a 16x8 grid of regions**.
  - A *flash pair* is two opposite steps of 10% or more in the same region within 1 s.
  - Verdict: PASS, or CHECK if any regional step reaches 10%.
  - The region size scales with the frame, so cropping a frame makes the check stricter.
- **video_safety2 v2.1** (on the render PC): the calibrated verdict.
  - 160x100 analysis grid.
  - A WCAG-derived minimum flash area (0.006 sr).
  - A 2 Hz flash limit.
  - A red-flash test.
  - A counterphase test.
  - An unconditional whole-frame step limit.

  It runs on every output before it reaches the author, including in-engine captures of game textures.

The Mac's check is stricter than v2.1: it counts small local changes that are below the WCAG area. Things that pass v2.1
but fail photosafe are reviewed, not shipped blind.

## What failed, and the fix
| Case | Finding | Fix |
|---|---|---|
| Steady fly-throughs | photosafe flagged local steps; v2.1 PASS (0 events) | none needed; kept as a reference |
| Helmet loop v1 | bright violet veins on near-black, moving a full spacing every 8 frames: small patches pulsed at 1.5 Hz with **local steps up to 23%** on the rendered model (the sheet itself passed in UV space, 1.02%) | **half the speed, half the brightness, thinner veins**: predicted 19.9% → 5.4% on the shader alone; real result under 10% on the loop |
| Turning previews | a bright plate edge sweeping through a region gives a single large step (11.2%) | not a flash (single step, no reversal); the loop itself is judged on the still panel |

## Design rules that keep loops safe
- **Test the shader alone before spending GPU time.** The paint follows the shader closely enough that the shader's
  regional steps predict the result.
- **Move shape and hue, not brightness.** For fire, flame tongues travel along the surface at steady luminance; the
  brightness envelope per texel stays fixed across the loop.
- **Darkness mobs are the easy case.** Low luminance means small absolute steps.
- **Seam step = normal step.** The wrap from the last frame to the first must measure like any other step.
- **Slow, periodic drift**, on circles with the loop as period. Never on/off.

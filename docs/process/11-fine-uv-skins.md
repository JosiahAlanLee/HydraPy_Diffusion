# 11 Painted skins on finely charted models (the Steward, 3 December 2026)

[Doc 05](05-painted-mob-skins.md) painted looping skins for the darkness mobs: models with a few hundred UV charts,
delivered as a 4 x 4 flipbook of 512^2 cells in one 2048^2 sheet. The Steward (a stained-glass "fallen angel" built in
Armature, round 25) broke that format, and the fix is worth keeping. In play the same day, Josiah: "The SD rotoscoping
really works." (darkness mobs, painted loops plus the shader overlay.)

## What broke

| | Darkness mobs | Steward R25 |
|---|---|---|
| UV charts | hundreds | ~2,300 (Armature unwrap, one chart per small glass pane) |
| Triangles (game LOD) | 10-40k | 93,120 (672k unwelded IQM vertices) |
| 16-frame loop, 512^2 cells | clean | charts crushed to mush; a black band where the smallest charts vanished from the 512^2 bake; 66% of texels seen by a view |

A loop needs 16 frames in one texture (the engine cannot stream per-frame textures, doc 05), so each frame gets 512^2.
When most charts are a few texels across at 512, the reprojection has nothing to land on.

## The fix: one full-resolution frame

- `MOB_CELL=2048 MOB_VIEW=1024,1024 mob_skin.py MOB RUN --frames 0 1 ...` paints a single frame straight into the 2048^2
  layout (painted views at 1024^2). 54% of texels are reached by a view; the rest keep the original albedo through the
  usual fallback.
- The model's own animation carries the motion; the skin is static. For a loop on a model like this, first merge charts
  in Armature (`unwrap --chart-merge-angle`) until the charts survive 512^2.
- **Brightness.** The de-lit painted atlas came out about a third darker than the source (mean 8-bit luma 30 -> 20).
  Match it in linear light over the painted texels only: gain = mean(lin(original)) / mean(lin(painted)), then back to
  sRGB; untouched padding keeps the original.
- Settings used: KD 5.8, ControlNet depth 0.6 + lineart 0.5 from the mesh, skip 0.65 (about 0.35 denoise), seed 4242.

## New in `mob_skin.py`

- `MOB_CELL` (env): cell size; 512 by default, 2048 for one full-resolution frame.
- `MOB_VIEW=H,W` (env): overrides any mob's painted-view size.
- `neg` (per mob): its own negative prompt. The darkness mobs' default negative forbids amber, copper and warm colours; a
  warm stained-glass figure needs them.
- `kind="glass"`: a daylight stained-glass shader. Hue drifts slowly between warm and cool across the panes, plus a thin
  soot veil, with luminance held per point, so motion reads as colour and never as brightness. On the 16-frame test
  sheet: largest regional luminance step 0.03% (rule < 10%), whole-frame 0.001%, loop seam 0.02% vs 0.01% normal step.
- `glass_example` in `MOBS` shows the shape of a config.

## Engine check: a daylight clip

The Steward is meant for the game's second part, outdoors. A test-only courtyard map (open sky, sector light 255, a warm
key, cool fill and warm rim light attached to the figure) ran its clips in UZDoom: walk, ward, rakes both sides, rebuke,
turn, walk off; 730 frames at 35 fps, captured per tic offscreen.
- The first 1.2 s failed the flash check (a 13% whole-frame jump as the spawned lights settled). Trimmed, the clip
  passed (largest whole-frame step 0.58%).
- Josiah's verdict on the model itself: "an extremely rough first draft". The paint pipeline held; the mesh is the next
  round's work.

## Lesson for the table in doc 07

| Problem | Cause | Fix |
|---|---|---|
| Painted loop turns to mush on a finely charted model | 16 x 512^2 cells cannot hold thousands of tiny charts | one 2048^2 frame (static skin), or merge charts before looping |
| Painted atlas darker than the source | de-lighting divides by the view light; the painter darkens | linear-light gain match over painted texels |

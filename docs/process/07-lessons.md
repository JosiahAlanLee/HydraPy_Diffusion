# 07: Lessons and failure modes

Every problem hit while developing the process, what caused it, and what fixed it. Newest work at the bottom.

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | Material boils every frame | fresh noise per frame | pin the noise to the geometry (doc 02) |
| 2 | Picture sticks to the screen while the camera zooms (0-50% of the zoom carried) | screen-fixed noise | camera-locked noise: 100% carried |
| 3 | Smoothing pass made one flight worse | it used camera flow, but that flight's picture didn't follow its camera (best-fit zoom 1.0) | estimated Lucas-Kanade flow, kept stiff |
| 4 | Burn-in confetti in entropy loops | unchanged noise under a tear in a feedback loop | renew half the noise per frame |
| 5 | Blocky confetti | duplicated noise where `shred` magnifies | fresh noise there |
| 6 | Detail piles into fibres | feedback accumulates high frequencies | 50% sketch anchor, soften before the tear |
| 7 | Pilot flight dark (31/255) | colour locked to frame 0 | hold the kept-sketch mean, 0.6 x sketch std, from frame 0 |
| 8 | Contrast crushed (std 0.005) / ran away (0.33) | contrast taken from frame 0 / left free in the pre-roll | as 7 |
| 9 | Seasick ratcheting camera | beat-driven direction changes | comfort rule: the beat shapes speed only; zoom ≥ 1; ≤ 2 reversals; preflight |
| 10 | Nave overexposed | lights too hot | lowered |
| 11 | Patterns 32x too fine | Blender object coordinates are Armature map units (32/m) | drive patterns from world Position |
| 12 | Negative positions clipped in the EXR | the position pass can't store negatives as written | +10 m offset |
| 13 | Ribs poking through the vault | diagonal ribs not on the vault surface | rebuild them on the surface |
| 14 | Colour blotches | smooth (correlated) world noise | white integral noise |
| 15 | Burn-in on the nave | persistent noise + feedback | video-input mode: the init is the render, every frame |
| 16 | Only 17% noise persistence | sub-pixel integral lattice | lattice = 4 pixel footprints: 61% |
| 17 | Fly-throughs flicker too much to share | residual boil | TAA-style deflicker through the exact 3D camera |
| 18 | GAN detail shimmers | per-frame ESRGAN | carry the detail band along the flow (persist 0.7) |
| 19 | `gan_video --fps 12.0` crashed PyAV | float frame rate | integer `--fps` |
| 20 | Upscale over the 30 MiB send limit | full-size H.264 at crf 18 | re-encode at crf 24-26 (PyAV; there is no ffmpeg on the Mac) |
| 21 | Helmet armour painted black | material-id PNG is RGBA with alpha 0; `.convert("L")` reads 0 | read the R channel |
| 22 | Armature refused the candidates file | the manifest must sit beside or below the candidates file's folder | write candidates next to `cond/` |
| 23 | Tan fill inside the helmet (no-amber period) | Armature's neutral fallback is the material base colour | `material_tiles` in the candidates file |
| 24 | Helmet loop failed the flash rule on the model (23% at 1.5 Hz) | bright, fast veins | half speed, dimmer, thinner |
| 25 | A mob mesh reprojected 0.2% of texels | the mesh is wound inside out | flip at load by signed volume; abs facing in the weights |
| 26 | Pale plates blown out in the SD input | linear exposure gain on near-black albedo | gamma lift (invertible, never clips) |
| 27 | SD redesigned the creature at strength 0.5 | no geometric conditioning | ControlNet depth + lineart rendered from the mesh |
| 28 | Region prompts alone collapsed the views | regions steer content, not geometry | use with ControlNet |
| 29 | Body drifted brown | one global colour match | match per region |
| 30 | Rust stain on iron plates | prompt "battered iron" | negate rust, copper |
| 31 | Painted loop almost still (paint/shader correlation 0.20) | SD paints the shader's motion away | multiply the moving darkness back on top (overlay) |
| 32 | Creeping darkness invisible | the body was already near-black | lift the body to cold mid-tones so the dark has light to eat |

| 33 | Painted skin turned maroon | the shader kept 55% of a warm albedo; SD amplified it | 25% albedo, 75% cold luminance |
| 34 | Quadruped's fur smoothed to felt, tan bands added | ControlNet lineart traced from fur | no ControlNet for compact bodies |
| 35 | A warm speck read as a glowing eye | SD left a few bright warm texels | fixed-rule speck cleanup on the sheet |

## Habits that paid off
- **Dry-run every new path with the answer known.** Feed the shader through the reprojection and compare it per texel
  (0.55/255), before any GPU time.
- **Test one frame, look at it on the model, then render the loop.** One frame costs 1-2 minutes; a loop costs about
  20.
- **Predict the flash check from the shader alone.**
- **Measure the seam.** The wrap must equal a normal step.
- **Look at outputs on the model, not as atlases.** An atlas hides what the silhouette cut hides.

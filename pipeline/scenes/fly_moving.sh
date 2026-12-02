#!/bin/zsh
# Josiah's stack, the nave: 3D environment + moving HydraPy shader + a light diffusion pass on top.
# Render with the moving shader -> SD 5.8 at strength 0.35 (video-input, stone-pinned integral noise, deterministic
# Euler, fixed seed, cross-frame attention) -> light temporal filter (0.4) -> stabilised ESRGAN 4x.
cd ~/clip-diffusion
for s in 0 132 264 396; do
  e=$((s+132)); [[ -f $(printf "scenes/nave/render/beauty_moving/f%04d.png" $((e-1))) ]] && continue
  .venv/bin/python scenes/nave/turn.py scenes/nave/fly.sh beauty_moving $s $e 2>&1 | grep -E "NAVE|Error|Traceback"
done
.venv/bin/python -u scenes/nave/nave_diffuse.py scenes/nave/moving --beauty-dir render/beauty_moving --sampler euler \
    --noise integral --seed-policy fixed --skip 0.65 --mix 1.0 --cross-frame \
    --prompt "gothic cathedral nave at night, walls and piers inlaid with glowing cobalt and ice-blue glass mosaic in flowing geometric patterns, pale grey stone ribbed vault, blue lancet windows, violet rose window at the far end, dark fantasy, highly detailed oil painting:1.0 | text, watermark, signature, blurry, cartoon, flat, woman, person, face, figure, amber, orange, gold, brown, sepia, warm colours:-0.6" \
    2>&1 | grep -E "change per frame|Traceback|Error|worker failed"
.venv/bin/python scenes/deflicker.py nave --src moving --alpha 0.4 --out deflicker 2>&1 | grep -E "deflicker\]|Traceback|Error"
d=scenes/nave/moving/kept; rm -rf $d; mkdir -p $d
for i in $(seq 144 527); do ln -s ~/clip-diffusion/scenes/nave/moving/deflicker/f$(printf %04d $i).png $d/f$(printf %04d $((i-144))).png; done
.venv/bin/python -u animation/gan_video.py $d scenes/nave/moving/upscaled --fps 12 --crf 23 --send-width 1536 2>&1 | grep -E "\[gan\] \{|Traceback|Error" | cut -c1-260

#!/bin/zsh
# The steady pipeline, both scenes: video-input (no feedback), stone-pinned integral noise, deterministic Euler,
# one fixed seed, cross-frame attention, strength 0.6; then the motion-compensated temporal filter; then the
# stabilised ESRGAN at 4x (with a 1536-wide copy).
cd ~/clip-diffusion
for s in nave tower; do
  .venv/bin/python -u scenes/$s/${s}_diffuse.py scenes/$s/steady --sampler euler --noise integral --seed-policy fixed \
      --skip 0.4 --mix 1.0 --cross-frame 2>&1 | grep -E "change per frame|Traceback|Error|worker failed"
  .venv/bin/python scenes/deflicker.py $s --src steady --alpha 0.75 --out deflicker 2>&1 | grep -E "deflicker\]|Traceback|Error"
  d=scenes/$s/steady/kept; rm -rf $d; mkdir -p $d
  for i in $(seq 144 527); do ln -s ~/clip-diffusion/scenes/$s/steady/deflicker/f$(printf %04d $i).png $d/f$(printf %04d $((i-144))).png; done
  .venv/bin/python -u animation/gan_video.py $d scenes/$s/steady/upscaled --fps 12 --crf 23 --send-width 1536 2>&1 | grep -E "\[gan\] \{|Traceback|Error" | cut -c1-260
done

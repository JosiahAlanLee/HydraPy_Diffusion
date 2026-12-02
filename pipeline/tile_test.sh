#!/bin/zsh
cd ~/clip-diffusion
export ECHEVARIAN_CACHE_DIR=~/clip-diffusion/cache PYTHONWARNINGS=ignore HF_HUB_DISABLE_TELEMETRY=1
run() { .venv/bin/python -u echevarian_clip_diffusion_mps.py "$@" 2>&1 | tr '\r' '\n' | grep -E "\[done\]|Error"; }
run --tile --pyramid --init-image sketches/flagstones.png --skip-ratio 0.55 --tv-scale 0 --steps 28 --seed 11 --output out/tex2-flagstones.png \
    --prompt "worn dark flagstone floor of an ancient hell temple, cracked stone, top-down orthographic game texture:1.0 | blurry, text, perspective, horizon:-0.35"
run --tile --pyramid --init-image sketches/riveted.png --skip-ratio 0.55 --tv-scale 0 --steps 28 --seed 12 --output out/tex2-riveted.png \
    --prompt "rusted riveted steel wall panels, grimy industrial, flat orthographic game texture:1.0 | blurry, text, perspective:-0.35"

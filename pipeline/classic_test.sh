#!/bin/zsh
cd ~/clip-diffusion
export PYTHONWARNINGS=ignore HF_HUB_DISABLE_TELEMETRY=1
P="worn dark flagstone floor of an ancient hell temple, cracked stone, top-down orthographic game texture:1.0 | blurry, text, perspective, horizon:-0.35"
echo "== smoke test (10 steps, 256)"
.venv/bin/python -u classic_disco.py --prompt "$P" --size 256 --steps 8 --tile --init-image sketches/flagstones.png --skip 0.45 --output out/classic-smoke.png 2>&1 | tr '\r' '\n' | grep -E "done|Error|error|Traceback|line [0-9]" || exit 1
[[ -f out/classic-smoke.png ]] || exit 1
echo "== classic 2021 sampler: 512, ddim250, eta 0.8, flagstone sketch, tiled"
.venv/bin/python -u classic_disco.py --prompt "$P" --size 512 --steps 250 --tile --init-image sketches/flagstones.png --skip 0.45 --seed 11 --output out/classic-flagstones.png 2>&1 | tr '\r' '\n' | grep -E "done|Error|error|Traceback" | tail -3

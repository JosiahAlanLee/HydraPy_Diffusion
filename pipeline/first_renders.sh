#!/bin/zsh
cd ~/clip-diffusion
export ECHEVARIAN_CACHE_DIR=~/clip-diffusion/cache VERIFY_SHA256=0 PYTHONWARNINGS=ignore HF_HUB_DISABLE_TELEMETRY=1
P="Zdzislaw Beksinski monolithic cast iron tower rising from ash:1.0 | blurry, text:-0.35"
echo "=== 256 single stage"
/usr/bin/time -l .venv/bin/python -u echevarian_clip_diffusion_mps.py --prompt "$P" --size 256 --steps 28 --seed 2021 --output out/fixed-256.png 2>&1 | tr '\r' '\n' | grep -E "\[done\]|Error|peak memory footprint|real"
echo "=== 512 pyramid, perlin init"
/usr/bin/time -l .venv/bin/python -u echevarian_clip_diffusion_mps.py --prompt "$P" --pyramid --perlin-init --steps 28 --seed 2021 --output out/fixed-512.png 2>&1 | tr '\r' '\n' | grep -E "\[done\]|Error|peak memory footprint|real"

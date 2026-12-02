#!/bin/zsh
# Render the whole flight, both passes, in GPU turns of 132 frames (resumable: skips chunks already on disk).
cd ~/clip-diffusion
for pass in beauty position; do
  ext=png; [[ $pass == position ]] && ext=exr
  for s in 0 132 264 396; do
    e=$((s+132)); last=$(printf "scenes/nave/render/$pass/f%04d.$ext" $((e-1)))
    [[ -f $last ]] && { echo "$pass $s-$((e-1)) already done"; continue; }
    .venv/bin/python scenes/nave/turn.py scenes/nave/fly.sh $pass $s $e 2>&1 | grep -E "NAVE|Error|Traceback"
  done
done
ls scenes/nave/render/beauty | wc -l; ls scenes/nave/render/position | wc -l

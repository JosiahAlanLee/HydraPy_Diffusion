#!/bin/zsh
# Render the whole tower flight, both passes, in GPU turns of 132 frames (resumable).
cd ~/clip-diffusion
for pass in beauty position; do
  ext=png; [[ $pass == position ]] && ext=exr
  for s in 0 132 264 396; do
    e=$((s+132)); last=$(printf "scenes/tower/render/$pass/f%04d.$ext" $((e-1)))
    [[ -f $last ]] && { echo "$pass $s-$((e-1)) already done"; continue; }
    .venv/bin/python scenes/tower/turn.py scenes/tower/fly.sh $pass $s $e 2>&1 | grep -E "TOWER|Error|Traceback"
  done
done
ls scenes/tower/render/beauty | wc -l; ls scenes/tower/render/position | wc -l

#!/bin/zsh
# Inkling ears v2: train the audio adapter in 1-hour GPU turns (resumable), then evaluate on held-out Song Describer.
cd ~/clip-diffusion
D=${1:-$HOME/agent-jobs/inkling-ears-20261202/features}; O=${2:-ears/adapter_run}
PY=/opt/homebrew/Cellar/omlx/0.8.4/libexec/bin/python3.11
until [[ -f $O/TRAINED ]]; do
  ./gpu_turn.sh $PY -u ears/adapter.py train $D $O --batch 2 --max-steps 6000 --hours 1 2>&1 | grep --line-buffered "\[adapter\]\|Error\|Trace\|gpu_turn\] [a-z]* \(running\|did\)"
  rc=${pipestatus[1]}
  if [[ $rc == 3 || $rc == 5 ]]; then sleep 60; continue; fi
  [[ $rc == 0 ]] || { echo "[adapter] train turn failed (exit $rc)"; exit 1; }
  sleep 30      # let a queued Inkling job take the GPU between turns
done
./gpu_turn.sh $PY -u ears/adapter.py eval $D $O --n 60 2>&1 | grep -v "gpu_turn\|transformers" | tail -40
echo "ADAPTER DONE $O"

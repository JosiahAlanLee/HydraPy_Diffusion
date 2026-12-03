#!/bin/zsh
# Inkling ears, real data: fit (one prelude pass over every caption; variants a/b/c; lambda on MTT valid), then evaluate
# on held-out Song Describer. Each step in a GPU turn (Inkling unloaded from oMLX, queue held).
cd ~/clip-diffusion
D=${1:-$HOME/agent-jobs/inkling-ears-20261202}; O=ears/run_$(date +%m%d_%H%M)
PY=/opt/homebrew/Cellar/omlx/0.8.4/libexec/bin/python3.11
./gpu_turn.sh $PY ears/ears_fit.py $D $O/fit 2>&1 | grep --line-buffered "\[ears\]\|Error\|Trace"
./gpu_turn.sh $PY ears/ears_eval.py $O/fit $O/eval --n 60 2>&1 | grep -v "gpu_turn\|transformers" | tail -40
echo "EARS DONE $O"

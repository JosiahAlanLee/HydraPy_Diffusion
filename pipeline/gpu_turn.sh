#!/bin/zsh
# Run a command with the GPU to itself: hold the Inkling queue, wait for any running job, unload Inkling
# from oMLX, run the command, then always release the queue. Never runs alongside Inkling or a render.
#   gpu_turn.sh COMMAND [ARGS...]
set -u
Q=~/inkling-search/queue
OMLX=http://127.0.0.1:11434
MODEL=Inkling-2-Mini-oQ4e-mtp
held_by_us=0
release() { [[ $held_by_us == 1 ]] && rm -f $Q/PAUSE && echo "[gpu_turn] queue released"; }
trap release EXIT INT TERM

if [[ ! -e $Q/PAUSE ]]; then touch $Q/PAUSE; held_by_us=1; echo "[gpu_turn] queue held"; fi
while pgrep -f "run_job.py" >/dev/null; do echo "[gpu_turn] waiting for the running Inkling job"; sleep 30; done
if pgrep -fil "blender|hydra" >/dev/null; then echo "[gpu_turn] a render is running; not starting"; exit 3; fi
curl -s -X POST $OMLX/v1/models/$MODEL/unload >/dev/null
for i in {1..30}; do
  loaded=$(curl -s $OMLX/v1/models/status | python3 -c "import json,sys;print(any(m.get('loaded') or m.get('is_loading') for m in json.load(sys.stdin)['models']))" 2>/dev/null)
  [[ $loaded == False ]] && break; sleep 2
done
[[ ${loaded:-} == False ]] || { echo "[gpu_turn] Inkling did not unload; not starting"; exit 4; }
echo "[gpu_turn] Inkling unloaded; GPU free"
# Hold the same lock render_gate.py, hydra_gate.py and the pilot use, so a render from the PC is refused while
# this runs, and this never starts during a render.
/usr/bin/python3 -I -c '
import fcntl, subprocess, sys
from pathlib import Path
lock = open(Path.home() / "agent-jobs" / ".render.lock", "a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    print("[gpu_turn] a render or pilot run holds the GPU lock; not starting"); sys.exit(5)
print("[gpu_turn] GPU lock held", flush=True)
sys.exit(subprocess.call(sys.argv[1:]))
' "$@"

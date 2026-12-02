"""Run a command in a GPU turn, waiting politely for other GPU work (labs, renders, upscales) between their turns."""
import subprocess, sys, time
from pathlib import Path
HERE = Path.home() / "clip-diffusion"; sys.path.insert(0, str(HERE))
import art_loop as al
al.LOOP = HERE / "scenes/tower"
for attempt in range(240):
    if not al.wait_turn():
        sys.exit("stopped")
    r = subprocess.run([str(HERE / "gpu_turn.sh"), *sys.argv[1:]], cwd=HERE, capture_output=True, text=True)
    if r.returncode == 5 or "holds the GPU lock" in r.stdout:
        time.sleep(20); continue
    print(r.stdout[-3000:]); print(r.stderr[-2000:], file=sys.stderr)
    sys.exit(r.returncode)
sys.exit("gave up waiting for the GPU")

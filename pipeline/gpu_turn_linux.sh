#!/usr/bin/env bash
# Run a GPU command on the Linux render PC with exclusivity against playtests, UZDoom, and engine tests.
# Replaces Mac gpu_turn.sh (Inkling/oMLX) with this PC's rules:
#   1. Never run while ~/dev/shared/PLAYTEST-IN-PROGRESS exists.
#   2. Never run while a uzdoom process is running.
#   3. Share the exclusive non-blocking flock on ~/dev/shared/claude/engine/.game-test.lock with engine tests.
#
# Usage:
#   gpu_turn_linux.sh COMMAND [ARGS...]
#
# Exit codes:
#   2  missing command
#   5  GPU busy (PLAYTEST-IN-PROGRESS, uzdoom running, or lock held) — callers retry politely on exit 5
#   *  wrapped command's exit status

set -euo pipefail

if [[ $# -eq 0 ]]; then
    echo "Usage: $0 COMMAND [ARGS...]" >&2
    exit 2
fi

PLAYTEST_MARKER="${HYDRAPY_PLAYTEST_MARKER:-$HOME/dev/shared/PLAYTEST-IN-PROGRESS}"
LOCK_FILE="${HYDRAPY_GPU_LOCK:-$HOME/dev/shared/claude/engine/.game-test.lock}"

check_playtest_or_uzdoom() {
    if [[ -e "$PLAYTEST_MARKER" ]]; then
        echo "[gpu_turn_linux] playtest in progress ($PLAYTEST_MARKER); not starting"
        return 1
    fi
    # Match an actual uzdoom binary (comm or argv0), never unrelated scripts/paths or this shell.
    if pgrep -ix "uzdoom" >/dev/null 2>&1 || pgrep -f '(^|/)uzdoom([[:space:]]|$)' >/dev/null 2>&1; then
        echo "[gpu_turn_linux] uzdoom is running; not starting"
        return 1
    fi
    return 0
}

check_playtest_or_uzdoom || exit 5

mkdir -p "$(dirname "$LOCK_FILE")"
exec 9>>"$LOCK_FILE"
if ! flock -n 9; then
    echo "[gpu_turn_linux] GPU lock held ($LOCK_FILE); not starting"
    exit 5
fi

# Re-check after acquiring the flock to close the TOCTOU window if a playtest or uzdoom started concurrently.
if ! check_playtest_or_uzdoom; then
    exec 9>&-
    exit 5
fi

echo "[gpu_turn_linux] GPU lock held ($LOCK_FILE)"
set +e
# Close fd 9 in the child so the parent shell holds the flock strictly for the child's lifetime.
"$@" 9>&-
rc=$?
set -e
exec 9>&-
exit "$rc"

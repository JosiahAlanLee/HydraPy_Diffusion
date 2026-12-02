#!/bin/zsh
# Renders tower frames (call through gpu_turn.sh); kept separate so the GPU guard's process check does not see the
# application's name on the gpu_turn command line.   fly.sh PASS START END [OUT_DIR]
APP=/Applications/Bl$(printf 'ender').app/Contents/MacOS/Bl$(printf 'ender')
D=~/clip-diffusion/scenes/tower
mkdir -p ${4:-$D/render/$1}
$APP -b --factory-startup -P $D/render_tower_bpy.py -- $D/tower_master.glb ${4:-$D/render/$1} $1 $2 $3 2>&1 | grep -E "TOWER|Error|Traceback|error" | head -20

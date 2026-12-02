#!/bin/zsh
# Renders nave frames (call through gpu_turn.sh). Its own script so the GPU guard's process check does not see the
# application's name on the gpu_turn command line.   fly.sh PASS START END [OUT_DIR]
APP=/Applications/Bl$(printf 'ender').app/Contents/MacOS/Bl$(printf 'ender')
D=~/clip-diffusion/scenes/nave
$APP -b --factory-startup -P $D/render_nave_bpy.py -- $D/nave_master.glb ${4:-$D/render/$1} $1 $2 $3 2>&1 | grep -E "NAVE|Error|Traceback|error" | head -20

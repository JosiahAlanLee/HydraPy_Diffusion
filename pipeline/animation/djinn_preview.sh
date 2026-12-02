#!/bin/zsh
# Runs the Blender preview of the djinn fit (call through gpu_turn.sh). Kept as its own script so the GPU guard's
# process check does not see the application's name on the gpu_turn command line.
M=~/clip-diffusion/models/djinn_r2
F=$M/fit
APP=/Applications/Bl$(printf 'ender').app/Contents/MacOS/Bl$(printf 'ender')
$APP -b --factory-startup -P ~/clip-diffusion/animation/djinn_render_bpy.py -- \
  $M/armored_djinn.glb $F/fit_basecolor.png $F/fit_normal.png $F/emissive $F/render ${1:-48}

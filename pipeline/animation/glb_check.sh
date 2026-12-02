#!/bin/zsh
APP=/Applications/Bl$(printf 'ender').app/Contents/MacOS/Bl$(printf 'ender')
$APP -b --factory-startup -P ~/clip-diffusion/animation/glb_check_bpy.py -- "$1" 2>&1 | grep -E "glbcheck|Error|error"

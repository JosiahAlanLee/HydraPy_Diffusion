#!/bin/zsh
cd ~/clip-diffusion
PY=.venv/bin/python
$PY -u animation/sandwich2.py vermiculatum_wave animation/s2_mosaic --contrast 2.5 --skip 0.6 \
  --prompt "opus vermiculatum mosaic of dark basalt and slag tesserae set in deep soot-black mortar joints, ancient worn stone floor, seamless tiling texture, flat orthographic:1.0 | glossy smooth plastic, clean, new, cartoon:-0.6 | text, letters, watermark:-0.6"
$PY -u animation/sandwich2.py leaded_voronoi animation/s2_glass --skip 0.6 \
  --prompt "medieval leaded stained glass of a ruined angel tower, ruby, cobalt, amber and turquoise panes, cracked and soot-stained hand-blown glass, heavy dark lead cames, seamless tiling texture, flat orthographic:1.0 | glossy smooth plastic, clean, new, cartoon:-0.6 | text, letters, watermark:-0.6"

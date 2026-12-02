#!/usr/bin/env python3
"""Generate the Armature recipe for a spiral tower interior to fly up through (armature.recipe.v0.1, 32 u = 1 m).

    python3 make_tower.py > tower.json

A 60 m cylindrical tower (inner radius ~7.6 m) with a stone spiral stair of individual steps winding up the wall
(37.5 steps per turn, 0.2 m rise, 8 turns), an inner handrail, 12 ribs up the inner wall, a ring course every
7.5 m, lancet windows following the stair, and a dome with an open oculus at the top, glowing. The central shaft is
open: the camera spirals up through it. Z up, the tower's axis is the Z axis.
"""
import json
import math

U = 32.0
H_T = 60.0                    # wall height (m)
R_WALL = 8.4                  # lathe_shell radius (outer); wall 0.8 thick
WALL = 0.8
R_IN = R_WALL - WALL          # inner wall face
STEP_RISE, PER_TURN = 0.2, 37.5
N_STEPS = int(H_T / STEP_RISE) - 4
R0, R1 = 5.2, R_IN - 0.05     # stair spans from the open shaft edge to the wall
D_THETA = 2 * math.pi / PER_TURN


def u(*v):
    return [round(c * U, 3) for c in v]


parts = []

# Tower wall (open shell) and the dome with an open oculus.
parts.append({"name": "wall", "material": "pale_bone_stone_masonry", "shapes": [
    {"lathe_shell": {"origin": [0, 0, 0], "axis": [0, 0, 1], "up": [1, 0, 0], "wall": WALL * U, "segments": "ring", "steps": 6,
                     "meridian": [[0, R_WALL * U], [H_T * U, R_WALL * U]]}},
    {"lathe_shell": {"origin": u(0, 0, H_T), "axis": [0, 0, 1], "up": [1, 0, 0], "wall": WALL * U, "segments": "ring", "steps": 1,
                     "meridian": [{"ellipse": {"centre": 0.0, "radii": [12 * U, R_WALL * U], "from_deg": 90, "to_deg": 166,
                                               "steps": "dome"}}]}}]})

# Floor.
parts.append({"name": "floor", "material": "worn_stair_stone_masonry", "shapes": [{"lathe": {
    "origin": u(0, 0, -0.3), "axis": [0, 0, 1], "up": [1, 0, 0], "segments": "ring", "stations": [[0, R_WALL * U], [0.3 * U, R_WALL * U]]}}]})

# Spiral stair: one stone block per step, overlapping its neighbour a little so it reads as a continuous flight.
steps = []
for k in range(N_STEPS):
    th = k * D_THETA
    z = 0.6 + k * STEP_RISE
    rm = (R0 + R1) / 2
    radial = (math.cos(th), math.sin(th), 0.0)
    tang = (-math.sin(th), math.cos(th), 0.0)
    half = rm * D_THETA * 0.6
    c = (rm * radial[0], rm * radial[1], z)
    sec = lambda sgn: {"origin": u(c[0] + sgn * half * tang[0], c[1] + sgn * half * tang[1], c[2]), "normal": list(tang),
                       "up": [0, 0, 1], "profile": {"rect": [(R1 - R0) * U, 0.32 * U]}}
    steps.append({"loft": {"sections": [sec(-1), sec(1)]}})
parts.append({"name": "stair", "material": "worn_stair_stone_masonry", "shapes": steps})

# Handrail on the open side of the stair: a helix (circular profile, so the sweep's frame twist cannot show).
rail = []
for k in range(0, N_STEPS * 2 + 1):
    th = k * D_THETA / 2
    rail.append(u(R0 + 0.12, 0, 0))
    rail[-1] = u((R0 + 0.12) * math.cos(th), (R0 + 0.12) * math.sin(th), 0.6 + k * STEP_RISE / 2 + 1.0)
parts.append({"name": "handrail", "material": "verdigris_copper_metal", "shapes": [{"sweep": {
    "path": rail, "profile": {"circle": 0.07 * U, "segments": "pipe"}, "up": [1, 0, 0]}}]})

# Ribs up the inner wall, and ring courses every 7.5 m.
rib = lambda z: {"origin": u(R_IN - 0.15, 0, z), "normal": [0, 0, 1], "up": [1, 0, 0], "profile": {"rect": [0.5 * U, 0.35 * U]}}
parts.append({"name": "wall_ribs", "material": "verdigris_copper_metal", "shapes": [{
    "loft": {"sections": [rib(0.0), rib(H_T)]},
    "copies": {"rotate": {"axis": [0, 0, 1], "origin": [0, 0, 0], "count": 12, "start_deg": 15}}}]})
parts.append({"name": "ring_courses", "material": "verdigris_copper_metal", "shapes": [{
    "sweep": {"path": [{"arc": {"centre": [0, 0, 0], "u": [1, 0, 0], "v": [0, 1, 0], "radius": (R_IN - 0.15) * U,
                                "from_deg": 0, "to_deg": 360, "steps": "ring"}}],
              "closed": True, "profile": {"rect": [0.45 * U, 0.3 * U]}, "up": [0, 0, 1]},
    "copies": {"translate": [[0, 0, z * U] for z in (7.5, 15, 22.5, 30, 37.5, 45, 52.5, 60)]}}]})

# Lancet windows on the inner wall, following the stair (four per turn), standing just proud of the wall face.
lancet = [[-0.6, 0.0], [0.6, 0.0], [0.6, 2.2]]
for deg in range(15, 61, 15):
    t = math.radians(deg); lancet.append([round(-0.6 + 1.2 * math.cos(t), 4), round(2.2 + 1.2 * math.sin(t), 4)])
for deg in range(45, -1, -15):
    t = math.radians(deg); lancet.append([round(0.6 - 1.2 * math.cos(t), 4), round(2.2 + 1.2 * math.sin(t), 4)])
pts = []
for x, y in lancet:
    if not pts or abs(x - pts[-1][0]) > 1e-6 or abs(y - pts[-1][1]) > 1e-6:
        pts.append([round(x * U, 3), round(y * U, 3)])
if abs(pts[0][0] - pts[-1][0]) < 1e-6 and abs(pts[0][1] - pts[-1][1]) < 1e-6:
    pts.pop()
wins = []
for k in range(0, N_STEPS, int(PER_TURN / 4)):
    th = k * D_THETA + D_THETA * 4.5        # a little ahead of the step, above the treads
    z = 0.6 + k * STEP_RISE + 1.6
    radial = (math.cos(th), math.sin(th))
    sec = lambda r: {"origin": u(r * radial[0], r * radial[1], z), "normal": [-radial[0], -radial[1], 0], "up": [0, 0, 1],
                     "profile": {"points": pts}}
    wins.append({"loft": {"sections": [sec(R_IN - 0.02), sec(R_IN - 0.14)]}})
parts.append({"name": "lancet_glass", "material": "window_glass", "shapes": wins})

# The oculus light, just above the dome's opening.
parts.append({"name": "oculus_light", "material": "oculus_glass", "shapes": [{"lathe": {
    "origin": u(0, 0, H_T + 11.9), "axis": [0, 0, 1], "up": [1, 0, 0], "segments": "ring",
    "stations": [[0, 2.6 * U], [0.15 * U, 2.6 * U]]}}]})

recipe = {
    "schema": "armature.recipe.v0.1", "name": "spiral_tower_flythrough",
    "summary": "Spiral tower interior to fly up through: 60 m cylinder, stone spiral stair of individual steps, handrail, "
               "wall ribs, ring courses, lancet windows following the stair, dome with an open oculus. Z up, map units.",
    "detail": {"game": {"ring": 48, "dome": 12, "pipe": 8}, "master": {"ring": 96, "dome": 28, "pipe": 12}},
    "materials": [
        {"name": "pale_bone_stone_masonry", "base_color": [0.42, 0.4, 0.35, 1.0], "roughness": 0.85},
        {"name": "worn_stair_stone_masonry", "base_color": [0.3, 0.3, 0.28, 1.0], "roughness": 0.75},
        {"name": "verdigris_copper_metal", "base_color": [0.2, 0.42, 0.36, 1.0], "metallic": 0.6, "roughness": 0.55},
        {"name": "window_glass", "base_color": [0.75, 0.95, 0.85, 1.0], "roughness": 0.2},
        {"name": "oculus_glass", "base_color": [0.9, 1.0, 0.95, 1.0], "roughness": 0.2}],
    "parts": parts,
    "sockets": [{"name": "flight_start", "position": u(1.5, 0, 3.0), "description": "Camera start in the open shaft."},
                {"name": "oculus", "position": u(0, 0, H_T + 11.9), "description": "Light at the top of the dome."}]}
print(json.dumps(recipe, indent=1))

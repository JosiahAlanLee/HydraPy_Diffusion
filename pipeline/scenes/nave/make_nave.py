#!/usr/bin/env python3
"""Generate the Armature recipe for a gothic nave to fly through (armature.recipe.v0.1, map units: 32 u = 1 m).

    python3 make_nave.py > nave.json

The nave runs along +X (Armature's forward), +Y left, +Z up. 14 bays of 6 m; equilateral pointed transverse arches
spring from turned piers at 8 m and peak at about 17.7 m; four diagonal half-ribs per bay meet a ridge rib at each
bay's crown; a faceted pointed vault sits behind the ribs; side walls carry one glowing lancet window per bay; the far
end wall carries a rose window, which sits at the vanishing point of a flight straight down the nave.
"""
import json
import math

U = 32.0                      # map units per metre
BAYS, BAY = 14, 6.0           # bays and bay length (m)
Y_P, Z_S = 5.6, 8.0           # pier line (half span) and springing height (m)
R = 2 * Y_P                   # equilateral pointed arch: radius = span
Z_A = Z_S + R * math.sin(math.radians(60))   # apex height
LENGTH = BAYS * BAY
WALL_Y = 6.3                  # side walls, just behind the piers


def u(*v):
    return [round(c * U, 3) for c in v]


def norm(v):
    n = math.sqrt(sum(c * c for c in v))
    return [c / n for c in v]


def arch_point(side, deg, offset=0.0):
    """Point on the transverse arch (side +1: half springing at +Y), offset outward along its normal (m)."""
    c = (-side * Y_P, Z_S)                     # each half is centred at the opposite springing point
    t = math.radians(deg)
    n = (side * math.cos(t), math.sin(t))      # outward normal = radial direction
    return (c[0] + (R + offset) * n[0], c[1] + (R + offset) * n[1]), n


xs_ribs = [[i * BAY * U, 0, 0] for i in range(BAYS + 1)]
xs_bays = [[i * BAY * U, 0, 0] for i in range(BAYS)]

parts = []

# Piers: turned shafts on both sides of every rib line.
pier_offsets = [[i * BAY * U, 0, 0] for i in range(BAYS + 1)] + [[i * BAY * U, -2 * Y_P * U, 0] for i in range(BAYS + 1)]
parts.append({"name": "piers", "material": "dark_umber_masonry", "shapes": [{
    "lathe": {"origin": u(0, Y_P, 0), "axis": [0, 0, 1], "up": [1, 0, 0], "segments": "ring",
              "stations": [[0, 0.78 * U], [0.45 * U, 0.78 * U], [0.6 * U, 0.55 * U], [Z_S * U - 0.7 * U, 0.46 * U],
                           [Z_S * U - 0.35 * U, 0.62 * U], [Z_S * U, 0.66 * U]]},
    "copies": {"translate": pier_offsets}}]})

# Transverse ribs: two swept half arcs per rib line, meeting at the apex.
rib_shapes = []
for side in (1, -1):
    rib_shapes.append({"sweep": {
        "path": [{"arc": {"centre": u(0, -side * Y_P, Z_S), "u": [0, side, 0], "v": [0, 0, 1], "radius": R * U,
                          "from_deg": 0, "to_deg": 60.5, "steps": "arch"}}],
        "profile": {"rect": [0.55 * U, 0.75 * U]}, "up": [1, 0, 0]},
        "copies": {"translate": xs_ribs}})
parts.append({"name": "transverse_ribs", "material": "bronze_rib_metal", "shapes": rib_shapes})

# Diagonal half-ribs: from each bay corner up to the crown at the bay's centre, lying ON the pointed vault, so they
# hug the webbing instead of cutting through it: above the diagonal's plan line, at the vault's height for that y.
def vault_z(y):
    return Z_S + math.sqrt(max(R * R - (abs(y) + Y_P) ** 2, 0.0))


diag = []
for cx in (0.0, BAY):
    for side in (1, -1):
        pts = []
        for k in range(0, 25):
            s_ = k / 24
            y = side * Y_P * (1 - s_) ** 1.0
            x = cx + (BAY / 2 - cx) * s_
            pts.append(u(x, y, min(vault_z(y), Z_A) - 0.02))
        d = (BAY / 2 - cx, -side * Y_P)
        a = math.hypot(*d)
        diag.append({"sweep": {"path": pts, "profile": {"rect": [0.36 * U, 0.5 * U]}, "up": [-d[1] / a, d[0] / a, 0]},
                     "copies": {"translate": xs_bays}})
parts.append({"name": "diagonal_ribs", "material": "bronze_rib_metal", "shapes": diag})

# Ridge rib along the crown line.
parts.append({"name": "ridge_rib", "material": "bronze_rib_metal", "shapes": [{"sweep": {
    "path": [u(0, 0, Z_A - 0.15), u(LENGTH, 0, Z_A - 0.15)], "profile": {"rect": [0.4 * U, 0.4 * U]}, "up": [0, 0, 1]}}]})

# Vault: a faceted pointed barrel behind the ribs, one lofted strip per facet, running the whole nave.
vault = []
steps = 10
for side in (1, -1):
    for k in range(steps):
        t0, t1 = 60.5 * k / steps, 60.5 * (k + 1) / steps
        (p0, _), (p1, _) = arch_point(side, t0, 0.5), arch_point(side, t1, 0.5)
        mid = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
        seg = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        _, n = arch_point(side, (t0 + t1) / 2)
        up = [0, n[0], n[1]]
        vault.append({"loft": {"sections": [
            {"origin": u(-0.5, mid[0], mid[1]), "normal": [1, 0, 0], "up": up, "profile": {"rect": [seg * 1.04 * U, 0.3 * U]}},
            {"origin": u(LENGTH + 0.5, mid[0], mid[1]), "normal": [1, 0, 0], "up": up, "profile": {"rect": [seg * 1.04 * U, 0.3 * U]}}]}})
parts.append({"name": "vault", "material": "dark_umber_masonry", "shapes": vault})

# Side walls up to the springing, plus a cornice ledge where the vault begins.
walls = []
for side in (1, -1):
    for (y, z, w, h) in ((side * WALL_Y, (Z_S + 0.4) / 2, 0.4, Z_S + 0.4), (side * (WALL_Y - 0.35), Z_S + 0.1, 1.2, 0.35)):
        sec = lambda x: {"origin": u(x, y, z), "normal": [1, 0, 0], "up": [0, 0, 1], "profile": {"rect": [w * U, h * U]}}
        walls.append({"loft": {"sections": [sec(-0.5), sec(LENGTH + 0.5)]}})
parts.append({"name": "walls", "material": "dark_umber_masonry", "shapes": walls})

# Lancet windows: a glowing glass panel per bay on each wall, standing just proud of the wall face.
lancet = [[-1.0, 0.0], [1.0, 0.0], [1.0, 3.4]]
for deg in range(10, 61, 10):                  # pointed head: two arcs of radius 2 (equilateral over a 2 m width)
    t = math.radians(deg)
    lancet.append([round(-1.0 + 2.0 * math.cos(t), 4), round(3.4 + 2.0 * math.sin(t), 4)])
for deg in range(50, -1, -10):
    t = math.radians(deg)
    lancet.append([round(1.0 - 2.0 * math.cos(t), 4), round(3.4 + 2.0 * math.sin(t), 4)])
lancet = [[x * U, y * U] for x, y in lancet[:-1]] + [[-1.0 * U, 3.4 * U]]
dedup = []
for pt in lancet:
    if not dedup or (abs(pt[0] - dedup[-1][0]) > 1e-6 or abs(pt[1] - dedup[-1][1]) > 1e-6):
        dedup.append(pt)
if abs(dedup[0][0] - dedup[-1][0]) < 1e-6 and abs(dedup[0][1] - dedup[-1][1]) < 1e-6:
    dedup.pop()
windows = []
for side in (1, -1):
    face = side * (WALL_Y - 0.2)
    sec = lambda y: {"origin": u(BAY / 2, y, 1.8), "normal": [0, -side, 0], "up": [0, 0, 1], "profile": {"points": dedup}}
    windows.append({"loft": {"sections": [sec(face), sec(face - side * 0.12)]}, "copies": {"translate": xs_bays}})
parts.append({"name": "lancet_glass", "material": "amber_glass", "shapes": windows})

# Floor.
fs = lambda x: {"origin": u(x, 0, -0.15), "normal": [1, 0, 0], "up": [0, 0, 1], "profile": {"rect": [14 * U, 0.3 * U]}}
parts.append({"name": "floor", "material": "floor_stone_masonry", "shapes": [{"loft": {"sections": [fs(-2), fs(LENGTH + 2)]}}]})

# End wall: the nave's cross-section, closing the far end; a rose window and its tracery at the vanishing point.
EW = R + 0.8 - Y_P                      # the end wall's half width at the springing (its arch is the nave's, 0.8 m out)
outline = [[-EW * U, -0.3 * U], [EW * U, -0.3 * U]]
for deg in range(0, 61, 6):              # up the +Y side of the arch to the apex (convex all the way round)
    (p, _) = arch_point(1, deg, 0.8)
    outline.append([round(p[0] * U, 3), round(p[1] * U, 3)])
for deg in range(54, -1, -6):            # and down the -Y side
    (p, _) = arch_point(-1, deg, 0.8)
    outline.append([round(p[0] * U, 3), round(p[1] * U, 3)])
ew = lambda x: {"origin": u(x, 0, 0), "normal": [1, 0, 0], "up": [0, 0, 1], "profile": {"points": outline}}
parts.append({"name": "end_wall", "material": "dark_umber_masonry", "shapes": [{"loft": {"sections": [ew(LENGTH + 0.5), ew(LENGTH + 1.0)]}}]})
ROSE_X, ROSE_Z, ROSE_R = LENGTH + 0.35, 11.2, 3.6
parts.append({"name": "rose_glass", "material": "rose_glass", "shapes": [{"lathe": {
    "origin": u(ROSE_X, 0, ROSE_Z), "axis": [1, 0, 0], "up": [0, 0, 1], "segments": "rose",
    "stations": [[0, ROSE_R * U], [0.12 * U, ROSE_R * U]]}}]})
tracery = [{"sweep": {"path": [{"arc": {"centre": u(ROSE_X - 0.15, 0, ROSE_Z), "u": [0, 1, 0], "v": [0, 0, 1], "radius": rr * U,
                                        "from_deg": 0, "to_deg": 360, "steps": "rose"}}],
                      "closed": True, "profile": {"circle": 0.16 * U, "segments": "pipe"}, "up": [1, 0, 0]}}
           for rr in (ROSE_R, ROSE_R * 0.55, ROSE_R * 0.18)]
for k in range(12):
    t = math.radians(k * 30)
    a, b = (0, math.cos(t), math.sin(t)), ROSE_R * 0.18
    tracery.append({"sweep": {"path": [u(ROSE_X - 0.15, a[1] * b, ROSE_Z + a[2] * b),
                                       u(ROSE_X - 0.15, a[1] * ROSE_R, ROSE_Z + a[2] * ROSE_R)],
                              "profile": {"rect": [0.18 * U, 0.18 * U]}, "up": [1, 0, 0]}})
parts.append({"name": "rose_tracery", "material": "bronze_rib_metal", "shapes": tracery})

recipe = {
    "schema": "armature.recipe.v0.1", "name": "gothic_nave_flythrough",
    "summary": "Gothic nave to fly through: 14 bays of 6 m, pointed transverse and diagonal ribs on turned piers, "
               "faceted vault, lancet windows, rose window at the far end. +X down the nave, Z up, map units.",
    "detail": {"game": {"ring": 20, "arch": 14, "rose": 40, "pipe": 8},
               "master": {"ring": 40, "arch": 32, "rose": 96, "pipe": 12}},
    "materials": [
        {"name": "dark_umber_masonry", "base_color": [0.11, 0.075, 0.05, 1.0], "roughness": 0.85},
        {"name": "floor_stone_masonry", "base_color": [0.09, 0.07, 0.055, 1.0], "roughness": 0.7},
        {"name": "bronze_rib_metal", "base_color": [0.32, 0.2, 0.09, 1.0], "metallic": 0.7, "roughness": 0.45},
        {"name": "amber_glass", "base_color": [0.95, 0.6, 0.2, 1.0], "roughness": 0.2},
        {"name": "rose_glass", "base_color": [0.95, 0.5, 0.18, 1.0], "roughness": 0.2}],
    "parts": parts,
    "sockets": [{"name": "flight_start", "position": u(2.0, 0, 6.0), "description": "Camera start: looking +X down the nave."},
                {"name": "rose_window", "position": u(ROSE_X, 0, ROSE_Z), "description": "Vanishing point of the flight."}]}
print(json.dumps(recipe, indent=1))

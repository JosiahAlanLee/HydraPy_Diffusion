#!/usr/bin/env python3
"""Cut a rendered panel into its tiles and make a review preview.

    panel_split.py PANEL.png [--grid 2]
      -> PANEL_tiles/r0c0.png ... (512 px each, place them as rows/columns)
      -> PANEL_preview.jpg: left, the tiles pulled apart with gaps; right, the whole panel repeated 2x2 (seam check)
"""
import sys
from pathlib import Path

from PIL import Image


def main():
    src = Path(sys.argv[1])
    g = int(sys.argv[sys.argv.index("--grid") + 1]) if "--grid" in sys.argv else 2
    im = Image.open(src).convert("RGB")
    side = im.width // g
    out = src.with_name(src.stem + "_tiles"); out.mkdir(exist_ok=True)
    gap, ps = 12, 512
    t = ps // g
    apart = Image.new("RGB", (ps + gap * (g - 1), ps + gap * (g - 1)), (16, 16, 16))
    for r in range(g):
        for c in range(g):
            tile = im.crop((c * side, r * side, (c + 1) * side, (r + 1) * side))
            tile.save(out / f"r{r}c{c}.png")
            apart.paste(tile.resize((t, t), Image.LANCZOS), (c * (t + gap), r * (t + gap)))
    rep = Image.new("RGB", (im.width * 2, im.height * 2))
    for r in range(2):
        for c in range(2):
            rep.paste(im, (c * im.width, r * im.height))
    rep = rep.resize((ps, ps), Image.LANCZOS)
    prev = Image.new("RGB", (apart.width + gap + ps, max(apart.height, ps)), (16, 16, 16))
    prev.paste(apart, (0, 0)); prev.paste(rep, (apart.width + gap, 0))
    prev.save(src.with_name(src.stem + "_preview.jpg"), quality=90)
    print(out, src.with_name(src.stem + "_preview.jpg"))


if __name__ == "__main__":
    main()

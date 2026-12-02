#!/usr/bin/env python3
"""Turn a sandwich run into things to watch: MP4s (PyAV, no ffmpeg needed) and a 2x2-tiled GIF for seam checks.

    make_media.py RUN_DIR [--fps 60]
      -> RUN_DIR/shaded.mp4      the post-shaded 60 fps loop (preview lighting baked in)
      -> RUN_DIR/albedo.mp4      the diffusion keyframes alone, interpolated frames excluded (what the game would use)
      -> RUN_DIR/shaded_2x2.gif  the shaded loop tiled 2x2, so any seam or pop shows
"""
import glob, sys
from pathlib import Path

import av
import numpy as np
from PIL import Image


def write_mp4(paths, out, fps):
    first = Image.open(paths[0]).convert("RGB")
    c = av.open(str(out), "w")
    s = c.add_stream("libx264", rate=fps)
    s.width, s.height, s.pix_fmt = first.width, first.height, "yuv420p"
    s.options = {"crf": "16"}
    for p in paths:
        for pkt in s.encode(av.VideoFrame.from_ndarray(np.asarray(Image.open(p).convert("RGB")), format="rgb24")):
            c.mux(pkt)
    for pkt in s.encode():
        c.mux(pkt)
    c.close()


def main():
    rd = Path(sys.argv[1])
    fps = int(sys.argv[sys.argv.index("--fps") + 1]) if "--fps" in sys.argv else 60
    shaded = sorted(glob.glob(str(rd / "frames_60fps/frame_*.png")))
    keys = sorted(glob.glob(str(rd / "unet_keyframes/unet_*.png")))
    write_mp4(shaded * 3, rd / "shaded.mp4", fps)          # three loops, so the wrap point is visible
    write_mp4(keys * 3, rd / "albedo.mp4", max(1, fps // 4))
    gif = []
    for p in shaded:
        im = Image.open(p).convert("RGB"); w = im.width
        t = Image.new("RGB", (2 * w, 2 * w))
        for r in range(2):
            for c in range(2):
                t.paste(im, (c * w, r * w))
        gif.append(t.resize((min(2 * w, 512), min(2 * w, 512)), Image.LANCZOS))
    gif[0].save(rd / "shaded_2x2.gif", save_all=True, append_images=gif[1:], duration=round(1000 / fps * 2), loop=0)
    print(rd / "shaded.mp4", rd / "albedo.mp4", rd / "shaded_2x2.gif")


if __name__ == "__main__":
    main()

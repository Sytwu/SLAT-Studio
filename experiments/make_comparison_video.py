"""Reconstructed on 2026-12-14 from surviving outputs and notes; the original script was lost.

Redrawn approximation of the surviving comparison videos, not guaranteed to be
identical to the originals. For one object it tiles the orbit.mp4 renders of 12
perturbation variants in a 4x3 grid (256 px tiles, 24 px dark caption bar above
each tile, 30 fps, H.264, padded to 1024x848). Tiles are ordered with the clean
reference first, then by CLIP score (render vs input) descending. Captions read
"<variant> · <clip> Δ<delta vs clean>". Scores are read from clip_scores.csv.

Usage:
    python make_comparison_video.py --results <trellis_results/results> --out <dir> [--stem NAME]
"""
import argparse
import csv
from pathlib import Path

import imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Variants shown in the old videos (identical set for the objects inspected).
VARIANTS = ["clean", "bg_black", "bg_natural", "blur_sigma5", "canny_edges", "downscale_64",
            "hflip", "jpeg_q10", "occlusion_0.15", "occlusion_0.30", "rot180", "rot90"]
COLS, TILE, BAR, FPS = 4, 256, 24, 30
PAD_H = 848  # 3 * (24 + 256) = 840, padded up to a multiple of 16 for H.264


def load_scores(results, stem):
    with open(results / "clip_scores.csv", newline="", encoding="utf-8") as f:
        return {r["variant"]: r for r in csv.DictReader(f) if r["stem"] == stem}


def make_video(results, stem, out):
    scores = load_scores(results, stem)
    rest = sorted((v for v in VARIANTS if v != "clean"),
                  key=lambda v: -float(scores[v]["clip_vs_input"]))
    order = ["clean"] + rest
    font_path = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"
    font = ImageFont.truetype(str(font_path), 12)

    # Pre-render one caption bar per tile.
    bars = []
    for v in order:
        bar = Image.new("RGB", (TILE, BAR), (16, 16, 16))
        s = scores[v]
        tail = "ref" if v == "clean" else f"Δ{float(s['delta_vs_clean']):+.2f}"
        ImageDraw.Draw(bar).text((4, 12), f"{v} · {float(s['clip_vs_input']):.2f} {tail}",
                                 font=font, fill=(255, 255, 255), anchor="lm")
        bars.append(np.asarray(bar))

    readers = [imageio.get_reader(str(results / stem / v / "orbit.mp4")) for v in order]
    rows = (len(order) + COLS - 1) // COLS
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out), fps=FPS, codec="libx264", macro_block_size=16)
    n = 0
    try:
        for frames in zip(*readers):  # stops at the shortest clip
            canvas = np.zeros((max(PAD_H, rows * (BAR + TILE)), COLS * TILE, 3), np.uint8)
            for k, fr in enumerate(frames):
                tile = np.asarray(Image.fromarray(fr).convert("RGB").resize((TILE, TILE), Image.BICUBIC))
                r, c = divmod(k, COLS)
                y, x = r * (BAR + TILE), c * TILE
                canvas[y:y + BAR, x:x + TILE] = bars[k]
                canvas[y + BAR:y + BAR + TILE, x:x + TILE] = tile
            writer.append_data(canvas)
            n += 1
    finally:
        writer.close()
        for rd in readers:
            rd.close()
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="output dir (not the original figures dir)")
    ap.add_argument("--stem", default=None, help="one object stem; default = all stems in the CSV")
    a = ap.parse_args()
    with open(a.results / "clip_scores.csv", newline="", encoding="utf-8") as f:
        stems = sorted({r["stem"] for r in csv.DictReader(f)})
    for stem in stems:
        if a.stem and stem != a.stem:
            continue
        dst = a.out / f"comparison_{stem}.mp4"
        print(f"{stem}: {make_video(a.results, stem, dst)} frames -> {dst}")


if __name__ == "__main__":
    main()

"""Reconstructed on 2026-12-14 from surviving outputs and notes; the original script was lost.

Draw an overview grid of the perturbed inputs produced by perturb.py.

The column set and order (clean, occ 15%, occ 30%, blur sigma 5, bg black, bg natural, jpeg q10,
rot 90, rot 180, downscale 64, canny edges, hflip) and the dark caption bars were copied by eye
from the surviving perturbed_grid.png and perturbed_zoom_*.png; fonts, spacing and thumbnail size
are guesses and the output is not pixel-identical. With one --stem a 4x3 zoom sheet is drawn,
with several stems one row per stem.
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLUMNS = [
    ("clean", "clean"), ("occlusion_0.15", "occ 15%"), ("occlusion_0.30", "occ 30%"),
    ("blur_sigma5", "blur σ5"), ("bg_black", "bg black"), ("bg_natural", "bg natural"),
    ("jpeg_q10", "jpeg q10"), ("rot90", "rot 90°"), ("rot180", "rot 180°"),
    ("downscale_64", "downscale 64"), ("canny_edges", "canny edges"), ("hflip", "hflip"),
]


def font(size):
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perturbed", default="perturbed", help="root written by perturb.py")
    ap.add_argument("--stem", action="append", help="stem(s) to draw; default: all found")
    ap.add_argument("--out", default="perturbed_grid.png")
    ap.add_argument("--cell", type=int, default=0, help="thumbnail size in px (default: 400 zoom / 200 grid)")
    args = ap.parse_args()
    root = Path(args.perturbed)
    stems = args.stem or sorted(p.name for p in root.iterdir() if p.is_dir())
    zoom = len(stems) == 1
    cell = args.cell or (400 if zoom else 200)
    bar, gap, label_w = 24, 4, (0 if zoom else 160)
    f = font(14)
    ncol = 4 if zoom else len(COLUMNS)
    nrow = 3 if zoom else len(stems)
    cw, ch = cell + gap, cell + bar + gap
    sheet = Image.new("RGB", (label_w + ncol * cw, nrow * ch), "white")
    d = ImageDraw.Draw(sheet)
    for r, stem in enumerate(stems):
        if not zoom:
            d.text((4, r * ch + bar + cell // 2), stem, fill="black", font=f)
        for c, (variant, title) in enumerate(COLUMNS):
            row, col = (c // 4, c % 4) if zoom else (r, c)
            x, y = label_w + col * cw, row * ch
            im = Image.open(root / stem / f"{variant}.png").convert("RGB").resize((cell, cell), Image.LANCZOS)
            sheet.paste(im, (x, y + bar))
            if zoom or r == 0:
                d.rectangle([x, y, x + cell, y + bar], fill=(45, 45, 45) if zoom else "white")
                d.text((x + 4, y + 3), title, fill="white" if zoom else "black", font=f)
    sheet.save(args.out)
    print(f"saved {args.out} ({sheet.width}x{sheet.height}, {len(stems)} stem(s))")


if __name__ == "__main__":
    main()

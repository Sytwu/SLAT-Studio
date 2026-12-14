"""Reconstructed on 2026-12-14 from surviving outputs and notes; the original script was lost.

Generate the input perturbations used in the TRELLIS robustness study.

Which parts are fitted and which are not
----------------------------------------
Every parameter below was fitted against the surviving ``results/<stem>/<variant>/input.png``
files (6 images x 17 variants). Reproduced to rounding level (mean absolute error below 0.004
on a 0-255 scale for every image; at most a few hundred pixels per image differ): clean, hflip, rot90 (counter-clockwise, np.rot90 k=1), rot180, bg_black, blur_sigma*,
downscale_* (cv2.INTER_AREA down, cv2.INTER_LINEAR up), jpeg_q10 and canny_edges
(Canny 80/160 on grayscale, dilated with a 2x2 box, black edges on white).

NOT reproducible and therefore only statistically equivalent:
  * occlusion_*: the side length (round(frac * H)) and the black colour are exact, but the patch
    position came from an unknown RNG seed. Observed centres always fell on opaque foreground
    pixels, so we draw the centre from pixels with alpha > 127 (seeded by the stem name) and
    clamp the patch to the image.
  * bg_natural: despite the name, the original background was i.i.d. uniform RGB noise (not a
    photo). The exact noise could not be recovered (seed/generator unknown), so we use a
    deterministic seeded noise field; pass --natural-bg <image> to use a real photo instead.
    The compositing formula itself is exact (see below).

Notes on quirks that were reproduced on purpose
-----------------------------------------------
  * The images are kept at their native size (704 or 719 px); they are NOT resized to 512,
    contrary to the original plan.
  * "clean" = RGBA input alpha-composited on white, floor-rounded, stored as RGB.
  * bg_black = floor(clean * alpha), i.e. the already-white-composited image is multiplied by
    alpha again, which leaves slightly brighter fringes than a true composite of the RGBA input.
    bg_natural uses the same formula: floor(clean * alpha + noise * (1 - alpha)).
  * Inputs without an alpha channel are background-removed with rembg if it is installed,
    otherwise treated as fully opaque (not verifiable: all six example images have alpha).
"""
import argparse
import io
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

VARIANTS = [
    "clean", "bg_black", "bg_natural",
    "blur_sigma1", "blur_sigma3", "blur_sigma5",
    "canny_edges",
    "downscale_32", "downscale_64", "downscale_128",
    "hflip", "jpeg_q10",
    "occlusion_0.05", "occlusion_0.15", "occlusion_0.30",
    "rot90", "rot180",
]


def load_rgba(path):
    img = Image.open(path)
    if img.mode != "RGBA":
        try:  # optional: only used for inputs lacking alpha
            from rembg import remove
            img = remove(img.convert("RGB"))
        except ImportError:
            img = img.convert("RGBA")
    return np.array(img.convert("RGBA"))


def composite(rgb, alpha, bg):
    """floor(rgb * a + bg * (1 - a)) with a = alpha / 255, returned as uint8."""
    a = alpha[..., None].astype(np.float64) / 255.0
    return np.floor(rgb.astype(np.float64) * a + bg.astype(np.float64) * (1.0 - a)).astype(np.uint8)


def seed_from(stem, salt=""):
    return zlib.crc32((stem + salt).encode()) & 0xFFFFFFFF


def occlude(clean, alpha, frac, seed):
    h, w = clean.shape[:2]
    side = int(round(frac * h))
    ys, xs = np.nonzero(alpha > 127)
    rng = np.random.default_rng(seed)
    k = rng.integers(len(ys)) if len(ys) else None
    cy, cx = (int(ys[k]), int(xs[k])) if k is not None else (h // 2, w // 2)
    y0 = int(np.clip(cy - side // 2, 0, h - side))
    x0 = int(np.clip(cx - side // 2, 0, w - side))
    out = clean.copy()
    out[y0:y0 + side, x0:x0 + side] = 0
    return out


def natural_background(shape, stem, path=None):
    h, w = shape[:2]
    if path:
        return np.array(Image.open(path).convert("RGB").resize((w, h), Image.LANCZOS))
    rng = np.random.default_rng(seed_from(stem, "bg_natural"))
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def jpeg(rgb, quality):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality)
    return np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def downscale(rgb, n):
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (n, n), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def canny(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 80, 160), np.ones((2, 2), np.uint8))
    return np.repeat((255 - edges)[..., None], 3, axis=2)  # black edges on white


def make_variants(rgba, stem, natural_bg=None):
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    white = np.full_like(rgb, 255)
    clean = composite(rgb, alpha, white)
    out = {"clean": clean}
    out["bg_black"] = composite(clean, alpha, np.zeros_like(rgb))
    out["bg_natural"] = composite(clean, alpha, natural_background(rgb.shape, stem, natural_bg))
    for s in (1, 3, 5):
        out[f"blur_sigma{s}"] = cv2.GaussianBlur(clean, (0, 0), s)
    out["canny_edges"] = canny(clean)
    for n in (32, 64, 128):
        out[f"downscale_{n}"] = downscale(clean, n)
    out["hflip"] = clean[:, ::-1]
    out["jpeg_q10"] = jpeg(clean, 10)
    for p in ("0.05", "0.15", "0.30"):
        out[f"occlusion_{p}"] = occlude(clean, alpha, float(p), seed_from(stem, p))
    out["rot90"] = np.rot90(clean, 1)   # counter-clockwise
    out["rot180"] = np.rot90(clean, 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", default="inputs", help="directory of input PNGs")
    ap.add_argument("--out", default="perturbed", help="output root: <out>/<stem>/<variant>.png")
    ap.add_argument("--natural-bg", default=None, help="image to use for bg_natural (default: seeded noise)")
    args = ap.parse_args()
    for path in sorted(Path(args.inputs).glob("*.png")):
        stem = path.stem
        dest = Path(args.out) / stem
        dest.mkdir(parents=True, exist_ok=True)
        variants = make_variants(load_rgba(path), stem, args.natural_bg)
        assert list(variants) == VARIANTS
        for name, arr in variants.items():
            Image.fromarray(np.ascontiguousarray(arr)).save(dest / f"{name}.png")
        print(f"{stem}: wrote {len(variants)} variants to {dest}")


if __name__ == "__main__":
    main()

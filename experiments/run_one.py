"""Reconstructed on 2026-12-14 from surviving outputs and notes; the original script was lost. NOT re-run after reconstruction (the TRELLIS environment no longer exists).

Run TRELLIS on one raw (not yet background-removed) image.

Environment variables:
    ATTN_BACKEND=xformers   SPCONV_ALGO=native   (set by trellis_common if unset)

Usage:
    python run_one.py path/to/photo.png --out adhoc/mycases [--name dice] [--seed 1]

Outputs, in <out>/<name>/ (same layout as trellis_results/adhoc/mycases/<case>/
and adhoc/glass_cube_loader/):
    input_original.png      the input file as loaded (mode and size unchanged)
    input_preprocessed.png  TRELLIS preprocess_image() result: 518x518 RGB, black bg
    view_0_front.png, view_1_right.png, view_2_back.png, view_3_left.png
    orbit.mp4               512x512, 30 fps, 120 frames

This script uses preprocess_image=True because its input is a raw photo that
we have NOT background-removed ourselves (contrast batch_runner.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import trellis_common as tc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("image", type=Path, help="raw input image")
    ap.add_argument("--out", type=Path, default=tc.EXPERIMENTS_DIR / "adhoc" / "mycases",
                    help="parent output directory (default: adhoc/mycases)")
    ap.add_argument("--name", default=None, help="case name (default: image file stem)")
    ap.add_argument("--seed", type=int, default=tc.DEFAULT_SEED)  # ASSUMPTION: seed of the old adhoc runs unknown
    args = ap.parse_args()

    out_dir = args.out / (args.name or args.image.stem)
    out_dir.mkdir(parents=True, exist_ok=True)

    image = tc.load_image(args.image)
    image.save(out_dir / "input_original.png")

    pipeline = tc.load_pipeline()

    # Saved for inspection only. pipeline.run(..., preprocess_image=True) calls
    # this same method internally (trellis_image_to_3d.py, run()).
    pipeline.preprocess_image(image).save(out_dir / "input_preprocessed.png")

    outputs = tc.generate(pipeline, image, seed=args.seed, preprocess_image=True)
    gaussian = outputs["gaussian"][0]
    tc.save_four_views(gaussian, out_dir)
    tc.save_orbit(gaussian, out_dir / "orbit.mp4")
    print(f"[run_one] wrote {out_dir}")


if __name__ == "__main__":
    main()

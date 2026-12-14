"""Reconstructed on 2026-12-14 from surviving outputs and notes; the original script was lost. NOT re-run after reconstruction (the TRELLIS environment no longer exists).

Ad-hoc A/B/C test that pinned the missing-wings bug on double background removal.

Environment variables:
    ATTN_BACKEND=xformers   SPCONV_ALGO=native   (set by trellis_common if unset)

Usage:
    python adhoc_preprocess_confirm.py [--original inputs/typical_creature_dragon.png]
        [--clean perturbed/typical_creature_dragon/clean.png] [--out adhoc/preprocess_confirm]

Three runs, all with seed 1 and default sampler settings:
    A_orig_preprocTrue    original image,           preprocess_image=True   (single preprocessing)
    B_clean_preprocTrue   our clean.png (already    preprocess_image=True   (double preprocessing;
                          background-removed)                                what the first batch did)
    C_clean_preprocFalse  our clean.png             preprocess_image=False  (the fix)

Outputs, in adhoc/preprocess_confirm/ (same names as trellis_results/adhoc/preprocess_confirm/):
    {A_orig_preprocTrue,B_clean_preprocTrue,C_clean_preprocFalse}_{FED,front,frontright}.png
FED is the image the model actually sees: pipeline.preprocess_image(image)
when preprocessing is on (518x518, black background), otherwise the input
unchanged (the surviving C_..._FED.png is byte-identical to
results/typical_creature_dragon/clean/input.png).

Result recorded in the notes: A and C have wings, B does not; B_..._FED.png
already shows the wings cut off by the second rembg pass.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import trellis_common as tc

SEED = 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--original", type=Path,
                    default=tc.EXPERIMENTS_DIR / "inputs" / "typical_creature_dragon.png")
    ap.add_argument("--clean", type=Path,
                    default=tc.EXPERIMENTS_DIR / "perturbed" / "typical_creature_dragon" / "clean.png")
    ap.add_argument("--out", type=Path, default=tc.EXPERIMENTS_DIR / "adhoc" / "preprocess_confirm")
    args = ap.parse_args()

    runs = [
        ("A_orig_preprocTrue", args.original, True),
        ("B_clean_preprocTrue", args.clean, True),
        ("C_clean_preprocFalse", args.clean, False),
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    pipeline = tc.load_pipeline()

    for tag, path, preprocess in runs:
        image = tc.load_image(path)
        # Same method run() applies internally when preprocess_image=True
        # (trellis_image_to_3d.py, run()); recomputed here only to save it.
        fed = pipeline.preprocess_image(image) if preprocess else image
        fed.save(args.out / f"{tag}_FED.png")

        outputs = tc.generate(pipeline, image, seed=SEED, preprocess_image=preprocess,
                              formats=["gaussian"])
        tc.save_views(outputs["gaussian"][0], args.out, tc.FRONT_VIEWS, prefix=f"{tag}_")
        del outputs
        tc.free_cuda()
        print(f"[preprocess_confirm] {tag} done")


if __name__ == "__main__":
    main()

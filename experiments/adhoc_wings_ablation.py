"""Reconstructed on 2026-12-14 from surviving outputs and notes; the original script was lost. NOT re-run after reconstruction (the TRELLIS environment no longer exists).

Ad-hoc check: does the dragon get its wings across seeds and stronger sparse-structure sampling?

Environment variables:
    ATTN_BACKEND=xformers   SPCONV_ALGO=native   (set by trellis_common if unset)

Usage:
    python adhoc_wings_ablation.py [--image inputs/typical_creature_dragon.png] [--out adhoc/wings_ablation]

Outputs, in adhoc/wings_ablation/ (same names as trellis_results/adhoc/wings_ablation/):
    seed{1,2,3,42}_default_{front,frontright}.png
    seed{1,2}_ss_steps50_cfg10_{front,frontright}.png

Context: wings were missing in the first batch run. This ablation showed they
appear for every seed and also with more sparse-structure steps / stronger
guidance; the real cause was the double background removal (see
adhoc_preprocess_confirm.py). The input here is the ORIGINAL dragon image with
preprocess_image=True (single preprocessing), which the surviving files
confirm: seed1_default_* matches preprocess_confirm A_orig_preprocTrue_*
(mean abs pixel diff < 0.03).

Assumptions: "ss_steps50_cfg10" changes only sparse_structure_sampler_params
{"steps": 50, "cfg_strength": 10}; the SLat sampler keeps the pipeline
defaults (pipeline.json: steps 25, cfg_strength 5.0). The notes name the input
"inputs/dragon.png"; the surviving copy is inputs/typical_creature_dragon.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import trellis_common as tc

CONFIGS = [
    # (tag, seeds, sparse_structure_sampler_params)
    ("default", [1, 2, 3, 42], {}),
    ("ss_steps50_cfg10", [1, 2], {"steps": 50, "cfg_strength": 10}),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--image", type=Path, default=tc.EXPERIMENTS_DIR / "inputs" / "typical_creature_dragon.png")
    ap.add_argument("--out", type=Path, default=tc.EXPERIMENTS_DIR / "adhoc" / "wings_ablation")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    image = tc.load_image(args.image)
    pipeline = tc.load_pipeline()

    for tag, seeds, ss_params in CONFIGS:
        for seed in seeds:
            prefix = f"seed{seed}_{tag}_"
            outputs = tc.generate(pipeline, image, seed=seed, preprocess_image=True,
                                  ss_params=ss_params, formats=["gaussian"])
            tc.save_views(outputs["gaussian"][0], args.out, tc.FRONT_VIEWS, prefix=prefix)
            del outputs
            tc.free_cuda()
            print(f"[wings] {prefix}* done")


if __name__ == "__main__":
    main()

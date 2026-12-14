"""Reconstructed on 2026-12-14 from surviving outputs and notes; the original script was lost. NOT re-run after reconstruction (the TRELLIS environment no longer exists).

Regenerate selected perturbed variants and render orbit videos per 3D representation.

Environment variables:
    ATTN_BACKEND=xformers   SPCONV_ALGO=native   (set by trellis_common if unset)

Usage:
    python render_videos.py --stem typical_creature_dragon --variants clean bg_black
    python render_videos.py --stem typical_creature_dragon --variants clean \\
        --formats gaussian mesh radiance_field --num-frames 300

Outputs, in results/<stem>/<variant>/:
    orbit_gs.mp4    gaussian splats, colour      (render_utils.render_video(...)["color"])
    orbit_mesh.mp4  mesh, normal map             (render_utils.render_video(...)["normal"])
    orbit_rf.mp4    radiance field, colour       (render_utils.render_video(...)["color"])
The suffixes follow TRELLIS example.py (sample_gs / sample_mesh / sample_rf).

ORIGINAL PURPOSE UNCERTAIN. The surviving notes only say that this script also
called pipeline.run(...) and, like batch_runner.py, had to pass
preprocess_image=False. No file in the surviving results can be attributed to
it with certainty; this version is a reasonable guess: re-run chosen
variants (same seed as batch_runner, so the same 3D output up to GPU
nondeterminism) and write one orbit video per requested representation,
without touching batch_runner's orbit.mp4. The output file names are an
assumption.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import trellis_common as tc

SUFFIX = {"gaussian": "gs", "mesh": "mesh", "radiance_field": "rf"}


def render_variant(pipeline, img_path: Path, out_dir: Path, formats, seed: int,
                   num_frames: int, fps: int) -> None:
    image = tc.load_image(img_path)
    # preprocess_image=False: perturbed inputs are already background-removed.
    outputs = tc.generate(pipeline, image, seed=seed, preprocess_image=False, formats=formats)
    for fmt in formats:
        path = out_dir / f"orbit_{SUFFIX[fmt]}.mp4"
        tc.save_orbit(outputs[fmt][0], path, key=tc.FRAME_KEY[fmt], num_frames=num_frames, fps=fps)
        print(f"[render_videos] wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--stem", required=True)
    ap.add_argument("--variants", nargs="+", default=["clean"])
    ap.add_argument("--formats", nargs="+", default=["gaussian"], choices=sorted(SUFFIX))
    ap.add_argument("--perturbed-dir", type=Path, default=tc.EXPERIMENTS_DIR / "perturbed")
    ap.add_argument("--results-dir", type=Path, default=tc.EXPERIMENTS_DIR / "results")
    ap.add_argument("--seed", type=int, default=tc.DEFAULT_SEED)
    ap.add_argument("--num-frames", type=int, default=tc.ORBIT_FRAMES,
                    help="120 matches orbit.mp4; example.py used the render_video default of 300")
    ap.add_argument("--fps", type=int, default=tc.ORBIT_FPS)
    args = ap.parse_args()

    pipeline = tc.load_pipeline()
    for variant in args.variants:
        img_path = args.perturbed_dir / args.stem / f"{variant}.png"
        if not img_path.is_file():
            print(f"[render_videos] missing {img_path}, skipped")
            continue
        out_dir = args.results_dir / args.stem / variant
        try:
            render_variant(pipeline, img_path, out_dir, args.formats, args.seed,
                           args.num_frames, args.fps)
        finally:
            tc.free_cuda()


if __name__ == "__main__":
    main()

"""Reconstructed on 2026-12-14 from surviving outputs and notes; the original script was lost. NOT re-run after reconstruction (the TRELLIS environment no longer exists).

Run TRELLIS on every perturbed variant: perturbed/<stem>/<variant>.png -> results/<stem>/<variant>/.

Environment variables:
    ATTN_BACKEND=xformers   SPCONV_ALGO=native   (set by trellis_common if unset)

Usage:
    python batch_runner.py                                  # all stems, all variants
    python batch_runner.py --stems typical_creature_dragon --variants clean bg_black
    python batch_runner.py --overwrite                      # redo finished variants

Outputs, in results/<stem>/<variant>/ (same layout as trellis_results/results/):
    input.png               the perturbed image exactly as fed to the model
    view_0_front.png, view_1_right.png, view_2_back.png, view_3_left.png
    orbit.mp4               512x512, 30 fps, 120 frames

IMPORTANT: preprocess_image=False. The perturbed images were already
background-removed by our own preprocessing, so TRELLIS's rembg must not run a
second time: doing so cut off thin parts (the dragon's wings) and removed the
swapped backgrounds again, which invalidated the first batch of results.
(The notes say the perturbed images are 512 px; the surviving input.png files
are 719x719 / 704x704 RGB on white, i.e. the original input resolution.
TRELLIS resizes to 518 internally either way.)

Resumable: a variant is skipped when all six output files already exist.
Seed is fixed (default 1) for every variant; VRAM is released after each one.
"""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

import trellis_common as tc

OUTPUT_FILES = ["input.png"] + [f"{name}.png" for name, _ in tc.FOUR_VIEWS] + ["orbit.mp4"]


def is_done(out_dir: Path) -> bool:
    return all((out_dir / f).is_file() for f in OUTPUT_FILES)


def find_jobs(perturbed_dir: Path, stems=None, variants=None):
    jobs = []
    for stem_dir in sorted(p for p in perturbed_dir.iterdir() if p.is_dir()):
        if stems and stem_dir.name not in stems:
            continue
        for img in sorted(stem_dir.glob("*.png")):
            if variants and img.stem not in variants:
                continue
            jobs.append((stem_dir.name, img.stem, img))
    return jobs


def run_variant(pipeline, img_path: Path, out_dir: Path, seed: int) -> None:
    image = tc.load_image(img_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    image.save(out_dir / "input.png")
    outputs = tc.generate(pipeline, image, seed=seed, preprocess_image=False)
    gaussian = outputs["gaussian"][0]
    tc.save_four_views(gaussian, out_dir)
    tc.save_orbit(gaussian, out_dir / "orbit.mp4")   # written last: marks the variant as done
    # Local references to the 3D outputs die when this function returns;
    # the caller then releases cached VRAM.


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--perturbed-dir", type=Path, default=tc.EXPERIMENTS_DIR / "perturbed")
    ap.add_argument("--results-dir", type=Path, default=tc.EXPERIMENTS_DIR / "results")
    ap.add_argument("--stems", nargs="*", default=None, help="only these stems")
    ap.add_argument("--variants", nargs="*", default=None, help="only these variant names")
    ap.add_argument("--seed", type=int, default=tc.DEFAULT_SEED)
    ap.add_argument("--overwrite", action="store_true", help="re-run variants that are already complete")
    args = ap.parse_args()

    jobs = find_jobs(args.perturbed_dir, args.stems, args.variants)
    todo = [j for j in jobs if args.overwrite or not is_done(args.results_dir / j[0] / j[1])]
    print(f"[batch] {len(jobs)} variants found, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    if not todo:
        return

    pipeline = tc.load_pipeline()
    failed = []
    for i, (stem, variant, img_path) in enumerate(todo, 1):
        out_dir = args.results_dir / stem / variant
        t0 = time.time()
        try:
            run_variant(pipeline, img_path, out_dir, args.seed)
            print(f"[batch] {i}/{len(todo)} {stem}/{variant} ok ({time.time() - t0:.1f}s)")
        except Exception:  # keep going; the variant stays incomplete and is retried next run
            traceback.print_exc()
            failed.append(f"{stem}/{variant}")
        finally:
            tc.free_cuda()
    if failed:
        print(f"[batch] {len(failed)} failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()

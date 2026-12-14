#!/usr/bin/env python3
"""Reconstructed on 2026-12-14 from surviving outputs and notes; the original script was lost.

CLIP-based scoring of TRELLIS v1 image-to-3D renders (OpenAI CLIP ViT-L/14,
cosine similarity between L2-normalised image embeddings, standard CLIP preprocessing).

Column definitions were recovered by recomputing every score on the surviving
renders (CPU, torch 2.x, OpenAI `clip` package) and comparing with the old CSVs
cell by cell. Max absolute error over all cells of the recomputed CSVs vs. the
old ones is reported at the bottom of this docstring.

  vs_input_{front,right,back,left}
      cos(CLIP(reference image), CLIP(view_k render)). The reference is the
      *clean* input of the same stem (results/<stem>/clean/input.png), shared by
      every variant of that stem, NOT the variant's own perturbed input.png
      (using the own input: max error 0.201; inputs/<stem>.png flattened on
      white: 0.0007; on black/gray/alpha dropped: 0.065/0.077/0.050).
  clip_vs_input
      mean of the four vs_input_* values (unrounded values, rounded at the end).
  clip_vs_clean
      mean over the four views of cos(CLIP(variant view_k), CLIP(clean view_k)),
      i.e. same-view pairing against the clean render of the same stem.
      The clean variant itself is therefore exactly 1.0.
  delta_vs_clean
      clip_vs_input(variant) - clip_vs_input(clean of the same stem).
  clip_cases.csv (self-captured material cases, adhoc/mycases/<case>/)
      reference image is input_preprocessed.png (what the model actually saw;
      input_original.png gives errors up to 0.06). delta_vs_easy_clean is
      clip_vs_input(case) - mean over the stems of clip_vs_input(clean), i.e. the
      average clean score of the six benchmark objects.
  Output values are rounded to 4 decimals.

Verification against the old CSVs (recomputed on CPU):
  clip_scores.csv : 102/102 rows match in (stem, variant) order;
                    max abs error 0.0006, mean 0.0001 over all numeric cells
                    (per column max: clip_vs_input 0.0003, clip_vs_clean 0.0002,
                    delta_vs_clean 0.0003, vs_input_* 0.0004-0.0006).
  clip_cases.csv  : 5/5 rows match; max abs error 0.0006, mean 0.00015.
  The residual (~1e-4) is consistent with CPU/library-version float noise; the
  old CSVs were presumably produced on GPU (possibly fp16) with another torch.

Usage:
  python clip_eval.py --results <results_dir> --cases <adhoc/mycases> \
      --out <output_dir> [--device cpu]
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

VIEWS = ["front", "right", "back", "left"]
VIEW_FILES = ["view_0_front.png", "view_1_right.png", "view_2_back.png", "view_3_left.png"]
SCORES_FIELDS = ["stem", "variant", "clip_vs_input", "clip_vs_clean", "delta_vs_clean"] + [
    f"vs_input_{v}" for v in VIEWS
]
CASES_FIELDS = ["case", "clip_vs_input", "delta_vs_easy_clean"] + [f"vs_input_{v}" for v in VIEWS]
DECIMALS = 4


class ClipScorer:
    """Wraps OpenAI CLIP ViT-L/14 and caches L2-normalised image embeddings by path."""

    def __init__(self, device: str, weights: str):
        import clip  # OpenAI CLIP: pip install git+https://github.com/openai/CLIP.git

        self.device = device
        self.model, self.preprocess = clip.load(weights, device=device)
        self.model.eval()
        self._cache: dict[Path, torch.Tensor] = {}

    @torch.no_grad()
    def embed(self, path: Path) -> torch.Tensor:
        if path not in self._cache:
            image = self.preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(self.device)
            feat = self.model.encode_image(image).float()
            self._cache[path] = torch.nn.functional.normalize(feat, dim=-1)[0].cpu()
        return self._cache[path]

    def sim(self, a: Path, b: Path) -> float:
        return float(self.embed(a) @ self.embed(b))


def variants_of(stem_dir: Path) -> list[str]:
    return sorted(p.name for p in stem_dir.iterdir() if p.is_dir())


def score_results(scorer: ClipScorer, results_dir: Path) -> list[dict]:
    """Score every <results_dir>/<stem>/<variant>/ directory. Rows are unrounded floats."""
    rows = []
    for stem_dir in sorted(p for p in results_dir.iterdir() if p.is_dir() and p.name != "figures"):
        stem = stem_dir.name
        clean_dir = stem_dir / "clean"
        reference = clean_dir / "input.png"  # the clean input is the reference for all variants
        for variant in variants_of(stem_dir):
            vdir = stem_dir / variant
            vs_input = [scorer.sim(reference, vdir / f) for f in VIEW_FILES]
            vs_clean = [scorer.sim(vdir / f, clean_dir / f) for f in VIEW_FILES]
            row = {"stem": stem, "variant": variant,
                   "clip_vs_input": float(np.mean(vs_input)),
                   "clip_vs_clean": float(np.mean(vs_clean))}
            row.update({f"vs_input_{v}": s for v, s in zip(VIEWS, vs_input)})
            rows.append(row)
            print(f"[results] {stem}/{variant}: {row['clip_vs_input']:.4f}", flush=True)
    clean_score = {r["stem"]: r["clip_vs_input"] for r in rows if r["variant"] == "clean"}
    for r in rows:
        r["delta_vs_clean"] = r["clip_vs_input"] - clean_score[r["stem"]]
    return rows


def score_cases(scorer: ClipScorer, cases_dir: Path, baseline: float) -> list[dict]:
    """Score adhoc/mycases/<case>/ against input_preprocessed.png."""
    rows = []
    for cdir in sorted(p for p in cases_dir.iterdir() if p.is_dir()):
        reference = cdir / "input_preprocessed.png"
        vs_input = [scorer.sim(reference, cdir / f) for f in VIEW_FILES]
        mean = float(np.mean(vs_input))
        row = {"case": cdir.name, "clip_vs_input": mean, "delta_vs_easy_clean": mean - baseline}
        row.update({f"vs_input_{v}": s for v, s in zip(VIEWS, vs_input)})
        rows.append(row)
        print(f"[cases] {cdir.name}: {mean:.4f}", flush=True)
    return rows


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, DECIMALS) if isinstance(v, float) else v)
                             for k, v in r.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, help="results dir (contains <stem>/<variant>/ sub-folders)")
    ap.add_argument("--cases", type=Path, help="dir with one sub-folder per material case")
    ap.add_argument("--out", type=Path, required=True, help="output directory for the CSV files")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    ap.add_argument("--weights", default="ViT-L/14", help="CLIP model name or path to a .pt file")
    ap.add_argument("--baseline-csv", type=Path, default=None,
                    help="clip_scores.csv used for the easy-clean baseline when --results is not given")
    args = ap.parse_args()
    if not (args.results or args.cases):
        ap.error("give --results and/or --cases")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    scorer = ClipScorer(device, args.weights)

    baseline = None
    if args.results:
        rows = score_results(scorer, args.results)
        write_csv(args.out / "clip_scores.csv", SCORES_FIELDS, rows)
        baseline = float(np.mean([r["clip_vs_input"] for r in rows if r["variant"] == "clean"]))
    if args.cases:
        if baseline is None:
            src = args.baseline_csv or (args.out / "clip_scores.csv")
            with open(src, newline="", encoding="utf-8") as f:
                baseline = float(np.mean([float(r["clip_vs_input"]) for r in csv.DictReader(f)
                                          if r["variant"] == "clean"]))
        write_csv(args.out / "clip_cases.csv", CASES_FIELDS, score_cases(scorer, args.cases, baseline))


if __name__ == "__main__":
    main()

# TRELLIS v1 robustness experiments (reconstructed)

Scripts for the "Data Augmentation" and material-limitation experiments of our
NYCU Computer Vision 2026 final project: how robust is TRELLIS v1 image-to-3D
to perturbed inputs, measured with CLIP similarity.

**These scripts are a reconstruction.** The originals (written in June 2026)
were lost together with the TRELLIS environment. They were rebuilt on
2026-12-14 from the surviving outputs (model inputs, renders, CSVs, figures)
and from notes taken at the time. What could be checked against the old
outputs was checked; what could not be re-run is marked below.

## Pipeline

Run the scripts from this folder; the paths below are relative to it.

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `perturb.py` | `inputs/<stem>.png` | `perturbed/<stem>/<variant>.png` (17 variants) |
| 2 | `batch_runner.py` | `perturbed/` | `results/<stem>/<variant>/{input.png, view_{0_front,1_right,2_back,3_left}.png, orbit.mp4}` |
| 3 | `clip_eval.py` | `results/`, `adhoc/mycases/` | `clip_scores.csv`, `clip_cases.csv` |
| 4 | `make_figures.py`, `make_comparison_video.py` | CSVs + renders | figures and side-by-side videos |

Other scripts:

- `run_one.py`: one raw photo to a material case folder (`adhoc/mycases/<name>/`).
- `adhoc_wings_ablation.py`, `adhoc_preprocess_confirm.py`: the two one-off
  checks behind the double-preprocessing finding below.
- `render_videos.py`: re-generates a variant and saves orbit videos per output
  format. The purpose of the original script is uncertain.
- `make_perturbed_grid.py`: overview image of all perturbations.
- `trellis_common.py`: shared pipeline loading and rendering helpers.
- `sm120_patch.py`: attention workaround for RTX 50-series (Blackwell, sm_120)
  GPUs, see below.

## Reference scores

`reference_scores/clip_scores.csv` (6 objects x 17 variants) and
`reference_scores/clip_cases.csv` (5 self-captured material cases) are the
scores from the original June 2026 run. The renders they were computed from
are not in this repository; `inputs/`, `perturbed/`, `results/` and `adhoc/`
are created locally when the pipeline is run.

## Variants

`clean`, `bg_black`, `bg_natural`, `blur_sigma{1,3,5}`, `canny_edges`,
`downscale_{32,64,128}`, `hflip`, `jpeg_q10`, `occlusion_{0.05,0.15,0.30}`,
`rot90`, `rot180`.

## Verification status

| Script | How it was checked | Result |
|---|---|---|
| `perturb.py` | Re-ran on the 6 inputs and compared with the old model inputs, pixel by pixel | 13 of 17 variants match to rounding level: mean abs error below 0.004 on a 0-255 scale for every image, with at most a few hundred pixels per image differing. `occlusion_*` and `bg_natural` use the recovered formula, but the original random patch positions and noise could not be recovered, so those images differ |
| `clip_eval.py` | Recomputed every score from the old renders on CPU and compared with the old CSVs cell by cell | 102/102 and 5/5 rows match, max abs error 0.0006 |
| `make_figures.py` | Re-drawn from the CSVs and compared with the old figures by eye | Same cases, order and data points; fonts and tick styling are approximate |
| `make_comparison_video.py` | Compared with two of the six old videos | Same resolution, fps, length and variant layout |
| `batch_runner.py`, `run_one.py`, `render_videos.py`, `adhoc_*.py`, `trellis_common.py` | Every TRELLIS call checked against the TRELLIS source; dry run with a stub pipeline | **Not re-run on real TRELLIS.** Output names match the old result folders |
| `sm120_patch.py` | CPU unit test against a dense block-diagonal mask reference | **Not re-run on a GPU.** Numerically equal in the unit test |

## Findings worth knowing before re-running

- **Do not preprocess twice.** `perturb.py` already composites the object on a
  white background. `batch_runner.py` must call the pipeline with
  `preprocess_image=False`; otherwise TRELLIS removes the background a second
  time, which cuts thin structures (the dragon lost its wings) and cancels the
  background perturbations. `run_one.py` takes raw photos and keeps
  `preprocess_image=True`.
- **CLIP reference image.** Every variant is scored against the *clean* input
  of the same object, not against its own perturbed input.
- **Blackwell GPUs.** The xformers wheel has no sm_120 kernels. `sm120_patch.py`
  routes attention through `torch.nn.functional.scaled_dot_product_attention`.
  It never materialises the block-diagonal mask of the windowed attention:
  doing so allocates memory quadratic in the number of voxels and froze the
  machine on perturbed inputs.

## Environment

TRELLIS scripts need a working TRELLIS v1 install and these variables:

```bash
export ATTN_BACKEND=xformers
export SPCONV_ALGO=native
export TRELLIS_ROOT=~/TRELLIS   # if `trellis` is not importable
```

`perturb.py` needs `pillow numpy opencv-python`. `clip_eval.py` needs `torch`
and OpenAI CLIP (`pip install git+https://github.com/openai/CLIP.git`).
`make_figures.py` needs `matplotlib pillow numpy`; `make_comparison_video.py`
also needs `imageio imageio-ffmpeg`.

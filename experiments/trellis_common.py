"""Reconstructed on 2026-12-14 from surviving outputs and notes; the original script was lost. NOT re-run after reconstruction (the TRELLIS environment no longer exists).

Shared helpers for the TRELLIS v1 robustness experiments.

Environment variables (this module sets them with ``setdefault`` before
TRELLIS is imported, so importing it first is enough):
    ATTN_BACKEND=xformers   # routed to torch SDPA by sm120_patch
    SPCONV_ALGO=native
    TRELLIS_ROOT=~/TRELLIS  # optional; added to sys.path if `trellis` is not importable

Usage (from another script in this folder):
    import trellis_common as tc
    pipeline = tc.load_pipeline()
    outputs = tc.generate(pipeline, image, seed=1, preprocess_image=False)
    tc.save_four_views(outputs["gaussian"][0], out_dir)
    tc.save_orbit(outputs["gaussian"][0], out_dir / "orbit.mp4")

Render settings were inferred by measuring the surviving outputs
(trellis_results/): every view PNG is 512x512 RGB on a black background, every
orbit.mp4 is 512x512 h264 yuv420p, 30 fps, 120 frames (4.0 s). View yaws were
matched against orbit frames; the pitch was judged from the dice case (no top
face visible) and is an estimate.
"""

from __future__ import annotations

import gc
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

EXPERIMENTS_DIR = Path(__file__).resolve().parent

# --- Settings --------------------------------------------------------------
MODEL_ID = "microsoft/TRELLIS-image-large"     # example.py
DEFAULT_SEED = 1                               # example.py uses seed=1; the old results match seed 1
                                               # (preprocess_confirm C == results/<dragon>/clean)
RESOLUTION = 512                               # measured: views and orbit are 512x512
BG_COLOR = (0, 0, 0)                           # measured: black corners; render_utils default
CAMERA_R = 2                                   # render_utils.render_video default; object size matches orbit
CAMERA_FOV = 40                                # render_utils.render_video default (degrees)
ORBIT_FRAMES = 120                             # measured: 120 frames
ORBIT_FPS = 30                                 # measured: 30/1
VIEW_PITCH = 0.0                               # ESTIMATE (radians): dice views show no top face

# (file stem, yaw in radians). TRELLIS yaw 0 shows the side seen as "front"
# in the old results; yaws were matched to orbit frames (0, ~90, ~180, ~270 deg).
FOUR_VIEWS: List[Tuple[str, float]] = [
    ("view_0_front", 0.0),
    ("view_1_right", math.pi / 2),
    ("view_2_back", math.pi),
    ("view_3_left", 3 * math.pi / 2),
]
# Used by the two adhoc scripts. "frontright" yaw is an ESTIMATE: the surviving
# frontright renders best match orbit frames at yaw ~36-42 deg; 45 deg assumed.
FRONT_VIEWS: List[Tuple[str, float]] = [
    ("front", 0.0),
    ("frontright", math.pi / 4),
]

# Output key of render_utils.render_frames per representation.
FRAME_KEY = {"gaussian": "color", "radiance_field": "color", "mesh": "normal"}


# --- Pipeline ----------------------------------------------------------------
def _ensure_trellis_importable() -> None:
    try:
        import trellis  # noqa: F401
        return
    except ImportError:
        pass
    root = Path(os.environ.get("TRELLIS_ROOT", "~/TRELLIS")).expanduser()
    if (root / "trellis").is_dir():
        sys.path.insert(0, str(root))
    else:
        raise ImportError(f"Cannot import `trellis`; set TRELLIS_ROOT (tried {root})")


def load_pipeline(model: str = MODEL_ID):
    """Load TrellisImageTo3DPipeline on the GPU (as in example.py)."""
    import sm120_patch  # noqa: F401  (must be active before the first attention call)
    _ensure_trellis_importable()
    from trellis.pipelines import TrellisImageTo3DPipeline

    pipeline = TrellisImageTo3DPipeline.from_pretrained(model)
    pipeline.cuda()
    return pipeline


def generate(pipeline, image: Image.Image, *, seed: int = DEFAULT_SEED,
             preprocess_image: bool,
             ss_params: Optional[dict] = None,
             slat_params: Optional[dict] = None,
             formats: Sequence[str] = ("mesh", "gaussian", "radiance_field")) -> dict:
    """Call ``pipeline.run``. ``preprocess_image`` is required on purpose.

    Pass False for images that were already background-removed by us
    (perturbed/<stem>/<variant>.png); running TRELLIS's rembg a second time cut
    off thin structures such as the dragon's wings and undid background
    perturbations. Pass True only for raw, unprocessed photos.
    """
    return pipeline.run(
        image,
        seed=seed,
        sparse_structure_sampler_params=dict(ss_params or {}),
        slat_sampler_params=dict(slat_params or {}),
        formats=list(formats),
        preprocess_image=preprocess_image,
    )


def free_cuda() -> None:
    """Release cached VRAM between runs (call after dropping references)."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# --- Rendering ---------------------------------------------------------------
def _render_utils():
    _ensure_trellis_importable()
    from trellis.utils import render_utils
    return render_utils


def render_views(sample, views: Sequence[Tuple[str, float]], *, pitch: float = VIEW_PITCH,
                 key: str = "color") -> Dict[str, np.ndarray]:
    """Render fixed cameras; returns {name: HxWx3 uint8}."""
    ru = _render_utils()
    yaws = [float(y) for _, y in views]
    pitchs = [float(pitch)] * len(views)
    extrinsics, intrinsics = ru.yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitchs, CAMERA_R, CAMERA_FOV)
    frames = ru.render_frames(sample, extrinsics, intrinsics,
                              {"resolution": RESOLUTION, "bg_color": BG_COLOR},
                              verbose=False)[key]
    return {name: frame for (name, _), frame in zip(views, frames)}


def save_views(sample, out_dir: Path, views: Sequence[Tuple[str, float]], *,
               prefix: str = "", pitch: float = VIEW_PITCH, key: str = "color") -> List[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, frame in render_views(sample, views, pitch=pitch, key=key).items():
        path = out_dir / f"{prefix}{name}.png"
        Image.fromarray(frame).save(path)
        paths.append(path)
    return paths


def save_four_views(sample, out_dir: Path) -> List[Path]:
    """view_0_front.png ... view_3_left.png, 512x512 on black."""
    return save_views(sample, out_dir, FOUR_VIEWS)


def save_orbit(sample, path: Path, *, key: str = "color", num_frames: int = ORBIT_FRAMES,
               fps: int = ORBIT_FPS) -> Path:
    """Orbit video via render_utils.render_video (yaw 0 -> 2*pi, pitch 0.25 + 0.5*sin)."""
    import imageio  # same writer as example.py

    ru = _render_utils()
    frames = ru.render_video(sample, resolution=RESOLUTION, bg_color=BG_COLOR,
                             num_frames=num_frames, r=CAMERA_R, fov=CAMERA_FOV,
                             verbose=False)[key]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial" + path.suffix)  # an interrupted write never looks finished
    imageio.mimsave(str(partial), frames, fps=fps)
    os.replace(partial, path)
    return path


def load_image(path: Path) -> Image.Image:
    """Open an image fully into memory (mode kept as stored)."""
    with Image.open(path) as im:
        im.load()
        return im.copy()

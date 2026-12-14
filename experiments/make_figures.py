"""Reconstructed on 2026-12-14 from surviving outputs and notes; the original script was lost.

The layouts here were redrawn to approximate the surviving report figures
(CLIP-vs-perturbation curves, failure-case grid, per-object overview sheets and
the material-case figures for the TRELLIS v1 robustness study). They are close
approximations, not guaranteed to be pixel-identical to the originals.

All numbers come from the CSV files and rendered images; only the human-written
captions of the material cases are stored in this script.

Usage:
    python make_figures.py --results <trellis_results/results> \
        --cases <trellis_results/adhoc/mycases> --out <output dir> [--only NAME]

NAME is one of: severity_curves, failure_cases, overview, material_clip_bar,
material_gallery, material_viewvar.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

RED = "#c0392b"
GRAY = "#555555"

# ---------------------------------------------------------------- material cases
# Display metadata for the self-found material cases (display order = top to bottom
# in the gallery / bar chart). Captions are qualitative notes, not measurements.
CASES = {
    "ice_cube": dict(tag="transparent", color="#2980b9",
                     note="→ opaque turbid blob; zero transparency"),
    "kettle_steel": dict(tag="metal / mirror", color="#7f8c8d",
                         note="geometry OK; reflections baked as albedo blotches"),
    "dice": dict(tag="translucent", color="#c0392b",
                 note="shape OK; back pips ghost through, front pips smear"),
    "basketball": dict(tag="textured (control)", color="#e67e22",
                       note="reconstructs faithfully — texture+seams give depth"),
    "ball_plain": dict(tag="untextured (control)", color="#27ae60",
                       note="geometry OK; minor baked-lighting front/back drift"),
}
VIEWS = ["front", "right", "back", "left"]
VIEW_FILES = ["view_0_front.png", "view_1_right.png", "view_2_back.png", "view_3_left.png"]


# ---------------------------------------------------------------- helpers
def read_scores(results):
    """Return rows of clip_scores.csv with numeric columns converted to float."""
    with open(results / "clip_scores.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in ("stem", "variant"):
                r[k] = float(v)
    return rows


def read_cases(results):
    with open(results / "clip_cases.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k != "case":
                r[k] = float(r[k])
    return {r["case"]: r for r in rows}


def short(stem):
    return stem.replace("typical_", "", 1)


def px_axes(fig, x, y_top, w, h, W, H):
    """Add axes given in pixels (origin top-left) on a W x H pixel figure."""
    return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])


def show_image(ax, path, facecolor="white"):
    ax.imshow(Image.open(path).convert("RGB"))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor(facecolor)
    for s in ax.spines.values():
        s.set_linewidth(1.0)
        s.set_color("black")


def side_label(fig, text, x_right, y_center, W, H, size=9):
    fig.text(x_right / W, 1 - y_center / H, text, ha="right", va="center",
             fontsize=size, linespacing=1.15)


# ---------------------------------------------------------------- figures
def severity_curves(results, out):
    rows = read_scores(results)
    by = defaultdict(dict)
    for r in rows:
        by[r["variant"]][r["stem"]] = r["clip_vs_input"]

    def stats(variant):
        v = np.array(list(by[variant].values()))
        return v.mean(), v.std()  # population std (matches the 0.028 in the old figure)

    panels = [
        ("Gaussian blur", "blur σ", ["clean", "blur_sigma1", "blur_sigma3", "blur_sigma5"],
         ["0", "1", "3", "5"]),
        ("Downscale", "downscale → N px (smaller = harsher)",
         ["clean", "downscale_128", "downscale_64", "downscale_32"],
         ["full", "128", "64", "32"]),
        ("Occlusion", "patch fraction", ["clean", "occlusion_0.05", "occlusion_0.15", "occlusion_0.30"],
         ["0", "0.05", "0.15", "0.30"]),
    ]
    base = stats("clean")[0]
    n_obj = len(by["clean"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), dpi=150)
    for ax, (title, xlabel, variants, ticks) in zip(axes, panels):
        m, s = zip(*[stats(v) for v in variants])
        x = np.arange(len(variants))
        ax.axhline(base, color="gray", ls="--", lw=1, alpha=0.6)
        ax.errorbar(x, m, yerr=s, color=RED, marker="o", lw=2, ms=6, capsize=4, capthick=2,
                    elinewidth=2)
        ax.set_xticks(x)
        ax.set_xticklabels(ticks)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("mean CLIP (render vs input)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    fig.suptitle("TRELLIS image-to-3D — quality degradation vs perturbation strength "
                 f"(mean ± std over {n_obj} objects)", fontsize=13, y=0.97)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "severity_curves.png")
    plt.close(fig)


def failure_cases(results, out, n=10):
    rows = [r for r in read_scores(results) if r["variant"] != "clean"]
    rows.sort(key=lambda r: r["delta_vs_clean"])  # most negative CLIP drop first
    rows = rows[:n]
    W, H = 1288, 3293
    x0, size, gap, top, pitch = 247, 250, 10, 160, 319
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.text(0.5, 1 - 23 / H, f"TRELLIS image-to-3D — worst {n} failure cases by CLIP drop",
             ha="center", va="center", fontsize=16)
    heads = ["clean input", "perturbed input", "render · front", "render · side"]
    for j, h in enumerate(heads):
        fig.text((x0 + j * (size + gap) + size / 2) / W, 1 - 143 / H, h, ha="center",
                 va="center", fontsize=11)
    for i, r in enumerate(rows):
        d = results / r["stem"]
        y = top + i * pitch
        paths = [d / "clean" / "input.png", d / r["variant"] / "input.png",
                 d / r["variant"] / "view_0_front.png", d / r["variant"] / "view_1_right.png"]
        for j, p in enumerate(paths):
            ax = px_axes(fig, x0 + j * (size + gap), y, size, size, W, H)
            show_image(ax, p, "white" if j < 2 else "black")
        side_label(fig, f"{short(r['stem'])}\n{r['variant']}\n"
                        f"CLIP {r['clip_vs_input']:.3f}  Δ{r['delta_vs_clean']:+.3f}",
                   173, y + size / 2, W, H, size=10)
    fig.savefig(out / "failure_cases.png")
    plt.close(fig)


def overview(results, out, only_stem=None):
    rows = read_scores(results)
    stems = sorted({r["stem"] for r in rows})
    W, H = 946, 5601
    x0, size, gap, top, pitch = 213, 235, 7, 137, 325.5
    for stem in stems:
        if only_stem and stem != only_stem:
            continue
        rs = [r for r in rows if r["stem"] == stem]
        clean = next(r for r in rs if r["variant"] == "clean")
        rest = sorted((r for r in rs if r["variant"] != "clean"),
                      key=lambda r: -r["clip_vs_input"])
        order = [clean] + rest  # clean (reference) first, then by CLIP descending
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        fig.text(35 / W, 1 - 22 / H, f"TRELLIS — perturbation degradation gradient: {short(stem)}",
                 ha="left", va="center", fontsize=14)
        for j, h in enumerate(["input", "render · front", "render · side"]):
            fig.text((x0 + j * (size + gap) + size / 2) / W, 1 - 119 / H, h, ha="center",
                     va="center", fontsize=11)
        for i, r in enumerate(order):
            y = top + i * pitch
            d = results / stem / r["variant"]
            for j, f in enumerate(["input.png", "view_0_front.png", "view_1_right.png"]):
                ax = px_axes(fig, x0 + j * (size + gap), y, size, size, W, H)
                show_image(ax, d / f, "white" if j == 0 else "black")
            delta = "ref" if r["variant"] == "clean" else f"Δ{r['delta_vs_clean']:+.3f}"
            side_label(fig, f"{r['variant']}\nCLIP {r['clip_vs_input']:.3f}\n{delta}",
                       139, y + size / 2, W, H)
        fig.savefig(out / f"overview_{stem}.png")
        plt.close(fig)


def _case_order(cases):
    return [c for c in CASES if c in cases]


def material_clip_bar(results, out):
    cases = read_cases(results)
    scores = read_scores(results)
    clean = np.array([r["clip_vs_input"] for r in scores if r["variant"] == "clean"])
    mu, sd = clean.mean(), clean.std()
    order = _case_order(cases)[::-1]  # barh draws the first entry at the bottom
    fig, ax = plt.subplots(figsize=(9.84, 7.49), dpi=120)
    ax.axvspan(mu - sd, mu + sd, color="#e8e8e8", zorder=0, label="easy-object clean ±1σ")
    ax.axvline(mu, color="gray", ls="--", lw=1.8, zorder=1)
    y = np.arange(len(order))
    vals = [cases[c]["clip_vs_input"] for c in order]
    ax.barh(y, vals, height=0.62, color=[CASES[c]["color"] for c in order], zorder=2)
    for yi, v in zip(y, vals):
        ax.text(v + 0.003, yi, f"{v:.3f}", va="center", fontsize=10)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c}\n[{CASES[c]['tag']}]" for c in order], fontsize=10)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(-0.5, len(order) - 0.5)
    ax.set_xlabel("CLIP (render vs input photo) — higher = more faithful", fontsize=11)
    ax.set_title("Material-case reconstruction fidelity (CLIP)", fontsize=13)
    ax.text(mu, 1.025, f"easy-object clean baseline\n{mu:.3f} ± {sd:.3f}",
            transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9, color=GRAY)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    fig.text(0.5, 0.025,
             "Caveat: CLIP measures appearance similarity to the photo, not physical material "
             "correctness. Baked-in reflections / lost transparency can still look photo-like\n"
             "from a fixed view, so CLIP under-detects material failure. Use the gallery figure "
             "as primary evidence.", ha="center", va="center", fontsize=8.5, color=GRAY)
    fig.subplots_adjust(left=0.187, right=0.979, top=0.925, bottom=0.161)
    fig.savefig(out / "material_clip_bar.png")
    plt.close(fig)


def material_gallery(results, cases_dir, out):
    cases = read_cases(results)
    order = _case_order(cases)
    W, H = 1214, 1619
    x0, w, h, gap, top, pitch = 491, 170, 203, 0, 178, 306.5
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.text(13 / W, 1 - 22 / H, "TRELLIS image-to-3D — material reconstruction (self-found cases)",
             ha="left", va="center", fontsize=15)
    heads = ["input (preprocessed)", "render · front", "render · right", "render · back"]
    for j, t in enumerate(heads):
        fig.text((x0 + j * w + w / 2) / W, 1 - 161 / H, t, ha="center", va="center", fontsize=12)
    files = ["input_preprocessed.png", VIEW_FILES[0], VIEW_FILES[1], VIEW_FILES[2]]
    for i, c in enumerate(order):
        y = top + i * pitch
        for j, f in enumerate(files):
            ax = px_axes(fig, x0 + j * (w + gap), y, w, h, W, H)
            show_image(ax, cases_dir / c / f, "black")
        side_label(fig, f"{c}\n[{CASES[c]['tag']}]\n{CASES[c]['note']}\n"
                        f"CLIP {cases[c]['clip_vs_input']:.3f}", 473, y + h / 2, W, H, size=10)
    fig.savefig(out / "material_gallery.png")
    plt.close(fig)


def material_viewvar(results, out):
    cases = read_cases(results)
    stats = {}
    for c, r in cases.items():
        v = np.array([r[f"vs_input_{k}"] for k in VIEWS])
        stats[c] = (v, v.mean(), v.std())  # population std over the 4 views
    order = sorted((c for c in CASES if c in cases), key=lambda c: -stats[c][2])  # widest first
    fig, ax = plt.subplots(figsize=(10.4, 7.89), dpi=120)
    n = len(order)
    for i, c in enumerate(order):
        yy = n - 1 - i
        v, m, s = stats[c]
        col = CASES[c]["color"]
        ax.plot([v.min(), v.max()], [yy, yy], color=col, lw=3, alpha=0.5, solid_capstyle="round", zorder=1)
        ax.scatter(v, [yy] * 4, color=col, s=55, zorder=3)
        for val, name in zip(v, VIEWS):
            ax.text(val, yy + 0.11, name, ha="center", va="bottom", fontsize=7, color=GRAY)
        ax.plot([m, m], [yy - 0.12, yy + 0.12], color="black", lw=2, zorder=4)
        ax.text(1.012, yy, f"σ={s:.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=10)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{c}\n[{CASES[c]['tag']}{' (view-dependent)' if c == 'kettle_steel' else ''}]"
                        for c in order[::-1]], fontsize=10)
    ax.set_xlim(0.65, 1.0)
    ax.set_ylim(-0.2, n - 0.8)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_xlabel("per-view CLIP (render view vs input photo)", fontsize=11)
    top_c = order[0]
    v = stats[top_c][0]
    ax.set_title("Per-view CLIP spread catches view-dependent (specular) material failure\n"
                 f"{top_c.split('_')[0]}'s baked mirror reflection: right view {v[1]:.2f} vs front "
                 f"{v[0]:.2f} — invisible to the CLIP mean", fontsize=11.5)
    fig.text(0.5, 0.03,
             "Black tick = mean. A wide spread flags a reflection baked for one viewing angle. Note dice "
             "(translucent ghosting) has SMALL spread — a view-independent failure the\n"
             "mean and the spread both miss → no single CLIP scalar catches every material error.",
             ha="center", va="center", fontsize=8.5, color=GRAY)
    fig.subplots_adjust(left=0.248, right=0.923, top=0.9325, bottom=0.172)
    fig.savefig(out / "material_viewvar.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True, type=Path, help="results dir (clip_scores.csv + per-variant dirs)")
    ap.add_argument("--cases", required=True, type=Path, help="material cases dir (adhoc/mycases)")
    ap.add_argument("--out", required=True, type=Path, help="output dir (must not be the original figures dir)")
    ap.add_argument("--only", default=None, help="severity_curves|failure_cases|overview|"
                                                  "material_clip_bar|material_gallery|material_viewvar")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = {
        "severity_curves": lambda: severity_curves(a.results, a.out),
        "failure_cases": lambda: failure_cases(a.results, a.out),
        "overview": lambda: overview(a.results, a.out),
        "material_clip_bar": lambda: material_clip_bar(a.results, a.out),
        "material_gallery": lambda: material_gallery(a.results, a.cases, a.out),
        "material_viewvar": lambda: material_viewvar(a.results, a.out),
    }
    if a.only and a.only not in jobs:
        ap.error(f"--only must be one of {sorted(jobs)}")
    for name, fn in jobs.items():
        if a.only in (None, name):
            print("making", name)
            fn()


if __name__ == "__main__":
    main()

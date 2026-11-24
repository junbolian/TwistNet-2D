"""
Figures 4 and 5 of the manuscript: run-level paired differences, mean difference and its
95% confidence interval (computed by paired_stats.py).

    python scripts/paired_stats.py results/runs.csv results/paired_stats.json
    python scripts/make_figures.py results/runs.csv results/paired_stats.json outdir
"""
import json
import sys

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

import os
for f in ["Regular", "Bold", "Italic", "BoldItalic"]:        # Liberation Serif if installed (Linux)
    path = f"/usr/share/fonts/truetype/liberation/LiberationSerif-{f}.ttf"
    if os.path.exists(path):
        font_manager.fontManager.addfont(path)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 9.5, "axes.titlesize": 10,
    "xtick.labelsize": 8.5, "ytick.labelsize": 9.5, "pdf.fonttype": 42,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "xtick.major.size": 2.5,
})
GREY, NAVY, GRID, ZERO = "#9aa5b1", "#1f3a5f", "#e3e6ea", "#555555"
B = ["dtd", "fmd", "cub200", "flowers102"]
TITLE = {"dtd": "DTD", "fmd": "FMD", "cub200": "CUB-200", "flowers102": "Flowers-102"}


def diffs(runs, a, b, bench):
    A = runs[(runs.model == a) & (runs.benchmark == bench)].set_index(["fold", "seed"])["acc"]
    Bm = runs[(runs.model == b) & (runs.benchmark == bench)].set_index(["fold", "seed"])["acc"]
    return (A - Bm.reindex(A.index)).sort_index().values


def strip_figure(runs, stats, rows, key_fn, pair_fn, xlim, xticks, size, axes_box, xlabel, out):
    """rows: list of (label, model). axes_box: (left, bottom, width, height, gap) in points."""
    fig = plt.figure(figsize=(size[0] / 72, size[1] / 72))
    left, bottom, width, height, gap = axes_box
    rng = np.random.default_rng(0)
    for j, bench in enumerate(B):
        ax = fig.add_axes([(left + j * (width + gap)) / size[0], bottom / size[1], width / size[0], height / size[1]])
        for t in xticks:
            ax.axvline(t, color=GRID, lw=0.5, zorder=0)
        ax.axvline(0, color=ZERO, lw=0.7, zorder=1)
        for i, (label, model) in enumerate(rows):
            d = diffs(runs, *pair_fn(model), bench)
            ax.scatter(d, i + rng.uniform(-0.2, 0.2, len(d)), s=5, color=GREY, alpha=0.75, linewidths=0, zorder=2)
            r = stats[key_fn(model)]["rows"][bench]
            ax.plot([r["lo"], r["hi"]], [i, i], color=NAVY, lw=1.5, solid_capstyle="butt", zorder=3)
            ax.plot([r["mean"]], [i], marker="D", ms=4.2, color=NAVY, mec=NAVY, mew=1.0, zorder=4)
        ax.set_xlim(*xlim); ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_xticks(xticks); ax.set_xticklabels([str(t).replace("-", "−") for t in xticks])
        ax.set_title(TITLE[bench], pad=4)
        for s in ["left", "right", "top"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([l for l, _ in rows] if j == 0 else [])
    fig.text(0.5 * (left + 4 * width + 3 * gap + left) / size[0], 5.8 / size[1], xlabel, ha="center", va="baseline", fontsize=9.5)
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    runs = pd.read_csv(sys.argv[1]); runs = runs[runs.phase.isin(["main", "components"])].copy()
    runs["acc"] = runs["test_acc"] * 100
    stats = json.load(open(sys.argv[2])); out = sys.argv[3]
    base = [("ResNet-18", "resnet18"), ("SE-ResNet-18", "seresnet18"), ("ConvNeXtV2-Nano", "convnextv2_nano"),
            ("FastViT-SA12", "fastvit_sa12"), ("RepViT-M1.5", "repvit_m1_5")]
    strip_figure(runs, stats, base, lambda m: f"twistnet18|{m}", lambda m: ("twistnet18", m),
                 (-9.5, 23), [-5, 0, 5, 10, 15, 20], (453.6, 165.6), (90.26, 40.548, 82.57, 103.851, 7.6),
                 "Test accuracy of TwistNet-2D-18 minus baseline (points), paired by run", out + "/paired_differences.pdf")
    var = [("Additive pairing", "twistnet18_additive"), ("Learned mixing", "twistnet18_mix1x1"),
           ("Identity kernel", "twistnet18_identity"), ("Frozen shift", "twistnet18_frozenshift"),
           ("Directional variant", "twistnet18_directional"), ("Without AIS", "twistnet18_noais"),
           ("Without branch", "twistnet18_nobranch")]
    strip_figure(runs, stats, var, lambda m: f"{m}|twistnet18", lambda m: (m, "twistnet18"),
                 (-9, 7), [-8, -4, 0, 4], (453.6, 187.2), (85.1975, 40.836, 83.8356, 125.163, 7.6),
                 "Test accuracy of the variant minus TwistNet-2D-18 (points), paired by run", out + "/component_differences.pdf")

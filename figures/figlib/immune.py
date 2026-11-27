"""
SPARE immune benchmark panels, same data and encoding as figures/3_immune/fig3_immune_spare.py
(that script draws and saves at import, so its data prep is repeated here).
  ranking(fig, ...)     panel a: mean aggregated SPARE score over 5 datasets + per-dataset markers
  components(fig, ...)  panel b: every SPARE component per dataset (heatmaps)
"""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from . import config

ROOT = config.PROJECT
sys.path.insert(0, str(ROOT / "benchmarking_simulations"))
from amiasw_plot import FAMILIES, PALETTES   # noqa: E402

RESULTS = ROOT / "benchmarking_immune" / "spare_results_immune.csv"
INK, INK2, MUTED = "#0b0b0b", "#4d4c48", "#8a8984"
COLORS = dict(zip(FAMILIES, PALETTES["Nature (NPG)"][1]))
SEQ = LinearSegmentedColormap.from_list("blue", ["#f3f7fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DATASETS = ["binvignat", "nehar", "schafflick", "straeten", "perez_ctx1"]
DLABEL = {"binvignat": "Binvignat", "nehar": "Nehar", "schafflick": "Schafflick", "straeten": "Straeten",
          "perez_ctx1": "Perez"}
DMARK = dict(zip(DATASETS, ["o", "s", "D", "^", "v"]))
NAMES = {"FLOREN_softmax": "FLOREN-softmax", "FLOREN_ssl": "FLOREN-ssl", "SampleCLR_sup": "SampleCLR-sup",
         "SampleCLR_unsup": "SampleCLR-unsup", "Pseudobulk_xgb": "Pseudobulk-XGB", "Pseudobulk_X": "Pseudobulk",
         "MrVI_z": "MrVI-z", "MrVI_u": "MrVI-u", "PULSAR_aligned": "PULSAR-aligned", "PULSAR_pbmc": "PULSAR-pbmc",
         "GloScope": "GloScope", "scFeatures": "scFeatures", "CloudPred": "CloudPred"}
METRICS = [("disease_retention", "Disease retention"), ("batch_removal", "Batch removal"),
           ("age_trajectory", "Age (trajectory)"), ("robustness", "Robustness (disease)")]

df = pd.read_csv(RESULTS)
df = df[df.dataset.isin(DATASETS) & (df.method != "Random")].copy()
df["name"] = df.representation.map(NAMES)
df["family"] = df.method.map(lambda m: {"FLOREN": "FloREN"}.get(m, m))
fam = df.groupby("name").family.first()
mean = df.groupby("name").aggregated.mean().sort_values(ascending=False)
order = mean.index.tolist()


def frame(ax):
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(INK); s.set_linewidth(0.8)
    ax.tick_params(labelsize=6, color=INK, labelcolor=INK, length=2.5, width=0.6, pad=1.5)
    ax.grid(False)


def ranking(fig, W, H, x, top, side, legend_below=True):
    ax = fig.add_axes([x / W, (top - side) / H, side / W, side / H])
    y = np.arange(len(order))[::-1]
    ax.barh(y, mean.values, height=0.62, color=[COLORS[fam[n]] for n in order], zorder=1)
    rng = np.random.default_rng(1)
    for d in DATASETS:
        s = df[df.dataset == d].set_index("name").aggregated.reindex(order)
        ax.scatter(s.values, y + rng.uniform(-0.17, 0.17, len(y)), marker=DMARK[d], s=9, facecolor="white",
                   edgecolor=INK, linewidth=0.55, zorder=3, label=DLABEL[d])
    for yi, v in zip(y, mean.values):
        ax.text(1.015, yi, f"{v:.2f}", va="center", ha="left", fontsize=5.6, color=INK,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(y); ax.set_yticklabels(order, fontsize=5.8)
    ax.set_xlim(0, 1); ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("Aggregated SPARE score", fontsize=6.5, color=INK, labelpad=2)
    frame(ax)
    if legend_below:
        leg = ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.13), ncol=5, frameon=False, fontsize=5.6,
                        handletextpad=0.1, columnspacing=0.7, borderaxespad=0, markerscale=1.2)
    else:
        leg = ax.legend(title="Dataset", loc="upper left", bbox_to_anchor=(1.12, 1.0), frameon=False, fontsize=6,
                        title_fontsize=6.5, handletextpad=0.3, borderaxespad=0, markerscale=1.3)
        leg._legend_box.align = "left"
    return ax


def components(fig, W, H, x0, top, cell_w=0.30, cell_h=0.255, gap=0.22):
    hm_h = cell_h * len(order)
    for k, (m, title) in enumerate(METRICS):
        hx = x0 + k * (cell_w * len(DATASETS) + gap)
        ax = fig.add_axes([hx / W, (top - hm_h) / H, cell_w * len(DATASETS) / W, hm_h / H])
        Mx = df.pivot(index="name", columns="dataset", values=m).reindex(index=order, columns=DATASETS)
        im = ax.imshow(Mx.values.astype(float), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(Mx.values.astype(float)):
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=5, color=MUTED)
            else:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.2,
                        color="white" if v > 0.55 else INK)
        ax.set_xticks(range(len(DATASETS))); ax.set_xticklabels([DLABEL[d] for d in DATASETS], rotation=90)
        ax.set_yticks(range(len(order))); ax.set_yticklabels(order if k == 0 else [])
        ax.set_title(title, fontsize=6.8, color=INK, fontweight="bold", pad=4)
        frame(ax); ax.tick_params(length=0)
    cax = fig.add_axes([(x0 + 4 * (cell_w * len(DATASETS) + gap) - gap + 0.12) / W, (top - hm_h) / H,
                        0.09 / W, hm_h / H])
    cb = fig.colorbar(im, cax=cax); cb.outline.set_linewidth(0.6); cb.outline.set_edgecolor(INK)
    cb.ax.tick_params(labelsize=5.8, color=INK, length=2, width=0.6); cb.set_label("Score", fontsize=6.5, color=INK)
    return top - hm_h

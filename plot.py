"""
Disease vs nuisance AMI / ASW figure (runs in the `bench` env).

One landscape page per nuisance column (default: the batch column): two square panels, AMI and ASW,
with the nuisance score on x and the disease score on y. Top-left = the embedding separates disease
and ignores the nuisance. Same encoding as the paper figures: colour = method family (Nature / NPG
palette, ggsci "npg"), circle = unsupervised, square = supervised (sees the disease labels),
dashed grey lines = chance (0), black frame, no grid. Labels are placed automatically.

Output: <out>/figures/disease_vs_<nuisance>.pdf and .png

Usage:  python plot.py --out results/                      # disease vs batch
        python plot.py --out results/ --nuisance batch sex  # one figure per column
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

FAMILIES = ["FloREN", "SampleCLR", "Pseudobulk", "PULSAR", "MrVI", "GloScope", "CloudPred", "scFeatures"]
NPG = ["#3C5488", "#E64B35", "#00A087", "#F39B7F", "#8491B4", "#4DBBD5", "#DC0000", "#91D1C2"]  # ggsci npg
COLORS = dict(zip(FAMILIES, NPG))
INK, INK2, MUTED = "#1a1a1a", "#4d4d4d", "#9e9e9e"
LIMS = {"AMI": (-0.1, 1.0), "ASW": (-0.25, 1.0)}
TITLES = {"AMI": "AMI  —  k-means clusters vs true labels", "ASW": "ASW  —  silhouette of the true labels"}


def place_labels(ax, texts):
    """Greedy label placement (used when adjustText is not installed): each label takes the first
    position around its point, at growing distance, that overlaps no placed label and no point;
    a dotted leader joins labels moved away from their point."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    to_disp, to_data = ax.transData.transform, ax.transData.inverted().transform
    pts = [to_disp(t.get_position()) for t in texts]
    placed = [((px - 7, py - 7), (px + 7, py + 7)) for px, py in pts]  # point markers
    frame = ax.get_window_extent(r)

    def free(box):
        (x0, y0), (x1, y1) = box
        if x0 < frame.x0 or x1 > frame.x1 + 60 or y0 < frame.y0 or y1 > frame.y1:
            return False
        return all(x1 < a0 or x0 > a1 or y1 < b0 or y0 > b1 for (a0, b0), (a1, b1) in placed)

    order = sorted(range(len(texts)), key=lambda i: -pts[i][1])
    for i in order:
        t, (px, py) = texts[i], pts[i]
        bb = t.get_window_extent(r)
        w, h = bb.width, bb.height
        best = None
        for dist in (9, 18, 30, 45, 65, 90, 120):
            for dx, dy in ((1, 0), (1, 1), (1, -1), (-1, 0), (-1, 1), (-1, -1), (0, 1.4), (0, -1.4)):
                x0 = px + dx * dist if dx >= 0 else px + dx * dist - w
                y0 = py + dy * dist * 0.7 - h / 2
                box = ((x0, y0), (x0 + w, y0 + h))
                if free(box):
                    best = (x0, y0, dist)
                    break
            if best:
                break
        if best is None:
            best = (px + 9, py - h / 2, 9)
        x0, y0, dist = best
        placed.append(((x0, y0), (x0 + w, y0 + h)))
        t.set_position(to_data((x0, y0 + h / 2)))
        t.set_va("center")
        if dist > 18:
            ex = x0 if x0 > px else x0 + w
            ax.plot(*zip(to_data((px, py)), to_data((ex, y0 + h / 2))), color=MUTED, lw=0.7,
                    ls=(0, (1, 1.5)), zorder=1, clip_on=False)


def panel(ax, d: pd.DataFrame, metric: str, nuisance: str, disease: str):
    lo, hi = LIMS[metric]
    lo = min(lo, d[[nuisance, disease]].min().min() - 0.05)
    ax.axhline(0, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.axvline(0, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
    texts = []
    for m, r in d.iterrows():
        c = COLORS.get(r.family, INK2)
        ax.scatter(r[nuisance], r[disease], s=95, marker="s" if r.supervised else "o", color=c,
                   edgecolor="white", linewidth=1.0, zorder=4, clip_on=False)
        texts.append(ax.text(r[nuisance], r[disease], m, fontsize=8.5, color=INK, zorder=5))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_box_aspect(1)
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, expand=(1.3, 1.5),
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, ls=(0, (1, 1.5))))
    except ImportError:
        place_labels(ax, texts)
    ax.set_title(TITLES[metric], fontsize=11.5, fontweight="bold", color=INK, loc="left", pad=8)
    ax.set_xlabel(f"{nuisance}  {metric}   (lower = less {nuisance} signal)", fontsize=10, color=INK)
    ax.set_ylabel(f"{disease}  {metric}   (higher = better)", fontsize=10, color=INK)
    ax.tick_params(labelsize=8.5, color=INK, labelcolor=INK2, length=3.5)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(INK)
        s.set_linewidth(1.2)
    ax.grid(False)


def figure(long: pd.DataFrame, disease: str, nuisance: str, dataset: str, path: Path):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.05, 0.955, f"Sample embeddings: {disease} vs {nuisance}", fontsize=15, fontweight="bold", color=INK)
    n = int(long.loc[long.label == disease, "n_samples"].max())
    fig.text(0.05, 0.925, f"{dataset}  ·  {n} samples  ·  top-left = separates {disease}, ignores {nuisance}",
             fontsize=10, color=INK2)
    present = [f for f in FAMILIES if f in set(long.family)]
    fam = [plt.Line2D([], [], ls="", marker="o", ms=9, color=COLORS[f], label=f) for f in present]
    leg = fig.legend(handles=fam, loc="upper left", bbox_to_anchor=(0.05, 0.905), ncol=8, frameon=False,
                     fontsize=9.5, handletextpad=0.35, columnspacing=1.6)
    enc = [plt.Line2D([], [], ls="", marker="o", ms=8, color=INK2, label="unsupervised"),
           plt.Line2D([], [], ls="", marker="s", ms=8, color=INK2, label=f"supervised (uses {disease})")]
    fig.legend(handles=enc, loc="upper left", bbox_to_anchor=(0.05, 0.87), ncol=2, frameon=False, fontsize=9.5,
               handletextpad=0.35, columnspacing=1.6)
    fig.add_artist(leg)
    for j, metric in enumerate(("AMI", "ASW")):
        d = (long[(long.metric == metric) & long.label.isin([disease, nuisance])]
             .pivot_table(index=["method", "family", "supervised"], columns="label", values="value")
             .reset_index().set_index("method").dropna(subset=[disease, nuisance]))
        panel(fig.add_axes([0.07 + j * 0.49, 0.07, 0.40, 0.74]), d, metric, nuisance, disease)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"written {path.with_suffix('.pdf')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--nuisance", nargs="*", default=None,
                    help="label column(s) for the x axis (default: the batch column)")
    args = ap.parse_args()
    cfg = json.loads((args.out / "input" / "config.json").read_text())
    long = pd.read_csv(args.out / "metrics" / "metrics_long.csv")
    nuisance = args.nuisance or ([cfg["batch"]] if cfg.get("batch") else [])
    if not nuisance:
        raise SystemExit("no batch column given: pass --nuisance <column> to choose the x axis")
    (args.out / "figures").mkdir(exist_ok=True)
    for nz in nuisance:
        if nz not in set(long.label):
            print(f"[skip] '{nz}' was not scored (not a label column, or < 2 classes)")
            continue
        figure(long, cfg["disease"], nz, Path(cfg["source"]).stem, args.out / "figures" / f"disease_vs_{nz}")


if __name__ == "__main__":
    main()

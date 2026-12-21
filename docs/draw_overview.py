# Draws docs/benchmark_overview.png:  python benchmarking/docs/draw_overview.py benchmarking/docs/benchmark_overview.png
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
INK, MUTED, LINE, BG = "#1a1a1a", "#5f6368", "#c9ccd1", "#f6f7f9"
plt.rcParams.update({"font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(16, 8.6), dpi=200); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 160); ax.set_ylim(0, 86); ax.axis("off")

def box(x, y, w, h, fc="white", ec=LINE, lw=1.2, r=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, lw=1.6, color=MUTED))
def step(x, n, title, y=77.5):
    ax.text(x, y, n, fontsize=10, color="white", ha="center", va="center", fontweight="bold",
            bbox=dict(boxstyle="circle,pad=0.3", fc=INK, ec="none"))
    ax.text(x + 2.2, y, title, fontsize=12.5, color=INK, va="center", fontweight="bold")

ax.text(2, 83.6, "FloREN sample-embedding benchmark", fontsize=17, fontweight="bold", color=INK, va="center")
ax.text(2, 80.5 - 4.2 + 0.2, "", fontsize=1)

# ---- 0: input
step(3, "0", "Input")
box(2, 46, 24, 27, fc=BG)
ax.text(14, 69.5, "cells.h5ad", fontsize=12, ha="center", fontweight="bold", color=INK)
for i, t in enumerate(["raw counts", "gene symbols", "obs: sample", "obs: disease", "obs: batch, sex, …", "obs: cell type (opt.)"]):
    ax.text(4, 65.2 - i * 3.0, "•  " + t, fontsize=9.6, color=INK, va="center")
box(2, 30, 24, 14)
ax.text(14, 40.7, "prepare_input.py", fontsize=10.5, ha="center", fontweight="bold", color=INK, family="monospace")
ax.text(14, 35.7, "raw + CP10K-log1p counts\none row per sample\n(samples.csv)", fontsize=8.8, ha="center", va="center", color=MUTED, linespacing=1.4)
arrow(14, 46, 14, 44.3)
cmd = ("python run_benchmark.py --h5ad data.h5ad --out results/\n"
       "    --sample donor_id --disease disease --batch batch --sex sex --celltype cell_type")
box(2, 3, 156, 10.5, fc=INK, ec=INK)
ax.text(5, 8.25, "one\ncommand", fontsize=9.5, color="#9aa0a6", va="center", fontweight="bold")
ax.text(18, 8.25, cmd, fontsize=10.2, color="white", va="center", family="monospace", linespacing=1.5)

# ---- 1: methods
step(32, "1", "8 methods · 15 sample embeddings · each in its own environment")
M = [("FloREN", "#3C5488", ["FloREN-ssl", "FloREN-softmax ■"], "GPU rec."),
     ("SampleCLR", "#E64B35", ["SampleCLR-unsup", "SampleCLR-bc", "SampleCLR-bc-sup ■", "SampleCLR-sup ■"], "GPU rec."),
     ("PULSAR", "#F39B7F", ["PULSAR-pbmc", "PULSAR-aligned"], "GPU req."),
     ("MrVI", "#8491B4", ["MrVI-u", "MrVI-z"], "CPU / GPU"),
     ("Pseudobulk", "#00A087", ["Pseudobulk", "Pseudobulk-XGB ■"], "CPU"),
     ("CloudPred", "#DC0000", ["CloudPred ■"], "CPU"),
     ("GloScope", "#4DBBD5", ["GloScope"], "CPU · R"),
     ("scFeatures", "#91D1C2", ["scFeatures"], "CPU · R")]
x0, y0, w, h, gx, gy = 32, 55.5, 21.5, 17.5, 1.8, 2.5
for k, (name, col, cfg, gpu) in enumerate(M):
    r, c = divmod(k, 4); x = x0 + c * (w + gx); y = y0 - r * (h + gy)
    box(x, y, w, h, ec=col, lw=1.8)
    ax.add_patch(Rectangle((x + 0.05, y + h - 4.4), w - 0.1, 4.3, fc=col, ec="none"))
    ax.text(x + 1.2, y + h - 2.25, name, fontsize=11.2, color="white", fontweight="bold", va="center")
    req = gpu.startswith("GPU req")
    ax.text(x + w - 1.0, y + h - 2.25, gpu, fontsize=7.8, color="white", va="center", ha="right",
            fontweight="bold" if req else "normal",
            bbox=dict(boxstyle="round,pad=0.25", fc=(0, 0, 0, 0.35 if req else 0.18), ec="none"))
    for i, t in enumerate(cfg):
        ax.text(x + 1.4, y + h - 6.9 - i * 2.85, t, fontsize=9.4, color=INK, va="center")
ax.text(x0, 31.0, "■ supervised (trained with the disease labels)     configurations with a batch term need --batch; scFeatures needs --celltype",
        fontsize=8.6, color=MUTED, va="center")
ax.text(x0, 27.6, "→ results/embeddings/<configuration>.csv   (one row per sample)", fontsize=9, color=INK, va="center", family="monospace")
ax.add_patch(FancyArrowPatch((26.3, 37), (31.5, 48), arrowstyle="-|>", mutation_scale=16, lw=1.6, color=MUTED, connectionstyle="arc3,rad=-0.2"))

# ---- 2: metrics
X2 = 126.5
step(X2 + 1, "2", "Scores")
arrow(124.0, 52, X2 - 0.2, 52) if False else None
box(X2, 52, 31.5, 21.5, fc=BG)
ax.text(X2 + 1.5, 70.3, "for every embedding × label column", fontsize=8.8, color=MUTED, va="center")
ax.text(X2 + 1.5, 65.7, "AMI", fontsize=11.5, fontweight="bold", color=INK, va="center")
ax.text(X2 + 8.5, 65.7, "k-means (k = n classes)\nvs true labels", fontsize=8.6, color=INK, va="center", linespacing=1.3)
ax.text(X2 + 1.5, 59.7, "ASW", fontsize=11.5, fontweight="bold", color=INK, va="center")
ax.text(X2 + 8.5, 59.7, "silhouette of the\ntrue label groups", fontsize=8.6, color=INK, va="center", linespacing=1.3)
ax.text(X2 + 1.5, 54.8, "disease · batch · sex · any --labels", fontsize=8.6, color=MUTED, va="center")
arrow(124.6, 63, X2 - 0.3, 63)

# ---- 3: figure
step(X2 + 1, "3", "Figure", y=47.5)
ax.text(X2 + 4.5, 47.7, "", fontsize=1)
arrow(X2 + 15.75, 52, X2 + 15.75, 49.6)
pa = fig.add_axes([(X2 + 5.2) / 160, 19.5 / 86, 25.0 / 160, 24.0 / 86])
rng = np.random.default_rng(3)
pts = [("#3C5488", "o", .08, .86), ("#3C5488", "s", .30, .93), ("#E64B35", "o", .22, .62), ("#E64B35", "s", .45, .80),
       ("#F39B7F", "o", .55, .35), ("#8491B4", "o", .40, .52), ("#00A087", "o", .62, .30), ("#00A087", "s", .12, .78),
       ("#DC0000", "s", .35, .66), ("#4DBBD5", "o", .70, .45), ("#91D1C2", "o", .50, .20)]
for c, m, x, y in pts:
    pa.scatter(x, y, c=c, marker=m, s=46, edgecolor="white", lw=0.6, zorder=3)
pa.set_xlim(-.05, .85); pa.set_ylim(.05, 1.02)
pa.axvspan(-.05, .25, ymin=.62, color="#00A087", alpha=.08, lw=0)
pa.text(.0, .985, "better", fontsize=7.5, color="#00A087", va="top", fontweight="bold")
pa.set_xticks([]); pa.set_yticks([])
pa.set_xlabel("batch AMI / ASW  (lower)", fontsize=8.2, color=INK); pa.set_ylabel("disease AMI / ASW  (higher)", fontsize=8.2, color=INK)
for s in pa.spines.values(): s.set_color(INK); s.set_lw(1)
ax.text(X2 + 15.75, 15.6, "results/figures/disease_vs_batch.pdf", fontsize=8.3, color=INK, ha="center", va="center", family="monospace")
fig.savefig(sys.argv[1], dpi=200, facecolor="white")

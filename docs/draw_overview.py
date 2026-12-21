"""Draw docs/floren_grn_overview.png (summary of FLOREN Supplementary Figure 1).

    python docs/draw_overview.py

Toy matrices illustrate each step; the precision panel uses the counts of Sup. Fig. 1c.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, RegularPolygon

OUT = Path(__file__).resolve().parent / "floren_grn_overview.png"
INK, INK2, EDGE = "#1f2328", "#59636e", "#c5ccd6"
GENE, GENE_E = "#7fbf8e", "#3f7f55"
PK_C, DATA_C, INDIGO = "#3f7f55", "#CC6677", "#332288"
LANE_PK, LANE_DATA = "#eef3fb", "#eef6f0"
PI_BASE, PI_MAX, CUT = 0.03, 0.5, 0.7
logit = lambda p: np.log(p / (1 - p))
LBF_STAR = logit(CUT) - logit(PI_BASE)
rng = np.random.default_rng(7)
plt.rcParams.update({"font.size": 10, "mathtext.fontset": "dejavusans"})

W, H = 16.0, 12.0
Y0 = 2.4  # room for the bottom row (drawn at y < 0.4)
fig = plt.figure(figsize=(W, H), dpi=200)
S = fig.add_axes([0, 0, 1, 1]); S.set_xlim(0, W); S.set_ylim(-Y0, H - Y0); S.axis("off")


def inset(x, y, w, h):
    return fig.add_axes([x / W, (y + Y0) / H, w / W, h / H])


def frame(ax, fs=8):
    ax.tick_params(labelsize=fs, color=INK, labelcolor=INK2, length=2.5, width=0.6, pad=1.5)
    for s in ax.spines.values():
        s.set_color(INK); s.set_linewidth(0.7)


def heat(ax, M, cmap):
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(INK); s.set_linewidth(0.8)


def box(x, y, w, h, fc="white", ec=EDGE, lw=1.0, r=0.12):
    S.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=0))


def arrow(x0, y0, x1, y1, color="#9aa0a8", lw=1.6):
    S.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, color=color, lw=lw,
                                shrinkA=0, shrinkB=0, zorder=3))


def step(x, y, num, title, sub=None):
    S.text(x, y, f"{num}  {title}", fontsize=11, fontweight="bold", color=INK, ha="center", va="bottom")
    if sub:
        S.text(x, y - 0.06, sub, fontsize=9, color=INK2, ha="center", va="top", linespacing=1.3)


S.text(0.35, 9.25, "FLOREN-grn", fontsize=22, fontweight="bold", color=INK, va="center")
S.text(2.75, 9.22, "per-sample gene–gene networks: prior knowledge × single-cell evidence, combined by Bayes' rule",
       fontsize=13, color=INK2, va="center")

# ---------------------------------------------------------------- input column
box(0.35, 5.15, 2.2, 3.55, fc="#f6f7f9")
S.text(1.45, 8.3, "bundled prior", fontsize=13, fontweight="bold", color=INK, ha="center")
for k, t in enumerate(["InnateDB + STRING", "94,301 gene pairs", "13,643 genes", "Ensembl ids + symbols"]):
    S.text(0.55, 7.8 - k * 0.5, "•  " + t, fontsize=10, color=INK, va="top")
S.text(1.45, 5.55, "--prior  --gene-key", fontsize=9, family="monospace", color=INK2, ha="center")
box(0.35, 0.55, 2.2, 4.4, fc="#f6f7f9")
S.text(1.45, 4.55, "cells.h5ad", fontsize=13, fontweight="bold", color=INK, ha="center")
for k, t in enumerate(["log-normalised\n   expression", "obs: sample id", "obsm: cell PCA\n   (optional, e.g.\n   Harmony)"]):
    S.text(0.55, 4.05 - k * 0.8, "•  " + t, fontsize=10, color=INK, va="top", linespacing=1.25)
S.text(1.45, 0.95, "--h5ad  --sample\n--layer  --pca", fontsize=9, family="monospace", color=INK2, ha="center",
       va="center", linespacing=1.4)
# ---------------------------------------------------------------- toy data
n, d = 12, 18
base = rng.normal(size=(3, d))
mod = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
Emb = np.vstack([base[m] * (1.0 if m < 2 else 0.15) + rng.normal(scale=0.55, size=d) for m in mod])
A = np.abs(np.corrcoef(Emb)); np.fill_diagonal(A, 0)
PK = np.zeros((n, n))
for i, j, v in [(0, 1, 1.0), (1, 2, 0.6), (4, 5, 0.9), (5, 7, 0.4), (8, 10, 0.7), (2, 9, 0.3), (6, 11, 0.5)]:
    PK[i, j] = PK[j, i] = v

# ---------------------------------------------------------------- lanes
xl, xr = 2.85, 10.75
box(xl, 5.15, xr - xl, 3.55, fc=LANE_PK)
box(xl, 0.55, xr - xl, 4.4, fc=LANE_DATA)
S.text(xl + 0.17, 6.92, "Prior knowledge", rotation=90, fontsize=11, fontweight="bold", color=INK2, va="center", ha="center")
S.text(xl + 0.17, 2.75, "Data-driven evidence", rotation=90, fontsize=11, fontweight="bold", color=INK2, va="center", ha="center")
cx = [4.35, 6.35, 8.35]

step(cx[0], 8.3, "1", "Prior support", "PK′ = min(1, max(PK$_{ij}$, PK$_{ji}$))")
ax = inset(cx[0] - 0.62, 5.55, 1.24, 1.95); heat(ax, PK, "Blues"); ax.set_xlabel("genes", fontsize=8.5, color=INK2, labelpad=2)
step(cx[1], 8.3, "2", "Prior edge probability", r"$\pi_{ij}=\pi_{base}+(\pi_{max}-\pi_{base})\,$PK′$_{ij}$")
ax = inset(cx[1] - 0.45, 5.75, 1.3, 1.65)
xs = np.linspace(0, 1, 50); ax.plot(xs, PI_BASE + (PI_MAX - PI_BASE) * xs, color=INDIGO, lw=1.8)
ax.set_xlim(0, 1); ax.set_ylim(0, 0.55); ax.set_xticks([0, 1]); ax.set_yticks([PI_BASE, PI_MAX])
ax.set_yticklabels(["0.03", "0.5"]); ax.set_xlabel("PK′", fontsize=8.5, color=INK2, labelpad=1)
ax.set_ylabel(r"$\pi$", fontsize=10, color=INK2, labelpad=1); frame(ax)
box(cx[2] - 0.85, 5.9, 1.7, 1.45, ec=PK_C, lw=1.6, r=0.1)
S.text(cx[2], 7.03, "PK backbone", fontsize=11.5, fontweight="bold", color=PK_C, ha="center", va="center")
S.text(cx[2], 6.45, "every pair with\nPK > 0 is kept (type 1)", fontsize=9.5, color=INK, ha="center", va="center", linespacing=1.3)
S.text(cx[2], 8.3, "3", fontsize=11, fontweight="bold", color=INK, ha="center", va="bottom", alpha=0)
for x0, x1 in [(cx[0] + 0.72, cx[1] - 0.95), (cx[1] + 0.9, cx[2] - 0.95)]:
    arrow(x0, 6.6, x1, 6.6)

cd = [3.95, 5.65, 7.45, 9.35]
step(cd[0], 4.5, "3", "Gene embeddings", "gene autoencoder,\nper sample (genes × 256)")
ax = inset(cd[0] - 0.55, 1.15, 1.1, 2.3); heat(ax, (Emb - Emb.min()) / np.ptp(Emb), "Greens")
ax.set_xlabel("latent dim.", fontsize=8.5, color=INK2, labelpad=2); ax.set_ylabel("genes", fontsize=8.5, color=INK2, labelpad=2)
step(cd[1], 4.5, "4", "Association", r"$a_{ij}=|\mathrm{corr}(e_i,e_j)|$")
ax = inset(cd[1] - 0.62, 1.6, 1.24, 1.85); heat(ax, A, "Greens"); ax.set_xlabel("genes", fontsize=8.5, color=INK2, labelpad=2)
step(cd[2], 4.5, "5", "Calibration", "row z-score; null from\npermuted embeddings")
ax = inset(cd[2] - 0.62, 1.6, 1.3, 1.55)
bins = np.linspace(-4, 8, 40)
ax.hist(rng.normal(size=20000), bins=bins, density=True, color="#c9ccd1", lw=0, label="null")
ax.hist(np.concatenate([rng.normal(size=18000), rng.normal(4.5, 1.2, size=600)]), bins=bins, density=True,
        histtype="step", color=GENE_E, lw=1.1, label="observed")
ax.axvline(4.2, color=DATA_C, lw=1.1); ax.axvspan(4.2, 8, color=DATA_C, alpha=0.13, lw=0)
ax.text(4.5, 0.36, "$p_{ij}$", fontsize=10, color=DATA_C)
ax.set_ylim(0, 0.62); ax.set_yticks([]); ax.set_xticks([0, 4, 8]); ax.set_xlim(-4, 8)
ax.set_xlabel("$z_{ij}$", fontsize=9, color=INK2, labelpad=1); frame(ax)
ax.legend(loc="upper left", frameon=False, fontsize=7.5, handlelength=1.0, borderaxespad=0.1)
step(cd[3], 4.5, "6", "Bayes factor", r"$BF=1/(-e\,p\ln p)$")
ax = inset(cd[3] - 0.55, 1.6, 1.3, 1.55)
p = np.logspace(-6, -0.45, 200); ax.plot(p, 1 / (-np.e * p * np.log(p)), color=INDIGO, lw=1.8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.minorticks_off()
ax.axhline(np.exp(LBF_STAR), color=DATA_C, lw=0.9, ls="--")
ax.set_xticks([1e-6, 1e-3]); ax.set_yticks([1, 1e2, 1e4])
ax.set_xlabel("$p_{ij}$", fontsize=9, color=INK2, labelpad=1); ax.set_ylabel("BF", fontsize=9, color=INK2, labelpad=1); frame(ax)
S.text(7.1, 0.82, "BF = 1 if p ≥ 1/e, or a gene is detected in < 10% of the sample's metacells",
       fontsize=9, color=INK2, ha="center")
for x0, x1 in [(cd[0] + 0.6, cd[1] - 0.68), (cd[1] + 0.68, cd[2] - 0.7), (cd[2] + 0.75, cd[3] - 0.65)]:
    arrow(x0, 2.45, x1, 2.45)
arrow(2.55, 6.9, 2.85, 6.9, color=INK2)
arrow(2.55, 2.75, 2.85, 2.75, color=INK2)

# ---------------------------------------------------------------- posterior + network
box(11.0, 0.55, 4.65, 8.15)
mx = 13.33
S.text(mx, 8.3, "7  Edge posterior", fontsize=11, fontweight="bold", color=INK, ha="center", va="bottom")
S.text(mx, 8.2, r"$P_{ij}=\sigma(\mathrm{logit}\,\pi_{ij}+\ln BF_{ij})$", fontsize=11, color=INK, ha="center", va="top")
ax = inset(12.0, 5.55, 3.25, 1.95)
b = np.logspace(0, 4, 200)
for pi, c, ls, lab in [(PI_BASE, DATA_C, "-", "no prior support (π = 0.03)"), (PI_MAX, PK_C, "--", "full prior support (π = 0.5)")]:
    ax.plot(b, 1 / (1 + np.exp(-(logit(pi) + np.log(b)))), color=c, lw=1.8, ls=ls, label=lab)
ax.axhline(CUT, color=INK2, lw=0.8, ls=":")
ax.set_xscale("log"); ax.set_ylim(0, 1); ax.minorticks_off()
ax.set_xticks([1, 1e2, 1e4]); ax.set_yticks([0, CUT, 1]); ax.set_yticklabels(["0", "0.7", "1"])
ax.set_xlabel("BF", fontsize=9, color=INK2, labelpad=1); ax.set_ylabel("$P_{ij}$", fontsize=9, color=INK2, labelpad=1)
ax.legend(loc="lower right", frameon=False, fontsize=7.5); frame(ax)
S.text(mx, 4.88, "8  Sample network", fontsize=11, fontweight="bold", color=INK, ha="center", va="bottom")
S.text(mx, 4.78, "edge = [PK > 0]  OR  [P ≥ 0.7]", fontsize=10, color=INK, ha="center", va="top")
arrow(xr, 6.6, 11.45, 6.6, color=INDIGO)
arrow(xr - 0.25, 2.45, 11.45, 5.8, color=INDIGO)
arrow(mx, 5.25, mx, 5.05)
pos = {0: (11.9, 3.4), 1: (12.5, 3.85), 2: (13.1, 3.5), 3: (12.2, 2.75), 4: (13.75, 3.95), 5: (14.35, 3.55),
       6: (13.9, 2.95), 7: (13.25, 2.65), 8: (14.6, 2.6)}
for i, j in [(0, 1), (1, 2), (0, 3), (4, 5), (5, 6), (2, 4), (6, 8)]:
    S.plot(*zip(pos[i], pos[j]), color=PK_C, lw=2.0, solid_capstyle="round", zorder=2)
for i, j in [(3, 7), (7, 6), (2, 7)]:
    S.plot(*zip(pos[i], pos[j]), color=DATA_C, lw=2.0, ls=(0, (2.5, 1.4)), zorder=2)
for x, y in pos.values():
    S.add_patch(RegularPolygon((x, y), 6, radius=0.17, fc=GENE, ec=GENE_E, lw=1.0, zorder=3))
S.plot([11.45, 11.95], [2.0, 2.0], color=PK_C, lw=2.0); S.text(12.05, 2.0, "prior backbone (type 1)", fontsize=9.5, va="center")
S.plot([11.45, 11.95], [1.62, 1.62], color=DATA_C, lw=2.0, ls=(0, (2.5, 1.4))); S.text(12.05, 1.62, "data-driven (type 2)", fontsize=9.5, va="center")
S.text(mx, 0.95, "networks/<sample>_edges.csv  + .npz", fontsize=8.5, family="monospace", color=INK2, ha="center")

# ---------------------------------------------------------------- bottom row: command + validation
box(0.35, -2.2, 7.6, 2.45, fc="#1b1b1b", ec="#1b1b1b")
S.text(0.7, -0.15, "one command", fontsize=11, fontweight="bold", color="#bbbbbb", va="top")
S.text(0.7, -0.65, "pip install -e .\nfloren-grn --h5ad data.h5ad --sample patient_id --out results/\n"
       "    [--layer logcounts] [--pca X_pca_harmony]",
       fontsize=10.5, family="monospace", color="white", va="top", linespacing=1.6)
S.text(0.7, -1.85, "→ one network per sample, a summary table and edge recurrence across samples",
       fontsize=9.5, color="#bbbbbb", va="center")
box(8.25, -2.2, 7.4, 2.45)
S.text(8.5, -0.1, "Validation (FLOREN paper, Sup. Fig. 1c)",
       fontsize=10, fontweight="bold", color=INK, va="top")
meth = [("FLOREN-grn", 16, 30, DATA_C), ("hdWGCNA", 13, 108, "#9aa0a8"), ("GENIE3", 130, 1539, "#9aa0a8"),
        ("Pearson", 48, 664, "#9aa0a8"), ("GRNBoost2", 82, 1209, "#9aa0a8")]
ax = inset(9.6, -1.72, 5.6, 1.08)
for k, (name, hit, tot, c) in enumerate(meth):
    ph = hit / tot
    zz = 1.96
    centre = (ph + zz * zz / (2 * tot)) / (1 + zz * zz / tot)
    half = zz * np.sqrt(ph * (1 - ph) / tot + zz * zz / (4 * tot * tot)) / (1 + zz * zz / tot)
    y = len(meth) - 1 - k
    ax.plot([100 * (centre - half), 100 * (centre + half)], [y, y], color=c, lw=1.6)
    ax.plot(100 * ph, y, "o", color=c, ms=6, mec=INK, mew=0.5)
    ax.text(100 * (centre + half) + 1.5, y, f"{hit}/{tot}", fontsize=8, color=INK2, va="center")
ax.set_yticks(range(len(meth))); ax.set_yticklabels([m[0] for m in meth][::-1], fontsize=8.5)
ax.set_xlim(0, 85); ax.set_ylim(-0.6, len(meth) - 0.4)
ax.text(1.0, -0.33, "precision, %  (Wilson 95% CI)", transform=ax.transAxes, fontsize=8.5, color=INK2, ha="right")
frame(ax)
S.text(8.5, -0.45, "new edges (outside the prior) found in KEGG, RA PBMC data", fontsize=9, color=INK2, va="top")

fig.savefig(OUT, dpi=200, facecolor="white")
print("written", OUT)

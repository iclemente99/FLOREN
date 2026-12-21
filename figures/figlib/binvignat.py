"""
Binvignat (RA vs control) panels for Fig. 4 and Supplementary Figs. 24-27, drawn with the helpers of the
binvignat/ scripts (read-only) from their saved tables:
  node-score bars        cells_level_evaluation{,_pos,_neg}_{rough,fine}_RA.csv
  cell-type niches       FLOREN downstream.cell_niches_analysis (as cell_embeddings_evaluation.py), cached
  communication matrix   FLOREN downstream.cell_communication_profiling, cached by cache/make_comm.py
  gene programs          gene_fine_program_pseudobulk.csv + _activity_tests.csv (linear models only)
"""
from pathlib import Path
import sys

import tempfile

from . import config

BV = config.PROJECT / "binvignat"
CACHE = config.CACHE
SCRATCH = Path(tempfile.gettempdir())
sys.path.insert(0, str(BV))
sys.path.insert(0, str(config.FLOREN_SRC))
import cells_level_evaluation as C            # noqa: E402
import gene_fine_program as GF                # noqa: E402

import matplotlib.pyplot as plt               # noqa: E402
import numpy as np                            # noqa: E402
import pandas as pd                           # noqa: E402

INK, INK2, MUTED, W, H = C.INK, C.INK2, C.MUTED, C.W, C.H
CT_NAME = {"CD4Tcells": "CD4 T", "CD8Tcells": "CD8 T", "NKcells": "NK", "Bcells": "B", "Monocytes": "Monocytes"}


def letter(fig, x, y, k, title, sub=None):
    W, H = fig.get_size_inches()                 # positions are in inches on this figure
    fig.text(x / W, y / H, k, fontsize=10, fontweight="bold", color=INK, va="bottom")
    t = fig.text((x + 0.22) / W, y / H, title, fontsize=7.5, fontweight="bold", color=INK, va="bottom")
    if sub:
        r = fig.canvas.get_renderer()
        fig.text((t.get_window_extent(r).x1 / fig.dpi + 0.12) / W, y / H, sub, fontsize=6.3, color=INK2,
                 va="bottom")


def frame(ax, square=False):
    C.frame(ax, square=square)


# ── node-score bars ──────────────────────────────────────────────────────────

def bar_table(kind, level):
    """kind: '' (signed), '_pos', '_neg'; level: rough / fine."""
    return pd.read_csv(BV / f"cells_level_evaluation{kind}_{level}_RA.csv", index_col=0)


def bars(ax, t, color, rotate, ylabel):
    C.bars(ax, t, color, rotate)
    ax.set_ylabel(ylabel, fontsize=6.5, color=INK, labelpad=2)
    frame(ax)


# ── niches (rough_annot / fine_annot) ────────────────────────────────────────

USE_CACHE = True      # False: compute the niche distances from the FLOREN cell embeddings


def niches(level):
    """Euclidean distance matrices of FLOREN cell_niches_analysis, cached per level."""
    f = CACHE / f"binvignat_niches_{level}.npz"
    if USE_CACHE and f.exists():
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in ("RA vs control", "within RA", "within control")}, list(z["order"])
    import anndata as ad
    import cell_embeddings_evaluation as CE
    CE.SCRATCH = SCRATCH
    a = ad.read_h5ad(C.H5AD, backed="r")
    obs = a.obs[["donor_id", "disease"]].astype(str)
    a.file.close()
    mats, order = CE.niches(obs, level)
    if USE_CACHE:
        np.savez(f, order=np.array(order, dtype=object), **mats)
    return mats, list(order)


def niche_row(fig, x0, top, mats, order, size, gap, label_fs, cbar=True, short=False):
    W, H = fig.get_size_inches()                 # positions are in inches on this figure
    vmax = max(m.max() for m in mats.values())
    n = len(order)
    names = [CT_NAME.get(c, c) for c in order]
    im = None
    for j, (name, M) in enumerate(mats.items()):
        ax = fig.add_axes([(x0 + j * (size + gap)) / W, (top - size) / H, size / W, size / H])
        im = ax.imshow(M, cmap="RdBu_r", vmin=0, vmax=vmax, interpolation="nearest")
        frame(ax, square=True)
        ax.tick_params(length=0)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(names, rotation=90, fontsize=label_fs)
        ax.set_yticklabels(names if j == 0 else [], fontsize=label_fs)
        ax.set_title(name + ("  (rows RA, columns control)" if j == 0 and not short else ""), fontsize=6.3, color=INK,
                     loc="left", pad=2.5, fontweight="bold" if j == 0 else "normal")
    if cbar:
        cax = fig.add_axes([(x0 + 3 * size + 2 * gap + 0.10) / W, (top - size) / H, 0.07 / W, size / H])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=5.4)
        cb.set_label("Euclidean distance", fontsize=5.8, color=INK)
        cb.outline.set_linewidth(0.6)


# ── cell-cell communication ──────────────────────────────────────────────────

def comm_matrix(which="rheumatoid_arthritis_-_normal"):
    return pd.read_csv(CACHE / f"binvignat_comm_{which}.csv", index_col=0)


def comm_heatmap(fig, x, top, side, M):
    W, H = fig.get_size_inches()                 # positions are in inches on this figure
    ax = fig.add_axes([x / W, (top - side) / H, side / W, side / H])
    ax.set_facecolor("#e6e6e3")
    lim = float(np.nanmax(np.abs(M.values)))
    im = ax.imshow(np.ma.masked_invalid(M.values), cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    n = len(M)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(M.columns, rotation=90, fontsize=5.6)
    ax.set_yticklabels(M.index, fontsize=5.6)
    ax.set_xticks(np.arange(-0.5, n), minor=True); ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="white", lw=0.35)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(INK); s.set_linewidth(0.8)
    ax.set_xlabel("Target cell type", fontsize=6.5, color=INK, labelpad=3)
    ax.set_ylabel("Source cell type", fontsize=6.5, color=INK, labelpad=3)
    cax = fig.add_axes([(x + side + 0.10) / W, (top - side) / H, 0.08 / W, side / H])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=5.4)
    cb.formatter.set_powerlimits((-3, 3)); cb.update_ticks()
    cb.ax.yaxis.get_offset_text().set_fontsize(5.4)
    cb.set_label("Δ mean edge attribution (RA − control)\n> 0 towards RA", fontsize=5.8, color=INK)
    cb.outline.set_linewidth(0.6)
    return ax


# ── gene programs ────────────────────────────────────────────────────────────

PROGS = GF.programs()
PB = pd.read_csv(BV / "gene_fine_program_pseudobulk.csv", index_col=0)
PB["activity_python_crp"] = PB.activity_python_crp.fillna("NA")          # "NA" group read as missing
TESTS = pd.read_csv(BV / "gene_fine_program_activity_tests.csv", index_col=0)


def weight_panel(ax, k):
    p = PROGS[k]
    GF.weight_bars(ax, p["w"], p["side"])
    ax.set_title(f"top 10 {p['side']}", fontsize=5.8, color=INK2, loc="left", pad=2.5)
    for tl in ax.get_yticklabels():
        tl.set_fontsize(5.6)
    ax.tick_params(axis="x", labelsize=5)
    ax.xaxis.label.set_fontsize(5.6)


def _bracket(ax, x1, x2, y, h, text, fs=5.4):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=INK, lw=0.55)
    ax.text((x1 + x2) / 2, y + h * 1.3, text, ha="center", va="bottom", fontsize=fs, color=INK)


def box_disease(ax, k, title=True):
    v = PB[k].dropna()
    lab = PB.disease.reindex(v.index)
    data = [v[lab == C.CTRL].values, v[lab == C.CASE].values]
    GF.boxplot(ax, data, [C.DIS_COL[C.CTRL], C.DIS_COL[C.CASE]], ["healthy", "RA"])
    ymin, ymax = min(map(np.min, data)), max(map(np.max, data))
    span = ymax - ymin
    ax.set_ylim(ymin - 0.08 * span, ymax + 0.26 * span)
    _bracket(ax, 1, 2, ymax + 0.07 * span, 0.04 * span, f"p = {TESTS.loc[k, 'lm_disease_p']:.2g}")
    cells = PROGS[k]["cells"]
    ax.set_ylabel("mean activity per patient" + ("" if cells == "all" else f"\n({cells})"), fontsize=5.8,
                  color=INK, labelpad=1.5)
    _style_box(ax)
    if title:
        ax.set_title("RA vs healthy\n~ disease + batch", fontsize=5.6, color=INK2, loc="left", pad=2.5,
                     linespacing=1.2)


def box_activity(ax, k, title=True):
    v = PB[k].dropna()
    act = PB.activity_python_crp.reindex(v.index)
    data = [v[act == g].values for g in GF.ACT]
    GF.boxplot(ax, data, [GF.ACT_COL[g] for g in GF.ACT],
               ["healthy" if g == "control" else GF.ACT_NAME[g][:5] for g in GF.ACT])
    ne = [d for d in data if len(d)]
    ymin, ymax = min(map(np.min, ne)), max(map(np.max, ne))
    span = ymax - ymin
    ax.set_ylim(ymin - 0.08 * span, ymax + 0.26 * span)
    _bracket(ax, 1, 4, ymax + 0.07 * span, 0.04 * span, f"F p = {TESTS.loc[k, 'lm_group_p']:.2g}")
    _style_box(ax)
    for tl in ax.get_xticklabels():
        tl.set_fontsize(4.6)
    if title:
        ax.set_title("by DAS28-CRP group\n~ group + batch (NA excluded)", fontsize=5.6, color=INK2, loc="left",
                     pad=2.5, linespacing=1.2)


def _style_box(ax):
    ax.tick_params(axis="y", labelsize=5.2)
    ax.yaxis.get_offset_text().set_fontsize(5)
    for tl in ax.get_xticklabels():
        tl.set_fontsize(5.2)


# ── compact panels for Fig4_v2 / SupFig24_ensemble ───────────────────────────

def hbars(ax, t, color, xlabel, fs=5.4, scale=1.0):
    """Horizontal node-score bars (mean ± SEM), first row of the table on top; values multiplied by scale."""
    t = t[["mean", "sem"]] * scale
    y = np.arange(len(t))[::-1]
    ax.barh(y, t["mean"], height=0.72, color=color, edgecolor=INK, linewidth=0.5, zorder=2)
    ax.errorbar(t["mean"], y, xerr=t["sem"], fmt="none", ecolor=INK, elinewidth=0.55, capsize=1.3, capthick=0.55,
                zorder=3)
    ax.axvline(0, color=INK, lw=0.6, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(t.index, fontsize=fs)
    ax.set_ylim(-0.6, len(t) - 0.4)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
    ax.xaxis.get_offset_text().set_fontsize(5.0)
    ax.set_xlabel(xlabel, fontsize=6, color=INK, labelpad=2)
    frame(ax)
    ax.tick_params(axis="y", length=0, pad=2, labelcolor=INK)
    ax.tick_params(axis="x", labelsize=5.2)


_UMAP = {}


def load_obs_umap():
    """obs (donor, disease, annotations) + original UMAP of the curated object, without the FLOREN node scores."""
    import anndata as ad
    a = ad.read_h5ad(C.H5AD, backed="r")
    obs = a.obs[["donor_id", "disease", "rough_annot", "fine_annot"]].copy()
    for c in obs:
        obs[c] = obs[c].astype(str)
    obs["u1"], obs["u2"] = np.asarray(a.obsm["X_umap"])[:, 0], np.asarray(a.obsm["X_umap"])[:, 1]
    a.file.close()
    obs["node_score"] = np.nan
    return obs


def umap_data(scores=False):
    """obs with original UMAP (u1, u2), FLOREN UMAP coordinates, shared node-score norm and fine palette."""
    if not _UMAP:
        from matplotlib.colors import TwoSlopeNorm
        obs = C.load() if scores else load_obs_umap()
        fu = pd.read_csv(BV / "floren_cell_umap.csv", index_col=0).reindex(obs.index)
        lo, hi = (float(v) for v in obs.node_score.quantile([0.01, 0.99])) if scores else (-1.0, 1.0)
        fcol, f2r = C.fine_palette(obs)
        _UMAP.update(obs=obs, fu=fu, lo=lo, hi=hi, norm=TwoSlopeNorm(vcenter=0, vmin=lo, vmax=hi), fcol=fcol,
                     f2r=f2r)
    return _UMAP


def umap_panel(fig, ax, tag, what, cbar=True, cbar_w=0.07):
    """tag: 'original' / 'FLOREN'; what: 'fine' (fine_annot) / 'score' (node score of RA cells, others grey)."""
    W, H = fig.get_size_inches()                 # positions are in inches on this figure
    d = umap_data()
    ob = d["obs"].copy()
    if tag == "FLOREN":
        ob["u1"], ob["u2"] = d["fu"]["UMAP1"].values, d["fu"]["UMAP2"].values
    if what == "fine":
        C.umap_cat(ax, ob, "fine_annot", d["fcol"], None)
    else:
        sc = C.umap_score(ax, ob, d["norm"], mask=(ob.disease == C.CASE).values)
    ax.set_xlabel(f"{tag} UMAP 1", fontsize=5.8, color=INK2, labelpad=2)
    ax.set_ylabel(f"{tag} UMAP 2", fontsize=5.8, color=INK2, labelpad=2)
    if what == "score" and cbar:
        pos = ax.get_position()
        cax = fig.add_axes([pos.x1 + 0.06 / W, pos.y0, cbar_w / W, pos.height])
        cb = fig.colorbar(sc, cax=cax, extend="both")
        cb.ax.tick_params(labelsize=5.0, length=1.8)
        cb.formatter.set_powerlimits((-3, 3)); cb.update_ticks()
        cb.ax.yaxis.get_offset_text().set_fontsize(5.0)
        cb.set_label("node score", fontsize=5.6, color=INK, labelpad=1.5)
        cb.outline.set_linewidth(0.5)


def fine_legend(fig, x, y, ncol=1, fs=4.6, ms=3.0, title="fine_annot", **kw):
    W, H = fig.get_size_inches()                 # positions are in inches on this figure
    d = umap_data()
    f2r = d["f2r"]
    hs = [plt.Line2D([], [], ls="", marker="o", ms=ms, color=d["fcol"][f], label=f)
          for r in C.CT_ORDER for f in sorted(f2r.index[f2r == r])]
    kw = {"handletextpad": 0.15, "labelspacing": 0.32, "columnspacing": 0.8, **kw}
    lg = fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(x / W, y / H), frameon=False, ncol=ncol,
                    fontsize=fs, title=title, title_fontsize=fs + 0.8, alignment="left", borderaxespad=0, **kw)
    lg.get_title().set_fontweight("bold")
    return lg

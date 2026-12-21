"""
Perez (SLE; context 1 = SLE vs Healthy donors, context 2 = Status samples, Flare vs rest) panels for Fig. 5 and
Supplementary Figs. 31-35, drawn with the perez/ and permutation/ helpers (read-only) from their saved tables:
  node-score bars        <ctx>_cell_evaluation_bars.csv (gene · MLP run)
  program overlap        context2_{gene,tf}_programs_lev1_evaluation_pairs.csv (rows 1, 4, 6 overlaid)
  program volcano        context2_{gene,tf}_programs_lev1_evaluation_programs.csv (row 6 = rank / uniqueness WS)
  WS bars                context2_{gene,tf}_programs_lev1_ws_rank.csv + _WS.csv (top genes of a program)
  KO UMAPs               permutation/permutation_evaluation_all_coords.csv (+ _samples.csv)
  page crops             pages that exist only as PDF (trajectory, cell-evaluation UMAPs), as vector SVG
"""
from pathlib import Path
import sys

from . import config

PZ = config.PROJECT / "perez"
PERM = config.PROJECT / "permutation"
CACHE = config.CACHE
sys.path.insert(0, str(PZ))
import cell_evaluation as CE                     # noqa: E402  perez/cell_evaluation.py
import gene_programs_evaluation as GPE           # noqa: E402
import gene_programs_ws as GPW                   # noqa: E402
from . import compose as _compose                                  # noqa: E402

import matplotlib.pyplot as plt                  # noqa: E402
import numpy as np                               # noqa: E402
import pandas as pd                              # noqa: E402
from scipy.stats import gaussian_kde             # noqa: E402

assert Path(CE.__file__).parent.name == "perez"
INK, INK2, MUTED, W, H = CE.INK, CE.INK2, CE.MUTED, CE.W, CE.H
ROWS = {r["key"]: r for r in GPE.ROWS}
ROW_NO = {r["key"]: i + 1 for i, r in enumerate(GPE.ROWS)}
ROW_NAME = {"top10": "top 10 · attention", "pelka": "Pelka WS · top 150", "rank": "rank / uniqueness WS · 99%"}


def letter(fig, x, y, k, title, sub=None, size=7.5):
    W, H = fig.get_size_inches()                 # positions are in inches on this figure
    fig.text(x / W, y / H, k, fontsize=10, fontweight="bold", color=INK, va="bottom")
    if not title:
        return
    t = fig.text((x + 0.22) / W, y / H, title, fontsize=size, fontweight="bold", color=INK, va="bottom")
    if sub:
        r = fig.canvas.get_renderer()
        fig.text((t.get_window_extent(r).x1 / fig.dpi + 0.10) / W, y / H, sub, fontsize=6.2, color=INK2,
                 va="bottom")


# ── node-score bars ──────────────────────────────────────────────────────────

def bar_table(ctx, level, run="gene_mlp"):
    b = pd.read_csv(PZ / f"{ctx}_cell_evaluation_bars.csv", keep_default_na=False)
    b = b[(b.run == run) & (b.level == level)].set_index("celltype")
    return b[["mean", "sem", "n_patients", "n_cells"]].astype(float).sort_values("mean", ascending=False)


def bars(ax, ctx, level, colours=None, fs=5.4, run="gene_mlp", table=None):
    """table: a bar table computed elsewhere (default: the saved one of the cell-evaluation script)"""
    t = bar_table(ctx, level, run) if table is None else table
    tg = "SLE" if ctx == "context1" else "Flare"
    CE.bar_panel(ax, t, colours or CE.CG_COL, tg, rotate=45)
    for tl in ax.get_xticklabels():
        tl.set_fontsize(fs)
    ax.set_ylabel(f"mean node score\n({tg} samples)", fontsize=5.8, color=INK, labelpad=2)


def ct_palette(ctx):
    return CE.ct_palette(pd.read_pickle(PZ / "derived" / f"obs_{ctx}_gene.pkl"))


# ── program overlap and tests (context 2, cg_cov) ────────────────────────────

def pairs(run):
    return pd.read_csv(PZ / f"context2_{run}_programs_lev1_evaluation_pairs.csv")


def programs(run, row="rank"):
    R = pd.read_csv(PZ / f"context2_{run}_programs_lev1_evaluation_programs.csv", index_col=0)
    return R[R.row == row]


def density_overlay(ax, run, col, xlabel, rows=("top10", "pelka", "rank"), legend=True):
    pr = pairs(run)
    xs = np.linspace(0, 1, 400)
    ymax = 0
    for k in rows:
        v = pr[pr.row == k][col].dropna().values
        c = ROWS[k]["colour"]
        lab = f"{ROW_NO[k]}  {ROW_NAME[k]} · median {np.median(v):.2f}"
        if np.ptp(v) < 1e-9:
            ax.axvline(v[0], color=c, lw=1.3, label=lab)
            continue
        y = gaussian_kde(v)(xs)
        ax.plot(xs, y, color=c, lw=1.2, label=lab)
        ax.fill_between(xs, y, color=c, alpha=0.18, lw=0)
        ymax = max(ymax, y.max())
    ax.set_xlim(0, 1); ax.set_ylim(0, ymax * 1.10)
    ax.set_xlabel(xlabel, fontsize=6, color=INK, labelpad=1.5)
    ax.set_ylabel("density (program pairs)", fontsize=6, color=INK, labelpad=1.5)
    GPE.clean(ax)
    ax.set_box_aspect(1)
    if legend:
        ax.legend(loc="upper right", frameon=False, fontsize=4.8, handlelength=1.2, handletextpad=0.4,
                  borderaxespad=0.3, labelspacing=0.3)
    else:                                            # medians only, coloured by row
        for i, k in enumerate(rows):
            v = pr[pr.row == k][col].dropna().values
            ax.text(0.97, 0.95 - 0.075 * i, f"median {np.median(v):.2f}", transform=ax.transAxes, ha="right",
                    va="top", fontsize=5.0, color=ROWS[k]["colour"])
    return len(pr[pr.row == rows[0]])


def row_legend(fig, x, y, rows=("top10", "pelka", "rank"), fs=5.6):
    W, H = fig.get_size_inches()                 # positions are in inches on this figure
    hs = [plt.Line2D([], [], color=ROWS[k]["colour"], lw=1.6, label=f"row {ROW_NO[k]} · {ROW_NAME[k]}") for k in rows]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(x / W, y / H), ncol=3, frameon=False, fontsize=fs,
               handlelength=1.4, handletextpad=0.4, columnspacing=1.2, borderaxespad=0)


LABEL_OFF = {("gene", "cM|negative"): (7, 0, "left"), ("gene", "T4|negative"): (-7, -4, "right"),
             ("gene", "NK|negative"): (-7, 0, "right"), ("gene", "ncM|positive"): (-7, 0, "right")}


def volcano(ax, run):
    """GPE.volcano (row 6) with the significant programs ringed; labels placed here so they do not overlap."""
    R = programs(run, "rank")
    sel = list(R.index[R.selected])
    GPE.volcano(ax, R, ROWS["rank"]["colour"], "Flare", mark=sel, label=False)
    for p in sel:
        r = R.loc[p]
        ct, side = p.split("|")
        dx, dy, ha = LABEL_OFF.get((run, p), (-7, 0, "right"))
        ax.annotate(f"{ct} {'+' if side == 'positive' else '−'}", (r.effect, -np.log10(r.lm_p)), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center", fontsize=5.2, fontweight="bold", color=INK,
                    zorder=6)
    ax.set_box_aspect(1)
    return R


def ws_top(run, program):
    ws = pd.read_csv(PZ / f"context2_{run}_programs_lev1_ws_rank.csv", index_col=0)
    t = pd.read_csv(PZ / f"context2_{run}_programs_lev1_WS.csv").set_index("program")
    genes = t.loc[program, "top10"].split(",")
    sign = -1 if program.endswith("negative") else 1
    return sign * ws.loc[program, genes], int(t.loc[program, "n_genes"]), t.loc[program]


def ws_bars(ax, run, program):
    w, n, row = ws_top(run, program)
    GPW.ws_bars(ax, w, "negative" if program.endswith("negative") else "positive")
    for tl in ax.get_yticklabels():
        tl.set_fontsize(5.2)
    return n, row


# ── permutation (KO) UMAPs, context 2 gene run ───────────────────────────────

KO_FILL, KO_EDGE = "#C9B3DE", "#5B2C83"


def ko_umap(ax, option, layer, program="gene cM − (cg_cov)", treated=False, ms=1.0, lw=1.0):
    c = pd.read_csv(PERM / "permutation_evaluation_all_coords.csv")
    c = c[(c.program == program) & (c.option == option) & (c.layer == layer)].set_index("sample")
    ko = c.index.str.startswith("KO_")
    status = c.index.str.rsplit("_", n=1).str[-1]
    orig = c[~ko]
    for p in c.index[ko]:                                     # before -> after
        a, b = c.loc[p[3:]], c.loc[p]
        ax.plot([a.x, b.x], [a.y, b.y], color="#8f8f8a", lw=0.45 * lw, zorder=2)
    for s in ["Healthy", "Managed", "Treated", "Flare"]:
        if s == "Treated" and not treated:
            continue
        o = orig[status[~ko] == s]
        ax.scatter(o.x, o.y, s=(7 if s != "Flare" else 10) * ms, c=CE.DIS_COL[s], edgecolors=INK, linewidths=0.15, zorder=3)
    k = c[ko]
    ax.scatter(k.x, k.y, s=15 * ms, marker="D", c=KO_FILL, edgecolors=KO_EDGE, linewidths=0.55 * lw, zorder=4)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_box_aspect(1)
    for s in ax.spines.values():
        s.set_color(INK); s.set_linewidth(0.8 * lw)
    S = pd.read_csv(PERM / "permutation_evaluation_all_samples.csv")
    S = S[(S.program == program) & (S.option == option)]
    return S


def ko_legend(fig, x, y, ncol=6, fs=5.6):
    W, H = fig.get_size_inches()                 # positions are in inches on this figure
    hs = [plt.Line2D([], [], ls="", marker="o", ms=3.8, color=CE.DIS_COL[s], markeredgecolor=INK,
                     markeredgewidth=0.25, label=s) for s in ("Healthy", "Managed", "Flare")]
    hs += [plt.Line2D([], [], ls="", marker="D", ms=3.8, color=KO_FILL, markeredgecolor=KO_EDGE, markeredgewidth=0.6,
                      label="Flare KO"),
           plt.Line2D([], [], color="#8f8f8a", lw=0.8, label="same sample, before → after KO")]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(x / W, y / H), ncol=ncol, frameon=False, fontsize=fs,
               handletextpad=0.3, columnspacing=1.0, borderaxespad=0)


# ── crops of PDF-only pages ──────────────────────────────────────────────────

TRAJ = PZ / "context2_status_program_trajectory_no_treated.pdf"
CROPS = {   # name: (pdf, page, box in pt = x, y, w, h)
    "ctx1_patients": (PZ / "context1_cell_evaluation.pdf", 0, (18, 82, 135, 168)),
    "ctx2_patients": (PZ / "context2_cell_evaluation.pdf", 0, (18, 82, 135, 168)),
    "ctx1_cg_umap": (PZ / "context1_cell_evaluation.pdf", 0, (155, 82, 142, 205)),
    "ctx1_ct_umap": (PZ / "context1_cell_evaluation.pdf", 0, (296, 82, 143, 205)),
    "traj_pred": (TRAJ, 1, (165, 77, 140, 180)),
    "traj_pseudo": (TRAJ, 1, (304, 77, 140, 180)),
    "traj_pred_vs_pseudo": (TRAJ, 1, (165, 270, 140, 150)),
    "traj_runs": (TRAJ, 0, (25, 80, 282, 230)),
    "traj_subsets": (TRAJ, 0, (305, 358, 272, 195)),
    "traj_ols": (TRAJ, 0, (25, 592, 292, 172)),
}


def crop(name, x, y_top, w):
    """insert dict for _compose.embed: crop `name` placed at (x, y_top) inches, w inches wide; returns (ins, h)."""
    pdf, page, box = CROPS[name]
    svg = _compose.pdf_page_svg(pdf, page, CACHE / f"page_{pdf.stem}_p{page}.svg")
    return dict(src=svg, box=box, x=x, y_top=y_top, w=w), w * box[3] / box[2]


# ── Nehar-Belaid transfer of the Perez programs (permutation_evaluation_all_nehar) ──
NEHAR_COL = {"HD": "#9DB89A", "SLE": "#7E4E9C"}          # = permutation_evaluation_all_nehar.DIS_COL


def nehar_ko_umap(ax, option, layer, program="gene cM −", ms=1.0, lw=1.0):
    """Joint UMAP of the 56 Nehar originals (16 HD, 40 SLE) + the 40 SLE KO copies, styled as ko_umap."""
    c = pd.read_csv(PERM / "permutation_evaluation_all_nehar_coords.csv")
    c = c[(c.program == program) & (c.option == option) & (c.layer == layer)].set_index("sample")
    ko = c.index.str.startswith("KO_")
    for p in c.index[ko]:
        a, b = c.loc[p[3:]], c.loc[p]
        ax.plot([a.x, b.x], [a.y, b.y], color="#8f8f8a", lw=0.45 * lw, zorder=2)
    orig = c[~ko]
    hd = orig.index.str.contains("HD")
    ax.scatter(orig.x[hd], orig.y[hd], s=7 * ms, c=NEHAR_COL["HD"], edgecolors=INK, linewidths=0.15, zorder=3)
    ax.scatter(orig.x[~hd], orig.y[~hd], s=10 * ms, c=NEHAR_COL["SLE"], edgecolors=INK, linewidths=0.15, zorder=3)
    k = c[ko]
    ax.scatter(k.x, k.y, s=15 * ms, marker="D", c=KO_FILL, edgecolors=KO_EDGE, linewidths=0.55 * lw, zorder=4)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_box_aspect(1)
    for s in ax.spines.values():
        s.set_color(INK); s.set_linewidth(0.8 * lw)
    S = pd.read_csv(PERM / "permutation_evaluation_all_nehar_samples.csv")
    return S[(S.program == program) & (S.option == option)], int(hd.sum()), int((~hd).sum())


def nehar_legend(fig, x, y, n_hd=16, n_sle=40, ncol=4, fs=5.4):
    W, H = fig.get_size_inches()                 # positions are in inches on this figure
    hs = [plt.Line2D([], [], ls="", marker="o", ms=3.8, color=NEHAR_COL[s], markeredgecolor=INK,
                     markeredgewidth=0.25, label=f"{s} ({n})") for s, n in (("HD", n_hd), ("SLE", n_sle))]
    hs += [plt.Line2D([], [], ls="", marker="D", ms=3.8, color=KO_FILL, markeredgecolor=KO_EDGE, markeredgewidth=0.6,
                      label=f"SLE KO ({n_sle})")]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(x / W, y / H), ncol=ncol, frameon=False, fontsize=fs,
               handletextpad=0.3, columnspacing=1.0, borderaxespad=0)

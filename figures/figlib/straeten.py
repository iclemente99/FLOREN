"""
Straeten (MS vs control CSF, 20 / 11 samples) panels for Fig. 4 g-j and Supplementary Figs. 28-30, drawn with the
helpers of the straeten/ scripts (read-only) from their saved tables; per-cell activities cached in cache/.
  cell UMAPs + Lev2 palette      cell_evaluation (derived/expression_umap.csv.gz)
  MS program + (top-10 positive) MS_programs b: weights, activity on the ref. UMAP, all-samples boxplot
  gene UMAP · e score            genes_expression_evaluation d2 (derived/gene_emb_umap_mean.csv)
  gene-gene network, res. 1      grn_evaluation_150 b (nodes / edges / modules csv; same layout code)
"""
from pathlib import Path
import sys

from . import config

ST = config.PROJECT / "straeten"
CACHE = config.CACHE
sys.path.insert(0, str(ST))
sys.path.insert(0, str(config.FLOREN_SRC))
import cell_evaluation as CE                    # noqa: E402
import gene_evaluation as GE                    # noqa: E402
import grn_evaluation as GR                     # noqa: E402

import matplotlib.pyplot as plt                 # noqa: E402
import networkx as nx                           # noqa: E402
import numpy as np                              # noqa: E402
import pandas as pd                             # noqa: E402

INK, INK2, MUTED, W, H, TG, REF = CE.INK, CE.INK2, CE.MUTED, CE.W, CE.H, CE.TG, CE.REF
RES = 1.0
USE_CACHE = True      # False: compute the layout, per-cell program activity and module activities from the data


def letter(fig, x, y, k, title, sub=None):
    W, H = fig.get_size_inches()                 # positions are in inches on this figure
    fig.text(x / W, y / H, k, fontsize=10, fontweight="bold", color=INK, va="bottom")
    t = fig.text((x + 0.22) / W, y / H, title, fontsize=7.5, fontweight="bold", color=INK, va="bottom")
    if sub:
        r = fig.canvas.get_renderer()
        fig.text((t.get_window_extent(r).x1 / fig.dpi + 0.12) / W, y / H, sub, fontsize=6.3, color=INK2,
                 va="bottom")


# ── data ─────────────────────────────────────────────────────────────────────

_OBS = None


def obs():
    global _OBS
    if _OBS is None:
        _OBS = CE.load_obs()
    return _OBS


def program_weights():
    """MS program + = top 10 positive overall MS attention scores (MS_programs b)."""
    lm = pd.read_csv(ST / "MS_programs_lm.csv")
    genes = lm[lm.program == "positive"].genes.iloc[0].split(",")
    sc = pd.read_csv(ST / "gene_embedding_distance.csv").set_index("gene").score
    return sc.reindex(genes)


def program_activity():
    f = CACHE / "straeten_msprog_pos.npy"
    if USE_CACHE and f.exists():
        return np.load(f)
    w = program_weights()
    X, gi = GE.read_logcounts(list(w.index))
    a = X[:, [gi[g] for g in w.index]] @ w.values
    pb = pd.Series(a, index=obs().index).groupby(obs().patient.values).mean()
    ref = pd.read_csv(ST / "MS_programs_pseudobulk.csv", index_col=0)["positive"]
    assert np.allclose(pb.reindex(ref.index), ref, rtol=1e-5), "activity does not match MS_programs_pseudobulk"
    if USE_CACHE:
        np.save(f, a)
    return a


def network():
    nodes = pd.read_csv(ST / "grn_evaluation_150_nodes.csv").set_index("gene")
    und = pd.read_csv(ST / "grn_evaluation_150_edges.csv")
    mem = {r: nodes[f"module_res{r}"].dropna().astype(int) for r in GR.RES}
    keep = sorted(set().union(*(set(m.index) for m in mem.values())))
    G = nx.Graph()
    G.add_nodes_from(keep)
    for e in und[und.gene_a.isin(keep) & und.gene_b.isin(keep)].itertuples():
        G.add_edge(e.gene_a, e.gene_b)
    f = CACHE / "straeten_network_layout.csv"
    if USE_CACHE and f.exists():
        p = pd.read_csv(f, index_col=0)
        pos = {g: p.loc[g].values for g in p.index}
    else:
        pos = pack_layout(G)
        P = np.array(list(pos.values())); lo, hi = P.min(0), P.max(0)
        pos = {g: (np.array(v) - lo) / (hi - lo) for g, v in pos.items()}
        if USE_CACHE:
            pd.DataFrame(pos, index=["x", "y"]).T.to_csv(f)
    return G, pos, mem, nodes.attention_MS, und


def pack_layout(G):
    """grn_evaluation.pack_layout with a fixed component order (size, then first gene name): the original orders
    equal-size components by set iteration, which changes with Python's string hashing between runs."""
    comps = sorted(nx.connected_components(G), key=lambda c: (-len(c), min(c)))
    ncol = int(np.ceil(np.sqrt(len(comps) * 1.6)))
    pos, x, y, rowh = {}, 0.0, 0.0, 0.0
    for c in comps:
        sub = G.subgraph(sorted(c))
        side = 0.55 + 0.25 * np.sqrt(len(c))
        if len(c) == 1:
            p = {next(iter(c)): np.zeros(2)}
        else:
            p = nx.kamada_kawai_layout(sub)
            q = np.array(list(p.values())); q = (q - q.mean(0)) / (np.abs(q - q.mean(0)).max() + 1e-9)
            p = dict(zip(p.keys(), q * side / 2))
        if x + side > ncol * 1.2:
            x, y, rowh = 0.0, y - rowh - 0.35, 0.0
        for g, v in p.items():
            pos[g] = np.array(v) + [x + side / 2, y - side / 2]
        x += side + 0.35
        rowh = max(rowh, side)
    return pos


def module_activity():
    """per-sample mean activity of every resolution-1 module (as grn_evaluation_150.module_tests), cached."""
    f = CACHE / "straeten_module_pb.csv"
    if USE_CACHE and f.exists():
        return pd.read_csv(f, index_col=0)
    _, _, mem, score, _ = network()
    m = mem[RES]
    X, gi = GE.read_logcounts(sorted(m.index))
    o = obs()
    out = {}
    for c, gs in m.groupby(m):
        gs = list(score.reindex(gs.index).sort_values(ascending=False).index)
        a = X[:, [gi[g] for g in gs]] @ score.reindex(gs).values
        out[str(c)] = pd.Series(a, index=o.index).groupby(o.patient.values).mean()
    pb = pd.DataFrame(out)
    if USE_CACHE:
        pb.to_csv(f)
    return pb


def module_table():
    R = pd.read_csv(ST / "grn_evaluation_150_modules.csv")
    return R[R.resolution == RES].set_index("module")


def samples():
    return GE.patient_table(obs())


# ── panels ───────────────────────────────────────────────────────────────────

def umap_lev2(ax):
    o = obs()
    fcol, order = CE.fine_palette(o)
    codes = o.fine.map({k: i for i, k in enumerate(order)}).values
    perm = np.random.default_rng(0).permutation(len(o))
    CE.umap_codes(ax, o.e1.values, o.e2.values, codes, [fcol[k] for k in order], perm, 0.12, "ref.")
    return fcol, order


def umap_activity(fig, ax, a, cbar=True):
    W, H = fig.get_size_inches()                 # positions are in inches on this figure
    o = obs()
    lo, hi = np.quantile(a, [0.01, 0.99])
    i = np.argsort(np.abs(a))
    m = ax.scatter(o.e1.values[i], o.e2.values[i], c=a[i], cmap="Reds", vmin=lo, vmax=hi, s=0.12, linewidths=0,
                   rasterized=True)
    CE.umap_base(ax, "ref.")
    if cbar:
        pos = ax.get_position()
        cax = fig.add_axes([pos.x1 + 0.05 / W, pos.y0, 0.06 / W, pos.height])
        cb = fig.colorbar(m, cax=cax, extend="both")
        cb.ax.tick_params(labelsize=4.8)
        cb.formatter.set_powerlimits((-3, 3)); cb.update_ticks()
        cb.ax.yaxis.get_offset_text().set_fontsize(4.8)
        cb.set_label("activity Σ wᵢ·xᵢ", fontsize=5.4, color=INK, labelpad=1.5)
        cb.outline.set_linewidth(0.5)
    return m


def weight_bars(ax, w):
    GE.weight_bars(ax, w, "positive")
    for tl in ax.get_yticklabels():
        tl.set_fontsize(5.4)


def program_box(ax):
    pb = pd.read_csv(ST / "MS_programs_pseudobulk.csv", index_col=0)
    r = pd.read_csv(ST / "MS_programs_lm.csv").set_index(["program", "test"]).loc[("positive", "all")]
    st = samples()
    v, lab = pb["positive"], st.label.reindex(pb.index)
    data = [v[lab == REF].values, v[lab == TG].values]
    GE.boxplot(ax, data, [CE.DIS_COL[REF], CE.DIS_COL[TG]], [REF, TG])
    ymin, ymax = min(map(np.min, data)), max(map(np.max, data))
    span = ymax - ymin
    ax.set_ylim(ymin - 0.08 * span, ymax + 0.30 * span)
    sig = r.q < 0.05
    GE.bracket(ax, 1, 2, ymax + 0.07 * span, 0.04 * span, f"q = {GE.pfmt(r.q)}" + (" *" if sig else ""), fs=5.2,
               bold=sig)
    ax.texts[-1].set_color(GE.SIG_COL["BH q < 0.05"] if sig else INK)
    ax.set_ylabel("mean activity per sample", fontsize=5.8, color=INK, labelpad=1.5)
    ax.tick_params(labelsize=5.2)
    for t in ax.get_xticklabels():
        t.set_fontsize(5.4)
    ax.yaxis.get_offset_text().set_fontsize(5)
    return r


def gene_umap(fig, ax, nlab=8, cbar_below=True, fs=4.8):
    W, H = fig.get_size_inches()                 # positions are in inches on this figure
    um = pd.read_csv(ST / "derived" / "gene_emb_umap_mean.csv").merge(
        pd.read_csv(ST / "gene_embedding_distance.csv")[["gene", "distance", "p_rest"]], on="gene")
    um["score"] = -np.log10(um.p_rest)
    um = um.sort_values("score")
    m = ax.scatter(um.u1, um.u2, c=um.score, cmap="Reds", vmin=0, vmax=um.score.max(), s=2.0, linewidths=0,
                   rasterized=True)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("gene UMAP 1", fontsize=5.6, color=INK2, labelpad=1.5)
    ax.set_ylabel("gene UMAP 2", fontsize=5.6, color=INK2, labelpad=1.5)
    CE.frame(ax)
    top = um.nlargest(nlab, "score")
    for i, (_, r) in enumerate(top.iterrows()):
        ax.annotate(r.gene, (r.u1, r.u2), xytext=(0.03, 0.97 - 0.08 * i), textcoords="axes fraction",
                    fontsize=fs, color=INK, va="top", ha="left", zorder=5, style="italic",
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.8),
                    arrowprops=dict(arrowstyle="-", color="#7a7a75", lw=0.35, shrinkA=0, shrinkB=1.5))
    ax.scatter(top.u1, top.u2, s=7, facecolors="none", edgecolors=INK, linewidths=0.4, zorder=4)
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0, pos.y0 - 0.20 / H, pos.width, 0.06 / H])
    cb = fig.colorbar(m, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=4.8, length=1.5, pad=1)
    cb.set_label("−log10 p, MS–control embedding distance", fontsize=5.2, color=INK, labelpad=1.5)
    cb.outline.set_linewidth(0.5)
    return len(um)


def network_panel(ax, label_fs=None):
    G, pos, mem, score, und = network()
    m = mem[RES]
    GR.draw(ax, G, pos, m, score, und, RES, GR.HILITE in m.index)
    ax.set_xlim(-0.08, 1.08); ax.set_ylim(-0.14, 1.10)
    ax.set_box_aspect(None)
    labs = sorted([t for t in ax.texts if t.get_text() in pos], key=lambda t: (round(t.get_position()[1], 2),
                                                                               t.get_position()[0]))
    prev = None
    for t in labs:                       # neighbours on one line: every second label goes below its node
        x, y = t.get_position()
        if prev is not None and abs(y - prev[1]) < 0.03 and x - prev[0] < 0.11 and not prev[2]:
            t.set_position((x, y - 0.075)); t.set_va("top"); prev = (x, y, True)
        else:
            prev = (x, y, False)
    if label_fs:
        for t in ax.texts:
            t.set_fontsize(label_fs if t.get_text() != GR.HILITE else label_fs + 1.2)
    for c in sorted(m.unique()):
        xy = np.mean([pos[g] for g in m.index[m == c]], axis=0)
        ax.text(xy[0], xy[1] - 0.075, str(c), fontsize=6, fontweight="bold", ha="center", va="top",
                color=GR.PAL[(c - 1) % len(GR.PAL)], zorder=6)
    return m, und[und.gene_a.isin(m.index) & und.gene_b.isin(m.index)]


def network_legend(fig, x, y, ncol=2, fs=5.2):
    W, H = fig.get_size_inches()                 # positions are in inches on this figure
    hs = [plt.Line2D([], [], color=INK2, lw=1.8, label=f"edge > 0 (towards {TG})"),
          plt.Line2D([], [], color=INK2, lw=1.8, ls=(0, (2, 1.2)), label="edge < 0 (towards control)"),
          plt.Line2D([], [], ls="", marker="o", ms=4.5, mfc=GR.PAL[0], mec=INK, mew=0.4, label=f"attention > 0 ({TG})"),
          plt.Line2D([], [], ls="", marker="o", ms=4.5, mfc=GR.PAL[0], mec="#ffffff", mew=1.0,
                     label="attention < 0 (white border)")]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(x / W, y / H), ncol=ncol, frameon=False, fontsize=fs,
               handletextpad=0.4, columnspacing=0.9, borderaxespad=0)


def module_box(fig, ax, k, pb, R, st):
    v = pb[str(k)]
    e = int(np.floor(np.log10(np.abs(v).max())))
    v = v / 10.0 ** e
    lab = st.label.reindex(v.index)
    data = [v[lab == REF].values, v[lab == TG].values]
    GE.boxplot(ax, data, [CE.DIS_COL[REF], CE.DIS_COL[TG]], [REF, TG])
    ymin, ymax = min(map(np.min, data)), max(map(np.max, data))
    span = (ymax - ymin) or 1
    ax.set_ylim(ymin - 0.08 * span, ymax + 0.34 * span)
    t = R.loc[k]
    sig = t.q < 0.05
    col = GE.SIG_COL["BH q < 0.05"] if sig else (GE.SIG_COL["p < 0.05"] if t.p < 0.05 else INK)
    GE.bracket(ax, 1, 2, ymax + 0.07 * span, 0.04 * span, f"q = {GE.pfmt(t.q)}" + (" *" if sig else ""), fs=5.2,
               bold=sig)
    ax.texts[-1].set_color(col)
    ax.tick_params(labelsize=5.2)
    for tl in ax.get_xticklabels():
        tl.set_fontsize(5.2)
    ax.text(0.0, 1.0, f"×10$^{{{e}}}$", transform=ax.transAxes, fontsize=4.8, color=INK2, ha="right", va="bottom")
    ax.set_title(f"module {k} · {t.n_genes} genes\np = {GE.pfmt(t.p)} · log2FC {t.log2FC:+.2f}", fontsize=5.6,
                 color=GR.PAL[(k - 1) % len(GR.PAL)], loc="left", pad=8, linespacing=1.3,
                 fontweight="bold" if sig else "normal")
    return t

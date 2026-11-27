import os
import glob
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt


#------------------------------------------------------------------------------
#
#                   SHARED: FLOREN EXPLANATION FILES
#
#   floren_training.py writes signed explanations to
#   "<result_dir>/floren_explanations/":
#     <patient>_edge_explain.csv       one row per edge src -> tgt (the message
#                                      tgt receives from src): attgrad_full
#                                      (attention x gradient)
#     <patient>_node_explain.csv       one row per node (genes, then cells):
#                                      attgrad_in_full, attgrad_out_full
#     <patient>_celltype_knockout_<column>.csv
#                                      one row per cell type: effect, effect_se
#     explain_summary.csv              labels and predictions per patient
#     explain_classes.csv              class code -> class name
#   Node indices follow the original adata order: genes [0, n_genes) in
#   var order, cells n_genes + position in the patient's obs order.
#   Every score is signed: > 0 pushes the prediction towards class code 1
#   (binary). Multi-class runs have one column per class with suffix
#   "_c<k>", selected here with target="_c<k>".
#
#------------------------------------------------------------------------------

POS_COLOR, NEG_COLOR = "#b2182b", "#2166ac"


def _explain_patients(explain_dir):
    """Patients that have explanation files in explain_dir."""
    files = sorted(glob.glob(os.path.join(explain_dir, "*_node_explain.csv")))
    if not files:
        raise FileNotFoundError(
            f"No '*_node_explain.csv' files in {explain_dir}; re-run floren_training.py "
            f"(it writes them to <result_dir>/floren_explanations/)")
    return [os.path.basename(f)[:-len("_node_explain.csv")] for f in files]


def _common_header(explain_dir, patients, kind):
    """Columns present in every patient's '<kind>_explain.csv' (kind = node/edge),
    so a missing column (e.g. after a full-graph out-of-memory skip) is
    reported up front."""
    common = None
    for p in patients:
        cols = pd.read_csv(os.path.join(explain_dir, f"{p}_{kind}_explain.csv"), nrows=0).columns
        common = list(cols) if common is None else [c for c in common if c in set(cols)]
    return common


def _label_groups(explain_dir, target=None):
    """{patient: (sign, group, label)} for label alignment and balanced means.
    sign = +1 for the positive class (class code 1, or class k for
    target="_c<k>") and -1 otherwise; group = the patient's class (binary) or
    class k / "not <k>" (multi-class, one class against the rest)."""
    classes = pd.read_csv(os.path.join(explain_dir, "explain_classes.csv"))["class"].astype(str).tolist()
    summary = pd.read_csv(os.path.join(explain_dir, "explain_summary.csv"),
                          dtype={"patient": str, "label": str})
    if target:
        positive = classes[int(target[2:])]
    elif len(classes) == 2:
        positive = classes[1]
    else:
        raise ValueError("Multi-class explanations: choose target= '_c<k>'")
    out = {}
    for p, lab in zip(summary["patient"], summary["label"]):
        if lab == positive:
            out[p] = (1.0, positive, lab)
        else:
            out[p] = (-1.0, lab if len(classes) == 2 else f"not {positive}", lab)
    return out


def _target_name(explain_dir, target):
    """'_c<k>' -> class name (for titles)."""
    if not target:
        return ""
    classes = pd.read_csv(os.path.join(explain_dir, "explain_classes.csv"))["class"].astype(str).tolist()
    return classes[int(target[2:])]


def _balanced(df, item_cols, value="value", group="group"):
    """Per item: mean over patients within each group, then the average of the
    group means, so every group weighs the same whatever its size.
    Returns (balanced Series, group-mean DataFrame, group-SEM DataFrame)."""
    g = df.groupby(item_cols + [group])[value]
    means, sems = g.mean().unstack(group), g.sem().unstack(group)
    return means.mean(axis=1), means, sems


def _symlog_threshold(values):
    """Width of the linear band around 0 of a symmetric-log axis: the 5th
    percentile of the non-zero magnitudes, so almost every point is on the log part."""
    v = np.abs(np.asarray(values, dtype=float).ravel())
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.percentile(v, 5)) if len(v) else 1.0


def _frame_axes(ax, lw=1.2):
    """Black line all around the plotting area."""
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("black")
        s.set_linewidth(lw)


# Cell-type colours without reds and blues (those mark negative / positive bars).
CT_COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d",
             "#666666", "#8c564b", "#bcbd22", "#9467bd", "#ff7f0e", "#2ca02c", "#b15928",
             "#c49c94", "#000000", "#7f7f00", "#f781bf", "#984ea3", "#4daf4a"]


def _score_column(columns, score, target=None):
    """Resolve a score name (plus multi-class target suffix) to an existing column."""
    columns = list(columns)
    col = score if target is None else score + target
    if col in columns:
        return col
    per_class = [c[len(score):] for c in columns
                 if c.startswith(score + "_c") and c[len(score) + 2:].isdigit()]
    if target is None and per_class:
        raise ValueError(f"Multi-class explanations: choose target= one of {per_class}")
    raise KeyError(f"Column '{col}' not in the explanation files; available: {columns}")


def _node_score_cols(columns, score, target=None):
    """Node columns behind a node score. "attgrad_full" is the attribution of all
    the node's edges: attgrad_in_full + attgrad_out_full."""
    if score == "attgrad_full":
        return [_score_column(columns, "attgrad_in_full", target),
                _score_column(columns, "attgrad_out_full", target)]
    return [_score_column(columns, score, target)]


def _node_values(nodes, cols):
    return nodes[cols].sum(axis=1, min_count=1).values


def _read_nodes(explain_dir, patient):
    """Node table of one patient, row i = node index i."""
    nodes = pd.read_csv(os.path.join(explain_dir, f"{patient}_node_explain.csv"),
                        dtype={"name": str, "celltype": str})
    nodes = nodes.sort_values("node").reset_index(drop=True)
    if not np.array_equal(nodes["node"].values, np.arange(len(nodes))):
        raise ValueError(f"Node indices of {patient} are not contiguous")
    return nodes


def _read_edges(explain_dir, patient, col):
    """(src, tgt, score) of one patient; None (with a warning) if the column is
    missing. Edges without a value (never seen in the Monte Carlo views) are dropped."""
    path = os.path.join(explain_dir, f"{patient}_edge_explain.csv")
    if col not in pd.read_csv(path, nrows=0).columns:
        print(f"WARNING: '{col}' missing for {patient}; skipping this patient")
        return None
    return pd.read_csv(path, usecols=["src", "tgt", col]).rename(columns={col: "score"}).dropna()


def _read_obs(h5ad_path):
    """adata.obs only, read straight from the file (no X, no layers)."""
    import h5py
    try:
        from anndata.io import read_elem
    except ImportError:                       # anndata < 0.11
        from anndata.experimental import read_elem
    with h5py.File(h5ad_path, "r") as f:
        return read_elem(f["obs"])


def _ensure_col(obs, col):
    """Composite column "a+b+c" (values of a, b, c joined with "_"), built in
    memory when it is not already an obs column."""
    if obs is not None and col and col not in obs.columns and "+" in col:
        parts = col.split("+")
        v = obs[parts[0]].astype(str)
        for c in parts[1:]:
            v = v + "_" + obs[c].astype(str)
        obs[col] = v.values
    return obs


def _node_celltypes(nodes, patient, obs=None, celltype_col=None, sample_col=None, meta=None):
    """Cell type per node (None for genes). Sources, in order of preference:
    adata.obs (positional, checked against the stored cell names), the node
    file's own 'celltype' column, or a meta table whose 'barcode' column is
    '<patient>__<cell name>'."""
    is_cell = (nodes["type"] == "cell").values
    ct = np.full(len(nodes), None, dtype=object)
    if obs is not None:
        _ensure_col(obs, sample_col)
        obs_p = obs[obs[sample_col].astype(str) == str(patient)]
        pos = nodes.loc[is_cell, "node"].values - int((~is_cell).sum())
        if len(pos) and (pos.max() >= len(obs_p) or not np.array_equal(
                obs_p.index.astype(str).values[pos], nodes.loc[is_cell, "name"].values)):
            raise ValueError(f"Cells of {patient} in the h5ad do not match the explanation "
                             f"files (is sample_col the training --patient_id column?)")
        ct[is_cell] = obs_p[celltype_col].astype(str).values[pos]
    elif "celltype" in nodes.columns:
        ct[is_cell] = nodes.loc[is_cell, "celltype"].values
    elif meta is not None:
        lut = dict(zip(meta["barcode"].astype(str), meta["celltype"].astype(str)))
        ct[is_cell] = [lut.get(f"{patient}__{n}") for n in nodes.loc[is_cell, "name"]]
    else:
        raise ValueError("No cell-type source: pass h5ad_path + celltype_col (or meta), "
                         "or train with --celltype_col")
    return ct


def _group_resolver(group_assignment):
    """dict {patient_id: group} or (match_condition, [label_if_match, label_if_not])
    -> function patient_id -> group ("unknown" if unassigned)."""
    if isinstance(group_assignment, tuple):
        match_condition, (label_match, label_nomatch) = group_assignment
        if isinstance(match_condition, (list, tuple)):
            prefixes = tuple(match_condition)
            return lambda pid: label_match if str(pid).startswith(prefixes) else label_nomatch
        return lambda pid: label_match if match_condition in str(pid) else label_nomatch
    if isinstance(group_assignment, dict):
        return lambda pid: group_assignment.get(pid, "unknown")
    raise ValueError("group_assignment must be a dict or (match_condition, [label, label]) tuple")


def _group_palette(group_labels):
    """Group -> color: the original blue / red for the first two groups,
    then further distinct colors for any additional group."""
    base = ["#3A7FB0", "#C23B3B", "#4DAF4A", "#984EA3", "#FF7F00",
            "#A65628", "#F781BF", "#999999", "#E6AB02", "#1B9E77"]
    extra = plt.get_cmap("tab20").colors
    colors = base + [extra[i % len(extra)] for i in range(max(0, len(group_labels) - len(base)))]
    return {g: colors[i] for i, g in enumerate(group_labels)}


def _sign_label(explain_dir, target=None, align=None):
    """Text describing the sign convention, using the class names of the run."""
    if align == "label":
        return "> 0 supports the patient's true class"
    path = os.path.join(explain_dir, "explain_classes.csv")
    if not os.path.exists(path):
        return "> 0 pushes towards class code 1"
    classes = pd.read_csv(path)["class"].astype(str).tolist()
    if target:
        return f"> 0 pushes towards '{classes[int(target[2:])]}'"
    if len(classes) == 2:
        return f"> 0 towards '{classes[1]}', < 0 towards '{classes[0]}'"
    return "> 0 pushes towards the target class"


#------------------------------------------------------------------------------
#------------------------------------------------------------------------------
#
#                         PLOT CELL TYPE IMPORTANCE
#
#------------------------------------------------------------------------------
#------------------------------------------------------------------------------


def cells_attention_ranking(
    floren_results_path: str,
    h5ad_path: str,
    output_pdf: str = None,
    celltype_col: str = "celltype",
    sample_col: str = "Sample",
    agg: str = "mean",          # "mean" or "median" over a patient's cells of a type
    top_n: int = None,          # None = show all cell types
    score: str = "attgrad_full",
    target: str = None,
    knockout: bool = True,
    explain_subdir: str = "floren_explanations",
):
    """
    Rank cell types by their contribution to the classification, with two
    panels: attention x gradient of the cells' edges (left) and the paired
    cell-type knockout effect (right).

    Values are label-aligned: each patient's score is multiplied by +1 for the
    positive class (class code 1, or class k for target="_c<k>") and by -1
    otherwise, so > 0 means "supports the patient's true class" (for class k:
    pushes class-k patients towards k and the others away from it). For every
    cell type, the two bars are the mean aligned value within each patient
    group, the dots the individual patients (coloured by their label), and the
    black diamond the balanced mean = average of the two group means, so both
    groups weigh the same whatever their size. Cell types are ordered by the
    balanced attention x gradient. Page 1: linear x axis; page 2: symmetric
    log x axis; page 3: symmetric log with one bar per cell type = mean over
    all patients, and smaller patient dots.

    Parameters
    ----------
    floren_results_path : str
        Root folder holding "<explain_subdir>/" (node explanations, knockouts,
        explain_summary.csv, explain_classes.csv).
    h5ad_path : str
        AnnData used for training; provides the cell types.
    output_pdf : str, optional
        Defaults to "<floren_results_path>/plots/cells_attention_ranking.pdf";
        the plotted values are written next to it as .csv.
    celltype_col, sample_col : str
        Column names in adata.obs (sample_col = the training --patient_id).
    agg : str
        How a patient's cells of one type are summarised: "mean" or "median".
    top_n : int, optional
        Only the top N cell types by |balanced attention x gradient|.
    score : str
        Node score for the left panel: "attgrad_full" (default; all the cell's
        edges = attgrad_in_full + attgrad_out_full), "attgrad_in_full" or
        "attgrad_out_full".
    target : str, optional
        Multi-class runs only: "_c<k>" selects the class.
    knockout : bool
        Add the knockout panel (needs "<patient>_celltype_knockout_<celltype_col>.csv").

    Returns
    -------
    pd.Series
        Balanced aligned attention x gradient per cell type, sorted descending.
    """
    explain_dir = os.path.join(floren_results_path, explain_subdir)
    if output_pdf is None:
        plots_dir = os.path.join(floren_results_path, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        output_pdf = os.path.join(plots_dir, "cells_attention_ranking.pdf")
    if agg not in ("mean", "median"):
        raise ValueError("agg must be 'mean' or 'median'")

    patients = _explain_patients(explain_dir)
    groups = _label_groups(explain_dir, target)
    missing = [p for p in patients if p not in groups]
    if missing:
        print(f"WARNING: no label for {missing}; dropped")
    patients = [p for p in patients if p in groups]

    # ---- attention x gradient: per patient and cell type ----
    obs = _read_obs(h5ad_path)
    cols = _node_score_cols(_common_header(explain_dir, patients, "node"), score, target)
    rows = []
    for patient in patients:
        nodes = _read_nodes(explain_dir, patient)
        ct = _node_celltypes(nodes, patient, obs, celltype_col, sample_col)
        is_cell = (nodes["type"] == "cell").values
        cells = pd.DataFrame({"celltype": ct[is_cell], "value": _node_values(nodes, cols)[is_cell]}).dropna()
        s = getattr(cells.groupby("celltype")["value"], agg)()
        rows.append(s.reset_index().assign(patient=patient))
    att = pd.concat(rows, ignore_index=True)

    # ---- knockout: per patient and cell type ----
    ko = None
    if knockout:
        rows = []
        for patient in patients:
            path = os.path.join(explain_dir, f"{patient}_celltype_knockout_{celltype_col}.csv")
            if not os.path.exists(path):
                path = os.path.join(explain_dir, f"{patient}_celltype_knockout.csv")
            if not os.path.exists(path):
                rows = None
                break
            k = pd.read_csv(path, dtype={"celltype": str})
            kc = _score_column(k.columns, "effect", target)
            rows.append(pd.DataFrame({"celltype": k["celltype"], "value": k[kc], "patient": patient}))
        if rows:
            ko = pd.concat(rows, ignore_index=True)
        else:
            print(f"WARNING: no knockouts for '{celltype_col}'; plotting attention x gradient only")

    panels = [("att", att)] + ([("ko", ko)] if ko is not None else [])
    stats = {}
    for key, df in panels:
        df = df.copy()
        df["sign"] = df["patient"].map(lambda p: groups[p][0])
        df["group"] = df["patient"].map(lambda p: groups[p][1])
        df["label"] = df["patient"].map(lambda p: groups[p][2])
        df["value"] = df["value"] * df["sign"]
        bal, gmean, gsem = _balanced(df, ["celltype"])
        stats[key] = (df, bal, gmean, gsem)

    bal_att = stats["att"][1].sort_values(ascending=False)
    order = bal_att
    if top_n is not None:
        order = order.loc[order.abs().sort_values(ascending=False).head(top_n).index]
    order = list(order.sort_values(ascending=True).index)      # bottom -> top

    # group order: positive group first; label colours shared with the dots
    group_names = list(dict.fromkeys([g for _, g, _ in sorted(groups.values(), key=lambda x: -x[0])]))
    classes = pd.read_csv(os.path.join(explain_dir, "explain_classes.csv"))["class"].astype(str).tolist()
    label_colors = _group_palette(classes)
    group_colors = {g: label_colors.get(g, "#9e9e9e") for g in group_names}

    # ---- table next to the figure ----
    table = pd.DataFrame(index=order[::-1])
    for key, (df, bal, gmean, gsem) in stats.items():
        name = "attgrad" if key == "att" else "knockout"
        table[f"{name}_balanced"] = bal.reindex(table.index)
        table[f"{name}_mean_all"] = df.groupby("celltype")["value"].mean().reindex(table.index)
        for g in gmean.columns:
            table[f"{name}_mean_{g}"] = gmean[g].reindex(table.index)
            table[f"{name}_sem_{g}"] = gsem[g].reindex(table.index)
    table.index.name = "celltype"
    table.to_csv(os.path.splitext(output_pdf)[0] + ".csv")

    # ---- plot ----
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
    plt.rcParams['pdf.fonttype'] = 42
    n = len(order)
    side = max(5.5, 0.55 * n + 1.5)
    y = np.arange(n)
    h = 0.8 / max(len(group_names), 1)
    tname = _target_name(explain_dir, target)
    titles = {"att": f"Attention × gradient ({score}, {agg} per patient)",
              "ko": "Cell-type knockout effect"}
    from matplotlib.backends.backend_pdf import PdfPages

    def draw(log, single=False):
        rng = np.random.default_rng(0)
        fig, axes = plt.subplots(1, len(stats), figsize=(side * len(stats) + 3.0, side + 1.2),
                                 sharey=True, squeeze=False)
        for ax, (key, (df, bal, gmean, gsem)) in zip(axes[0], stats.items()):
            if single:                                   # one bar = mean over all patients
                pos = {c: i for i, c in enumerate(order)}
                ax.barh(y, df.groupby("celltype")["value"].mean().reindex(order).values, height=0.7,
                        color="#bdbdbd", alpha=0.6, edgecolor="#757575", linewidth=0.8, zorder=2)
                sub = df[df["celltype"].isin(pos)]
                yy = sub["celltype"].map(pos).values + rng.uniform(-0.28, 0.28, len(sub))
                ax.scatter(sub["value"].values, yy, s=7, facecolors="none",
                           edgecolors=[label_colors.get(l, "#9e9e9e") for l in sub["label"]],
                           linewidths=0.5, alpha=0.8, zorder=3)
            for gi, g in enumerate([] if single else group_names):
                off = ((len(group_names) - 1) / 2 - gi) * h          # first (positive) group on top
                vals = gmean[g].reindex(order).values if g in gmean.columns else np.full(n, np.nan)
                ax.barh(y + off, vals, height=h * 0.92, color=group_colors[g], alpha=0.45,
                        edgecolor=group_colors[g], linewidth=0.8, zorder=2, label=f"{g} (mean)")
                sub = df[df["group"] == g]
                pos = {c: i for i, c in enumerate(order)}
                sub = sub[sub["celltype"].isin(pos)]
                yy = sub["celltype"].map(pos).values + off + rng.uniform(-h * 0.35, h * 0.35, len(sub))
                ax.scatter(sub["value"].values, yy, s=14, facecolors="none",
                           edgecolors=[label_colors.get(l, "#9e9e9e") for l in sub["label"]],
                           linewidths=0.6, alpha=0.55, zorder=3)
            if not single:
                ax.scatter(bal.reindex(order).values, y, marker="D", s=34, color="black", zorder=4,
                           label="balanced mean")
            ax.axvline(0, color="black", linewidth=0.9, zorder=1)
            if log:
                ax.set_xscale("symlog", linthresh=_symlog_threshold(
                    np.concatenate([df["value"].values, gmean.values.ravel()])))
            ax.set_title(titles[key], fontsize=12, pad=10)
            ax.set_xlabel("aligned score (> 0 supports the patient's true class)"
                          + ("\nsymmetric log scale" if log else ""), fontsize=11)
            ax.tick_params(axis="x", labelsize=10)
            ax.xaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
            ax.set_box_aspect(1)                                  # square plotting area
            _frame_axes(ax)
        axes[0][0].set_yticks(y)
        axes[0][0].set_yticklabels(order, fontsize=12)
        axes[0][0].set_ylim(-0.6, n - 0.4)
        from matplotlib.lines import Line2D
        import matplotlib.patches as mpatches
        if single:
            handles = [mpatches.Patch(facecolor="#bdbdbd", alpha=0.6, edgecolor="#757575",
                                      label="mean of all patients")]
        else:
            handles = [mpatches.Patch(facecolor=group_colors[g], alpha=0.45, edgecolor=group_colors[g],
                                      label=f"{g}: group mean") for g in group_names]
        handles += [Line2D([0], [0], marker="o", color="none", markeredgecolor=label_colors[c],
                           markerfacecolor="none", markersize=4 if single else 6, label=f"{c} patient")
                    for c in classes]
        if not single:
            handles += [Line2D([0], [0], marker="D", color="none", markerfacecolor="black",
                               markeredgecolor="black", markersize=6, label="balanced mean")]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=10)
        fig.suptitle("Cell type contribution" + (f" — {tname} vs rest" if tname else "")
                     + (" (log scale)" if log else "") + (", mean of all patients" if single else ""),
                     fontsize=13, y=1.01)
        plt.tight_layout()
        return fig

    with PdfPages(output_pdf) as pdf:      # page 1 linear, page 2 symmetric log, page 3 log, one bar
        for log, single in ((False, False), (True, False), (True, True)):
            fig = draw(log, single)
            pdf.savefig(fig, dpi=300, bbox_inches='tight')
            plt.close(fig)
    print(f"Saved: {output_pdf}")

    return bal_att



#------------------------------------------------------------------------------
#------------------------------------------------------------------------------
#
#                         PLOT GENE SIGNATURES
#
#------------------------------------------------------------------------------
#------------------------------------------------------------------------------

import os
import glob
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns


def gene_signatures(
    floren_results_path: str,
    h5ad_path: str,
    gene_names = None,                      # optional gene order/subset: list, OR a path to a reference count-matrix CSV
    cell_types: list = None,         # None = all cell types
    celltype_col: str = "celltype",
    sample_col: str = "Sample",
    top_n_genes: int = 20,
    output_pdf: str = None,
    attention_matrix_path : str = "floren_annotated_signatures.csv",
    return_matrix: bool = False,
    score: str = "attgrad_full",
    target: str = None,
    explain_subdir: str = "floren_explanations",
):
    """
    Build per-cell-type gene signatures from the attention x gradient of
    gene -> cell messages and plot the most negative and most positive genes.

    For each patient, cell type T and gene g: mean score over the edges g -> c
    with c of type T. Each patient's values are label-aligned (+1 positive
    class, -1 otherwise, so > 0 supports the patient's true class) and
    combined with a balanced mean (average of the per-group means, so every
    patient group weighs the same). The gene's overall value is the mean over
    cell types of that balanced signature.

    Figure: left, the top_n_genes genes with the most negative overall value
    (bars in light blue, gene labels on the left, x from negative values up to
    0 on the right); right, the mirrored panel with the most positive genes
    (bars in light red, labels on the right). Dots are the gene's balanced
    value in each cell type, coloured by cell type. Page 1: linear x axis;
    page 2: symmetric log x axis; page 3: as page 2 without the bars, each
    cell type's dots joined by a line across the gene ranking.

    Parameters
    ----------
    floren_results_path : str
        Root folder holding "<explain_subdir>/".
    h5ad_path : str
        AnnData used for training; provides the cell types.
    gene_names : list-like or str, optional
        Restrict/reorder the output columns to these genes, or a path to the
        reference count-matrix CSV (genes as rows, "Unnamed: 0" as gene-name
        column). Defaults to all genes of the explanation files.
    cell_types : list, optional
        Cell types to keep (rows). Defaults to all.
    top_n_genes : int
        Genes per panel.
    output_pdf : str, optional
        Defaults to "<floren_results_path>/plots/gene_signatures_{top_n_genes}.pdf"
    score : str
        Edge score column (default "attgrad_full").
    target : str, optional
        Multi-class runs only: "_c<k>" selects the class.

    Returns
    -------
    pd.DataFrame
        celltype x gene balanced aligned signature (written to
        attention_matrix_path when return_matrix=True).
    """
    explain_dir = os.path.join(floren_results_path, explain_subdir)
    if output_pdf is None:
        plots_dir = os.path.join(floren_results_path, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        output_pdf = os.path.join(plots_dir, f"gene_signatures_{top_n_genes}.pdf")

    patients = _explain_patients(explain_dir)
    groups = _label_groups(explain_dir, target)
    obs = _read_obs(h5ad_path)
    col = _score_column(_common_header(explain_dir, patients, "edge"), score, target)

    # ---- per patient: mean score per (cell type, gene) over gene -> cell edges ----
    per_patient, names = [], None
    for patient in patients:
        if patient not in groups:
            print(f"WARNING: no label for {patient}; skipping this patient")
            continue
        edges = _read_edges(explain_dir, patient, col)
        if edges is None:
            continue
        nodes = _read_nodes(explain_dir, patient)
        ct = _node_celltypes(nodes, patient, obs, celltype_col, sample_col)
        is_gene = (nodes["type"] == "gene").values
        if names is None:
            names = nodes.loc[is_gene, "name"].values
        e = edges[is_gene[edges["src"].values] & ~is_gene[edges["tgt"].values]].copy()
        e["celltype"] = ct[e["tgt"].values]
        e = e.dropna(subset=["celltype"])
        m = e.groupby(["celltype", "src"])["score"].mean().reset_index()
        sign, grp, _ = groups[patient]
        per_patient.append(m.assign(value=m["score"] * sign, group=grp))

    if not per_patient:
        raise RuntimeError("No patient had usable edge scores.")

    long = pd.concat(per_patient, ignore_index=True)
    bal, _, _ = _balanced(long, ["celltype", "src"])
    celltype_attention_matrix = bal.unstack("src")
    celltype_attention_matrix = celltype_attention_matrix.reindex(columns=range(len(names)))
    celltype_attention_matrix.columns = names
    celltype_attention_matrix.columns.name = None
    celltype_attention_matrix.index.name = None

    if cell_types is not None:
        celltype_attention_matrix = celltype_attention_matrix.reindex(cell_types)
    if gene_names is not None:
        if isinstance(gene_names, str):
            reference = pd.read_csv(gene_names)
            reference = reference.set_index("Unnamed: 0").T.reset_index().rename(columns={"index": "gene"})
            gene_names = reference[reference.columns[0]].values
        celltype_attention_matrix = celltype_attention_matrix.reindex(columns=np.asarray(gene_names))
    if return_matrix:
        celltype_attention_matrix.to_csv(attention_matrix_path)

    # ---- most negative and most positive genes (mean over cell types) ----
    gene_means = celltype_attention_matrix.mean(axis=0).dropna()
    neg = gene_means[gene_means < 0].sort_values(ascending=True).head(top_n_genes)
    pos = gene_means[gene_means > 0].sort_values(ascending=False).head(top_n_genes)
    cts = list(celltype_attention_matrix.index)
    ct_color = {c: CT_COLORS[i % len(CT_COLORS)] for i, c in enumerate(cts)}

    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
    plt.rcParams['pdf.fonttype'] = 42
    n_rows = max(len(neg), len(pos), 1)
    side = max(6.0, 0.36 * n_rows + 2.0)
    sign_txt = _sign_label(explain_dir, target, "label")
    tname = _target_name(explain_dir, target)
    from matplotlib.backends.backend_pdf import PdfPages

    def panel(ax, genes, bar_color, labels_right, log, lines=False):
        g_list = list(genes.index)
        y = np.arange(len(g_list))[::-1]                         # strongest at the top
        if not lines:
            ax.barh(y, genes.values, height=0.75, color=bar_color, edgecolor="none", zorder=1)
        for c in cts:
            vals = celltype_attention_matrix.loc[c, g_list].values
            if lines:                                            # one line per cell type across the ranking
                ok = np.isfinite(vals)
                ax.plot(vals[ok], y[ok], color=ct_color[c], linewidth=1.0, alpha=0.8, zorder=2)
            ax.scatter(vals, y, s=26, color=ct_color[c], edgecolors="white", linewidths=0.3,
                       zorder=3, label=c)
        ax.axvline(0, color="black", linewidth=0.9, zorder=2)
        if log:
            ax.set_xscale("symlog", linthresh=_symlog_threshold(
                np.concatenate([genes.values, celltype_attention_matrix.loc[:, g_list].values.ravel()])))
        ax.set_yticks(y)
        ax.set_yticklabels(g_list, fontsize=11)
        ax.set_ylim(-0.6, len(g_list) - 0.4)
        if labels_right:
            ax.yaxis.tick_right()
        ax.set_xlabel(f"{col} (balanced, mean per gene → cell edge)"
                      + ("\nsymmetric log scale" if log else ""), fontsize=10)
        ax.tick_params(axis="x", labelsize=9)
        ax.xaxis.grid(True, linestyle="--", alpha=0.35, zorder=0)
        ax.set_box_aspect(1)                                  # square plotting area
        _frame_axes(ax)

    def draw(log, lines=False):
        fig, (axl, axr) = plt.subplots(1, 2, figsize=(2 * side + 3.0, side + 1.5))
        panel(axl, neg, "#c9dcf2", labels_right=False, log=log, lines=lines)
        panel(axr, pos, "#f6c7c7", labels_right=True, log=log, lines=lines)
        # zero at the inner edges unless a cell type crosses it
        allv = celltype_attention_matrix.loc[:, list(neg.index)].values
        lo = np.nanmin(np.concatenate([allv.ravel(), neg.values])) if len(neg) else -1
        hi = max(0.0, np.nanmax(allv)) if len(neg) else 0.0
        pad = 0.05 * (hi - lo if hi > lo else 1)
        axl.set_xlim(lo - (pad if not log else 0.3 * abs(lo)), hi + (pad if hi > 0 else 0))
        allv = celltype_attention_matrix.loc[:, list(pos.index)].values
        hi = np.nanmax(np.concatenate([allv.ravel(), pos.values])) if len(pos) else 1
        lo = min(0.0, np.nanmin(allv)) if len(pos) else 0.0
        pad = 0.05 * (hi - lo if hi > lo else 1)
        axr.set_xlim(lo - (pad if lo < 0 else 0), hi + (pad if not log else 0.3 * abs(hi)))
        axl.set_title(f"Most negative genes ({len(neg)})", fontsize=12, pad=8)
        axr.set_title(f"Most positive genes ({len(pos)})", fontsize=12, pad=8)
        handles = [plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=ct_color[c],
                              markeredgecolor="white", markersize=7, label=c) for c in cts]
        if not lines:
            handles += [plt.Rectangle((0, 0), 1, 1, color="#c9dcf2", label="gene mean (negative)"),
                        plt.Rectangle((0, 0), 1, 1, color="#f6c7c7", label="gene mean (positive)")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02 - 0.012 * len(cts)),
                   ncol=min(len(handles), 6), frameon=False, fontsize=10, title=f"Cell type — {sign_txt}",
                   title_fontsize=10)
        fig.suptitle("Cell-type gene signatures" + (f" — {tname} vs rest" if tname else "")
                     + (" (log scale)" if log else "") + (", cell types joined across genes" if lines else ""),
                     fontsize=13, y=1.01)
        plt.tight_layout()
        return fig

    with PdfPages(output_pdf) as pdf:      # page 1 linear, page 2 symmetric log, page 3 log with lines
        for log, lines in ((False, False), (True, False), (True, True)):
            fig = draw(log, lines)
            pdf.savefig(fig, dpi=300, bbox_inches="tight")
            plt.close(fig)
    print(f"Saved: {output_pdf}")

    return celltype_attention_matrix



#------------------------------------------------------------------------------
#------------------------------------------------------------------------------
#
#                         PLOT DIFFERENTIAL ABUNDANCE
#
#------------------------------------------------------------------------------
#------------------------------------------------------------------------------

import os
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from itertools import combinations
from scipy.stats import mannwhitneyu, kruskal
from statsmodels.stats.multitest import multipletests


def differential_abundance_analysis(
    floren_results_path: str,
    h5ad_path: str,
    group_assignment,
    celltype_col: str = "celltype",
    sample_col: str = "Sample",
    agg: str = "sum",              # "sum" (weighted abundance) or "mean" (mean importance per cell)
    scale: str = "both",            # "linear", "log", or "both"
    output_pdf: str = None,
    da_matrix_path: str = "floren_DA_matrix.csv",
    return_matrix: bool = False,
    score: str = "attgrad_full",
    weight: str = "abs",            # "abs", "positive", or "negative"
    normalize: str = None,          # None or "total"
    target: str = None,
    reference_group: str = None,    # compare every group to this one (else all pairs)
    results_csv: str = None,
    explain_subdir: str = "floren_explanations",
    cell_embeddings_dir: str = None,   # FLOREN cell embeddings -> neighbourhood DA pages (Option B)
    nhood_k: int = 30,
    nhood_cells_per_patient: int = 300,
    nhood_max: int = 3000,
    seed: int = 0,
):
    """
    Compare model-weighted cell-type abundance between two or more patient
    groups (e.g. disease labels) and plot boxplot+stripplot per cell type.

    Two groups: Mann-Whitney U test per cell type. More groups: Kruskal-Wallis
    omnibus test per cell type plus pairwise Mann-Whitney U tests (all pairs,
    or every group against `reference_group`). P-values are BH-corrected
    across cell types (per comparison), and every comparison reports
    log2FC = log2((mean_test + eps) / (mean_ref + eps)).

    Every cell gets a NON-NEGATIVE weight w_c derived from its signed FLOREN
    explanation score, and each patient's value for cell type T is
    sum_{c in T} w_c (agg="sum"). Because no weight is negative, more cells
    of T can only increase the sum, so the value is a weighted cell count:
    abundance x how much the model relies on those cells. A patient without
    cells of type T contributes 0 (not missing) to that cell type's test.

    Parameters
    ----------
    floren_results_path : str
        Root FLOREN output folder. Must contain
        "<explain_subdir>/<patient>_node_explain.csv" for each patient.
    h5ad_path : str
        AnnData used for training; provides the cell types.
    group_assignment : dict or tuple
        How to assign each patient to a group. Either:
          - dict {patient_id: group_label}, or
          - tuple (substring or list of prefixes, [label_if_match, label_if_not]),
            e.g. ("MS", ["MS", "HC"]) reproduces the original substring logic.
        Unassigned patients (dict without them) are skipped.
    celltype_col, sample_col : str
        Column names in adata.obs (sample_col = the training --patient_id).
    agg : str
        "sum" (default): weighted abundance, sensitive to cell counts by
        design. "mean": mean weight per cell (importance, count-free); cell
        types absent in a patient are then missing, not 0.
    scale : str
        "linear", "log", or "both" (both saved as separate pages in one PDF).
        Zero values are not shown on the log scale.
    output_pdf : str, optional
        Defaults to "<floren_results_path>/plots/differential_abundance_analysis.pdf"
    score : str
        Signed per-cell explanation score: "attgrad_full" (default; attention
        x gradient summed over all the cell's edges), "attgrad_in_full" or
        "attgrad_out_full".
    weight : str
        How the signed score becomes a non-negative weight:
          "abs"      |score| — how much the cell matters, either direction;
          "positive" max(score, 0) — cells pushing towards class code 1;
          "negative" max(-score, 0) — cells pushing towards class code 0.
    normalize : str or None
        None (default): raw sums. "total": divide by the patient's total
        weight over all cells, i.e. the share of the model's reliance that
        falls on each cell type (removes differences in cells per patient).
    target : str, optional
        Multi-class runs only: "_c<k>" selects the class.
    reference_group : str, optional
        If given, each other group is compared to it (group_ref = reference);
        otherwise all pairs of groups are compared, in sorted order (with two
        groups: the second sorted label vs the first).
    results_csv : str, optional
        Where to save results_df. Defaults to "<output_pdf stem>_results.csv".

    The PDF has three parts:
      1. model-weighted abundance (pages 1-2, linear and log scale);
      2. decomposition (Option A): weighted abundance = n_cells x mean weight per
         cell, so each patient's value splits into the cell-type proportion
         (n_cells / patient cells, model-free) and the per-cell reliance (mean
         weight per cell). Both are tested like the weighted abundance, and every
         cell type is labelled abundance-driven, reliance-driven, both or none
         (BH-adjusted p < 0.05). Table: "<output_pdf stem>_decomposition.csv";
      3. neighbourhood differential abundance on the FLOREN cell embeddings
         (Option B, only with cell_embeddings_dir): up to nhood_cells_per_patient
         cells per patient are sampled, each patient's embeddings are
         standardised per dimension (raw embeddings cluster by patient), a kNN
         graph (k = nhood_k) is built on the first 30 principal components, and the
         neighbourhoods of up to nhood_max random index cells (Milo-like) are
         tested: per patient, the fraction of its sampled cells in the
         neighbourhood; groups compared with Mann-Whitney U, BH across
         neighbourhoods. Each neighbourhood is annotated with its majority cell
         type and the mean signed node score of its cells. Table:
         "<output_pdf stem>_nhood_da.csv".

    Returns
    -------
    results_df : pd.DataFrame
        One row per (cell type, comparison): celltype, comparison
        ("<test> vs <ref>"), group_ref, group_test, n_ref, n_test, mean_ref,
        mean_test, median_ref, median_test, log2FC, U_statistic, p_value,
        p_adj (BH within the comparison). With more than two groups also
        H_statistic, kw_p_value, kw_p_adj (Kruskal-Wallis per cell type).
        eps for log2FC is 1% of the median non-zero patient value.
    all_cells : pd.DataFrame
        Long-format per-patient-per-celltype table used for the test/plot
        (saliency = weighted abundance, n_cells = raw cell count,
        signed_sum = sum of the signed scores, n_imputed = cells whose
        score was imputed).
    """
    explain_dir = os.path.join(floren_results_path, explain_subdir)
    if output_pdf is None:
        plots_dir = os.path.join(floren_results_path, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        output_pdf = os.path.join(plots_dir, "differential_abundance_analysis.pdf")

    if scale not in ("linear", "log", "both"):
        raise ValueError("scale must be 'linear', 'log', or 'both'")
    if agg not in ("sum", "mean"):
        raise ValueError("agg must be 'sum' or 'mean'")
    if weight not in ("abs", "positive", "negative"):
        raise ValueError("weight must be 'abs', 'positive' or 'negative'")
    if normalize not in (None, "total"):
        raise ValueError("normalize must be None or 'total'")

    assign_group = _group_resolver(group_assignment)
    patients = _explain_patients(explain_dir)
    obs = _read_obs(h5ad_path)
    cols = _node_score_cols(_common_header(explain_dir, patients, "node"), score, target)
    col = score + (target or "")

    # ---- per-patient weighted abundance per cell type ----
    all_patients_cell_df = []
    signed_by_patient, group_of = {}, {}
    for patient in patients:
        group = assign_group(patient)
        if group == "unknown":
            continue
        nodes = _read_nodes(explain_dir, patient)
        ct = _node_celltypes(nodes, patient, obs, celltype_col, sample_col)
        is_cell = (nodes["type"] == "cell").values
        signed_all = _node_values(nodes, cols)[is_cell]
        signed_by_patient[patient], group_of[patient] = signed_all, group
        cells = pd.DataFrame({"celltype": ct[is_cell], "signed": signed_all})
        cells = cells.dropna(subset=["celltype"])
        n_total = len(cells)

        # Cells never sampled in the Monte Carlo views have no score; dropping
        # them would undercount abundance, so impute the patient's mean signed
        # score for that cell type (logged in n_imputed).
        missing = cells["signed"].isna()
        if missing.any():
            cells["signed"] = cells["signed"].fillna(cells.groupby("celltype")["signed"].transform("mean"))
            print(f"  {patient}: imputed {int(missing.sum())} cell scores with the cell-type mean")
        cells["imputed"] = missing.values
        n_before = len(cells)
        cells = cells.dropna(subset=["signed"])
        if len(cells) < n_before:
            print(f"  WARNING {patient}: {n_before - len(cells)} cells of types with no scored "
                  f"cell were dropped (raise --explain_views)")

        if weight == "abs":
            cells["w"] = cells["signed"].abs()
        elif weight == "positive":
            cells["w"] = cells["signed"].clip(lower=0)
        else:
            cells["w"] = (-cells["signed"]).clip(lower=0)
        if normalize == "total":
            total = cells["w"].sum()
            cells["w"] = cells["w"] / total if total > 0 else 0.0

        grouped = cells.groupby("celltype")
        celltype_df = pd.DataFrame({
            "saliency": grouped["w"].sum() if agg == "sum" else grouped["w"].mean(),
            "n_cells": grouped.size(),
            "signed_sum": grouped["signed"].sum(),
            "n_imputed": grouped["imputed"].sum().astype(int),
        }).reset_index()
        celltype_df["patient"] = patient
        celltype_df["group"] = group
        celltype_df["n_total"] = n_total
        all_patients_cell_df.append(celltype_df)

    all_cells = pd.concat(all_patients_cell_df, ignore_index=True)

    if agg == "sum":
        # A patient with no cells of a type has weighted abundance 0, not missing.
        celltypes = sorted(all_cells["celltype"].unique())
        pats = all_cells[["patient", "group"]].drop_duplicates()
        full = pats.merge(pd.DataFrame({"celltype": celltypes}), how="cross")
        all_cells = full.merge(all_cells, on=["patient", "group", "celltype"], how="left")
        all_cells[["saliency", "n_cells", "signed_sum", "n_imputed"]] = (
            all_cells[["saliency", "n_cells", "signed_sum", "n_imputed"]].fillna(0))
        all_cells[["n_cells", "n_imputed"]] = all_cells[["n_cells", "n_imputed"]].astype(int)
        all_cells["n_total"] = all_cells["patient"].map(
            all_cells.dropna(subset=["n_total"]).groupby("patient")["n_total"].first())
    # Option A: weighted abundance = n_cells x mean weight per cell
    all_cells["proportion"] = all_cells["n_cells"] / all_cells["n_total"]
    all_cells["reliance"] = (all_cells["saliency"] / all_cells["n_cells"] if agg == "sum"
                             else all_cells["saliency"]).where(all_cells["n_cells"] > 0)

    if (all_cells["saliency"] < 0).any():                 # guaranteed by construction
        raise AssertionError("negative weighted abundance; weights must be >= 0")

    mean_celltype_saliency = (
        all_cells.groupby("celltype")["saliency"].mean().sort_values(ascending=False)
    )
    ordered_cells = mean_celltype_saliency.index.tolist()

    if return_matrix:
        mean_celltype_saliency.to_csv(da_matrix_path)

    group_labels = sorted(all_cells["group"].unique())
    if len(group_labels) < 2:
        raise ValueError(f"Expected at least 2 groups, got {group_labels}")
    if reference_group is not None:
        if reference_group not in group_labels:
            raise ValueError(f"reference_group '{reference_group}' not in {group_labels}")
        pairs = [(reference_group, g) for g in group_labels if g != reference_group]
    else:
        pairs = list(combinations(group_labels, 2))          # (ref, test)

    nonzero = all_cells.loc[all_cells["saliency"] > 0, "saliency"]
    eps = 0.01 * float(nonzero.median()) if len(nonzero) else 1e-12

    # ---- pairwise Mann-Whitney U (+ Kruskal-Wallis with > 2 groups) per cell type ----
    results = []
    for celltype, df_ct in all_cells.groupby("celltype"):
        vals = {g: df_ct.loc[df_ct["group"] == g, "saliency"] for g in group_labels}
        kw = {}
        if len(group_labels) > 2:
            present = [v for v in vals.values() if len(v) > 0]
            if len(present) >= 2 and pd.concat(present).nunique() > 1:
                H, kw_p = kruskal(*present)
            else:
                H, kw_p = np.nan, np.nan
            kw = {"H_statistic": H, "kw_p_value": kw_p}
        for ref, test in pairs:
            v_ref, v_test = vals[ref], vals[test]
            if len(v_ref) == 0 or len(v_test) == 0:
                continue
            stat, pval = mannwhitneyu(v_test, v_ref, alternative="two-sided")
            results.append({
                "celltype": celltype, "comparison": f"{test} vs {ref}",
                "group_ref": ref, "group_test": test,
                "n_ref": len(v_ref), "n_test": len(v_test),
                "mean_ref": v_ref.mean(), "mean_test": v_test.mean(),
                "median_ref": v_ref.median(), "median_test": v_test.median(),
                "log2FC": np.log2((v_test.mean() + eps) / (v_ref.mean() + eps)),
                "U_statistic": stat, "p_value": pval, **kw,
            })
    results_df = pd.DataFrame(results)
    results_df["p_adj"] = np.nan
    for _, idx in results_df.groupby("comparison").groups.items():
        results_df.loc[idx, "p_adj"] = multipletests(results_df.loc[idx, "p_value"], method="fdr_bh")[1]
    if len(group_labels) > 2:
        kw_ct = results_df.drop_duplicates("celltype")[["celltype", "kw_p_value"]].dropna()
        kw_ct["kw_p_adj"] = multipletests(kw_ct["kw_p_value"], method="fdr_bh")[1] if len(kw_ct) else []
        results_df = results_df.merge(kw_ct[["celltype", "kw_p_adj"]], on="celltype", how="left")
    lead = ["celltype", "comparison", "group_ref", "group_test", "n_ref", "n_test", "mean_ref",
            "mean_test", "median_ref", "median_test", "log2FC", "U_statistic", "p_value", "p_adj"]
    results_df = results_df[[c for c in lead if c in results_df] + [c for c in results_df if c not in lead]]

    if results_csv is None:
        results_csv = os.path.splitext(output_pdf)[0] + "_results.csv"
    results_df.to_csv(results_csv, index=False)
    print(f"Saved: {results_csv}")

    # ---- plot ----
    plot_df = all_cells.copy()
    plot_df["celltype"] = pd.Categorical(plot_df["celltype"], categories=ordered_cells, ordered=True)

    palette = _group_palette(group_labels)
    groups_txt = " vs ".join(group_labels)
    sns.set_style("white")

    w_txt = {"abs": f"|{col}|", "positive": f"max({col}, 0)", "negative": f"max(-{col}, 0)"}[weight]
    y_label = (f"{'Σ' if agg == 'sum' else 'mean'} {w_txt} per cell type"
               + (" (share of patient total)" if normalize == "total" else ""))
    scales_to_plot = ["linear", "log"] if scale == "both" else [scale]

    with PdfPages(output_pdf) as pdf:
        for sc_type in scales_to_plot:
            fig, ax = plt.subplots(figsize=(22, 8))
            sns.boxplot(
                data=plot_df, x="celltype", y="saliency", hue="group", hue_order=group_labels,
                palette=palette, dodge=True, width=0.6, showcaps=True, showfliers=False,
                boxprops=dict(facecolor='none', linewidth=1.5),
                whiskerprops=dict(linewidth=1.2), capprops=dict(linewidth=1.2),
                medianprops=dict(linewidth=2), ax=ax,
            )
            sns.stripplot(
                data=plot_df, x="celltype", y="saliency", hue="group", hue_order=group_labels,
                palette=palette, dodge=True, size=4, alpha=0.7, linewidth=0, ax=ax,
            )
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles[:len(group_labels)], labels[:len(group_labels)], frameon=False)

            if sc_type == "log":
                ax.set_yscale("log")
                ax.set_title(f"Model-weighted Cell Type Abundance ({groups_txt}, Log Scale)", fontsize=16)
                ax.set_ylabel(f"Log {y_label}")
            else:
                ax.set_title(f"Model-weighted Cell Type Abundance ({groups_txt})", fontsize=16)
                ax.set_ylabel(y_label)

            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=90, labelsize=8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # ---- Option A: proportion x per-cell reliance ----
        decomp = _da_decomposition(all_cells, pairs)
        decomp_csv = os.path.splitext(output_pdf)[0] + "_decomposition.csv"
        decomp.to_csv(decomp_csv, index=False)
        print(f"Saved: {decomp_csv}")
        _plot_da_decomposition(pdf, all_cells, decomp, group_labels, palette, ordered_cells,
                               w_txt, groups_txt)

        # ---- Option B: neighbourhood DA on the FLOREN cell embeddings ----
        if cell_embeddings_dir is not None and os.path.isdir(cell_embeddings_dir):
            nh = _nhood_da(cell_embeddings_dir, h5ad_path, sample_col, celltype_col,
                           {p: g for p, g in group_of.items() if g in group_labels},
                           signed_by_patient, pairs, k=nhood_k,
                           cells_per_patient=nhood_cells_per_patient, max_nhoods=nhood_max, seed=seed)
            if nh is not None:
                nh_csv = os.path.splitext(output_pdf)[0] + "_nhood_da.csv"
                nh.to_csv(nh_csv, index=False)
                print(f"Saved: {nh_csv}")
                _plot_nhood_da(pdf, nh, pairs, palette, col, _sign_label(explain_dir, target))

    print(f"Saved: {output_pdf}")
    return results_df, all_cells


def _mwu_lfc(a, b):
    """Two-sided Mann-Whitney p (a = test vs b = reference) and both means; p is NaN when not testable."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    ma = a.mean() if len(a) else np.nan
    mb = b.mean() if len(b) else np.nan
    if len(a) == 0 or len(b) == 0 or np.unique(np.concatenate([a, b])).size < 2:
        return np.nan, ma, mb
    return mannwhitneyu(a, b, alternative="two-sided").pvalue, ma, mb


def _da_decomposition(all_cells, pairs):
    """Per cell type and comparison: weighted abundance, proportion and per-cell
    reliance, each with log2FC, Mann-Whitney p and BH p_adj (within the comparison)."""
    measures = (("saliency", "weighted"), ("proportion", "proportion"), ("reliance", "reliance"))
    eps = {}
    for m, _ in measures:
        nz = all_cells.loc[all_cells[m] > 0, m]
        eps[m] = 0.01 * float(nz.median()) if len(nz) else 1e-12
    rows = []
    for celltype, d in all_cells.groupby("celltype"):
        for ref, test in pairs:
            row = {"celltype": celltype, "comparison": f"{test} vs {ref}",
                   "group_ref": ref, "group_test": test}
            for m, name in measures:
                p, mt, mr = _mwu_lfc(d.loc[d["group"] == test, m], d.loc[d["group"] == ref, m])
                row[f"mean_ref_{name}"], row[f"mean_test_{name}"] = mr, mt
                row[f"log2FC_{name}"] = np.log2((mt + eps[m]) / (mr + eps[m]))
                row[f"p_{name}"] = p
            rows.append(row)
    out = pd.DataFrame(rows)
    for _, name in measures:
        out[f"p_adj_{name}"] = np.nan
        for _, idx in out.groupby("comparison").groups.items():
            pv = out.loc[idx, f"p_{name}"].dropna()
            if len(pv):
                out.loc[pv.index, f"p_adj_{name}"] = multipletests(pv, method="fdr_bh")[1]
    sp, sr = out["p_adj_proportion"] < 0.05, out["p_adj_reliance"] < 0.05
    out["driver"] = np.select([sp & sr, sp, sr], ["abundance + reliance", "abundance", "reliance"], "none")
    return out


def _plot_da_decomposition(pdf, all_cells, decomp, group_labels, palette, ordered_cells, w_txt, groups_txt):
    """Option A pages: proportion and per-cell reliance per cell type, then the
    log2FC map (proportion vs reliance) of every comparison."""
    plot_df = all_cells.copy()
    plot_df["celltype"] = pd.Categorical(plot_df["celltype"], categories=ordered_cells, ordered=True)
    fig, axes = plt.subplots(2, 1, figsize=(22, 14))
    for ax, m, title, ylab in (
            (axes[0], "proportion", "Cell-type proportion (model-free)", "cells of the type / patient cells"),
            (axes[1], "reliance", "Per-cell model reliance", f"mean {w_txt} per cell")):
        sns.boxplot(data=plot_df, x="celltype", y=m, hue="group", hue_order=group_labels, palette=palette,
                    dodge=True, width=0.6, showfliers=False, boxprops=dict(facecolor="none", linewidth=1.5),
                    whiskerprops=dict(linewidth=1.2), capprops=dict(linewidth=1.2),
                    medianprops=dict(linewidth=2), ax=ax)
        sns.stripplot(data=plot_df, x="celltype", y=m, hue="group", hue_order=group_labels, palette=palette,
                      dodge=True, size=4, alpha=0.7, linewidth=0, ax=ax)
        h, l = ax.get_legend_handles_labels()
        ax.legend(h[:len(group_labels)], l[:len(group_labels)], frameon=False)
        ax.set_yscale("log")
        ax.set_title(f"{title} ({groups_txt}, log scale)", fontsize=15)
        ax.set_ylabel(ylab)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=90, labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Decomposition of the model-weighted abundance: Σ weight = n_cells × mean weight per cell",
                 fontsize=16)
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    colors = {"abundance + reliance": "#7b3294", "abundance": "#C23B3B", "reliance": "#3A7FB0",
              "none": "#bdbdbd"}
    comps = list(dict.fromkeys(decomp["comparison"]))
    ncol = min(3, len(comps))
    nrow = int(np.ceil(len(comps) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(max(14, 7.5 * ncol), 7.0 * nrow), squeeze=False)
    for ax, comp in zip(axes.ravel(), comps):
        d = decomp[decomp["comparison"] == comp]
        x, y = d["log2FC_proportion"].values, d["log2FC_reliance"].values
        vals = np.abs(np.concatenate([x, y]))
        vals = vals[np.isfinite(vals)]
        lim = 1.15 * vals.max() if len(vals) and vals.max() > 0 else 1.0
        for c0 in np.arange(-np.ceil(2 * lim), np.ceil(2 * lim) + 1):   # lines of equal weighted-abundance change
            ax.plot([-lim, lim], [c0 + lim, c0 - lim], color="#e8e8e8", lw=0.8, zorder=0)
        ax.axhline(0, color="black", lw=0.8)
        ax.axvline(0, color="black", lw=0.8)
        ax.scatter(x, y, s=55, c=[colors[v] for v in d["driver"]], edgecolors="white", linewidths=0.5, zorder=3)
        for xi, yi, c, dv in zip(x, y, d["celltype"], d["driver"]):
            if np.isfinite(xi) and np.isfinite(yi) and (dv != "none" or abs(xi) + abs(yi) > 0.5 * lim):
                ax.annotate(c, (xi, yi), xytext=(4, 3), textcoords="offset points", fontsize=7)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_box_aspect(1)
        ax.set_xlabel("log2FC proportion (abundance)")
        ax.set_ylabel("log2FC per-cell reliance")
        ax.set_title(comp, fontsize=12)
        _frame_axes(ax)
    for ax in axes.ravel()[len(comps):]:
        ax.axis("off")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0], [0], marker="o", color="none", markerfacecolor=c, markersize=8,
                               label=(f"{k_} (BH p < 0.05)" if k_ != "none" else "not significant"))
                        for k_, c in colors.items()] +
               [Line2D([0], [0], color="#e8e8e8", lw=1.5, label="equal change of the weighted abundance")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("What drives the weighted-abundance difference: abundance or per-cell reliance", fontsize=15)
    plt.tight_layout(rect=(0, 0.08, 1, 0.96))
    pdf.savefig(fig)
    plt.close(fig)


_NHOOD_CACHE = {}


def _nhood_da(cell_embeddings_dir, h5ad_path, sample_col, celltype_col, group_of, signed_by_patient,
              pairs, k=30, cells_per_patient=300, max_nhoods=3000, seed=0):
    """Option B: Milo-like neighbourhood differential abundance on FLOREN cell embeddings."""
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors
    obs = _ensure_col(_read_obs(h5ad_path), sample_col)
    patients = sorted(group_of)
    key = (os.path.abspath(cell_embeddings_dir), h5ad_path, sample_col, tuple(patients),
           k, cells_per_patient, max_nhoods, seed)
    if key not in _NHOOD_CACHE:
        rng = np.random.default_rng(seed)
        pid = obs[sample_col].astype(str).values
        X, pat, pos = [], [], []
        for p in patients:
            f = os.path.join(cell_embeddings_dir, f"{p}_cell_embs.csv")
            rows = np.flatnonzero(pid == p)
            if not os.path.exists(f):
                continue
            e = pd.read_csv(f, index_col=0).values
            if len(e) != len(rows):
                print(f"  nhood DA: row mismatch for {p} ({len(e)} vs {len(rows)}); skipped")
                continue
            take = np.sort(rng.choice(len(rows), min(len(rows), cells_per_patient), replace=False))
            X.append(e[take])
            pat += [p] * len(take)
            pos.append(np.column_stack([rows[take], take]))
        if not X:
            return None
        X = np.vstack(X).astype(np.float32)
        ok = np.isfinite(X).all(1)
        X, pat, pos = X[ok], np.asarray(pat)[ok], np.vstack(pos)[ok]
        # Each patient graph is embedded separately, so raw embeddings cluster by
        # patient; standardise every dimension within each patient so that
        # neighbourhoods mix patients and reflect cell states.
        for p in np.unique(pat):
            m = pat == p
            X[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-8)
        X = (X - X.mean(0)) / (X.std(0) + 1e-8)
        Z = PCA(n_components=min(30, X.shape[1]), random_state=seed).fit_transform(X)
        index = np.sort(rng.choice(len(Z), min(max_nhoods, max(1, len(Z) // 10)), replace=False))
        nbrs = NearestNeighbors(n_neighbors=min(k, len(Z))).fit(Z).kneighbors(Z[index], return_distance=False)
        _NHOOD_CACHE[key] = (pat, pos, index, nbrs)
        print(f"  nhood DA: {len(Z)} cells from {len(set(pat))} patients, {len(index)} neighbourhoods (k = {k})")
    pat, pos, index, nbrs = _NHOOD_CACHE[key]

    ct = obs[celltype_col].astype(str).values[pos[:, 0]]
    signed = np.array([signed_by_patient[p][j] if p in signed_by_patient and j < len(signed_by_patient[p])
                       else np.nan for p, j in zip(pat, pos[:, 1])], dtype=float)
    up, pcode = np.unique(pat, return_inverse=True)
    n_sampled = np.bincount(pcode, minlength=len(up))
    counts = np.zeros((len(index), len(up)))
    np.add.at(counts, (np.repeat(np.arange(len(index)), nbrs.shape[1]), pcode[nbrs.ravel()]), 1)
    frac = counts / n_sampled[None, :]
    grp = np.array([group_of[p] for p in up])
    out = pd.DataFrame({"nhood": np.arange(len(index)), "index_cell_patient": pat[index],
                        "size": nbrs.shape[1]})
    maj = [pd.Series(ct[r]).value_counts() for r in nbrs]
    out["celltype"] = [m.index[0] for m in maj]
    out["purity"] = [m.iloc[0] / m.sum() for m in maj]
    with np.errstate(all="ignore"):
        out["mean_signed_score"] = np.nanmean(signed[nbrs], axis=1)
    # share of the neighbourhood's cells from each group (vs the group's share of all sampled cells):
    # neighbourhoods made of one group only mean the embedding itself separates the groups
    cell_grp = np.array([group_of[p] for p in pat])
    for g in sorted(set(group_of.values())):
        out[f"share_{g}"] = (cell_grp[nbrs] == g).mean(1)
        out[f"share_{g}_expected"] = (cell_grp == g).mean()
    eps = 0.01 * float(np.median(frac[frac > 0])) if (frac > 0).any() else 1e-12
    for ref, test in pairs:
        a, b = frac[:, grp == test], frac[:, grp == ref]
        pv = np.array([_mwu_lfc(a[i], b[i])[0] for i in range(len(index))])
        out[f"log2FC [{test} vs {ref}]"] = np.log2((a.mean(1) + eps) / (b.mean(1) + eps))
        out[f"p [{test} vs {ref}]"] = pv
        padj = np.full(len(pv), np.nan)
        okp = np.isfinite(pv)
        if okp.any():
            padj[okp] = multipletests(pv[okp], method="fdr_bh")[1]
        out[f"p_adj [{test} vs {ref}]"] = padj
    return out


def _plot_nhood_da(pdf, nh, pairs, palette, col, sign_txt, alpha=0.1):
    """Option B pages: neighbourhood log2FC per majority cell type, and log2FC vs
    the neighbourhoods' mean signed node score."""
    from scipy.stats import spearmanr
    from matplotlib.lines import Line2D
    for ref, test in pairs:
        lfc = nh[f"log2FC [{test} vs {ref}]"].values
        sig = (nh[f"p_adj [{test} vs {ref}]"] < alpha).values
        c_test, c_ref = palette.get(test, "#C23B3B"), palette.get(ref, "#3A7FB0")
        color = np.where(sig & (lfc > 0), c_test, np.where(sig & (lfc < 0), c_ref, "#c8c8c8"))
        order = list(nh.assign(l=lfc).groupby("celltype")["l"].median().sort_values().index)
        ypos = nh["celltype"].map({c: i for i, c in enumerate(order)}).values
        rng = np.random.default_rng(0)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(18, max(7.5, 0.35 * len(order) + 3)),
                                     gridspec_kw=dict(width_ratios=[1.2, 1]))
        a1.scatter(lfc, ypos + rng.uniform(-0.3, 0.3, len(nh)), s=9, c=color, alpha=0.8, linewidths=0)
        a1.axvline(0, color="black", lw=0.8)
        a1.set_yticks(range(len(order)))
        a1.set_yticklabels(order, fontsize=9)
        a1.set_xlabel(f"neighbourhood log2FC ({test} vs {ref})")
        a1.set_title(f"Neighbourhood DA on FLOREN cell embeddings: {int(sig.sum())}/{len(nh)} "
                     f"neighbourhoods with BH p < {alpha}", fontsize=12)
        _frame_axes(a1)
        y = nh["mean_signed_score"].values
        ok = np.isfinite(y) & np.isfinite(lfc)
        rho = spearmanr(lfc[ok], y[ok]).correlation if ok.sum() > 2 else np.nan
        a2.scatter(lfc, y, s=9, c=color, alpha=0.8, linewidths=0)
        a2.axvline(0, color="black", lw=0.8)
        a2.axhline(0, color="black", lw=0.8)
        a2.set_xlabel(f"neighbourhood log2FC ({test} vs {ref})")
        a2.set_ylabel(f"mean {col} of the neighbourhood's cells\n{sign_txt}")
        a2.set_title(f"Abundance change vs model attribution (Spearman rho = {rho:.2f})", fontsize=12)
        a2.set_box_aspect(1)
        _frame_axes(a2)
        fig.legend(handles=[Line2D([0], [0], marker="o", color="none", markerfacecolor=c_test, markersize=7,
                                   label=f"more in {test}"),
                            Line2D([0], [0], marker="o", color="none", markerfacecolor=c_ref, markersize=7,
                                   label=f"more in {ref}"),
                            Line2D([0], [0], marker="o", color="none", markerfacecolor="#c8c8c8", markersize=7,
                                   label="not significant")],
                   loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
        plt.tight_layout(rect=(0, 0.05, 1, 1))
        pdf.savefig(fig)
        plt.close(fig)



#------------------------------------------------------------------------------
#------------------------------------------------------------------------------
#
#                         PLOT DIFFERENTIAL GENE EXPRESSION
#
#------------------------------------------------------------------------------
#------------------------------------------------------------------------------

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.multitest import multipletests


def run_differential_gene_expression(
    gene_embeddings_dir: str,
    gene_names,                      # list-like or path to reference count-matrix CSV
    group_assignment,                # dict {patient_id: group} or (substring, [label_if_match, label_if_not])
    map_to_symbols: bool = True,
    p_threshold: float = 0.05,
    top_n_labels: int = 10,
    output_dir: str = None,
    make_plots: bool = True,
):
    """
    Compare per-gene embedding shift between two patient groups, using the
    Euclidean distance between group-mean gene embeddings as an effect size,
    and an empirical (rank-based) p-value for significance.

    NOTE ON STATISTICS: the p-value here is NOT computed against an
    independent null distribution. It is an empirical/rank-based p-value:
    p(gene) = (# genes with distance >= this gene's distance + 1) / (N + 1).
    This assumes most genes are not differentially represented and uses the
    bulk of the distance distribution as an implicit null. It is a useful
    ranking/triage tool, not a substitute for a permutation test against
    shuffled group labels. Treat results as exploratory.

    Parameters
    ----------
    gene_embeddings_dir : str
        Folder containing "<patient_id>_gene_embs.csv" per patient (headerless,
        rows = genes in the same order as `gene_names`, columns = embedding dims).
    gene_names : list-like or str
        Ordered gene identifiers matching the row order of the embedding CSVs,
        OR a path to the reference count-matrix CSV used at graph-construction
        time (genes as rows, "Unnamed: 0" as gene-name column).
    group_assignment : dict or tuple
        Either dict {patient_id: group_label}, or
        (substring, [label_if_match, label_if_not]) e.g. ("RA", ["RA", "HD"]).
    map_to_symbols : bool
        If True, attempts to map gene IDs to symbols via mygene for readable
        labels. Falls back to raw IDs if mygene is unavailable or a gene
        isn't found. Purely cosmetic — does not affect distances/p-values.
    p_threshold : float
        Significance threshold used for plot coloring/labeling.
    top_n_labels : int
        Number of top-distance genes to annotate on each plot.
    output_dir : str, optional
        Where to save plots. Defaults to "<gene_embeddings_dir>/../plots".
    make_plots : bool
        If False, skips plot generation and only returns the results table.

    Returns
    -------
    gene_results : pd.DataFrame
        Index = gene (symbol or ID), columns: distance, pval, padj.
        Sorted by distance, descending.
    group_means : dict[str, pd.DataFrame]
        {group_label: mean_embedding_df} for the two groups, aligned to the
        same gene index used in gene_results.
    """
    # ---- gene names ----
    if isinstance(gene_names, str):
        reference = pd.read_csv(gene_names)
        reference = reference.set_index("Unnamed: 0").T.reset_index().rename(columns={"index": "gene"})
        gene_names = reference[reference.columns[0]].values
    gene_names = np.asarray(gene_names)

    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(gene_embeddings_dir.rstrip("/\\")), "plots")
    os.makedirs(output_dir, exist_ok=True)

    # ---- optional symbol mapping (cosmetic only) ----
    gene_labels = pd.Series(gene_names, index=gene_names)  # identity fallback
    if map_to_symbols:
        try:
            import mygene
            mg = mygene.MyGeneInfo()
            gene_map = mg.querymany(
                gene_names.tolist(), scopes="ensembl.gene", fields="symbol",
                species="human", as_dataframe=True,
            )
            gene_labels = gene_map["symbol"].fillna(gene_map.index.to_series())
            gene_labels = gene_labels.reindex(gene_names).fillna(pd.Series(gene_names, index=gene_names))
        except Exception as e:
            print(f"Warning: gene symbol mapping failed ({e}); using raw gene IDs.")

    # ---- resolve group assignment ----
    if isinstance(group_assignment, tuple):
        substring, (label_match, label_nomatch) = group_assignment
        def assign_group(patient_id):
            return label_match if substring in patient_id else label_nomatch
    elif isinstance(group_assignment, dict):
        def assign_group(patient_id):
            return group_assignment.get(patient_id, "unknown")
    else:
        raise ValueError("group_assignment must be a dict or (substring, [label, label]) tuple")

    # ---- load per-patient gene embeddings ----
    emb_files = sorted(glob.glob(os.path.join(gene_embeddings_dir, "*_gene_embs.csv")))
    if not emb_files:
        raise FileNotFoundError(f"No '*_gene_embs.csv' files found in {gene_embeddings_dir}")

    group_dfs = {}
    for f in emb_files:
        patient_id = os.path.basename(f).replace("_gene_embs.csv", "")
        group = assign_group(patient_id)
        df = pd.read_csv(f, index_col=0)
        if len(df) != len(gene_names):
            raise ValueError(
                f"{f}: {len(df)} rows but gene_names has {len(gene_names)} entries"
            )
        df.index = gene_labels.values
        group_dfs.setdefault(group, []).append(df)

    group_labels = [g for g in group_dfs if g != "unknown"]
    if len(group_labels) != 2:
        raise ValueError(f"Expected exactly 2 groups, got {group_labels}")
    g0, g1 = group_labels
    print(f"{g0} patients: {len(group_dfs[g0])} | {g1} patients: {len(group_dfs[g1])}")

    mean_df_0 = pd.concat(group_dfs[g0]).groupby(level=0).mean()
    mean_df_1 = pd.concat(group_dfs[g1]).groupby(level=0).mean()

    # ---- align gene index between groups (fixes silent misalignment risk) ----
    common_genes = mean_df_0.index.intersection(mean_df_1.index)
    dropped = set(mean_df_0.index).symmetric_difference(set(mean_df_1.index))
    if dropped:
        print(f"Warning: {len(dropped)} genes present in only one group's embeddings; dropping from comparison.")
    mean_df_0 = mean_df_0.loc[common_genes]
    mean_df_1 = mean_df_1.loc[common_genes]

    # ---- effect size: Euclidean distance between group-mean embeddings ----
    distances = np.linalg.norm(mean_df_0.values - mean_df_1.values, axis=1)
    gene_distances = pd.Series(distances, index=common_genes, name="euclidean_distance")

    # ---- empirical (rank-based) p-values + FDR ----
    dist_vals = gene_distances.values
    N = len(dist_vals)
    pvals = np.array([(np.sum(dist_vals >= d) + 1) / (N + 1) for d in dist_vals])
    padj = multipletests(pvals, method="fdr_bh")[1]

    gene_results = pd.DataFrame({
        "distance": gene_distances,
        "pval": pvals,
        "padj": padj,
    }, index=gene_distances.index).sort_values("distance", ascending=False)
    gene_results.index.name = "gene"
    out_csv = os.path.join(output_dir, "gene_embedding_distance_results.csv")
    gene_results.to_csv(out_csv)
    print(f"Saved: {out_csv}")

    if make_plots:
        _plot_distance_distribution(gene_results, g0, g1, top_n_labels, output_dir)
        _plot_distance_volcano(gene_results, g0, g1, p_threshold, top_n_labels, output_dir)

    return gene_results, {g0: mean_df_0, g1: mean_df_1}


def _plot_distance_distribution(gene_results, g0, g1, top_n_labels, output_dir):
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['font.sans-serif'] = 'Arial'
    sns.set_style("white")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.histplot(
        gene_results["distance"], bins=60, kde=True,
        color="#2c3e50", edgecolor='white', line_kws={'linewidth': 2}, ax=ax,
    )
    outliers = gene_results["distance"].sort_values(ascending=False).head(top_n_labels)
    for i, (gene, dist) in enumerate(outliers.items()):
        ax.axvline(dist, color='red', alpha=0.2, linestyle='--', linewidth=0.8)
        ax.text(
            dist, ax.get_ylim()[1] * (0.9 - i * 0.07), f" {gene}",
            color='red', fontsize=8, fontweight='bold', va='center',
        )

    ax.set_xlabel(f"Euclidean Distance ({g0} vs {g1} Mean Embeddings)", fontsize=10, fontweight='bold')
    ax.set_ylabel("Number of Genes", fontsize=10, fontweight='bold')
    ax.set_title("Shift in Gene Representation Space", loc='left', fontsize=12, pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    plt.tight_layout()

    out = os.path.join(output_dir, "gene_embedding_distance_annotated.pdf")
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {out}")


def _plot_distance_volcano(gene_results, g0, g1, p_threshold, top_n_labels, output_dir):
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['font.sans-serif'] = 'Arial'
    sns.set_style("white")

    gr = gene_results.copy()
    gr["neg_log10_pval"] = -np.log10(gr["pval"])
    sig_mask = gr["pval"] < p_threshold
    adj_mask = gr["padj"] < p_threshold
    nominal = sig_mask & ~adj_mask

    # grey: not significant; dark grey: p < threshold only; red: padj < threshold
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(
        gr.loc[~sig_mask & ~adj_mask, "distance"], gr.loc[~sig_mask & ~adj_mask, "neg_log10_pval"],
        color="#e0e0e0", alpha=0.5, s=15, zorder=2, edgecolors='none',
        label=f"not significant ({int((~sig_mask & ~adj_mask).sum())})",
    )
    ax.scatter(
        gr.loc[nominal, "distance"], gr.loc[nominal, "neg_log10_pval"],
        color="#616161", alpha=0.85, s=28, zorder=3, edgecolors='white', linewidth=0.3,
        label=f"p < {p_threshold} ({int(nominal.sum())})",
    )
    ax.scatter(
        gr.loc[adj_mask, "distance"], gr.loc[adj_mask, "neg_log10_pval"],
        color="#C23B3B", alpha=0.9, s=40, zorder=4, edgecolors='white', linewidth=0.3,
        label=f"padj < {p_threshold} ({int(adj_mask.sum())})",
    )
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    top_hits = gr[sig_mask].sort_values("distance", ascending=False).head(top_n_labels)
    y_range = gr["neg_log10_pval"].max() - gr["neg_log10_pval"].min()
    offset_step = y_range * 0.03 if y_range > 0 else 0.1
    for i, (gene, row) in enumerate(top_hits.iterrows()):
        stagger = offset_step if i % 2 == 0 else -offset_step
        ax.annotate(
            gene, xy=(row["distance"], row["neg_log10_pval"]),
            xytext=(5, stagger), textcoords="offset points",
            fontsize=6, fontweight='bold', color='black', va='center',
            bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.7),
        )

    ax.axhline(-np.log10(p_threshold), color='black', linestyle='--', alpha=0.3, lw=1)
    ax.text(
        ax.get_xlim()[0], -np.log10(p_threshold), f' P={p_threshold}',
        va='bottom', ha='left', fontsize=8, color='gray',
    )

    ax.set_xlabel(f"Euclidean Distance ({g0} vs {g1})", fontsize=11, fontweight='bold')
    ax.set_ylabel(r"$-log_{10}(p)$-value", fontsize=11, fontweight='bold')
    ax.set_title("Gene Embedding Shift Significance", loc='left', fontsize=14, pad=20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()

    out = os.path.join(output_dir, "embedding_volcano_manual_clean.pdf")
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {out}")



#------------------------------------------------------------------------------
#------------------------------------------------------------------------------
#
#                             PLOT IMMUNE NETWORK
#
#------------------------------------------------------------------------------
#------------------------------------------------------------------------------

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.colorbar import ColorbarBase


def _normalize_pos(pos_dict, xmin=0.05, xmax=0.95, ymin=0.05, ymax=0.95):
    """Rescale a layout dict to a fixed [0,1]-ish box so nothing clips."""
    xs = np.array([v[0] for v in pos_dict.values()])
    ys = np.array([v[1] for v in pos_dict.values()])
    xr = xs.max() - xs.min() or 1.0
    yr = ys.max() - ys.min() or 1.0
    nodes = list(pos_dict.keys())
    xs_n = xmin + (xs - xs.min()) / xr * (xmax - xmin)
    ys_n = ymin + (ys - ys.min()) / yr * (ymax - ymin)
    return {n: (xs_n[i], ys_n[i]) for i, n in enumerate(nodes)}


def _build_two_ring_layout(G, cell_nodes, gene_nodes):
    """Deterministic two-ring layout: cells outer ring, genes inner ring,
    sorted by degree so high-degree nodes face each other."""
    cell_sorted = sorted(cell_nodes, key=lambda n: -G.degree(n))
    gene_sorted = sorted(gene_nodes, key=lambda n: -G.degree(n))
    pos = {}
    nc = len(cell_sorted)
    for i, n in enumerate(cell_sorted):
        a = 2 * np.pi * i / nc - np.pi / 2
        pos[n] = (np.cos(a) * 2.8, np.sin(a) * 2.8)
    ng = len(gene_sorted)
    for i, n in enumerate(gene_sorted):
        a = 2 * np.pi * i / ng - np.pi / 2 + np.pi / ng
        pos[n] = (np.cos(a) * 1.3, np.sin(a) * 1.3)
    return pos


def immune_network_plot(
    G,
    cell_nodes,
    gene_nodes=None,
    layout: str = "kamada",       # "kamada", "two_ring", "spring", or "spectral"
    figsize=(16, 16),
    label_fontsize_cell: float = 7.5,
    label_fontsize_gene: float = 6.0,
    save_path: str = "immune_network_plot.pdf",
):
    """
    Plot a signed cell-type/gene network on a diverging blue -> red colormap
    centred at 0 (red > 0, blue < 0: with FLOREN explanation scores, > 0
    pushes towards class code 1), plus node labels (black text, white
    background).

    Node color encodes the sign and magnitude of the node's score
    (G.nodes[n]['size'], any scale; cell types and genes are each scaled by
    their own max |score|); node size encodes |score|. Edge color encodes the
    sign and magnitude of G.edges[u,v]['weight'] (any scale, scaled by the
    max |weight|); edge width encodes |weight|. Edges with type == "gene-gene"
    are drawn on top of cell-cell edges, which are drawn on top of cell-gene
    edges.

    Parameters
    ----------
    G : networkx.Graph
        Node attribute 'size' (signed float) and edge attributes 'weight'
        (signed float) and optionally 'type' ("gene-gene" or unset/other for
        cell-cell and cell-gene edges).
    cell_nodes : iterable
        Node keys that represent cell types.
    gene_nodes : iterable, optional
        Node keys that represent genes. Defaults to all nodes in G not in
        cell_nodes.
    layout : str
        "kamada" (default, usually most readable), "two_ring", "spring",
        or "spectral". Layouts ignore the (signed) weights.
    save_path : str
        Output PDF path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    cell_nodes = set(cell_nodes)
    if gene_nodes is None:
        gene_nodes = set(G.nodes()) - cell_nodes
    else:
        gene_nodes = set(gene_nodes)

    CMAP = plt.get_cmap("RdBu_r")  # blue = negative, red = positive

    # ---- layout (unweighted: signed weights are not distances) ----
    if layout == "two_ring":
        raw_pos = _build_two_ring_layout(G, cell_nodes, gene_nodes)
    elif layout == "spring":
        seed = _build_two_ring_layout(G, cell_nodes, gene_nodes)
        raw_pos = nx.spring_layout(G, pos=seed, fixed=None, k=2.0, iterations=150,
                                    seed=42, weight=None)
    elif layout == "kamada":
        raw_pos = nx.kamada_kawai_layout(G, weight=None)
    else:
        raw_pos = nx.spectral_layout(G, weight=None)
    pos = _normalize_pos(raw_pos)

    def node_score(n):
        return float(G.nodes[n].get("size", 0.0))

    cell_max = max([abs(node_score(n)) for n in G.nodes() if n in cell_nodes] + [0.0]) or 1.0
    gene_max = max([abs(node_score(n)) for n in G.nodes() if n not in cell_nodes] + [0.0]) or 1.0

    def scaled(n):  # in [-1, 1]
        return node_score(n) / (cell_max if n in cell_nodes else gene_max)

    # ---- node visual attributes ----
    node_list = list(G.nodes())
    sizes, colors, edgecs = [], [], []
    for n in node_list:
        s = scaled(n)
        rgba = CMAP(0.5 + 0.5 * s)
        dark = tuple(max(0, c * 0.65) for c in rgba[:3]) + (1.0,)
        sizes.append(800 + 1400 * abs(s) if n in cell_nodes else 200 + 500 * abs(s))
        colors.append(rgba)
        edgecs.append(dark)

    # ---- edge visual attributes ----
    w_max = max([abs(float(d.get("weight", 0.0))) for _, _, d in G.edges(data=True)] + [0.0]) or 1.0
    e_col, e_wid, e_alp = [], [], []
    for u, v, d in G.edges(data=True):
        w = float(d.get("weight", 0.0)) / w_max
        t = d.get("type", "")
        rgba = CMAP(0.5 + 0.5 * w)
        if t == "gene-gene":
            e_col.append(rgba); e_wid.append(0.8 + abs(w) * 2); e_alp.append(0.70)
        elif u in cell_nodes and v in cell_nodes:
            e_col.append(rgba); e_wid.append(1.0 + abs(w) * 2.5); e_alp.append(0.60)
        else:
            e_col.append(rgba); e_wid.append(0.4 + abs(w) * 1.2); e_alp.append(0.40)

    # ---- figure layout with room for colorbars ----
    fig = plt.figure(figsize=figsize, facecolor="#FFFFFF")
    ax = fig.add_axes([0.02, 0.05, 0.78, 0.88])
    ax_cb1 = fig.add_axes([0.83, 0.55, 0.025, 0.35])
    ax_cb2 = fig.add_axes([0.83, 0.12, 0.025, 0.35])
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.axis("off")

    # ---- edges, drawn in layers so gene-gene sits on top ----
    for etype, z in [("ct_gene", 1), ("cell_cell", 2), ("gene_gene", 3)]:
        el = []
        for (u, v, d), c, w, a in zip(G.edges(data=True), e_col, e_wid, e_alp):
            t = d.get("type", "")
            is_cc = u in cell_nodes and v in cell_nodes
            if etype == "gene_gene" and t == "gene-gene": el.append((u, v, c, w, a))
            elif etype == "cell_cell" and is_cc and t != "gene-gene": el.append((u, v, c, w, a))
            elif etype == "ct_gene" and not is_cc and t != "gene-gene": el.append((u, v, c, w, a))
        for u, v, c, w, a in el:
            x0, y0 = pos[u]; x1, y1 = pos[v]
            ax.plot([x0, x1], [y0, y1], color=c, lw=w, alpha=a, zorder=z)

    # ---- nodes ----
    ax.scatter(
        [pos[n][0] for n in node_list], [pos[n][1] for n in node_list],
        s=sizes, c=colors, edgecolors=edgecs, linewidths=1.1, zorder=5,
    )

    # ---- node labels: black text, white background ----
    cx = np.mean([pos[n][0] for n in node_list])
    cy = np.mean([pos[n][1] for n in node_list])
    for n in node_list:
        x, y = pos[n]
        is_cell = n in cell_nodes
        dx, dy = x - cx, y - cy
        dist = max(np.hypot(dx, dy), 1e-3)
        off = 0.06 if is_cell else 0.045
        lx = np.clip(x + dx / dist * off, 0.02, 0.98)
        ly = np.clip(y + dy / dist * off, 0.02, 0.98)
        ha = "left" if dx >= 0 else "right"
        va = "bottom" if dy >= 0 else "top"
        ax.annotate(
            str(n), xy=(x, y), xytext=(lx, ly),
            fontsize=label_fontsize_cell if is_cell else label_fontsize_gene,
            fontweight="semibold" if is_cell else "normal",
            color="black",
            ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
            zorder=6,
        )

    # ---- colorbars (symmetric around 0) ----
    cb1 = ColorbarBase(ax_cb1, cmap=CMAP, norm=mcolors.Normalize(vmin=-cell_max, vmax=cell_max),
                       orientation="vertical")
    cb1.set_label("Cell type score (signed)", fontsize=9, color="#111111")
    cb1.ax.yaxis.set_tick_params(color="#111111", labelcolor="#111111", labelsize=8)
    ax_cb1.set_title("Cell type", fontsize=8, color="#111111", pad=6)

    cb2 = ColorbarBase(ax_cb2, cmap=CMAP, norm=mcolors.Normalize(vmin=-gene_max, vmax=gene_max),
                       orientation="vertical")
    cb2.set_label("Gene score (signed)", fontsize=9, color="#111111")
    cb2.ax.yaxis.set_tick_params(color="#111111", labelcolor="#111111", labelsize=8)
    ax_cb2.set_title("Gene", fontsize=8, color="#111111", pad=6)

    # ---- legend ----
    legend_elements = [
        Line2D([0], [0], color=CMAP(0.9), lw=2.0, alpha=0.7, label="Positive edge (> 0)"),
        Line2D([0], [0], color=CMAP(0.1), lw=2.0, alpha=0.7, label="Negative edge (< 0)"),
        Line2D([0], [0], color="#888888", lw=0.6, alpha=0.6, label="Cell-gene (thin = low |w|)"),
        Line2D([0], [0], color="#888888", lw=2.5, alpha=0.6, label="Cell-gene (thick = high |w|)"),
        Line2D([0], [0], color="#444444", lw=1.5, alpha=0.7, label="Cell-cell / gene-gene"),
        mpatches.Patch(fc="none", ec="none", label=""),
        mpatches.Patch(fc="none", ec="none", label="Color: blue < 0 < red"),
        mpatches.Patch(fc="none", ec="none", label="Size: |score|"),
    ]
    ax.legend(
        handles=legend_elements, loc="lower left", framealpha=0.9,
        facecolor="#F8F8F8", edgecolor="#CCCCCC", fontsize=8,
        labelcolor="#111111", title="Edge color = sign, width = |weight|", title_fontsize=8,
    )

    ax.set_title(
        f"GNN Attribution Network - Single Cell Transcriptomics\n"
        f"({G.number_of_nodes()} nodes - {G.number_of_edges()} edges - "
        f"{len(cell_nodes)} cell types - {len(gene_nodes)} genes)",
        color="#111111", fontsize=13, pad=14,
    )

    fig.patch.set_facecolor("#FFFFFF")
    try:
        os.remove(save_path)
    except OSError:
        pass
    fig.savefig(save_path, format="pdf", dpi=300, bbox_inches="tight",
                facecolor="#FFFFFF", edgecolor="none")
    print(f"Saved: {save_path}")
    return fig



#------------------------------------------------------------------------------
#------------------------------------------------------------------------------
#
#                            CELL NICHES ANALYSIS
#
#------------------------------------------------------------------------------
#------------------------------------------------------------------------------

import os
import glob
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform


def _row_zscore(X):
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    std[std == 0] = 1
    return (X - mean) / std


def _hierarchical_order(similarity_matrix, method="average"):
    """Leaf order from a [-1,1]-bounded similarity matrix, via 1-sim distance."""
    dist = 1 - similarity_matrix
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    dist = np.clip(dist, 0, None)
    link = linkage(squareform(dist, checks=False), method=method)
    return leaves_list(link)


def cell_niches_analysis(
    cell_embeddings_dir: str,
    h5ad_path: str,
    group_assignment,
    patient_col: str = "patient_id",
    celltype_col: str = "celltype",
    metrics=("euclidean",),
    cluster: bool = True,
    output_pdf: str = None,
    figsize=(15, 5),
    correlation_cmap: str = "RdBu_r",
    distance_cmap: str = "RdBu_r",      # same palette as 4g / 4h (blue = close, red = far)
):
    """
    Compare cell-type "niches" (mean embedding profile per cell type) between
    two patient groups: within-group A, within-group B, and cross-group A-vs-B
    similarity/distance heatmaps, on a shared cell-type ordering and color scale.

    Parameters
    ----------
    cell_embeddings_dir : str
        Folder with "<patient_id>_cell_embs.csv" per patient (headerless,
        rows = cells in the same order as that patient's cells in adata).
    h5ad_path : str
        AnnData with a patient-ID column and a cell-type column in .obs.
    group_assignment : dict or tuple
        Either dict {patient_id: group_label}, or
        (match_condition, [label_if_match, label_if_not]) where
        match_condition is a substring (checked via `in`) or a list/tuple
        of prefixes (checked via `str.startswith`).
        e.g. (["HC-", "IGTB"], ["HC", "SLE"])  or  ("RA", ["RA", "HD"])
    patient_col, celltype_col : str
        Column names in adata.obs.
    metrics : tuple of str
        Any of "cosine", "pearson", "euclidean". One PDF page per metric.
    cluster : bool
        If True, order cell types by hierarchical clustering of their
        averaged (group A + group B) profile, applied consistently to all
        three panels so rows/columns are comparable across panels.
    output_pdf : str, optional
        Defaults to "<cell_embeddings_dir>/../plots/cell_niches_analysis.pdf"

    Returns
    -------
    dict with keys:
        "group_means": {group_label: mean_embedding_df} (aligned, ordered)
        "celltypes_ordered": list of cell types in plotted order
    """
    if output_pdf is None:
        output_pdf = os.path.join(
            os.path.dirname(cell_embeddings_dir.rstrip("/\\")), "plots", "cell_niches_analysis.pdf"
        )
    os.makedirs(os.path.dirname(output_pdf), exist_ok=True)

    # ---- resolve group assignment ----
    if isinstance(group_assignment, tuple):
        match_condition, (label_match, label_nomatch) = group_assignment
        if isinstance(match_condition, (list, tuple)):
            prefixes = tuple(match_condition)
            def assign_group(pid): return label_match if str(pid).startswith(prefixes) else label_nomatch
        else:
            def assign_group(pid): return label_match if match_condition in str(pid) else label_nomatch
    elif isinstance(group_assignment, dict):
        def assign_group(pid): return group_assignment.get(pid, "unknown")
    else:
        raise ValueError("group_assignment must be a dict or (match_condition, [label, label]) tuple")

    # ---- metadata ----
    obs = _ensure_col(_read_obs(h5ad_path), patient_col)
    meta_full = obs[[patient_col, celltype_col]].copy()
    meta_full.columns = ["patient", "celltype"]

    # ---- load & aggregate per-patient cell embeddings by cell type ----
    emb_files = sorted(glob.glob(os.path.join(cell_embeddings_dir, "*_cell_embs.csv")))
    if not emb_files:
        raise FileNotFoundError(f"No '*_cell_embs.csv' files found in {cell_embeddings_dir}")

    patient_agg = {}
    for fpath in emb_files:
        patient_id = os.path.basename(fpath).replace("_cell_embs.csv", "")
        cells = pd.read_csv(fpath, index_col=0)
        meta_p = meta_full[meta_full["patient"].astype(str).str.contains(patient_id)].reset_index(drop=True)
        if len(cells) != len(meta_p):
            print(f"Warning: row mismatch for {patient_id} ({len(cells)} vs {len(meta_p)}); skipping.")
            continue
        patient_agg[patient_id] = cells.groupby(meta_p["celltype"].values).mean(numeric_only=True).fillna(0)

    print(f"Loaded {len(patient_agg)} patients.")

    groups = {}
    for pid, df in patient_agg.items():
        groups.setdefault(assign_group(pid), []).append(df)

    group_labels = [g for g in groups if g != "unknown"]
    if len(group_labels) != 2:
        raise ValueError(f"Expected exactly 2 groups, got {group_labels}")
    g0, g1 = group_labels
    print(f"{g0}: {len(groups[g0])} patients | {g1}: {len(groups[g1])} patients")

    def group_mean(dfs):
        combined = pd.concat(dfs)
        return combined.groupby(combined.index).mean()

    mean0, mean1 = group_mean(groups[g0]), group_mean(groups[g1])

    celltypes = sorted(set(mean0.index) & set(mean1.index))
    dropped = set(mean0.index).symmetric_difference(set(mean1.index))
    if dropped:
        print(f"Warning: {len(dropped)} cell types not shared between groups, excluded: {sorted(dropped)}")
    mean0, mean1 = mean0.loc[celltypes], mean1.loc[celltypes]

    # ---- one shared cell-type ordering for all three panels ----
    if cluster:
        avg_profile = (mean0.values + mean1.values) / 2
        order = _hierarchical_order(cosine_similarity(avg_profile))
        celltypes_ordered = [celltypes[i] for i in order]
    else:
        celltypes_ordered = celltypes
    mean0, mean1 = mean0.loc[celltypes_ordered], mean1.loc[celltypes_ordered]

    # ---- journal-style aesthetics ----
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
        "font.size": 9,
    })

    metric_cfg = {
        "cosine":    dict(cmap=correlation_cmap, vmin=-1, vmax=1, label="Cosine similarity"),
        "pearson":   dict(cmap=correlation_cmap, vmin=-1, vmax=1, label="Pearson correlation"),
        "euclidean": dict(cmap=distance_cmap,    vmin=None, vmax=None, label="Euclidean distance"),
    }

    with PdfPages(output_pdf) as pdf:
        for metric in metrics:
            cfg = metric_cfg[metric]
            h0, h1 = mean0.values, mean1.values

            if metric == "cosine":
                mat0, mat1 = cosine_similarity(h0), cosine_similarity(h1)
                cross = cosine_similarity(h0, h1)
            elif metric == "pearson":
                mat0, mat1 = np.corrcoef(h0), np.corrcoef(h1)
                cross = np.corrcoef(np.vstack([h0, h1]))[:len(celltypes_ordered), len(celltypes_ordered):]
            elif metric == "euclidean":
                z0, z1 = _row_zscore(h0), _row_zscore(h1)
                mat0, mat1 = euclidean_distances(z0), euclidean_distances(z1)
                cross = euclidean_distances(z0, z1)
            else:
                raise ValueError(f"Unknown metric: {metric}")

            vmin, vmax = cfg["vmin"], cfg["vmax"]
            if vmin is None:
                vmin, vmax = 0, max(mat0.max(), mat1.max(), cross.max())

            fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)
            panels = [(cross, f"{g0} vs {g1}"), (mat0, g0), (mat1, g1)]
            for ax, (mat, title) in zip(axes, panels):
                sns.heatmap(
                    mat, ax=ax, cmap=cfg["cmap"], vmin=vmin, vmax=vmax,
                    square=True, cbar=False,
                    xticklabels=celltypes_ordered, yticklabels=celltypes_ordered,
                    linewidths=0.0,
                )
                ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
                ax.tick_params(axis="x", labelsize=6, rotation=90)
                ax.tick_params(axis="y", labelsize=6, rotation=0)
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_linewidth(0.8)
                    spine.set_color("#333333")

            sm = plt.cm.ScalarMappable(cmap=cfg["cmap"], norm=plt.Normalize(vmin=vmin, vmax=vmax))
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=axes, shrink=0.6, pad=0.02, aspect=25)
            cbar.set_label(cfg["label"], fontsize=9, fontweight="bold")
            cbar.ax.tick_params(labelsize=8)

            fig.suptitle(f"Cell-type niche similarity — {cfg['label']}", fontsize=13, fontweight="bold", y=1.04)
            fig.patch.set_facecolor("white")
            pdf.savefig(fig, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            print(f"Added panel: {metric}")

    print(f"Saved: {output_pdf}")
    return {"group_means": {g0: mean0, g1: mean1}, "celltypes_ordered": celltypes_ordered}



#------------------------------------------------------------------------------
#------------------------------------------------------------------------------
#
#                            GENE PROGRAMS ANALYSIS
#
#------------------------------------------------------------------------------
#------------------------------------------------------------------------------

import os
import glob
import numpy as np
import pandas as pd
import networkx as nx
import igraph as ig
import leidenalg
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors


def _signed_leiden(n_nodes, edges, weights, resolution, seed):
    """Leiden membership on a signed, weighted, undirected graph.

    Without negative weights this is plain RB-configuration Leiden. With
    them, positive and |negative| edges form two layers optimised jointly
    with layer weights +1 / -1 (signed modularity, Traag & Bruggeman 2009):
    dense positive links pull genes together, negative links push them apart.
    """
    if len(edges) == 0:
        return list(range(n_nodes))
    w = np.asarray(weights, dtype=float)
    if not (w < 0).any():
        g = ig.Graph(n=n_nodes, edges=list(edges))
        return leidenalg.find_partition(
            g, leidenalg.RBConfigurationVertexPartition, weights=list(w),
            resolution_parameter=resolution, seed=seed).membership
    layers = []
    for mask in (w > 0, w < 0):
        g = ig.Graph(n=n_nodes, edges=[e for e, m in zip(edges, mask) if m])
        layers.append(leidenalg.RBConfigurationVertexPartition(
            g, weights=list(np.abs(w[mask])), resolution_parameter=resolution))
    optimiser = leidenalg.Optimiser()
    optimiser.set_rng_seed(seed)
    optimiser.optimise_partition_multiplex(layers, layer_weights=[1, -1])
    return layers[0].membership


def _symmetrise_edges(directed):
    """Directed (src, tgt, score) -> undirected (gene_a, gene_b, weight, asymmetry):
    weight = sum of both directions (the total attribution of the a-b
    interaction), asymmetry = w(a->b) - w(b->a) (NaN when only one direction exists)."""
    d = directed.copy()
    forward = d["src"] < d["tgt"]
    d["gene_a"] = np.where(forward, d["src"], d["tgt"])
    d["gene_b"] = np.where(forward, d["tgt"], d["src"])
    weight = d.groupby(["gene_a", "gene_b"])["score"].sum()
    ab = d[forward].set_index(["gene_a", "gene_b"])["score"]
    ba = d[~forward].set_index(["gene_a", "gene_b"])["score"]
    asymmetry = (ab - ba).reindex(weight.index)
    return pd.DataFrame({"weight": weight, "asymmetry": asymmetry}).reset_index()


def plot_grn_leiden_network(
    explain_dir: str,
    target_genes: list,         # genes to include (adata.var_names); None = whole gene-gene network
    group_assignment,           # dict {patient_id: group} or (match_condition, [label, label])
    gene_scores: dict = None,   # {group_label: pd.Series(index=gene, value=score)}; None = node_score
    score: str = "attgrad_full",
    node_score: str = "attgrad_full",
    target: str = None,
    leiden_resolution: float = 1.0,
    min_module_size: int = 3,
    layout: str = "kamada_kawai",   # "kamada_kawai", "spring", or "fruchterman_reingold"
    figsize=(26, 13),
    output_pdf: str = "Gene_programs_leiden_comparison.pdf",
    seed: int = 42,
    clustering: str = "magnitude",  # "magnitude" (Leiden on |weight|) or "signed" (+1/-1 layers)
    max_plot_modules: int = 6,
    max_plot_genes: int = 12,
    modules_csv: str = None,
):
    """
    Build signed gene-gene networks (restricted to `target_genes`) for two
    patient groups from the FLOREN edge attributions, detect Leiden modules
    with signed modularity within each, and plot them side by side with
    nodes colored by module and sized by |gene score| (border = sign).

    Per patient, the attributions of a directed gene pair are summed over
    its relation types; per group they are averaged over the patients where
    the pair exists, and both directions are summed into one undirected
    weight (the total attribution of the interaction; the difference is kept
    as 'asymmetry'). Positive
    and negative edges are optimised as two layers with weights +1 / -1, so
    negatively linked genes end up in different modules. Edge signs follow
    the explanation files: > 0 pushes towards class code 1.

    Parameters
    ----------
    explain_dir : str
        "<result_dir>/floren_explanations" written by floren_training.py.
    target_genes : list
        Gene names to restrict the network to. Typically a union of top
        signature genes and differentially-embedded genes.
    group_assignment : dict or tuple
        dict {patient_id: group_label}, or
        (match_condition, [label_if_match, label_if_not]) where
        match_condition is a substring or list of prefixes. Exactly two
        groups are expected.
    gene_scores : dict, optional
        {group_label: pd.Series(index=gene, value=score)} for node size and
        sign. Defaults to the group mean of the genes' `node_score`.
    score : str
        Edge score column (default "attgrad_full").
    node_score : str
        Node score used when gene_scores is None: "attgrad_full" (all the
        gene's edges, default), "attgrad_in_full" or "attgrad_out_full".
    target : str, optional
        Multi-class runs only: "_c<k>" selects the class.
    leiden_resolution : float
        Resolution parameter for Leiden community detection.
    min_module_size : int
        Modules smaller than this are dropped from the plot.
    layout : str
        Graph layout algorithm (unweighted).
    output_pdf : str
        Output PDF path.
    seed : int
        Leiden random seed.

    clustering : str
        "magnitude" (default): Leiden (RBConfiguration) on |weight|. The sign of
        an attribution says which class the interaction pushes towards, not
        whether two genes repel, so modules group strongly interacting genes and
        the sign is kept for the edge colours and each module's net direction.
        "signed": positive and negative edges as two layers (+1 / -1); only
        positive edges can join genes, so with mostly negative attributions few
        or no modules remain.
    max_plot_modules, max_plot_genes : int
        The figure shows the max_plot_modules strongest modules per group
        (sum of |weight| inside the module), each with its max_plot_genes genes
        of largest within-module strength. All modules are written to modules_csv.
    modules_csv : str, optional
        Defaults to "<output_pdf stem>_modules.csv": group, module, n_genes,
        genes, internal positive / negative / net weight in that group, and the
        net weight of the same gene set in the other group.

    Returns
    -------
    dict with keys:
        "graphs": {group_label: networkx.Graph} (post module-size filtering)
        "modules": {group_label: {module_id: [genes]}}
        "edges": {group_label: DataFrame gene_a, gene_b, weight, asymmetry}
    """
    assign_group = _group_resolver(group_assignment)
    patients = _explain_patients(explain_dir)
    col = _score_column(_common_header(explain_dir, patients, "edge"), score, target)
    ncols = (_node_score_cols(_common_header(explain_dir, patients, "node"), node_score, target)
             if gene_scores is None else None)
    target_set = set(target_genes) if target_genes is not None else None
    if clustering not in ("magnitude", "signed"):
        raise ValueError("clustering must be 'magnitude' or 'signed'")

    # ---- gather gene-gene edges restricted to target genes, per condition ----
    all_edges, all_scores, known_genes, group_labels = [], [], set(), []
    for patient in patients:
        condition = assign_group(patient)
        if condition == "unknown":
            continue
        if condition not in group_labels:
            group_labels.append(condition)
        nodes = _read_nodes(explain_dir, patient)
        genes = nodes[nodes["type"] == "gene"]
        known_genes.update(genes["name"])
        if ncols is not None:
            all_scores.append(pd.DataFrame({"gene": genes["name"].values,
                                            "score": _node_values(genes, ncols),
                                            "condition": condition}))
        edges = _read_edges(explain_dir, patient, col)
        if edges is None:
            continue
        name_of = dict(zip(genes["node"], genes["name"]))
        idx = (genes["node"].values if target_set is None
               else genes.loc[genes["name"].isin(target_set), "node"].values)
        e = edges[edges["src"].isin(idx) & edges["tgt"].isin(idx)
                  & (edges["src"] != edges["tgt"])].copy()      # drop self-loops
        e["src"] = e["src"].map(name_of)
        e["tgt"] = e["tgt"].map(name_of)
        # each direction exists once per relation type (g_g, rev_g_g): sum them
        e = e.groupby(["src", "tgt"], as_index=False)["score"].sum()
        e["condition"] = condition
        all_edges.append(e)

    if target_genes is None:
        target_genes = sorted(known_genes)
    target_genes = [g for g in dict.fromkeys(target_genes) if g in known_genes]
    if not target_genes:
        raise ValueError("None of target_genes were found in the explanation files.")
    if len(group_labels) != 2:
        raise ValueError(f"Expected exactly 2 groups, got {group_labels}")
    g0, g1 = group_labels

    all_edges = (pd.concat(all_edges, ignore_index=True) if all_edges
                 else pd.DataFrame(columns=["src", "tgt", "score", "condition"]))
    edge_mean = all_edges.groupby(["condition", "src", "tgt"], as_index=False)["score"].mean()
    all_scores = pd.concat(all_scores, ignore_index=True) if all_scores else None

    graphs, modules_out, edges_out = {}, {}, {}
    local_idx = {g: i for i, g in enumerate(target_genes)}
    for group in (g0, g1):
        if gene_scores is None:
            scores = (all_scores[all_scores["condition"] == group]
                      .groupby("gene")["score"].mean())
        elif group in gene_scores:
            scores = gene_scores[group]
        else:
            raise ValueError(f"gene_scores missing entry for group '{group}'")
        scores = scores.reindex(target_genes).fillna(0.0)

        und = _symmetrise_edges(edge_mean[edge_mean["condition"] == group])
        edges_out[group] = und
        pairs = list(zip(und["gene_a"].map(local_idx), und["gene_b"].map(local_idx)))

        # ---- Leiden community detection ----
        if clustering == "signed":
            membership = _signed_leiden(len(target_genes), pairs, und["weight"].values,
                                        leiden_resolution, seed)
        elif len(pairs):
            membership = leidenalg.find_partition(
                ig.Graph(n=len(target_genes), edges=pairs), leidenalg.RBConfigurationVertexPartition,
                weights=list(np.abs(und["weight"].values)), resolution_parameter=leiden_resolution,
                seed=seed).membership
        else:
            membership = list(range(len(target_genes)))

        # ---- build networkx graph with module + score attrs ----
        G_nx = nx.Graph()
        for i, gene in enumerate(target_genes):
            G_nx.add_node(gene, score=float(scores.iloc[i]), module=membership[i])
        for row in und.itertuples(index=False):
            G_nx.add_edge(row.gene_a, row.gene_b, weight=float(row.weight),
                          asymmetry=float(row.asymmetry))

        # ---- filter small modules ----
        module_sizes = pd.Series([G_nx.nodes[n]["module"] for n in G_nx.nodes()]).value_counts()
        keep_nodes = [n for n in G_nx.nodes() if module_sizes[G_nx.nodes[n]["module"]] >= min_module_size]
        G_filtered = G_nx.subgraph(keep_nodes).copy()

        graphs[group] = G_filtered
        modules_by_id = {}
        for n in G_filtered.nodes():
            modules_by_id.setdefault(G_filtered.nodes[n]["module"], []).append(n)
        modules_out[group] = modules_by_id

        n_neg = sum(1 for _, _, d in G_filtered.edges(data=True) if d["weight"] < 0)
        print(f"{group}: {G_filtered.number_of_nodes()} nodes, {G_filtered.number_of_edges()} edges "
              f"({n_neg} negative), {len(modules_by_id)} modules (>= {min_module_size} genes)")

    # ---- module table (all modules) and the strongest modules for the figure ----
    def internal(und, genes_):
        s_ = set(genes_)
        m = und["gene_a"].isin(s_) & und["gene_b"].isin(s_)
        w = und.loc[m, "weight"]
        return w[w > 0].sum(), w[w < 0].sum(), w.sum(), w.abs().sum()

    rows, plot_graphs = [], {}
    for group, other in ((g0, g1), (g1, g0)):
        G = graphs[group]
        strength = {}
        for mod, genes_ in modules_out[group].items():
            wp, wn, wnet, wabs = internal(edges_out[group], genes_)
            rows.append(dict(group=group, module=mod, n_genes=len(genes_), w_positive=wp, w_negative=wn,
                             w_net=wnet, w_abs=wabs, w_net_other_group=internal(edges_out[other], genes_)[2],
                             genes=";".join(sorted(genes_))))
            strength[mod] = wabs
        keep = []
        for mod in sorted(strength, key=strength.get, reverse=True)[:max_plot_modules]:
            sub = G.subgraph(modules_out[group][mod])
            st = {n: sum(abs(d["weight"]) for _, _, d in sub.edges(n, data=True)) for n in sub.nodes()}
            keep += sorted(st, key=st.get, reverse=True)[:max_plot_genes]
        plot_graphs[group] = G.subgraph(keep).copy()
    mod_df = pd.DataFrame(rows)
    if len(mod_df):
        mod_df = mod_df.sort_values(["group", "w_abs"], ascending=[True, False])
    if modules_csv is None:
        modules_csv = os.path.splitext(output_pdf)[0] + "_modules.csv"
    mod_df.to_csv(modules_csv, index=False)
    print(f"Saved: {modules_csv}")

    _plot_grn_pair(plot_graphs[g0], plot_graphs[g1], g0, g1, layout, figsize, output_pdf,
                   subtitle=(f"top {max_plot_modules} modules x {max_plot_genes} genes" if target_set is None
                             else None))

    return {"graphs": graphs, "modules": modules_out, "edges": edges_out}


def _plot_grn_pair(G0, G1, label0, label1, layout, figsize, output_pdf, subtitle=None):
    from matplotlib.lines import Line2D

    all_modules = sorted({G0.nodes[n]["module"] for n in G0.nodes()} |
                          {G1.nodes[n]["module"] for n in G1.nodes()}) or [-1]
    norm = mcolors.Normalize(vmin=min(all_modules), vmax=max(all_modules))
    n_mod = len(all_modules)
    cmap = plt.get_cmap("tab10" if n_mod <= 10 else "tab20" if n_mod <= 20 else "viridis", n_mod)

    # shared scales across both panels
    w_max = max([abs(d["weight"]) for G in (G0, G1) for _, _, d in G.edges(data=True)] + [0.0]) or 1.0
    s_max = max([abs(G.nodes[n]["score"]) for G in (G0, G1) for n in G.nodes()] + [0.0]) or 1.0

    def get_layout(G):
        if G.number_of_nodes() == 0:
            return {}
        if layout == "kamada_kawai":
            return nx.kamada_kawai_layout(G, weight=None)
        elif layout == "spring":
            return nx.spring_layout(G, seed=42, k=0.2, iterations=150, weight=None)
        elif layout == "fruchterman_reingold":
            return nx.fruchterman_reingold_layout(G, seed=42, k=0.25, weight=None)
        return nx.spring_layout(G, seed=42, weight=None)

    def draw(G, ax, title):
        if G.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "No nodes after filtering", ha="center", va="center")
            ax.set_title(title); ax.axis("off"); return
        pos = get_layout(G)
        node_sizes = [300 + 1700 * abs(G.nodes[n]["score"]) / s_max for n in G.nodes()]
        node_colors = [cmap(norm(G.nodes[n]["module"])) for n in G.nodes()]
        node_borders = [POS_COLOR if G.nodes[n]["score"] > 0 else NEG_COLOR
                        if G.nodes[n]["score"] < 0 else "gray" for n in G.nodes()]
        edge_list = list(G.edges(data=True))
        edge_widths = [0.4 + 4.0 * abs(d["weight"]) / w_max for _, _, d in edge_list]
        edge_colors = [POS_COLOR if d["weight"] >= 0 else NEG_COLOR for _, _, d in edge_list]

        nx.draw_networkx_edges(
            G, pos, edgelist=[(u, v) for u, v, _ in edge_list], width=edge_widths,
            edge_color=edge_colors, ax=ax, alpha=0.55,
        )
        nx.draw_networkx_nodes(
            G, pos, node_size=node_sizes, node_color=node_colors, ax=ax,
            edgecolors=node_borders, linewidths=1.6, alpha=0.95,
        )
        nx.draw_networkx_labels(
            G, pos, labels={n: n for n in G.nodes()}, font_size=9,
            font_family="Arial", ax=ax,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
        )
        ax.set_title(
            f"{title} — {G.number_of_nodes()} genes, " + (subtitle or "modules >= min size") + f" — {layout}",
            fontsize=13, pad=12,
        )
        ax.axis("off")

    fig, axs = plt.subplots(1, 2, figsize=figsize)
    draw(G0, axs[0], label0)
    draw(G1, axs[1], label1)
    axs[1].legend(handles=[
        Line2D([0], [0], color=POS_COLOR, lw=2.5, label="Positive edge (> 0)"),
        Line2D([0], [0], color=NEG_COLOR, lw=2.5, label="Negative edge (< 0)"),
        Line2D([0], [0], marker="o", color="none", markeredgecolor=POS_COLOR, markersize=9,
               markeredgewidth=1.6, label="Gene score > 0 (border)"),
        Line2D([0], [0], marker="o", color="none", markeredgecolor=NEG_COLOR, markersize=9,
               markeredgewidth=1.6, label="Gene score < 0 (border)"),
    ], loc="lower right", fontsize=8, frameon=False,
        title="Width = |weight|, size = |score|, fill = module", title_fontsize=8)
    plt.tight_layout()
    fig.savefig(output_pdf, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_pdf}")



#------------------------------------------------------------------------------
#------------------------------------------------------------------------------
#
#                    PLOT CELL-TYPE x CELL-TYPE ATTENTION HEATMAPS
#
#------------------------------------------------------------------------------
#------------------------------------------------------------------------------

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def cell_communication_profiling(
    explain_dir: str,
    group_assignment,            # dict {patient_id: group} or (match_condition, [label, label])
    h5ad_path: str = None,
    celltype_col: str = "celltype",
    sample_col: str = "Sample",
    meta: pd.DataFrame = None,   # alternative cell-type source: columns barcode, celltype
    score: str = "attgrad_full",
    target: str = None,
    drop_same_type: bool = False,
    reference_group: str = None,
    bar_role: str = "both",      # "sender", "receiver", or "both"
    output_pdf: str = "cell_communication_profiling.pdf",
    bars_pdf: str = None,
    cmap: str = "RdBu_r",
):
    """
    Build signed cell-type x cell-type communication matrices for two or more
    patient groups from the FLOREN edge attributions of cell -> cell
    messages, and plot them side by side on a shared symmetric scale, plus
    differences between groups. A second figure compares the groups per
    cell type: bars = group mean, dots = individual patients.

    For each patient: mean edge score over all cell-cell edges within each
    (celltype_src, celltype_tgt) pair — a mean, so abundant cell types are not
    favoured. Patients are averaged within each group (NaN, shown grey, where
    a pair never occurs). Scores are signed: > 0 pushes towards class code 1.

    Parameters
    ----------
    explain_dir : str
        "<result_dir>/floren_explanations" written by floren_training.py.
    group_assignment : dict or tuple
        dict {patient_id: group_label}, or
        (match_condition, [label_if_match, label_if_not]) where
        match_condition is a substring or list of prefixes.
    h5ad_path, celltype_col, sample_col :
        AnnData used for training and its obs columns (sample_col = the
        training --patient_id). Preferred cell-type source.
    meta : pd.DataFrame, optional
        Used when h5ad_path is None and the explanation files carry no cell
        types: columns "barcode" ("<patient>__<cell name>") and "celltype".
    score : str
        Edge score column (default "attgrad_full").
    target : str, optional
        Multi-class runs only: "_c<k>" selects the class.
    drop_same_type : bool
        Drop pairs with the same source and target cell type.
    reference_group : str, optional
        Difference panels show every other group minus this one. Without it,
        two groups give one panel (second minus first, sorted labels) and
        more groups give no difference panels.
    bar_role : str
        Per-cell-type value in the bar figure, per patient: "sender" = mean
        score of the messages the cell type sends, "receiver" = of the
        messages it receives, "both" = one row each.
    output_pdf : str
        Heatmap PDF path.
    bars_pdf : str, optional
        Bar figure path. Defaults to "<output_pdf stem>_celltype_bars.pdf".
    cmap : str
        Diverging colormap (centred at 0).

    Returns
    -------
    dict with one celltype x celltype DataFrame per group (rows = source,
    columns = target, plotting order), one per difference
    ("<group> - <reference>"), and "celltype_profile": long DataFrame
    (patient, group, celltype, role, score) behind the bar figure.
    """
    if bar_role not in ("sender", "receiver", "both"):
        raise ValueError("bar_role must be 'sender', 'receiver' or 'both'")
    assign_group = _group_resolver(group_assignment)
    patients = _explain_patients(explain_dir)
    obs = _read_obs(h5ad_path) if h5ad_path is not None else None
    col = _score_column(_common_header(explain_dir, patients, "edge"), score, target)

    # ---- per-patient celltype-celltype mean attribution ----
    per_group, profile_rows = {}, []
    for patient in patients:
        condition = assign_group(patient)
        if condition == "unknown":
            continue
        edges = _read_edges(explain_dir, patient, col)
        if edges is None:
            continue
        nodes = _read_nodes(explain_dir, patient)
        ct = _node_celltypes(nodes, patient, obs, celltype_col, sample_col, meta)
        is_cell = (nodes["type"] == "cell").values

        e = edges[is_cell[edges["src"].values] & is_cell[edges["tgt"].values]
                  & (edges["src"] != edges["tgt"])].copy()
        e["celltype_src"] = ct[e["src"].values]
        e["celltype_tgt"] = ct[e["tgt"].values]
        e = e.dropna(subset=["celltype_src", "celltype_tgt"])
        if drop_same_type:
            e = e[e["celltype_src"] != e["celltype_tgt"]]
        per_group.setdefault(condition, []).append(
            e.groupby(["celltype_src", "celltype_tgt"])["score"].mean().rename(patient))
        for role, key in (("sender", "celltype_src"), ("receiver", "celltype_tgt")):
            s = e.groupby(key)["score"].mean()
            profile_rows.append(pd.DataFrame({"patient": patient, "group": condition,
                                              "celltype": s.index, "role": role,
                                              "score": s.values}))

    group_labels = sorted(per_group)
    if len(group_labels) < 2:
        raise ValueError(f"Expected at least 2 groups with cell-cell edge scores, got {group_labels}")
    if reference_group is not None:
        if reference_group not in group_labels:
            raise ValueError(f"reference_group '{reference_group}' not in {group_labels}")
        diff_pairs = [(reference_group, g) for g in group_labels if g != reference_group]
    elif len(group_labels) == 2:
        diff_pairs = [(group_labels[0], group_labels[1])]
    else:
        diff_pairs = []

    means = {g: pd.concat(per_group[g], axis=1).mean(axis=1).unstack("celltype_tgt")
             for g in group_labels}
    celltypes = sorted(set().union(*[set(m.index) | set(m.columns) for m in means.values()]))
    matrices = {g: means[g].reindex(index=celltypes, columns=celltypes) for g in group_labels}

    # ── hierarchical ordering on the pooled mean (NaN -> 0) ───────────────────
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import pdist

    with np.errstate(all="ignore"):
        combined_vals = np.nan_to_num(np.nanmean(np.stack([m.values for m in matrices.values()]), axis=0))
    if np.abs(combined_vals).max() > 0 and len(celltypes) > 1:
        try:
            link  = linkage(pdist(combined_vals, metric="euclidean"), method="average")
            order = leaves_list(link)
        except Exception:
            order = list(range(len(celltypes)))
    else:
        order = list(range(len(celltypes)))

    ct_ord   = [celltypes[i] for i in order]
    matrices = {g: m.loc[ct_ord, ct_ord] for g, m in matrices.items()}
    diffs    = {f"{test} - {ref}": matrices[test] - matrices[ref] for ref, test in diff_pairs}
    n_pat    = {g: len(per_group[g]) for g in group_labels}

    # ── journal-quality plot ──────────────────────────────────────────────────
    plt.rcParams.update({
        "font.family":     "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.linewidth": 0.8, "font.size": 9,
    })

    def _lim(*mats):
        vals = np.concatenate([np.abs(m.values[np.isfinite(m.values)]) for m in mats])
        return float(vals.max()) if len(vals) and vals.max() > 0 else 1.0

    vmax = _lim(*matrices.values())
    dmax = _lim(*diffs.values()) if diffs else 1.0

    n_ct = len(ct_ord)
    cell_px    = max(0.3, min(0.65, 7.0 / max(n_ct, 1)))
    panel_side = max(3.5, cell_px * n_ct + 1.8)

    from matplotlib.gridspec import GridSpec
    k, d = len(group_labels), len(diffs)
    ratios = [1] * k + [0.045] + ([1] * d + [0.045] if d else [])
    fig = plt.figure(figsize=(panel_side * (k + d) + 1.3 * (1 + (d > 0)), panel_side))
    gs = GridSpec(1, len(ratios), width_ratios=ratios, wspace=0.25)
    group_axes = [fig.add_subplot(gs[0, i]) for i in range(k)]
    cax = fig.add_subplot(gs[0, k])
    diff_axes = [fig.add_subplot(gs[0, k + 1 + i]) for i in range(d)]
    dcax = fig.add_subplot(gs[0, k + 1 + d]) if d else None

    panels = ([(ax, matrices[g], f"{g}  (n = {n_pat[g]} patients)", vmax, i == 0)
               for i, (ax, g) in enumerate(zip(group_axes, group_labels))]
              + [(ax, diffs[name], name.replace(" - ", " − "), dmax, False)
                 for ax, name in zip(diff_axes, diffs)])
    for ax, mat, title, lim, ylabels in panels:
        ax.set_facecolor("#e6e6e6")          # NaN = pair never observed
        sns.heatmap(mat, ax=ax, mask=mat.isna(), cmap=cmap, vmin=-lim, vmax=lim, center=0,
                    square=True, cbar=False, linewidths=0.25, linecolor="white",
                    xticklabels=ct_ord, yticklabels=ct_ord if ylabels else False)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Target cell type", fontsize=9, fontweight="bold", labelpad=6)
        ax.set_ylabel("Source cell type" if ylabels else "", fontsize=9, fontweight="bold", labelpad=6)
        ax.tick_params(axis="x", labelsize=6, rotation=90)
        ax.tick_params(axis="y", labelsize=6, rotation=0)
        for spine in ax.spines.values():
            spine.set_visible(True); spine.set_linewidth(0.6); spine.set_color("#444444")

    sign_txt = _sign_label(explain_dir, target)
    if d == 1:
        diff_label = f"Difference ({next(iter(diffs)).replace(' - ', ' − ')})"
    else:
        diff_label = f"Difference (group − {reference_group})"
    colorbars = [(cax, vmax, f"Mean {col}\n{sign_txt}")] + ([(dcax, dmax, diff_label)] if d else [])
    for c_ax, lim, label in colorbars:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=-lim, vmax=lim))
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=c_ax)
        cbar.set_label(label, fontsize=8, fontweight="bold", labelpad=8)
        cbar.ax.tick_params(labelsize=7)
        cbar.outline.set_linewidth(0.6)

    fig.suptitle("Cell–Cell Communication Profiling (signed)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.06, right=0.95, bottom=0.18, top=0.90, wspace=0.30)
    try:
        os.remove(output_pdf)
    except OSError:
        pass
    fig.savefig(output_pdf, bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved: {output_pdf}")

    # ── per-cell-type group comparison: bars = group mean, dots = patients ────
    profile = pd.concat(profile_rows, ignore_index=True)
    if bars_pdf is None:
        bars_pdf = os.path.splitext(output_pdf)[0] + "_celltype_bars.pdf"
    roles = ["sender", "receiver"] if bar_role == "both" else [bar_role]
    palette = _group_palette(group_labels)
    role_txt = {"sender": "messages sent by the cell type",
                "receiver": "messages received by the cell type"}

    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(bars_pdf) as pdf:          # page 1 linear, page 2 symmetric log y axis
        for log in (False, True):
            fig, axes = plt.subplots(len(roles), 1, figsize=(max(8, 0.55 * n_ct * max(k, 2) / 2 + 3),
                                                             4.2 * len(roles)), squeeze=False)
            for ax, role in zip(axes[:, 0], roles):
                data = profile[profile["role"] == role]
                sns.barplot(data=data, x="celltype", y="score", hue="group", order=ct_ord,
                            hue_order=group_labels, palette=palette, errorbar=None, alpha=0.55,
                            edgecolor="#333333", linewidth=0.6, ax=ax)
                sns.stripplot(data=data, x="celltype", y="score", hue="group", order=ct_ord,
                              hue_order=group_labels, palette=palette, dodge=True, size=4,
                              edgecolor="#222222", linewidth=0.5, jitter=0.15, ax=ax, legend=False)
                ax.axhline(0, color="#444444", linewidth=0.8)
                if log:
                    ax.set_yscale("symlog", linthresh=_symlog_threshold(data["score"].values))
                ax.set_title(f"{role.capitalize()}: mean {col} of {role_txt[role]}",
                             loc="left", fontsize=11, fontweight="bold")
                ax.set_xlabel("")
                ax.set_ylabel(f"Mean {col} per patient\n{sign_txt}"
                              + ("\nsymmetric log scale" if log else ""), fontsize=9)
                ax.tick_params(axis="x", rotation=90, labelsize=8)
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(axis="y", alpha=0.2)
                handles, labels = ax.get_legend_handles_labels()
                ax.legend(handles[:k], [f"{g} (n = {n_pat[g]})" for g in labels[:k]],
                          frameon=False, fontsize=8, title="Bar = group mean, dot = patient",
                          title_fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
            plt.tight_layout()
            pdf.savefig(fig, bbox_inches="tight", dpi=300, facecolor="white")
            plt.close(fig)
    print(f"Saved: {bars_pdf}")

    return {**matrices, **diffs, "celltype_profile": profile}

#------------------------------------------------------------------------------
#------------------------------------------------------------------------------
#
#                   IN-SILICO PROGRAM KNOCK-OUT (option 6)
#
#   A gene program (list of genes) is knocked out in every sample of the
#   target class, and the KO copies are passed through the UNCHANGED trained
#   model:
#     1. program_knockout_inputs   writes the edited graphs (option 6) to
#                                  <out_dir>/job_cache/KO_<sample>.pt and an
#                                  obs-only h5ad with the KO copies
#     2. floren_posthoc.py         scores them with the trained model:
#          python src/floren_posthoc.py --result_dir <result_dir>
#            --adata_path <out_dir>/obs_ko.h5ad
#            --job_cache_dir <out_dir>/job_cache --out_dir <out_dir>/posthoc
#            --patient_id <sample_col> --metadata_group <label_col>
#            --steps explain --view_mode uniform
#     3. program_knockout_effect   compares T before / after the KO
#   Option 6 (graph unchanged, node features edited):
#     KO gene set   = program genes + their first-order gene-gene neighbours
#                     in the sample's graph
#     gene features = that gene's mean feature over the reference samples
#     cell features = every cell linked to a KO-set gene by a gene-cell edge
#                     gets the mean reference feature of its cell type
#
#------------------------------------------------------------------------------
#------------------------------------------------------------------------------

def _load_job(job_cache_dir, sample):
    """Cached FLOREN graph: [node_feature, node_type, edge_time, edge_index,
    edge_type, og_gene_indxs, og_cell_indxs] (genes first, node_type 0)."""
    import torch
    return torch.load(os.path.join(job_cache_dir, f"{sample}.pt"), map_location="cpu", weights_only=False)


def _reference_means(job_cache_dir, cell_types, reference):
    """Mean node feature per gene (by var position) and per cell type over the
    reference samples, plus the mean over all reference cells (fallback)."""
    gsum = gn = None
    csum, cn = {}, {}
    for p in reference:
        nf, nt, _, _, _, og_g, og_c = _load_job(job_cache_dir, p)
        X = nf.float().numpy()
        og_g = np.asarray(og_g)
        n_g = len(og_g)
        if gsum is None:
            gsum, gn = np.zeros((int(og_g.max()) + 1, X.shape[1])), np.zeros(int(og_g.max()) + 1)
        gsum[og_g] += X[:n_g]
        gn[og_g] += 1
        ct = cell_types[p][np.asarray(og_c)]
        for t in np.unique(ct):
            m = ct == t
            csum[t] = csum.get(t, 0) + X[n_g:][m].sum(0)
            cn[t] = cn.get(t, 0) + m.sum()
    gene_mean = gsum / np.maximum(gn, 1)[:, None]
    cell_mean = {t: csum[t] / cn[t] for t in csum}
    all_cells = sum(csum.values()) / sum(cn.values())
    return gene_mean, cell_mean, all_cells


def program_knockout_inputs(
    result_dir,
    h5ad_path,
    genes,
    out_dir,
    sample_col = "patient_id",
    label_col = "disease",
    celltype_col = "cell_type",
    target_group = None,
    reference_group = None,
    job_cache_dir = None,
    ko_prefix = "KO_",
):
    """
    Option-6 in-silico knock-out of a gene program in every target sample.

    For each sample of `target_group`, its cached training graph is copied
    with the node features edited (graph and edges unchanged):
      - KO gene set = the program genes present in the graph + their
        first-order gene-gene neighbours;
      - each KO-set gene gets its mean feature over the `reference_group`
        samples;
      - each cell linked to a KO-set gene by a gene-cell edge gets the mean
        reference feature of its cell type (`celltype_col`; cell types absent
        from the reference get the mean over all reference cells).
    Score the copies with floren_posthoc.py (see the section header) and
    compare them with program_knockout_effect.

    Parameters
    ----------
    result_dir : str
        Output folder of the trained FLOREN run (holds job_cache/).
    h5ad_path : str
        The h5ad the run was trained on (cells in training order).
    genes : list of str
        Program genes (names in adata.var_names); genes absent are dropped.
    out_dir : str
        Writes job_cache/<ko_prefix><sample>.pt, ko_summary.csv and
        obs_ko.h5ad (obs only: original cells + KO copies, for posthoc).
    sample_col, label_col, celltype_col : str
        adata.obs columns: sample id (training --patient_id), label
        (training --metadata_group) and cell type used for the cell means.
    target_group : str
        Label of the samples that are knocked out (e.g. "Flare", "SLE").
    reference_group : str
        Label of the samples that give the replacement means (e.g. "Healthy").
    job_cache_dir : str, optional
        Defaults to <result_dir>/job_cache.
    ko_prefix : str
        Prefix of the KO sample ids.

    Returns
    -------
    pd.DataFrame
        One row per KO sample: program genes in the graph, neighbour genes,
        cells changed.
    """
    import anndata as ad
    import scipy.sparse as sp
    import torch

    if target_group is None or reference_group is None:
        raise ValueError("target_group and reference_group are required")
    job_cache_dir = job_cache_dir or os.path.join(result_dir, "job_cache")
    a = ad.read_h5ad(h5ad_path, backed="r")
    obs = a.obs[[sample_col, label_col, celltype_col]].copy()
    for c in obs.columns:
        obs[c] = obs[c].astype(str)
    var = pd.Index(a.var_names.astype(str))
    a.file.close()

    present = [g for g in genes if g in var]
    if not present:
        raise ValueError("none of the program genes is in adata.var_names")
    if len(present) < len(genes):
        print(f"{len(genes) - len(present)} of {len(genes)} program genes are not in the data and are dropped")
    ko_var = np.array([var.get_loc(g) for g in present])

    labels = obs.groupby(sample_col, observed=True)[label_col].first()
    targets = sorted(labels.index[labels == target_group])
    reference = sorted(labels.index[labels == reference_group])
    if not targets or not reference:
        raise ValueError(f"no samples with {label_col} = {target_group!r} or {reference_group!r}")
    cell_types = {p: obs.loc[obs[sample_col] == p, celltype_col].values for p in targets + reference}
    print(f"{len(present)} program genes, {len(targets)} {target_group} samples, "
          f"{len(reference)} {reference_group} samples")

    gene_mean, cell_mean, all_cells = _reference_means(job_cache_dir, cell_types, reference)
    jobs = os.path.join(out_dir, "job_cache")
    os.makedirs(jobs, exist_ok=True)
    rows = []
    for p in targets:
        nf, nt, et, ei, ety, og_g, og_c = _load_job(job_cache_dir, p)
        og_g = np.asarray(og_g, dtype=np.int64)
        n_g = int((nt == 0).sum())
        assert n_g == len(og_g) and bool((nt[:n_g] == 0).all()), f"{p}: genes must come first"
        s, t = ei.numpy()
        # KO gene set: program genes + first-order gene-gene neighbours (graph positions)
        gg = (s < n_g) & (t < n_g)
        core = np.flatnonzero(np.isin(og_g, ko_var))
        is_core = np.zeros(len(nt), bool)
        is_core[core] = True
        nb = np.unique(np.r_[t[gg & is_core[s] & (s != t)], s[gg & is_core[t] & (s != t)]])
        drop = np.union1d(core, nb)
        # genes -> reference mean feature
        X = nf.clone()
        X[torch.as_tensor(drop)] = torch.as_tensor(gene_mean[og_g[drop]], dtype=nf.dtype)
        # cells linked to a KO-set gene -> reference mean of their cell type
        linked = (np.isin(s, drop) & (t >= n_g)) | (np.isin(t, drop) & (s >= n_g))
        cells = np.unique(np.r_[t[linked & np.isin(s, drop)], s[linked & np.isin(t, drop)]])
        cells = cells[cells >= n_g]
        if len(cells):
            ct = cell_types[p][np.asarray(og_c)]
            vals = np.stack([cell_mean.get(ct[i - n_g], all_cells) for i in cells])
            X[torch.as_tensor(cells)] = torch.as_tensor(vals, dtype=nf.dtype)
        torch.save([X, nt, et, ei, ety, og_g, og_c], os.path.join(jobs, f"{ko_prefix}{p}.pt"))
        rows.append(dict(sample=p, ko_sample=f"{ko_prefix}{p}", ko_genes=len(core),
                         neighbour_genes=len(drop) - len(core), cells_changed=len(cells),
                         frac_cells_changed=len(cells) / len(og_c),
                         neighbour_names=";".join(var[og_g[np.setdiff1d(drop, core)]])))

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, "ko_summary.csv"), index=False)

    # obs-only h5ad (original cells + KO copies) for floren_posthoc.py
    ko = obs[obs[sample_col].isin(targets)].copy()
    ko.index = ko.index.astype(str) + "-KO"
    ko[sample_col] = ko_prefix + ko[sample_col]
    o = pd.concat([obs, ko])
    o.index = o.index.astype(str)
    m = ad.AnnData(sp.csr_matrix((len(o), len(var)), dtype=np.float32), obs=o, var=pd.DataFrame(index=var))
    m.write_h5ad(os.path.join(out_dir, "obs_ko.h5ad"))
    print(f"Saved: {len(summary)} KO graphs in {jobs}; median {summary.neighbour_genes.median():.0f} neighbour "
          f"genes and {summary.cells_changed.median():.0f} cells changed per sample")
    return summary


def program_knockout_effect(reference_dir, ko_dir, target_group, control_groups=None, ko_prefix="KO_"):
    """
    Effect of the knock-out on the model output, from two posthoc folders.

    T = z_target - z_rest of the full-graph pass ("target_full", or
    "target_full_c<k>" for multi-class runs), read from
    <dir>/floren_explanations/explain_summary.csv of the original samples
    (`reference_dir`, the trained run or its posthoc output) and of the KO
    copies (`ko_dir`, floren_posthoc.py --out_dir).

    Parameters
    ----------
    reference_dir, ko_dir : str
        Folders holding floren_explanations/explain_summary.csv.
    target_group : str
        Class that was knocked out.
    control_groups : list of str, optional
        Classes for the T gap (median target - median control); default all
        other classes.
    ko_prefix : str
        Prefix of the KO sample ids.

    Returns
    -------
    pd.DataFrame
        One row per target sample: T_before, T_after, dT, pred_before,
        pred_after, p_after. Attributes (df.attrs): n_not_target_after,
        median_dT, gap, frac_of_gap, wilcoxon_p.
    """
    from scipy.stats import wilcoxon

    def read(d):
        return pd.read_csv(os.path.join(d, "floren_explanations", "explain_summary.csv"),
                           dtype={"patient": str}).set_index("patient")

    ref, ko = read(reference_dir), read(ko_dir)
    if "target_full" in ref.columns:
        col = "target_full"
    else:
        cls = pd.read_csv(os.path.join(reference_dir, "floren_explanations", "explain_classes.csv"))
        code = int(cls.loc[cls["class"].astype(str) == str(target_group), "code"].iloc[0])
        col = f"target_full_c{code}"
    orig = ~ref.index.str.startswith(ko_prefix)
    tg = ref.index[(ref.label.astype(str) == target_group) & orig]
    kos = [ko_prefix + p for p in tg]
    T = pd.DataFrame({"T_before": ref[col].reindex(tg).values, "T_after": ko[col].reindex(kos).values,
                      "pred_before": ref.pred_full.reindex(tg).values, "pred_after": ko.pred_full.reindex(kos).values,
                      "p_after": ko[f"prob_full_{target_group}"].reindex(kos).values},
                     index=pd.Index(tg, name="sample"))
    if T.T_after.isna().any():
        raise ValueError(f"{int(T.T_after.isna().sum())} KO samples missing in {ko_dir}")
    T["dT"] = T.T_after - T.T_before
    lab = ref.label.astype(str)
    ctrl = (lab.isin(control_groups) if control_groups else (lab != target_group)) & orig
    gap = T.T_before.median() - ref.loc[ctrl, col].median()
    T.attrs = dict(n_not_target_after=int((T.pred_after.astype(str) != target_group).sum()),
                   median_dT=float(T.dT.median()), gap=float(gap), frac_of_gap=float(T.dT.median() / gap),
                   wilcoxon_p=float(wilcoxon(T.T_after, T.T_before).pvalue) if (T.dT != 0).any() else np.nan)
    a = T.attrs
    print(f"not {target_group} after KO: {a['n_not_target_after']} / {len(T)}; median dT = {a['median_dT']:+.3g} "
          f"({100 * a['frac_of_gap']:+.0f}% of the gap {a['gap']:.3g}); Wilcoxon p = {a['wilcoxon_p']:.2g}")
    return T


#------------------------------------------------------------------------------
#
#                   MODEL OVERVIEW FIGURES
#
#   Written to <result_dir>/plots_att/ by floren_att.py (end of training):
#     FLOREN_training.pdf          loss curves (loss/<model name>.csv)
#     FLOREN_umap.pdf              UMAP of every patient embedding layer
#                                  (floren_patient_embeddings/layers/)
#     FLOREN_confusion_matrix.pdf  true vs predicted class (argmax of the
#                                  view-averaged class layer) + F1 / ROC-AUC
#
#------------------------------------------------------------------------------

UMAP_LAYERS = [("ssl", "ssl"), ("l128", "l_128"), ("g128", "g_128"), ("l64", "l_64"), ("g64", "g_64"),
               ("l32", "l_32"), ("g32", "g_32"), ("class", "ret_class")]


def find_loss_csv(result_dir):
    """Loss history of the run's best model (loss/<model name>.csv); else the newest loss CSV."""
    loss_dir = os.path.join(result_dir, "loss")
    files = glob.glob(os.path.join(loss_dir, "*.csv"))
    if not files:
        return None
    ckpt = os.path.join(result_dir, "model", "checkpoint_latest.pt")
    if os.path.isfile(ckpt):
        try:
            import torch
            best = torch.load(ckpt, map_location="cpu", weights_only=False).get("best_model_path")
            cand = os.path.join(loss_dir, os.path.basename(best) + ".csv") if best else None
            if cand and os.path.isfile(cand):
                return cand
        except Exception:
            pass
    return max(files, key=os.path.getmtime)


def plot_training_loss(loss_csv, output_pdf):
    """FLOREN_training.pdf: contrastive, classification, total and validation loss per epoch."""
    h = pd.read_csv(loss_csv)
    fig, ax = plt.subplots(figsize=(10, 6))
    for col, lab, colr, ls in (("train_contrastive", "Contrastive Loss (Self-Supervised)", "blue", "-"),
                               ("train_classification", "Classification Loss (Supervised)", "green", "-"),
                               ("val_total", "Validation Loss", "orange", "-"),
                               ("train_total", "Total Weighted Loss", "black", "--")):
        if col in h:
            ax.plot(h["epoch"], h[col], label=lab, color=colr, linestyle=ls)
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")
    ax.set_title("FLOREN loss evolution over training")
    ax.legend()
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(output_pdf, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    return output_pdf


def _read_layers(layers_dir, patients):
    out = {}
    for name, _ in UMAP_LAYERS:
        f = os.path.join(layers_dir, f"layer_{name}.csv")
        if os.path.isfile(f):
            d = pd.read_csv(f, index_col=0)
            d.index = d.index.astype(str)
            out[name] = d.reindex(patients)
    return out


def _softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def plot_patient_umaps(layers_dir, labels, classes, output_pdf, n_neighbors=15, seed=42):
    """FLOREN_umap.pdf: one UMAP per patient embedding layer (5 x 2 panels, no grid), coloured by group.
    labels: {patient: class name}; classes: class names in the model's output order. Two-class runs show the
    softmax as class probabilities (axes [0, 1], decision lines at 0.5); more classes as a UMAP."""
    import umap
    patients = sorted(labels)
    L = _read_layers(layers_dir, patients)
    lab = np.asarray([labels[p] for p in patients])
    groups = [c for c in classes if c in set(lab)]
    cmap = plt.get_cmap("tab10")
    colors = {g: cmap(i % 10) for i, g in enumerate(groups)}
    panels = [(title, L[name].values.astype(float)) for name, title in UMAP_LAYERS if name in L]
    if "class" in L:
        panels.append(("softmax(ret_class)", _softmax(L["class"].values.astype(float))))
    fig, axes = plt.subplots(5, 2, figsize=(12, 24), constrained_layout=True)
    axes = axes.flatten()
    nn = max(2, min(n_neighbors, len(patients) - 1))
    for ax, (title, X) in zip(axes, panels):
        ok = np.isfinite(X).all(axis=1)
        is_prob = title.startswith("softmax") and X.shape[1] == 2
        try:
            if X.shape[1] > 2:
                emb = np.full((len(X), 2), np.nan)
                emb[ok] = umap.UMAP(n_neighbors=nn, min_dist=0.1, n_components=2, metric="euclidean",
                                    random_state=seed).fit_transform(X[ok])
                ax.set_title(f"{title} (UMAP)")
                ax.set_xlabel("UMAP 1")
                ax.set_ylabel("UMAP 2")
            else:
                emb = X
                ax.set_title(title)
            for g in groups:
                i = lab == g
                ax.scatter(emb[i, 0], emb[i, 1], label=g, color=colors[g], alpha=0.75, clip_on=not is_prob)
            if is_prob:
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_aspect("equal")
                ax.axvline(0.5, color="black", linewidth=0.8, linestyle="--", zorder=0)
                ax.axhline(0.5, color="black", linewidth=0.8, linestyle="--", zorder=0)
                ax.set_xlabel(f"P({classes[0]})")
                ax.set_ylabel(f"P({classes[1]})")
            ax.legend(fontsize=8)
        except Exception as exc:
            ax.text(0.5, 0.5, f"Error: {exc}", ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
        ax.grid(False)
    for ax in axes[len(panels):]:
        ax.remove()
    fig.suptitle("FLOREN patient embeddings (view-averaged layers)", fontsize=12)
    fig.savefig(output_pdf, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    return output_pdf


def plot_confusion_matrix(layers_dir, labels, classes, output_pdf):
    """FLOREN_confusion_matrix.pdf: true vs predicted class (argmax of the view-averaged class layer).
    Returns F1 (macro, micro, weighted), ROC-AUC and the matrix."""
    from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
    patients = sorted(labels)
    Z = _read_layers(layers_dir, patients)["class"].values.astype(float)
    P = _softmax(Z)
    y_true = np.asarray([classes.index(str(labels[p])) for p in patients])
    y_pred = P.argmax(axis=1)
    k = list(range(len(classes)))
    try:
        auc = (roc_auc_score(y_true, P[:, 1]) if len(classes) == 2
               else roc_auc_score(y_true, P, multi_class="ovr", labels=k))
    except ValueError:
        auc = np.nan
    m = dict(f1_macro=f1_score(y_true, y_pred, average="macro"), f1_micro=f1_score(y_true, y_pred, average="micro"),
             f1_weighted=f1_score(y_true, y_pred, average="weighted"), roc_auc=auc,
             confusion_matrix=confusion_matrix(y_true, y_pred, labels=k))
    n = len(classes)
    fig, ax = plt.subplots(figsize=(1.2 * n + 3, 1.2 * n + 2.4))
    ConfusionMatrixDisplay(m["confusion_matrix"], display_labels=classes).plot(cmap="Blues", values_format="d", ax=ax,
                                                                               colorbar=False)
    ax.set_xticks(k)
    ax.set_xticklabels(classes, rotation=45 if n > 2 else 0, ha="right" if n > 2 else "center")
    ax.set_yticks(k)
    ax.set_yticklabels(classes)
    ax.set_title(f"FLOREN confusion matrix: {' vs '.join(classes)}\nF1 macro {m['f1_macro']:.2f} · "
                 f"F1 weighted {m['f1_weighted']:.2f} · ROC-AUC {m['roc_auc']:.2f}", fontsize=10)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(output_pdf, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    return m


def model_overview(result_dir, labels, classes, out_dir=None, layers_dir=None, loss_csv=None):
    """FLOREN_training.pdf, FLOREN_umap.pdf and FLOREN_confusion_matrix.pdf in out_dir
    (default <result_dir>/plots_att). labels: {patient: class name}; classes: class names in output order."""
    out_dir = out_dir or os.path.join(result_dir, "plots_att")
    layers_dir = layers_dir or os.path.join(result_dir, "floren_patient_embeddings", "layers")
    os.makedirs(out_dir, exist_ok=True)
    labels = {str(p): str(l) for p, l in labels.items()}
    classes = [str(c) for c in classes]
    loss_csv = loss_csv or find_loss_csv(result_dir)
    if loss_csv and os.path.isfile(loss_csv):
        plot_training_loss(loss_csv, os.path.join(out_dir, "FLOREN_training.pdf"))
    else:
        print(f"  model overview: no loss CSV in {result_dir}/loss, FLOREN_training.pdf skipped")
    if not os.path.isfile(os.path.join(layers_dir, "layer_class.csv")):
        print(f"  model overview: no patient layers in {layers_dir}, UMAP / confusion matrix skipped")
        return None
    plot_patient_umaps(layers_dir, labels, classes, os.path.join(out_dir, "FLOREN_umap.pdf"))
    m = plot_confusion_matrix(layers_dir, labels, classes, os.path.join(out_dir, "FLOREN_confusion_matrix.pdf"))
    print(f"  model overview -> {out_dir}: F1 macro {m['f1_macro']:.3f}, ROC-AUC {m['roc_auc']:.3f}", flush=True)
    return m

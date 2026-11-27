"""
FLOREN attention x gradient readouts  ->  <result_dir>/plots_att/      (binary or multiclass runs)

Runs at the end of floren_training.py (--plots_att true, default) and can be run alone on a finished run:
  python src/floren_att.py --result_dir <run> --adata_path <h5ad> --patient_id <col> --metadata_group <col> \
      --celltype_cols <col1,col2> [--reference <control class>] [--views 50] [--threads 8] [--plots_only]
Finished patients are skipped, so a rerun resumes; --plots_only rebuilds the summaries and figures from the scores.

Readouts (one forward pass per patient on the full graph, one backward pass per target):
  node score  = h_L . dT/dh_L    gradient x input of the final node embedding (the mean read-out input; sums to ~T)
  attgrad_e   = sum over layers and heads of alpha_e * dT/dalpha_e, per edge e = j -> i
  B           = (mean over target patients - mean over reference patients) / 2  (a shift shared by all cancels)

Targets T (the model's own logits z):
  2 classes  T = z_target - z_reference (reference = --reference, else a control-like class name)  -> plots_att/
  K classes  T_c = z_c - mean_k(z_k) for every class c (one-vs-rest; reference = the other K-1 classes)
                                                                                           -> plots_att/<class c>/
Written per target folder:
  scores/<patient>_node_score.csv         node, name, type, <celltype cols>, node_score, attgrad_in, attgrad_out
  scores/<patient>_gene_ct_sig_<col>.csv  genes x cell types: mean attgrad of gene -> cell edges (senders)
  scores/gene_embeddings_by_group.npz     mean final gene embeddings of target ("disease") / reference ("healthy")
  explain_summary.csv                     T on the full graph and averaged over training-like views, per patient
  <col>/cells_ranking.pdf/.csv            B of the per-patient mean / sum node score per cell type
  <col>/gene_signature_10.pdf/.csv        B of senders attgrad: overall + the top-3 cell types by B
  gene_embedding_shift.pdf/.csv           ||mean target h_L - mean reference h_L|| per gene
  README.txt                              target, reference group and n per group
Model overview (downstream.model_overview, once per run in plots_att/):
  FLOREN_training.pdf                     loss curves
  FLOREN_umap.pdf                         UMAP of every patient embedding layer (view-averaged), coloured by class
  FLOREN_confusion_matrix.pdf             true vs predicted class (view-averaged class layer), F1 and ROC-AUC
CSV column names keep the binary convention: disease_* = target class, healthy_* = reference group ("rest" in the
multiclass folders).
Shared: plots_att/_cache/<patient>.npz (logits + final gene embeddings; resume + summaries),
        plots_att/explain_summary_all.csv (logits of every class, full graph and views).
"""
import argparse
import os
import shutil
import sys
import textwrap
import time
import warnings

import numpy as np
import pandas as pd
import torch

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from floren_explain import set_keep_att, uniform_view_sampler                              # noqa: E402
from floren_posthoc import find_model, build_model, load_full_job, torch_load, label_table  # noqa: E402

RED, BLUE = "#d1495b", "#4a7fb5"
CONTROL_NAMES = ("healthy", "control", "controls", "ctrl", "hd", "hc", "normal", "pt", "non-disease", "none")


################################################################
#
# TARGETS
#
################################################################

def default_reference(class_names):
    """Control-like class of a binary run (HD, Healthy, Control, normal, PT, ...); else class code 0."""
    for c in class_names:
        if c.strip().lower() in CONTROL_NAMES:
            return c
    print(f"  WARNING: no control-like class in {class_names}; reference = {class_names[0]} "
          "(set --reference / --att_reference)", flush=True)
    return class_names[0]


def make_targets(class_names, reference=None):
    """[{name, ref, w, dir}] - logit contrasts to explain and their output sub-folder."""
    K = len(class_names)
    if K == 2:
        reference = reference if reference is not None else default_reference(class_names)
        assert reference in class_names, f"reference must be one of {class_names}"
        dis = [c for c in class_names if c != reference][0]
        w = torch.zeros(2)
        w[class_names.index(dis)], w[class_names.index(reference)] = 1.0, -1.0
        return [dict(name=dis, ref=reference, w=w, dir="")]
    eye = torch.eye(K)
    return [dict(name=c, ref="rest", w=eye[k] - 1.0 / K, dir=c) for k, c in enumerate(class_names)]


def in_ref(labels, t):
    labels = np.asarray(labels)
    return labels == t["ref"] if t["ref"] != "rest" else labels != t["name"]


################################################################
#
# EXTRACTION
#
################################################################

def explain_full(model, graph, ws):
    """One clean full-graph pass; per target: per-edge attgrad and gradient x input of the final embeddings."""
    nf, nt, et, ei, ety = graph
    with torch.enable_grad():
        h = torch.zeros(nf.size(0), model.n_hid, device=nf.device)
        for t_id in range(model.num_types):
            idx = nt == t_id
            if idx.any():
                h[idx] = model.adapt_ws[t_id](nf[idx])
        for gc in model.gcs:
            h = gc(h, nt, ei, ety, et)
        atts = [gc.base_conv.att for gc in model.gcs]
        z = model.mlp(h.mean(0, keepdim=True))[0].view(-1)
        out = []
        for k, w in enumerate(ws):
            grads = torch.autograd.grad((z * w.to(z.device)).sum(), atts + [h], retain_graph=k < len(ws) - 1)
            ag = sum((a * g).sum(dim=(1, 2)) for a, g in zip(atts, grads[:-1])).detach().double().cpu().numpy()
            gxi = (h * grads[-1]).sum(1).detach().double().cpu().numpy()
            out.append((ag, gxi))
    return z.detach().cpu(), out, h.detach().float().cpu().numpy()


def view_logits(model, graph, n_pairs, seed, rate=0.1):
    """Logits averaged over n_pairs training-like view pairs (uniform node dropping)."""
    torch.manual_seed(seed)
    sample = uniform_view_sampler(rate, rate)
    zs = []
    with torch.no_grad():
        for _ in range(n_pairs):
            v1, _ = sample(graph)
            v2, _ = sample(graph)
            u = (model.forward_one(*v1)[0].mean(0, keepdim=True) + model.forward_one(*v2)[0].mean(0, keepdim=True)) / 2
            zs.append(model.mlp(u)[0].view(-1))
    return torch.stack(zs).mean(0).cpu()


class Att:
    """Settings of one plots_att build (paths, columns, views)."""

    def __init__(self, result_dir, patient_id, metadata_group, celltype_cols, views=50, job_cache_dir=None,
                 adata_path="", reference=None, title=None):
        self.result_dir = result_dir
        self.out = os.path.join(result_dir, "plots_att")
        self.job_cache_dir = job_cache_dir or os.path.join(result_dir, "job_cache")
        self.patient_id, self.metadata_group = patient_id, metadata_group
        self.cols = list(celltype_cols or [])
        self.views, self.adata_path, self.reference = views, adata_path, reference
        parts = os.path.normpath(result_dir).split(os.sep)
        self.title = title or ("/".join(parts[-4:-1]) if len(parts) >= 4 else result_dir)

    def tdir(self, t, *sub):
        return os.path.join(self.out, t["dir"], *sub) if t["dir"] else os.path.join(self.out, *sub)


def extract(a, obs, genes, class_names, codes, targets, model=None, device=torch.device("cpu"), limit=0):
    cache = os.path.join(a.out, "_cache")
    os.makedirs(cache, exist_ok=True)
    for t in targets:
        os.makedirs(a.tdir(t, "scores"), exist_ok=True)
    if model is None:
        state = torch_load(find_model(a.result_dir)[0])
        model, arch = build_model(state["model"] if "model" in state else state, device)
        assert len(class_names) == arch["n_labels"], (class_names, arch["n_labels"])
    assert set_keep_att(model), "plots_att needs an HGT model (--layer_type hgt)"
    model.eval()
    ws = [t["w"] for t in targets]

    pid = obs[a.patient_id].astype(str).values
    patients = sorted(p for p in np.unique(pid) if os.path.isfile(os.path.join(a.job_cache_dir, f"{p}.pt")))
    missing = sorted(set(np.unique(pid)) - set(patients))
    assert not missing, f"patients without a job_cache file: {missing[:5]}"
    G = len(genes)
    for i, p in enumerate(patients[:limit] if limit else patients):
        cf = os.path.join(cache, f"{p}.npz")
        if os.path.isfile(cf) and all(os.path.isfile(os.path.join(a.tdir(t, "scores"), f"{p}_node_score.csv"))
                                      for t in targets):
            continue
        t0 = time.time()
        graph, og_g, og_c, _ = load_full_job(os.path.join(a.job_cache_dir, f"{p}.pt"), device)
        mask = pid == p
        cells = obs.index[mask].astype(str).values
        assert len(og_c) == len(cells) and int(og_g.max()) < G, f"{p}: job does not match the AnnData"
        z, res, h = explain_full(model, graph, ws)
        zv = view_logits(model, graph, a.views, seed=i)
        n_g = len(og_g)
        src, dst = graph[3].cpu().numpy()
        nn_ = h.shape[0]
        base = pd.DataFrame({"node": np.r_[og_g, G + og_c],
                             "name": np.r_[np.asarray(genes)[og_g], cells[og_c]],
                             "type": ["gene"] * n_g + ["cell"] * len(og_c)})
        for col in a.cols:
            base[col] = np.r_[[""] * n_g, obs[col].astype(str).values[mask][og_c]]
        m = (src < n_g) & (dst >= n_g)                       # senders: gene -> cell edges
        g_name = np.asarray(genes)[og_g[src[m]]]
        cts = {col: obs[col].astype(str).values[mask][og_c[dst[m] - n_g]] for col in a.cols}
        for t, (ag, gxi) in zip(targets, res):
            sdir = a.tdir(t, "scores")
            node = base.copy()
            node["node_score"] = gxi
            node["attgrad_in"] = np.bincount(dst, ag, nn_)
            node["attgrad_out"] = np.bincount(src, ag, nn_)
            node.to_csv(os.path.join(sdir, f"{p}_node_score.csv"), index=False, float_format="%.6g")
            if not m.any():          # graph without gene -> cell edges (e.g. TF runs): no sender signature
                continue
            for col in a.cols:
                sig = (pd.DataFrame({"gene": g_name, "ct": cts[col], "v": ag[m]}).groupby(["gene", "ct"])["v"].mean()
                       .unstack("ct").reindex(index=genes, columns=sorted(obs[col].astype(str).unique())))
                sig.to_csv(os.path.join(sdir, f"{p}_gene_ct_sig_{col}.csv"), float_format="%.6g")
        e = np.full((G, h.shape[1]), np.nan, dtype=np.float32)
        e[og_g] = h[:n_g]
        np.savez_compressed(cf, z=z.numpy(), zv=zv.numpy(), h_genes=e, label=class_names[int(codes[p])])
        Ts = " ".join(f"T[{t['name']}]={float((z * t['w']).sum()):+.2f}" for t in targets)
        print(f"  plots_att [{i + 1}/{len(patients)}] {p} ({class_names[int(codes[p])]}) {Ts} "
              f"({time.time() - t0:.1f}s)", flush=True)
        del graph
    return model


def summaries(a, genes, class_names, codes, targets):
    """explain_summary.csv + gene_embeddings_by_group.npz per target, from the per-patient caches."""
    cache = os.path.join(a.out, "_cache")
    patients = sorted(codes)
    Z, ZV, lab, H = [], [], [], {}
    for p in patients:
        d = np.load(os.path.join(cache, f"{p}.npz"))
        Z.append(d["z"]); ZV.append(d["zv"]); lab.append(str(d["label"]))
        H[p] = d["h_genes"]
    Z, ZV, lab = np.stack(Z), np.stack(ZV), np.asarray(lab)
    allz = pd.DataFrame({"patient": patients, "label": lab,
                         "pred_full": np.asarray(class_names)[Z.argmax(1)],
                         "pred_views": np.asarray(class_names)[ZV.argmax(1)]})
    for k, c in enumerate(class_names):
        allz[f"z_full_{c}"], allz[f"z_views_{c}"] = Z[:, k], ZV[:, k]
    allz.to_csv(os.path.join(a.out, "explain_summary_all.csv"), index=False)
    out = {}
    for t in targets:
        w = t["w"].numpy()
        s = pd.DataFrame({"patient": patients, "label": lab, "T_full": Z @ w, "pred_full": allz.pred_full,
                          "T_views": ZV @ w, "pred_views": allz.pred_views})
        s.to_csv(a.tdir(t, "explain_summary.csv"), index=False)
        is_t, is_r = lab == t["name"], in_ref(lab, t)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dm = np.nanmean(np.stack([H[p] for p, f in zip(patients, is_t) if f]), 0)
            hm = np.nanmean(np.stack([H[p] for p, f in zip(patients, is_r) if f]), 0)
        np.savez_compressed(a.tdir(t, "scores", "gene_embeddings_by_group.npz"), genes=np.asarray(genes),
                            disease=dm, healthy=hm, n_disease=int(is_t.sum()), n_healthy=int(is_r.sum()))
        ref_desc = t["ref"] if t["ref"] != "rest" else "rest = " + " + ".join(c for c in class_names if c != t["name"])
        T_desc = (f"T = z_{t['name']} - z_{t['ref']}" if t["ref"] != "rest"
                  else f"T = z_{t['name']} - mean(z over the {len(class_names)} classes)")
        with open(a.tdir(t, "README.txt"), "w", encoding="utf-8") as fh:
            fh.write(f"run: {a.result_dir}\nh5ad: {a.adata_path}\npatients: {a.patient_id}, labels: {a.metadata_group}\n"
                     f"target class: {t['name']}  (n = {int(is_t.sum())})\nreference group: {ref_desc}  "
                     f"(n = {int(is_r.sum())})\n{T_desc}; > 0 pushes towards {t['name']}\n"
                     "B = (mean target - mean reference) / 2\n"
                     "CSV columns keep the binary names: disease_* = target class, healthy_* = reference group\n")
        out[t["name"]] = s
        print(f"  plots_att {t['name']}: accuracy (views) {(s.pred_views == s.label).mean():.0%}, full vs views "
              f"agreement {(s.pred_full == s.pred_views).mean():.0%}, r(T) {np.corrcoef(s.T_full, s.T_views)[0, 1]:.3f}",
              flush=True)
    return out


################################################################
#
# PLOTS  (target / reference; binary runs: disease / control)
#
################################################################

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def run_header(t, s):
    acc = (s.pred_views == s.label).mean()
    it, ir = s.label == t["name"], in_ref(s.label, t)
    return (acc, f"model accuracy {acc:.0%} (view-averaged, all classes)   |   full-graph vs views agreement "
                 f"{(s.pred_full == s.pred_views).mean():.0%}   |   mean T: {t['name']} {s.loc[it, 'T_full'].mean():+.2f}, "
                 f"{t['ref']} {s.loc[ir, 'T_full'].mean():+.2f}   |   n = {it.sum()} {t['name']}, {ir.sum()} {t['ref']}")


def t_desc(t):
    return f"T = z_{t['name']} − z_{t['ref']}" if t["ref"] != "rest" else f"T = z_{t['name']} − mean(z)"


def plot_cells(a, t, col, s):
    plt = _plt()
    from matplotlib.backends.backend_pdf import PdfPages
    sdir = a.tdir(t, "scores")
    lab = s.set_index("patient")["label"]
    cm, cs = {}, {}
    for p in lab.index:
        n = pd.read_csv(os.path.join(sdir, f"{p}_node_score.csv"), keep_default_na=False,
                        usecols=["type", col, "node_score"])
        c = n[n["type"] == "cell"]
        cm[p], cs[p] = c.groupby(col)["node_score"].mean(), c.groupby(col)["node_score"].sum()
    acc, head2 = run_header(t, s)
    pdir = a.tdir(t, col)
    os.makedirs(pdir, exist_ok=True)
    tg, rf = t["name"], t["ref"]

    def bars(ax, cts, val, se, color, right=False):
        y = np.arange(len(cts))[::-1]
        v = val[cts].values
        c = color if isinstance(color, str) else [color[0] if x >= 0 else color[1] for x in v]
        ax.barh(y, v, xerr=se[cts].values, color=c, alpha=0.8, height=0.7,
                error_kw=dict(lw=0.8, ecolor="0.25", capsize=1.5))
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(cts, fontsize=8)
        if right:
            ax.yaxis.tick_right()
        ax.set_ylim(-0.6, len(cts) - 0.4)
        ax.grid(axis="x", lw=0.3, alpha=0.5)

    tables = []
    with PdfPages(os.path.join(pdir, "cells_ranking.pdf")) as pdf:
        for D, what in ((pd.DataFrame(cm).T, "mean"), (pd.DataFrame(cs).T, "sum")):
            l = lab.reindex(D.index)
            dis, hea = D[(l == tg).values], D[in_ref(l.values, t)]
            st = pd.DataFrame({"disease_mean": dis.mean(), "disease_se": dis.sem(),
                               "healthy_mean": hea.mean(), "healthy_se": hea.sem(),
                               "n_disease_patients": dis.notna().sum(), "n_healthy_patients": hea.notna().sum()})
            st["B"] = (st.disease_mean - st.healthy_mean) / 2
            st["B_se"] = 0.5 * np.sqrt(st.disease_se ** 2 + st.healthy_se ** 2)
            st["B_over_se"] = st.B / st.B_se
            st = st.sort_values("B", ascending=False)
            st.insert(0, "aggregation", what)
            st.insert(1, "rank_B", np.arange(1, len(st) + 1))
            tables.append(st)
            by_B = list(st.index)
            by_d = list(st.sort_values("disease_mean", ascending=False).index)
            fig, ax = plt.subplots(1, 4, figsize=(22, 0.42 * len(by_B) + 3.2), gridspec_kw=dict(wspace=0.75))
            bars(ax[0], by_B, st.B, st.B_se, (RED, BLUE))
            ax[0].set_title(f"1  B = ({tg} − {rf}) / 2, ranked by B", fontsize=9)
            ax[0].set_xlabel(f"B of per-patient {what}  (> 0: more towards {tg} in {tg} patients)", fontsize=8)
            bars(ax[1], by_d, st.disease_mean, st.disease_se, RED)
            ax[1].set_title(f"2  {tg} patients only, ranked by their mean", fontsize=9)
            ax[1].set_xlabel(f"{tg}-patient mean of per-patient {what}", fontsize=8)
            m = np.nanmax(np.abs(np.r_[st.disease_mean + st.disease_se.fillna(0), st.disease_mean - st.disease_se.fillna(0),
                                       st.healthy_mean + st.healthy_se.fillna(0), st.healthy_mean - st.healthy_se.fillna(0)])) * 1.08
            e = max(0.04 * m, np.nanmax(st.healthy_mean + st.healthy_se.fillna(0)) * 1.08,
                    -np.nanmin(st.disease_mean - st.disease_se.fillna(0)) * 1.08)
            bars(ax[2], by_B, st.healthy_mean, st.healthy_se, BLUE)
            ax[2].set_xlim(-m, e)
            ax[2].set_title(f"3  {rf} patients only (B order)   ← towards {rf}", fontsize=9)
            ax[2].set_xlabel(f"{rf}-patient mean of per-patient {what}", fontsize=8)
            bars(ax[3], by_B, st.disease_mean, st.disease_se, RED, right=True)
            ax[3].set_xlim(-e, m)
            ax[3].set_title(f"4  {tg} patients only (B order)   towards {tg} →", fontsize=9)
            ax[3].set_xlabel(f"{tg}-patient mean of per-patient {what}", fontsize=8)
            fig.suptitle(f"{a.title}  ·  {col}\nCell-type ranking towards {tg} — per-patient {what} of the node "
                         f"score h_L · ∂T/∂h_L over each type's cells   ({t_desc(t)}; > 0 pushes "
                         f"towards {tg})\n{head2}   |   panels 3 + 4: B = (bar 4 − bar 3) / 2",
                         fontsize=9.5, y=0.995)
            if acc < 0.7:
                fig.text(0.5, 0.5, f"MODEL ACCURACY {acc:.0%}\ninterpret with caution", ha="center", va="center",
                         fontsize=26, color="#a4161a", alpha=0.3, fontweight="bold", rotation=12)
            fig.subplots_adjust(top=1 - 1.15 / fig.get_figheight(), bottom=0.9 / fig.get_figheight(),
                                left=0.11, right=0.89)
            pdf.savefig(fig)
            plt.close(fig)
    out = pd.concat(tables)
    out.index.name = col
    out.to_csv(os.path.join(pdir, "cells_ranking.csv"))
    return tables[0]


def plot_genes(a, t, col, s, top_cts, top_n=10):
    plt = _plt()
    from matplotlib.backends.backend_pdf import PdfPages
    sdir = a.tdir(t, "scores")
    lab = s.set_index("patient")["label"]
    pdir = a.tdir(t, col)
    if not all(os.path.isfile(os.path.join(sdir, f"{p}_gene_ct_sig_{col}.csv")) for p in lab.index):
        with open(os.path.join(pdir, f"gene_signature_{top_n}_NOT_AVAILABLE.txt"), "w", encoding="utf-8") as fh:
            fh.write("The patient graphs of this run have no gene -> cell edges (only self-loops), so the sender\n"
                     "attgrad signature cannot be computed. Cell node scores and the gene embedding shift are valid.\n")
        print(f"  plots_att {t['name']} {col}: no gene -> cell edges, gene signature skipped", flush=True)
        return
    sig = {p: pd.read_csv(os.path.join(sdir, f"{p}_gene_ct_sig_{col}.csv"), index_col=0) for p in lab.index}
    ref = next(iter(sig.values()))
    tg, rf = t["name"], t["ref"]
    is_t = pd.Series(lab.values == tg, index=lab.index)
    is_r = pd.Series(in_ref(lab.values, t), index=lab.index)

    def grp(sel):
        arr = np.stack([sig[p].values for p in lab.index if sel[p]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return pd.DataFrame(np.nanmean(arr, 0), index=ref.index, columns=ref.columns)
    dm, hm = grp(is_t), grp(is_r)
    B = (dm - hm) / 2
    out = pd.DataFrame({"B_overall": B.mean(axis=1), "disease_overall": dm.mean(axis=1),
                        "healthy_overall": hm.mean(axis=1)})
    for ct in B.columns:
        out[f"B_{ct}"] = B[ct]
    out.sort_values("B_overall", ascending=False).to_csv(os.path.join(pdir, f"gene_signature_{top_n}.csv"))
    cts = list(B.columns)
    cmap = plt.get_cmap("tab20")
    ct_col = {ct: cmap(k % 20) for k, ct in enumerate(cts)}
    _, head2 = run_header(t, s)

    def page(pdf, score, ds, hs, dots, sub):
        sc = score.dropna().sort_values()
        neg, pos = sc.head(top_n), sc.tail(top_n)[::-1]
        fig, axes = plt.subplots(1, 2, figsize=(13, 0.4 * top_n + 3.0))
        for ax, gs, colr, side in ((axes[0], neg.index, "#9ecae1", f"towards {rf}"),
                                   (axes[1], pos.index, "#fcae91", f"towards {tg}")):
            y = np.arange(len(gs))[::-1]
            ax.barh(y, sc[gs], color=colr, edgecolor="0.4", lw=0.5, label="B (bar)")
            if dots:
                for ct in cts:
                    ax.scatter(B.loc[gs, ct], y, s=12, color=ct_col[ct], lw=0, alpha=0.9, label=ct, zorder=3)
            ax.scatter(ds[gs], y + 0.22, marker="|", s=70, color=RED, zorder=4, label=f"{tg}-patient mean")
            ax.scatter(hs[gs], y - 0.22, marker="|", s=70, color=BLUE, zorder=4, label=f"{rf}-patient mean")
            ax.axvline(0, color="k", lw=0.8)
            ax.set_yticks(y)
            ax.set_yticklabels(gs, fontsize=8)
            ax.set_title(f"Top {top_n} {side}", fontsize=9)
            ax.set_xlabel(f"B = ({tg} − {rf})/2 of mean attgrad over gene → cell edges")
        axes[1].legend(fontsize=6, loc="lower right", ncol=2)
        fig.suptitle(f"{a.title}  ·  {col}\nGene signature towards {tg} ({t_desc(t)}) — {sub}\n{head2}\n"
                     "S5 simulation benchmark: this readout (senders) reached ~1.2–2.3× random for cell-type DE genes; "
                     "treat it as genes whose messages shape the cells the model uses, not as a DE list", fontsize=8.5)
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        pdf.savefig(fig)
        plt.close(fig)

    with PdfPages(os.path.join(pdir, f"gene_signature_{top_n}.pdf")) as pdf:
        page(pdf, B.mean(axis=1), dm.mean(axis=1), hm.mean(axis=1), True, "overall (mean over cell types)")
        for ct in top_cts:
            page(pdf, B[ct], dm[ct], hm[ct], False,
                 f"gene → {ct} edges only (cell type ranked #{top_cts.index(ct) + 1} by B)")


def plot_embedding_shift(a, t, s, top_n=20):
    plt = _plt()
    from matplotlib.backends.backend_pdf import PdfPages
    from statsmodels.stats.multitest import multipletests
    z = np.load(a.tdir(t, "scores", "gene_embeddings_by_group.npz"))
    d = pd.Series(np.linalg.norm(z["disease"] - z["healthy"], axis=1), index=z["genes"]).dropna()
    d = d.sort_values(ascending=False)
    n = len(d)
    top_n = min(top_n, n)
    p = (np.arange(1, n + 1) + 1) / (n + 1)                   # rank-based, as downstream.run_differential_gene_expression
    res = pd.DataFrame({"distance": d.values, "pval": p, "padj": multipletests(p, method="fdr_bh")[1]}, index=d.index)
    res.index.name = "gene"
    res.to_csv(a.tdir(t, "gene_embedding_shift.csv"))
    _, head2 = run_header(t, s)
    top = res.head(top_n)
    with PdfPages(a.tdir(t, "gene_embedding_shift.pdf")) as pdf:
        fig, ax = plt.subplots(figsize=(12, 0.32 * top_n + 3.2))
        y = np.arange(top_n)[::-1]
        ax.barh(y, top.distance, color="#7f7f7f", alpha=0.85)
        ax.axvline(res.distance.median(), color="k", ls=(0, (4, 3)), lw=0.8, label="median over all genes")
        ax.set_yticks(y)
        ax.set_yticklabels(top.index, fontsize=8)
        ax.set_xlabel(f"‖mean final gene embedding ({t['name']}) − mean ({t['ref']})‖")
        ax.legend(fontsize=7, loc="lower right")
        txt = (f"{a.title}\nGene embedding shift between {t['name']} and {t['ref']} patients — top {top_n} of {n} "
               f"genes (unsigned: magnitude of change, not direction)\n{head2}\nS5 simulation benchmark: the most "
               "stable FLOREN gene readout (~1.6–2.0× random for cell-type DE genes)")
        fig.suptitle("\n".join(textwrap.fill(x, 150) for x in txt.split("\n")), fontsize=8.5)
        fig.tight_layout(rect=(0, 0, 1, 0.82))
        pdf.savefig(fig)
        plt.close(fig)


################################################################
#
# ENTRY POINTS
#
################################################################

def run_plots_att(result_dir, obs, genes, patient_id, metadata_group, celltype_cols=None, reference=None,
                  views=50, job_cache_dir=None, model=None, device=torch.device("cpu"), plots_only=False,
                  adata_path="", title=None, limit=0, overwrite=False):
    """Build <result_dir>/plots_att/. obs: cells x columns (patient_id, metadata_group, celltype_cols) in the AnnData
    order used for training; genes: var names. model: the trained GNN (else the run's best model is loaded).
    overwrite: recompute every patient (training does this: a new model makes earlier scores stale); otherwise
    patients already scored are skipped, so an interrupted build resumes."""
    cols = [c for c in (celltype_cols or []) if c]
    obs = obs[[patient_id, metadata_group] + [c for c in cols if c not in (patient_id, metadata_group)]].copy()
    genes = list(map(str, genes))
    class_names, codes = label_table(obs, patient_id, metadata_group)
    targets = make_targets(class_names, reference)
    a = Att(result_dir, patient_id, metadata_group, cols, views, job_cache_dir, adata_path, reference, title)
    print(f"plots_att: classes {class_names}; targets " +
          ", ".join(f"{t['name']} vs {t['ref']} -> plots_att/{t['dir']}" for t in targets), flush=True)
    if not cols:
        print("  plots_att: no cell-type column given: per-cell-type rankings and gene signatures are skipped",
              flush=True)
    if not plots_only:
        if overwrite:            # the per-patient caches mark finished patients: clear them to start over
            shutil.rmtree(os.path.join(a.out, "_cache"), ignore_errors=True)
        extract(a, obs, genes, class_names, codes, targets, model=model, device=device, limit=limit)
    if limit:
        print("  plots_att test run (limit): no summaries or plots", flush=True)
        return
    sums = summaries(a, genes, class_names, codes, targets)
    for t in targets:
        s = sums[t["name"]]
        for col in cols:
            st = plot_cells(a, t, col, s)
            plot_genes(a, t, col, s, list(st.index[:3]))
        plot_embedding_shift(a, t, s)
    # model overview: FLOREN_training.pdf, FLOREN_umap.pdf, FLOREN_confusion_matrix.pdf (downstream.py)
    import downstream
    downstream.model_overview(result_dir, {p: class_names[int(c)] for p, c in codes.items()}, class_names,
                              out_dir=a.out)
    print(f"plots_att done -> {a.out}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="FLOREN attention x gradient readouts -> <result_dir>/plots_att/")
    ap.add_argument("--result_dir", required=True, help="training --result_dir (model/, job_cache/)")
    ap.add_argument("--adata_path", required=True, help="the AnnData used for training")
    ap.add_argument("--patient_id", required=True)
    ap.add_argument("--metadata_group", required=True)
    ap.add_argument("--celltype_cols", default="", help="comma-separated obs columns (rankings per column)")
    ap.add_argument("--reference", default=None, help="control class of a binary run (default: control-like name)")
    ap.add_argument("--views", type=int, default=50, help="view pairs for the view-averaged logits")
    ap.add_argument("--job_cache_dir", default=None, help="default <result_dir>/job_cache")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--plots_only", action="store_true", help="summaries + figures from existing scores")
    ap.add_argument("--limit", type=int, default=0, help="test: extract only the first N patients, no plots")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    import anndata as ad
    cols = [c.strip() for c in args.celltype_cols.split(",") if c.strip()]
    ann = ad.read_h5ad(args.adata_path, backed="r")
    obs = ann.obs[list(dict.fromkeys([args.patient_id, args.metadata_group] + cols))].copy()
    genes = list(map(str, ann.var_names))
    ann.file.close()
    run_plots_att(args.result_dir, obs, genes, args.patient_id, args.metadata_group, cols, args.reference,
                  args.views, args.job_cache_dir, device=torch.device(args.device), plots_only=args.plots_only,
                  adata_path=args.adata_path, limit=args.limit)


if __name__ == "__main__":
    main()

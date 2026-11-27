"""
FLOREN post-hoc: explanations, visualization and downstream analysis for runs
trained with an earlier FLOREN version — no retraining.

Earlier versions saved |pre-softmax attention| (averaged with a feature-shuffled
pass) and exported cell/gene rows in a shuffled order. This script reloads each
run's trained model and cached graphs, writes the signed explanations exactly as
floren_training.py now does (floren_explanations/), re-exports node embeddings
in the original adata order, and then draws the model overview (downstream.model_overview) and the
downstream analyses 4a-4h on them.

Needed from every finished run (<result_dir>):
  model/<data_name>_epoch_<E>_n_hid_<H>_nheads_<K>_lr_01_n_batch<B>
                                  best model (found automatically; --model_path to override)
  job_cache/<patient>.pt          cached graphs; both cache formats are supported:
                                    - [full job]                 (node-dropping training)
                                    - [full job, view 1, view 2] (older sub_sample training)
  loss/                           only for the visualization step
plus an .h5ad with the patients' cells in training order (cell types, labels).
The architecture (n_hid, heads, layers, ...) is read from the saved weights;
data_name/epochs/n_batch from the model name. When the h5ad holds a different
gene set than the graph (e.g. TF activities vs. the training genes), the gene
names are taken from the run's own legacy files (or --gene_names_csv).

Written to --out_dir (default <result_dir>; files of the finished run are never
modified, unless --overwrite_patient_embeddings with out_dir == result_dir,
which first backs them up):
  floren_explanations/                          signed explanations (see floren_explain.py)
  floren_gene_embeddings_ordered/, floren_cell_embeddings_ordered/
                                                node embeddings in the original adata order
  floren_patient_embeddings/                    view-averaged patient embeddings (out_dir != result_dir)
  <plots_dir>/                                  visualization + downstream figures; with several
                                                --celltype_col values, cell-type analyses go to
                                                <plots_dir>/<column>/
  posthoc_report.csv                            status / time / note of every step

One run:
  python src/floren_posthoc.py --result_dir runs/ds1 --adata_path data/ds1.h5ad \
      --patient_id patient_id --metadata_group disease --celltype_col cell_type

Many runs (one row per run; columns = any option without the leading "--",
values on the command line act as defaults for every row):
  python src/floren_posthoc.py --manifest runs.csv --device cuda

  runs.csv
  result_dir,adata_path,patient_id,metadata_group,celltype_col
  runs/ds1,data/ds1.h5ad,patient_id,disease,cell_type
  runs/ds2,data/ds2.h5ad,donor,condition,"cg_cov,ct_cov"
"""

import argparse
import contextlib
import gc
import glob
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SRC_DIR)
sys.path.insert(0, SRC_DIR)

from pyHGT.model import GNN                                          # noqa: E402
from floren_explain import (make_targets, describe_targets, set_keep_att,  # noqa: E402
                            explain_patient, write_classes, write_summary,
                            uniform_view_sampler, connectivity_view_sampler)

warnings.filterwarnings("ignore")

STEPS = ["explain", "embeddings", "visualization",
         "4a", "4b", "4c", "4d", "4e", "4f", "4g", "4h"]
MODEL_RE = re.compile(r"^(?:Final_)?(?P<data_name>.+)_epoch_(?P<epochs>\d+)_n_hid_(?P<n_hid>\d+)"
                      r"_nheads_(?P<n_heads>\d+)_lr_01_n_batch(?P<n_batch>\d+)$")
EMB_PARTS = ("ssl", "g32", "l32", "g64", "l64", "g128", "l128", "class")


#---------------------------------------------------------------
#
#                 ARGUMENTS
#
#---------------------------------------------------------------

def build_parser():
    ap = argparse.ArgumentParser(description="FLOREN post-hoc explanations + downstream for finished runs")
    ap.add_argument("--manifest", default=None,
                    help="CSV with one row per run; columns are option names (e.g. result_dir, adata_path)")
    # run
    ap.add_argument("--result_dir", default=None, help="Output folder of a finished FLOREN run")
    ap.add_argument("--adata_path", default=None, help="h5ad with the patients' cells in training order")
    ap.add_argument("--patient_id", default="patient_id",
                    help="adata.obs column with patient IDs (training --patient_id); 'a+b+c' builds the "
                         "id from several columns joined with '_'")
    ap.add_argument("--metadata_group", default="disease", help="adata.obs column with the labels (training --metadata_group)")
    ap.add_argument("--celltype_col", default=None,
                    help="adata.obs cell-type column(s), comma-separated; each gets its own "
                         "knockouts and cell-type analyses")
    ap.add_argument("--job_cache_dir", default=None, help="Defaults to <result_dir>/job_cache")
    ap.add_argument("--model_path", default=None, help="Defaults to the run's best model")
    ap.add_argument("--gene_names_csv", default=None,
                    help="Gene names of the graph in training order (first column). Default: the h5ad "
                         "var_names when they match the graph, else the run's legacy outputs")
    ap.add_argument("--split_csv", default=None,
                    help="Optional CSV with columns patient,split (train/val/test) for explain_summary.csv")
    ap.add_argument("--out_dir", default=None,
                    help="Where all new outputs go (default <result_dir>)")
    ap.add_argument("--plots_dir", default=None, help="Figures folder (default <out_dir>/plots)")
    # views (must match how the model was trained)
    ap.add_argument("--view_mode", default="auto", choices=["auto", "uniform", "connectivity"],
                    help="auto: 'connectivity' for [full, view, view] caches (older sub_sample training), "
                         "'uniform' for full-graph-only caches (node-dropping training)")
    ap.add_argument("--gene_rate", type=float, default=0.1, help="Training --gene_rate")
    ap.add_argument("--cell_rate", type=float, default=0.1, help="Training --cell_rate")
    ap.add_argument("--count_layer", default="logcounts",
                    help="adata layer used to build the graph (connectivity views only)")
    # explanations
    ap.add_argument("--explain_views", type=int, default=200)
    ap.add_argument("--explain_ko_views", type=int, default=50)
    ap.add_argument("--explain_full_graph", default="True")
    ap.add_argument("--explain_seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument("--full_graph_lock", default=None,
                    help="Lock-file path shared by parallel processes: only one of them runs the "
                         "memory-heavy full-graph explanation at a time")
    ap.add_argument("--overwrite_patient_embeddings", action="store_true",
                    help="With out_dir == result_dir: replace floren_patient_embeddings/ with the "
                         "view-averaged embeddings (the old folder is first copied to "
                         "floren_patient_embeddings_legacy/). With a separate out_dir they are "
                         "always written there")
    # what to run
    ap.add_argument("--steps", default=",".join(STEPS),
                    help=f"Comma-separated subset of: {','.join(STEPS)}")
    ap.add_argument("--skip_existing", action="store_true",
                    help="Resume: skip patients already explained and analyses whose explanations exist")
    ap.add_argument("--patients", default=None,
                    help="Only these patients (comma-separated) in the explain/embeddings steps")
    ap.add_argument("--shard", default=None,
                    help="k/n: only every n-th patient starting at k (0-based) in the explain/embeddings "
                         "steps, to split one run over parallel processes; finish with a run without "
                         "--shard and with --skip_existing to merge the summary")
    ap.add_argument("--reverse", action="store_true",
                    help="Process the (sharded) patients in reverse order: with --skip_existing, a second "
                         "worker on the same shard works from the other end")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    # downstream settings
    ap.add_argument("--reference_group", default=None, help="Reference label for 4c/4g with > 2 groups")
    ap.add_argument("--top_n_celltypes", type=int, default=15)
    ap.add_argument("--top_n_genes", type=int, default=20)
    ap.add_argument("--python", default=sys.executable, help="Python interpreter (kept for manifests)")
    return ap


def run_argvs(ap, argv):
    """One argv per run: the command line alone, or the command line + each manifest row."""
    base = ap.parse_args(argv)
    if base.manifest is None:
        return [argv]
    stripped, skip = [], False
    for tok in argv:                      # drop --manifest from the shared defaults
        if skip:
            skip = False
            continue
        if tok == "--manifest":
            skip = True
            continue
        if tok.startswith("--manifest="):
            continue
        stripped.append(tok)
    flags = {a.dest: a for a in ap._actions}
    out = []
    for _, row in pd.read_csv(base.manifest, dtype=str).iterrows():
        extra = []
        for key, val in row.items():
            key = str(key).strip()
            if key not in flags or pd.isna(val) or str(val).strip() == "":
                continue
            val = str(val).strip()
            if flags[key].nargs == 0:                        # store_true options
                if val.lower() in ("1", "true", "yes"):
                    extra.append(f"--{key}")
            else:
                extra += [f"--{key}", val]
        out.append(stripped + extra)
    return out


#---------------------------------------------------------------
#
#                 LOADING A FINISHED RUN
#
#---------------------------------------------------------------

def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:                     # torch < 1.13 has no weights_only
        return torch.load(path, map_location="cpu")


def find_model(result_dir, model_path=None):
    """Best model of the run (as used by training for inference) + name fields."""
    model_dir = os.path.join(result_dir, "model")
    path = model_path
    if path is None:
        ckpt = os.path.join(model_dir, "checkpoint_latest.pt")
        if os.path.isfile(ckpt):
            try:
                best = torch_load(ckpt).get("best_model_path")
            except Exception:
                best = None
            if best:
                for cand in (best, os.path.join(model_dir, os.path.basename(best))):
                    if os.path.isfile(cand):
                        path = cand
                        break
    if path is None:
        names = [f for f in os.listdir(model_dir) if MODEL_RE.match(f)] if os.path.isdir(model_dir) else []
        pool = [f for f in names if not f.startswith("Final_")] or names
        if not pool:
            raise FileNotFoundError(f"No FLOREN model file in {model_dir} (use --model_path)")
        pool.sort(key=lambda f: os.path.getmtime(os.path.join(model_dir, f)), reverse=True)
        if len(pool) > 1:
            print(f"  WARNING: several models in {model_dir}; using the newest: {pool[0]}")
        path = os.path.join(model_dir, pool[0])
    m = MODEL_RE.match(os.path.basename(path))
    return path, (m.groupdict() if m else {})


def build_model(state_dict, device):
    """Re-create the GNN from the shapes stored in its weights."""
    sd = state_dict
    if "gcs.0.base_conv.relation_pri" not in sd:
        raise ValueError("Only HGT models (--layer_type hgt) can be explained")
    n_hid, in_dim = sd["adapt_ws.0.weight"].shape
    num_types = len({k.split(".")[1] for k in sd if k.startswith("adapt_ws.")})
    n_layers = len({k.split(".")[1] for k in sd if k.startswith("gcs.")})
    num_relations, n_heads = sd["gcs.0.base_conv.relation_pri"].shape
    n_labels = sd["mlp.linear4.weight"].shape[0]
    use_rte = any(".base_conv.emb." in k for k in sd)
    gnn = GNN(conv_name="hgt", in_dim=int(in_dim), n_hid=int(n_hid), n_heads=int(n_heads),
              n_layers=n_layers, dropout=0.0, num_types=num_types,
              num_relations=int(num_relations), n_labels=int(n_labels), use_RTE=use_rte)
    gnn.load_state_dict(sd)
    gnn.to(device).eval()
    arch = dict(in_dim=int(in_dim), n_hid=int(n_hid), n_heads=int(n_heads), n_layers=n_layers,
                num_relations=int(num_relations), n_labels=int(n_labels), use_RTE=use_rte)
    return gnn, arch


def load_full_job(path, device):
    """Full-graph job from either cache format: [full job] or [full, view, view]."""
    obj = torch_load(path)
    if len(obj) == 7 and torch.is_tensor(obj[0]):
        job, fmt = obj, "full"
    elif len(obj) >= 1 and isinstance(obj[0], (list, tuple)) and len(obj[0]) == 7:
        job, fmt = obj[0], "full+views"
    else:
        raise ValueError(f"Unrecognised job cache format: {path}")
    nf, nt, et, ei, ety, og_g, og_c = job
    graph = (nf.float().to(device), nt.long().to(device), et.long().to(device),
             ei.long().to(device), ety.long().to(device))
    return graph, np.asarray(og_g, dtype=np.int64), np.asarray(og_c, dtype=np.int64), fmt


def file_lock(path, poll=1.0, stale_after=1800):
    """Cross-process lock on a file (created exclusively, removed on release).
    A lock older than stale_after seconds is treated as left by a dead process."""
    @contextlib.contextmanager
    def guard():
        while True:
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(path) > stale_after:
                        os.remove(path)
                        continue
                except OSError:
                    pass
                time.sleep(poll)
        try:
            yield
        finally:
            os.close(fd)
            try:
                os.remove(path)
            except OSError:
                pass
    return guard


class LightAnnData:
    """obs + var_names of an .h5ad without loading X or the layers; the full
    (backed) AnnData is opened only when layers are needed (connectivity views)."""

    def __init__(self, path):
        import h5py
        try:
            from anndata.io import read_elem
        except ImportError:                   # anndata < 0.11
            from anndata.experimental import read_elem
        self.path = path
        with h5py.File(path, "r") as f:
            self.obs = read_elem(f["obs"])
            self.var_names = read_elem(f["var"]).index
        self._full = None

    def full(self):
        if self._full is None:
            self._full = sc.read_h5ad(self.path, backed="r")
        return self._full

    def close(self):
        if self._full is not None:
            self._full.file.close()
            self._full = None


def label_table(obs, patient_id, metadata_group):
    """Per-patient label coding, identical to floren_training.py."""
    metadata = obs[[patient_id, metadata_group]]
    metadata = metadata.groupby(patient_id).first().reset_index()
    cat = metadata[metadata_group].astype("category")
    class_names = [str(c) for c in cat.cat.categories]
    codes = dict(zip(metadata[patient_id].astype(str), cat.cat.codes))
    return class_names, codes


def resolve_gene_names(args, var_names, n_graph_genes, patients):
    """Gene names of the graph's gene nodes, in training (original) order."""
    if args.gene_names_csv:
        names = pd.read_csv(args.gene_names_csv).iloc[:, 0].astype(str).tolist()
        source = args.gene_names_csv
    elif len(var_names) == n_graph_genes:
        return list(map(str, var_names)), "h5ad var_names"
    else:
        names, source = None, None
        for p in patients:            # legacy outputs were labelled with the training var_names
            for cand in (os.path.join(args.result_dir, "interpretability", p, "genes_atts.csv"),
                         os.path.join(args.result_dir, "floren_gene_embeddings", f"{p}_gene_embs.csv")):
                if os.path.isfile(cand):
                    names = pd.read_csv(cand, index_col=0, usecols=[0]).index.astype(str).tolist()
                    source = cand
                    break
            if names is not None:
                break
        if names is None:
            raise ValueError(f"The graph has {n_graph_genes} genes but the h5ad {len(var_names)}; "
                             f"pass --gene_names_csv with the training gene names")
    if len(names) != n_graph_genes:
        raise ValueError(f"{len(names)} gene names from {source}, graph has {n_graph_genes} genes")
    return names, source


def write_node_embeddings(h, og_g, og_c, gene_names, cell_names, gene_dir, cell_dir, patient):
    """Final embeddings re-indexed from job order to the original adata order."""
    h = h.detach().cpu().float().numpy()
    n_g = len(og_g)
    genes = np.full((len(gene_names), h.shape[1]), np.nan, dtype=np.float32)
    genes[og_g] = h[:n_g]
    cells = np.full((len(cell_names), h.shape[1]), np.nan, dtype=np.float32)
    cells[og_c] = h[n_g:]
    pd.DataFrame(genes, index=gene_names).to_csv(os.path.join(gene_dir, f"{patient}_gene_embs.csv"))
    pd.DataFrame(cells, index=cell_names).to_csv(os.path.join(cell_dir, f"{patient}_cell_embs.csv"))


def patient_emb_name(patient, info):
    return (f"sample_{patient}_epoch_{info['epochs']}_n_hid_{info['n_hid']}_nheads_{info['n_heads']}"
            f"_lr_01_n_batch{info['n_batch']}")


def write_patient_embeddings(emb_dir, patient, mlp_mean, info):
    """Same files as floren_training.py, from the view-averaged outputs."""
    for sub in ("split", "patients", "layers"):
        os.makedirs(os.path.join(emb_dir, sub), exist_ok=True)
    cat, ret_class, g32, l32, g64, l64, g128, l128 = [x.detach().cpu().float().numpy() for x in mlp_mean]
    parts = {"ssl": cat, "g32": g32, "l32": l32, "g64": g64, "l64": l64,
             "g128": g128, "l128": l128, "class": ret_class}
    for name, arr in parts.items():
        np.savetxt(os.path.join(emb_dir, "split", f"{patient}_emb_{name}.csv"), arr, delimiter=",")
    flat = np.concatenate([parts[n].flatten() for n in EMB_PARTS])
    np.savetxt(os.path.join(emb_dir, "patients", f"{patient}.csv"), flat, delimiter=",")
    np.savetxt(os.path.join(emb_dir, f"{patient_emb_name(patient, info)}.csv"), flat, delimiter=",")


def write_layer_tables(emb_dir, patients):
    """layers/layer_<part>.csv (patients x dims) from the split files."""
    for name in EMB_PARTS:
        rows = {}
        for p in patients:
            f = os.path.join(emb_dir, "split", f"{p}_emb_{name}.csv")
            if os.path.isfile(f):
                rows[p] = np.atleast_1d(np.loadtxt(f, delimiter=",")).flatten()
        if rows:
            df = pd.DataFrame(rows).T
            df.index.name = "patient"
            df.to_csv(os.path.join(emb_dir, "layers", f"layer_{name}.csv"))


#---------------------------------------------------------------
#
#                 STEP: EXPLAIN (+ ordered node embeddings)
#
#---------------------------------------------------------------

def classifier_trained(result_dir):
    """(trained?, reason) from the loss history: with --weight_classification 0
    the total loss equals the contrastive loss and the classification head
    keeps its random initialisation (reported as a warning; the explanations
    still target the model's own head)."""
    files = glob.glob(os.path.join(result_dir, "loss", "*.csv"))
    if not files:
        return True, "no loss history found; assuming the head was trained"
    L = pd.read_csv(files[0])
    if {"train_total", "train_contrastive"} <= set(L.columns):
        if (L["train_total"] - L["train_contrastive"]).abs().max() < 1e-6:
            msg = "train_total == train_contrastive in every epoch (classification weight 0)"
            if "train_classification" in L.columns:
                msg += f"; classification loss stayed at {L['train_classification'].iloc[-1]:.3f}"
            return False, msg
    return True, "classification loss contributes to the total"


def load_run_model(args, device):
    model_path, info = find_model(args.result_dir, args.model_path)
    state = torch_load(model_path)
    gnn, arch = build_model(state["model"] if "model" in state else state, device)
    print(f"  model: {model_path}\n  architecture: {arch}")
    if not set_keep_att(gnn):
        raise RuntimeError("This model has no HGT attention to explain")
    return gnn, arch, info


def select_patients(args, obs, cache_dir):
    """(all patients with a job cache, the ones this process handles)."""
    pid_values = obs[args.patient_id].astype(str).values
    patients = [p for p in np.unique(pid_values) if os.path.isfile(os.path.join(cache_dir, f"{p}.pt"))]
    missing = sorted(set(pid_values) - set(patients))
    if missing:
        print(f"  WARNING: no job cache for {len(missing)} patient(s): {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    if not patients:
        raise FileNotFoundError(f"No <patient>.pt job caches in {cache_dir}")
    all_patients = list(patients)
    if args.patients:
        wanted = {p.strip() for p in args.patients.split(",") if p.strip()}
        patients = [p for p in patients if p in wanted]
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        patients = patients[k::n]
    if args.reverse:
        patients = patients[::-1]
    return all_patients, patients


def make_sampler(args, adata, mask, og_g, og_c, fmt):
    """View sampler matching how the model was trained; returns (mode, sampler)."""
    mode = args.view_mode
    if mode == "auto":
        mode = "connectivity" if fmt == "full+views" else "uniform"
    if mode == "connectivity":
        sub = adata.full()[mask]
        if args.count_layer not in sub.layers:
            raise KeyError(f"Layer '{args.count_layer}' not in the h5ad (needed for "
                           f"connectivity views; set --count_layer or --view_mode uniform)")
        X = sub.layers[args.count_layer]
        X = sp.csr_matrix(X) if not sp.issparse(X) else X.tocsr()
        expr_gc = X.T.tocsr()[og_g][:, og_c]                     # genes x cells, job order
        return mode, connectivity_view_sampler(expr_gc, args.gene_rate, args.cell_rate)
    return mode, uniform_view_sampler(args.gene_rate, args.cell_rate)


#---------------------------------------------------------------
#
#                 STEP: EXPLAIN (+ ordered node embeddings)
#
#---------------------------------------------------------------

def step_explain(args, adata, device, do_explain, do_embeddings):
    result_dir, out_dir = args.result_dir, args.out_dir
    cache_dir = args.job_cache_dir or os.path.join(result_dir, "job_cache")
    gnn, arch, info = load_run_model(args, device)

    obs = adata.obs
    class_names, codes = label_table(obs, args.patient_id, args.metadata_group)
    if len(class_names) != arch["n_labels"]:
        raise ValueError(f"{len(class_names)} labels in '{args.metadata_group}' but the model has "
                         f"{arch['n_labels']} outputs (wrong --metadata_group or h5ad?)")
    targets = make_targets(arch["n_labels"], device)
    print("  " + describe_targets(class_names))

    explain_dir = os.path.join(out_dir, "floren_explanations")
    rows_dir = os.path.join(explain_dir, "_patient_rows")
    gene_dir = os.path.join(out_dir, "floren_gene_embeddings_ordered")
    cell_dir = os.path.join(out_dir, "floren_cell_embeddings_ordered")
    if do_explain:
        os.makedirs(rows_dir, exist_ok=True)
        write_classes(explain_dir, class_names)
    if do_embeddings:
        os.makedirs(gene_dir, exist_ok=True)
        os.makedirs(cell_dir, exist_ok=True)

    split_of = {}
    if args.split_csv:
        sp_df = pd.read_csv(args.split_csv, dtype=str)
        split_of = dict(zip(sp_df["patient"], sp_df["split"]))

    # view-averaged patient embeddings: into out_dir, or (opt-in) over the run's own files
    separate = os.path.abspath(out_dir) != os.path.abspath(result_dir)
    write_emb = do_explain and args.explain_views > 0 and (separate or args.overwrite_patient_embeddings)
    emb_dir = os.path.join(out_dir, "floren_patient_embeddings")
    if write_emb and not separate:
        dst = os.path.join(result_dir, "floren_patient_embeddings_legacy")
        if os.path.isdir(emb_dir) and not os.path.exists(dst):
            shutil.copytree(emb_dir, dst)
            print(f"  backed up {emb_dir} -> {dst}")
    if write_emb and not info:
        raise ValueError("Cannot name patient embedding files: model name not in the usual format")

    pid_values = obs[args.patient_id].astype(str).values
    all_patients, patients = select_patients(args, obs, cache_dir)
    subset = len(patients) < len(all_patients)

    full_graph = str(args.explain_full_graph).lower() in ("true", "1", "yes")
    gene_names = None
    view_modes, n_done, n_skipped = set(), 0, 0
    for i, patient in enumerate(patients):
        node_file = os.path.join(explain_dir, f"{patient}_node_explain.csv")
        row_file = os.path.join(rows_dir, f"{patient}.csv")
        emb_file = os.path.join(cell_dir, f"{patient}_cell_embs.csv")
        need_explain = do_explain and not (args.skip_existing and os.path.isfile(node_file)
                                           and os.path.isfile(row_file))
        need_emb = do_embeddings and not (args.skip_existing and os.path.isfile(emb_file))
        if not (need_explain or need_emb):
            n_skipped += 1
            continue
        t0 = time.time()
        print(f"    [{i + 1}/{len(patients)}] {patient}")
        graph, og_g, og_c, fmt = load_full_job(os.path.join(cache_dir, f"{patient}.pt"), device)
        mask = pid_values == patient
        cell_names = obs.index[mask].astype(str).values
        if gene_names is None:
            gene_names, source = resolve_gene_names(args, adata.var_names, len(og_g), all_patients)
            print(f"  gene names: {len(gene_names)} from {source}")
        if len(og_c) != len(cell_names) or len(og_g) != len(gene_names):
            raise ValueError(f"{patient}: job has {len(og_g)} genes / {len(og_c)} cells, expected "
                             f"{len(gene_names)} / {len(cell_names)} (different h5ad than in training?)")
        legacy_cells = os.path.join(result_dir, "interpretability", patient, "cells_atts.csv")
        if os.path.isfile(legacy_cells):           # training labelled cells with its obs order
            old = pd.read_csv(legacy_cells, index_col=0, usecols=[0]).index.astype(str).values
            if len(old) == len(cell_names) and not np.array_equal(old, cell_names):
                raise ValueError(f"{patient}: cell order in the h5ad differs from training")

        if need_explain:
            mode, sampler = make_sampler(args, adata, mask, og_g, og_c, fmt)
            view_modes.add(mode)

            code = codes.get(patient)
            row, mc = explain_patient(
                gnn, graph, og_g, og_c, gene_names, cell_names, len(gene_names),
                targets, class_names, explain_dir, patient,
                label=class_names[int(code)] if code is not None and code >= 0 else "",
                split=split_of.get(patient, ""),
                celltypes={col: obs[col].values[mask] for col in args.celltype_cols} or None,
                n_views=args.explain_views, n_ko_views=args.explain_ko_views,
                full_graph=full_graph,
                seed=args.explain_seed, sample_view=sampler,
                full_graph_guard=file_lock(args.full_graph_lock) if args.full_graph_lock else None)
            row["view_mode"] = mode
            pd.DataFrame([row]).to_csv(row_file, index=False)
            if write_emb and mc is not None:
                write_patient_embeddings(emb_dir, patient, mc["mlp_mean"], info)
            del mc
            n_done += 1

        if need_emb:
            with torch.no_grad():          # clean full-graph pass h_0
                h, _ = gnn.forward_one(*graph)
            write_node_embeddings(h, og_g, og_c, gene_names, cell_names, gene_dir, cell_dir, patient)
            del h

        print(f"      patient done in {time.time() - t0:.1f}s")
        del graph
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    if do_explain and not args.shard:      # shards leave the summary to the final merge run
        done = [p for p in all_patients if os.path.isfile(os.path.join(rows_dir, f"{p}.csv"))]
        rows = [pd.read_csv(os.path.join(rows_dir, f"{p}.csv"), dtype={"patient": str}).iloc[0].to_dict()
                for p in done]
        write_summary(rows, explain_dir, targets)
        if write_emb:
            write_layer_tables(emb_dir, done)
    note = f"{len(patients)} patients ({n_done} explained, {n_skipped} already done)"
    if subset:
        note += f" [subset of {len(all_patients)}]"
    if view_modes:
        note += f"; views: {','.join(sorted(view_modes))}"
    return info, note


#---------------------------------------------------------------
#
#                 ONE RUN
#
#---------------------------------------------------------------

def run_one(args):
    if not args.result_dir or not args.adata_path:
        raise ValueError("--result_dir and --adata_path are required (per run)")
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = set(steps) - set(STEPS)
    if unknown:
        raise ValueError(f"Unknown steps: {sorted(unknown)}")
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    result_dir = args.result_dir
    args.out_dir = args.out_dir or result_dir
    args.celltype_cols = [c.strip() for c in (args.celltype_col or "").split(",") if c.strip()]
    out_dir = args.out_dir
    plots_dir = args.plots_dir or os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    explain_dir = os.path.join(out_dir, "floren_explanations")
    report = []

    def run_step(name, fn, note_ok=""):
        t0 = time.time()
        try:
            out = fn()
            note = out if isinstance(out, str) else note_ok
            report.append(dict(step=name, status="OK", seconds=round(time.time() - t0, 1), note=note))
            print(f"  [OK]   {name} ({time.time() - t0:.1f}s)")
            return out
        except Exception as exc:
            report.append(dict(step=name, status="FAIL", seconds=round(time.time() - t0, 1),
                               note=f"{type(exc).__name__}: {exc}"))
            print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            return None

    def skip(name, why):
        report.append(dict(step=name, status="SKIP", seconds=0.0, note=why))
        print(f"  [SKIP] {name}: {why}")

    print(f"\n{'=' * 70}\n  {result_dir}\n  -> {out_dir}\n{'=' * 70}")
    # obs/var only; X and the layers stay on disk
    adata = LightAnnData(args.adata_path)
    if args.patient_id not in adata.obs.columns and "+" in args.patient_id:
        # composite patient id "a+b+c": the columns' values joined with "_" (in memory only)
        parts = args.patient_id.split("+")
        pid = adata.obs[parts[0]].astype(str)
        for c in parts[1:]:
            pid = pid + "_" + adata.obs[c].astype(str)
        adata.obs[args.patient_id] = pid.values
    info = {}

    trained, why = classifier_trained(result_dir)
    if not trained:
        print(f"  WARNING: the classification head was not trained ({why}); the explanations "
              f"describe its (random) logits")

    # ---- explanations + ordered node embeddings (needs the model) ----
    do_explain = "explain" in steps
    do_embeddings = "embeddings" in steps
    if do_explain or do_embeddings:
        name = "+".join(s for s, on in (("explain", do_explain), ("embeddings", do_embeddings)) if on)

        def _explain():
            nonlocal info
            info, note = step_explain(args, adata, device, do_explain, do_embeddings)
            return note
        run_step(name, _explain)
    if not info:
        try:
            info = find_model(result_dir, args.model_path)[1]
        except Exception:
            info = {}

    obs = adata.obs
    adata.close()
    adata = None

    # ---- visualization: FLOREN_training / FLOREN_umap / FLOREN_confusion_matrix (downstream.py) ----
    if "visualization" in steps:
        separate = os.path.abspath(out_dir) != os.path.abspath(result_dir)
        layers_dir = os.path.join(out_dir if separate else result_dir, "floren_patient_embeddings", "layers")
        if not os.path.isfile(os.path.join(layers_dir, "layer_class.csv")):
            skip("visualization", "no view-averaged patient layers (run 'explain' first)")
        else:
            def _viz():
                import downstream as ds
                class_names, codes = label_table(adata.obs, args.patient_id, args.metadata_group)
                ds.model_overview(result_dir, {p: class_names[int(c)] for p, c in codes.items()}, class_names,
                                  out_dir=plots_dir, layers_dir=layers_dir)
                return "view-averaged patient embeddings" if separate else ""
            run_step("visualization", _viz)

    # ---- downstream ----
    ds_steps = [s for s in steps if s.startswith("4")]
    if not ds_steps:
        return report
    import downstream as ds

    pid = args.patient_id
    meta = obs[[pid, args.metadata_group]].astype(str).drop_duplicates(pid).set_index(pid)[args.metadata_group]
    group_assignment = {str(p): str(g) for p, g in meta.items()}
    n_groups = len(set(group_assignment.values()))
    del obs
    has_explain = os.path.isfile(os.path.join(explain_dir, "explain_summary.csv"))
    first_nodes = sorted(glob.glob(os.path.join(explain_dir, "*_node_explain.csv")))
    gene_names = None
    if first_nodes:
        n0 = pd.read_csv(first_nodes[0], usecols=["node", "name", "type"], dtype={"name": str})
        gene_names = n0.sort_values("node").loc[lambda d: d["type"] == "gene", "name"].tolist()
    ordered_gene_dir = os.path.join(out_dir, "floren_gene_embeddings_ordered")
    ordered_cell_dir = os.path.join(out_dir, "floren_cell_embeddings_ordered")
    gene_emb_dir = ordered_gene_dir if os.path.isdir(ordered_gene_dir) else os.path.join(result_dir, "floren_gene_embeddings")
    cell_emb_dir = ordered_cell_dir if os.path.isdir(ordered_cell_dir) else os.path.join(result_dir, "floren_cell_embeddings")
    emb_note = "" if gene_emb_dir == ordered_gene_dir else "WARNING: legacy (misordered) embeddings"
    if gene_names is None:
        f = sorted(glob.glob(os.path.join(gene_emb_dir, "*_gene_embs.csv")))
        gene_names = pd.read_csv(f[0], index_col=0, usecols=[0]).index.astype(str).tolist() if f else []

    def has_cell_cell_edges():
        if not first_nodes:
            return False
        p = os.path.basename(first_nodes[0])[:-len("_node_explain.csv")]
        n_genes = len(gene_names)
        e = pd.read_csv(os.path.join(explain_dir, f"{p}_edge_explain.csv"), usecols=["src", "tgt"])
        return bool(((e["src"] >= n_genes) & (e["tgt"] >= n_genes) & (e["src"] != e["tgt"])).any())

    def need(step, explain=True, celltype=False, two_groups=False, cell_edges=False):
        if explain and not has_explain:
            skip(step, "no floren_explanations (run the 'explain' step)")
            return False
        if celltype and not args.celltype_cols:
            skip(step, "needs --celltype_col")
            return False
        if two_groups and n_groups != 2:
            skip(step, f"needs exactly 2 groups (found {n_groups})")
            return False
        if cell_edges and not has_cell_cell_edges():
            skip(step, "the graphs have no cell-cell edges (trained without --cell_comm_path)")
            return False
        return True

    res = {}
    # ---- analyses that do not depend on a cell-type column ----
    if "4d" in ds_steps and need("4d", explain=False, two_groups=True):
        res["4d"] = run_step("4d run_differential_gene_expression", lambda: ds.run_differential_gene_expression(
            gene_embeddings_dir=gene_emb_dir, gene_names=gene_names, group_assignment=group_assignment,
            map_to_symbols=False, make_plots=True, output_dir=plots_dir), note_ok=emb_note)

    # ---- cell-type analyses, once per column (and per class when > 2 classes) ----
    # Multi-class explanations have one score per class (z_c - mean(z)); every
    # class-specific analysis is then run once per class, files suffixed _<class>.
    classes_csv = os.path.join(explain_dir, "explain_classes.csv")
    classes = pd.read_csv(classes_csv)["class"].astype(str).tolist() if os.path.isfile(classes_csv) else []
    targets = ([(None, "")] if len(classes) <= 2
               else [(f"_c{k}", f"_{name}") for k, name in enumerate(classes)])
    multi = len(args.celltype_cols) > 1
    for ctc in (args.celltype_cols or [None]):
        ct_dir = os.path.join(plots_dir, ctc) if (multi and ctc) else plots_dir
        os.makedirs(ct_dir, exist_ok=True)
        if "4e" in ds_steps and need("4e" + (f" [{ctc}]" if multi else ""), explain=False,
                                     celltype=True, two_groups=True):
            run_step("4e cell_niches_analysis" + (f" [{ctc}]" if multi else ""), lambda: ds.cell_niches_analysis(
                cell_embeddings_dir=cell_emb_dir, h5ad_path=args.adata_path, group_assignment=group_assignment,
                patient_col=pid, celltype_col=ctc,
                output_pdf=os.path.join(ct_dir, "cell_niches_analysis.pdf")), note_ok=emb_note)
        for target, sfx in targets:
            tag = " [" + ", ".join(x for x in ((ctc if multi else ""), sfx[1:]) if x) + "]" if (multi or sfx) else ""
            if "4a" in ds_steps and need("4a" + tag, celltype=True):
                res[("4a", ctc, target)] = run_step("4a cells_attention_ranking" + tag, lambda: ds.cells_attention_ranking(
                    floren_results_path=out_dir, h5ad_path=args.adata_path, celltype_col=ctc,
                    sample_col=pid, agg="mean", top_n=args.top_n_celltypes, target=target,
                    output_pdf=os.path.join(ct_dir, f"cells_attention_ranking{sfx}.pdf")))
            if "4b" in ds_steps and need("4b" + tag, celltype=True):
                res[("4b", ctc, target)] = run_step("4b gene_signatures" + tag, lambda: ds.gene_signatures(
                    floren_results_path=out_dir, h5ad_path=args.adata_path, gene_names=gene_names,
                    celltype_col=ctc, sample_col=pid, top_n_genes=args.top_n_genes, target=target,
                    output_pdf=os.path.join(ct_dir, f"gene_signatures_{args.top_n_genes}{sfx}.pdf")))
            if "4c" in ds_steps and need("4c" + tag, celltype=True):
                run_step("4c differential_abundance_analysis" + tag, lambda: ds.differential_abundance_analysis(
                    floren_results_path=out_dir, h5ad_path=args.adata_path, group_assignment=group_assignment,
                    celltype_col=ctc, sample_col=pid, agg="sum", scale="both", target=target,
                    cell_embeddings_dir=cell_emb_dir,
                    reference_group=args.reference_group,
                    output_pdf=os.path.join(ct_dir, f"differential_abundance_analysis{sfx}.pdf")))
            if "4g" in ds_steps and need("4g" + tag, celltype=True, cell_edges=True):
                run_step("4g cell_communication_profiling" + tag, lambda: ds.cell_communication_profiling(
                    explain_dir=explain_dir, group_assignment=group_assignment, h5ad_path=args.adata_path,
                    celltype_col=ctc, sample_col=pid, reference_group=args.reference_group, target=target,
                    output_pdf=os.path.join(ct_dir, f"cell_communication_profiling{sfx}.pdf")))
            if "4h" in ds_steps and need("4h" + tag, celltype=True):
                saliency, ct_gene = res.get(("4a", ctc, target)), res.get(("4b", ctc, target))
                if not isinstance(saliency, pd.Series) or not isinstance(ct_gene, pd.DataFrame):
                    skip("4h" + tag, "needs the outputs of 4a and 4b")
                else:
                    def _immune(saliency=saliency, ct_gene=ct_gene, ct_dir=ct_dir, sfx=sfx):
                        import networkx as nx
                        gene_means = ct_gene.mean(axis=0)
                        top_genes = list(gene_means.abs().dropna().sort_values(ascending=False)
                                         .head(args.top_n_celltypes).index)
                        G = nx.Graph()                      # signed scores; the plot scales them itself
                        for ct in ct_gene.index:
                            G.add_node(ct, size=float(saliency.get(ct, 0.0)))
                        for g in top_genes:
                            G.add_node(g, size=float(gene_means[g]))
                        flat = np.abs(ct_gene[top_genes].values.flatten())
                        flat = flat[np.isfinite(flat) & (flat > 0)]
                        thresh = float(np.percentile(flat, 75)) if len(flat) else 0.0
                        for ct in ct_gene.index:
                            for g in top_genes:
                                w = float(ct_gene.at[ct, g])
                                if np.isfinite(w) and abs(w) >= thresh:
                                    G.add_edge(ct, g, weight=w)
                        ds.immune_network_plot(G=G, cell_nodes=list(ct_gene.index), gene_nodes=top_genes,
                                               layout="kamada",
                                               save_path=os.path.join(ct_dir, f"immune_network_plot{sfx}.pdf"))
                    run_step("4h immune_network_plot" + tag, _immune)

    # ---- GRN modules on the whole attributed gene-gene network ----
    if "4f" in ds_steps and need("4f", two_groups=True):
        run_step("4f plot_grn_leiden_network", lambda: ds.plot_grn_leiden_network(
            explain_dir=explain_dir, target_genes=None, group_assignment=group_assignment,
            leiden_resolution=1.0, min_module_size=3, clustering="magnitude",
            output_pdf=os.path.join(plots_dir, "GRN_leiden.pdf")), note_ok="genes: whole gene-gene network")
    return report


#---------------------------------------------------------------
#
#                 MAIN
#
#---------------------------------------------------------------

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = build_parser()
    all_reports = []
    for run_argv in run_argvs(ap, argv):
        args = ap.parse_args(run_argv)
        t0 = time.time()
        try:
            report = run_one(args)
        except Exception as exc:                 # e.g. unreadable h5ad: record and go on
            traceback.print_exc()
            report = [dict(step="run", status="FAIL", seconds=0.0, note=f"{type(exc).__name__}: {exc}")]
        rep = pd.DataFrame(report)
        out = args.out_dir or args.result_dir
        if out and os.path.isdir(out):
            rep.to_csv(os.path.join(out, "posthoc_report.csv"), index=False)
        rep.insert(0, "result_dir", args.result_dir)
        all_reports.append(rep)
        print(f"  run finished in {(time.time() - t0) / 60:.1f} min")
        plt_close_all()
        gc.collect()

    summary = pd.concat(all_reports, ignore_index=True)
    print(f"\n{'=' * 70}\n  SUMMARY\n{'=' * 70}")
    print(summary[["result_dir", "step", "status", "seconds"]].to_string(index=False))
    base = ap.parse_args(argv)
    if base.manifest:
        out = os.path.splitext(base.manifest)[0] + "_posthoc_report.csv"
        summary.to_csv(out, index=False)
        print(f"\nSaved: {out}")
    n_fail = int((summary["status"] == "FAIL").sum())
    return 1 if n_fail else 0


def plt_close_all():
    try:
        import matplotlib.pyplot as plt
        plt.close("all")
    except Exception:
        pass


if __name__ == "__main__":
    sys.exit(main())

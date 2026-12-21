"""
SampleCLR sample embeddings, four task configurations (runs in the `sampleclr` env; GPU recommended).

  SampleCLR-unsup    tasks = {}                                         (contrastive only)
  SampleCLR-bc       tasks = {batch_correction: <batch>}                 (needs --batch)
  SampleCLR-bc-sup   tasks = {batch_correction: <batch>, classification: [<disease>]}  (needs --batch)
  SampleCLR-sup      tasks = {classification: [<disease>]}

Settings of the published runs:
  * input: the cell PCA chosen with --pca (obsm['X_pca'] of the prepared input, e.g. Harmony-corrected;
    used as-is); without one a 50-PC PCA: HVG (seurat_v3 on raw counts, top 2000, batch-aware when a
    batch column exists) -> normalised counts of those genes (layers['logcounts'], from --normalized)
    -> scale (max 10) -> PCA 50 (arpack); cached once in
    <out>/methods/SampleCLR/X_pca.npz and shared by every configuration
  * model "large" (envs/sampleclr/large.json): 16 layers, hidden 128, 8 aggregator heads,
    192-d output, XSampleCLR loss (temperature 0.1)
  * 1000-2000 cells sampled per sample, batch size 32 (lowered to n_samples/2 when there are
    fewer than 32 samples), 100 + 100 epochs; unsup = one stage (contrastive),
    the others = two stages (contrastive, then joint with the task heads)
  * embedding of every sample, in sorted sample order

Outputs: <out>/embeddings/SampleCLR-<config>.csv
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from sampleclr.contrastive_model import ContrastiveModel
from sampleclr.datasets import SamplesDataset
from sampleclr.utils import get_sample_representations

CONFIGS = ["SampleCLR-unsup", "SampleCLR-bc", "SampleCLR-bc-sup", "SampleCLR-sup"]
LAYER = "X_pca"

p = argparse.ArgumentParser()
p.add_argument("--out", required=True, type=Path)
p.add_argument("--configs", nargs="+", default=CONFIGS, choices=CONFIGS)
p.add_argument("--model_config", type=Path,
               default=Path(__file__).resolve().parents[1] / "envs" / "sampleclr" / "large.json")
p.add_argument("--n_hvg", type=int, default=2000)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--epochs1", type=int, default=100)
p.add_argument("--epochs2", type=int, default=100)
p.add_argument("--cells_per_sample", type=int, nargs=2, default=[1000, 2000],
               help="min and max cells drawn per sample at each step")
args = p.parse_args()

cfg = json.loads((args.out / "input" / "config.json").read_text())
batch, disease = cfg["batch"] or None, cfg["disease"]
work = args.out / "methods" / "SampleCLR"
work.mkdir(parents=True, exist_ok=True)
emb_dir = args.out / "embeddings"
emb_dir.mkdir(exist_ok=True)

full = sc.read_h5ad(args.out / "input" / "cells.h5ad")
cache = work / "X_pca.npz"
if LAYER in full.obsm:
    X = np.asarray(full.obsm[LAYER], dtype=np.float32)
    print(f"Using the input's obsm['X_pca'] as-is: {X.shape}", flush=True)
elif cache.exists():
    X = np.load(cache)["X_pca"]
else:
    t0 = time.time()
    sc.pp.highly_variable_genes(full, n_top_genes=args.n_hvg, flavor="seurat_v3", layer="raw_counts",
                                batch_key=batch, subset=False)
    idx = np.where(full.var["highly_variable"].values)[0]
    hv = ad.AnnData(X=full.layers["logcounts"][:, idx], obs=pd.DataFrame(index=full.obs_names))
    sc.pp.scale(hv, max_value=10)
    sc.tl.pca(hv, n_comps=50, svd_solver="arpack")
    X = np.asarray(hv.obsm["X_pca"], dtype=np.float32)
    np.savez(cache, X_pca=X, obs_names=full.obs_names.values.astype(str))
    print(f"PCA {X.shape} ({len(idx)} HVG) in {time.time() - t0:.0f}s", flush=True)

obs = full.obs[["bench_sample", disease] + ([batch] if batch else [])].copy()
for c in obs.columns:
    obs[c] = obs[c].astype(str)
del full
donor_ids = np.sort(obs["bench_sample"].unique())
batch_size = args.batch_size
if len(donor_ids) < batch_size:
    batch_size = max(2, len(donor_ids) // 2)
    print(f"{len(donor_ids)} samples < batch size {args.batch_size}: using {batch_size}", flush=True)
adata = ad.AnnData(X=np.zeros((len(obs), 1), dtype=np.float32), obs=obs, obsm={LAYER: X})
model_cfg = json.loads(args.model_config.read_text())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}", flush=True)

for name in args.configs:
    tasks = {}
    if name in ("SampleCLR-bc", "SampleCLR-bc-sup"):
        if not batch:
            print(f"[skip] {name}: no batch column given", flush=True)
            continue
        tasks["batch_correction"] = batch
    if name in ("SampleCLR-sup", "SampleCLR-bc-sup"):
        tasks["classification"] = [disease]
    two_stage = name != "SampleCLR-unsup"
    train_kw = (dict(two_stages=True, stage_2="joint", stage1_val_metric="loss", stage2_val_metric="total")
                if two_stage else
                dict(two_stages=False, stage_2="contrastive", stage1_val_metric="loss", stage2_val_metric="loss"))
    t0 = time.time()
    model = ContrastiveModel(adata=adata, sample_key="bench_sample", batch_size=batch_size, tasks=tasks,
                             layer=LAYER, device=device, n_cells_per_sample=args.cells_per_sample,
                             train_ids=donor_ids, **model_cfg)
    model.train(num_epochs_stage1=args.epochs1, num_epochs_stage2=args.epochs2, verbose=False, **train_kw)
    ds = SamplesDataset(data=model.adata, unique_categories=[str(d) for d in donor_ids],
                        sample_col=model.sample_key, classification_cols=None, regression_cols=None,
                        ordinal_regression_cols=None, batch_col=None, layer=model.layer)
    embs = get_sample_representations(model.projector, model.aggregator, ds, device=model.device)
    pd.DataFrame(embs, index=pd.Index(donor_ids, name="bench_sample"),
                 columns=[f"dim_{i}" for i in range(embs.shape[1])]).to_csv(emb_dir / f"{name}.csv")
    print(f"[{name}] tasks={tasks} {embs.shape} in {(time.time() - t0) / 60:.1f} min", flush=True)
    del model

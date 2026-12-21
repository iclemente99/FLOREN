"""
MrVI-u and MrVI-z sample embeddings (runs in the `mrvi` env; CPU by default, GPU optional).

Same model and training settings as the published runs (scvi-tools 1.3.3, scvi.external.MRVI):
  * raw counts (layers['raw_counts']); if the object has more than --n_hvg genes, the top
    --n_hvg highly-variable genes (seurat_v3, batch-aware when a batch column is given)
  * MRVI.setup_anndata(sample_key=<sample>, batch_key=<batch or None>)
  * max_epochs 400, early stopping (patience 30), lr 1e-3, batch size 256, seed 0
  * u (batch-corrected, sample-unaware) and z (sample-aware) latent means per cell,
    averaged over each sample's cells -> MrVI-u, MrVI-z
The differential-abundance / differential-expression part of the original runs is not
needed for the embeddings and is left out.

Outputs: <out>/methods/MrVI/model/, <out>/embeddings/MrVI-u.csv, MrVI-z.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import scvi
from scvi.external import MRVI

p = argparse.ArgumentParser()
p.add_argument("--out", required=True, type=Path)
p.add_argument("--configs", nargs="+", default=["MrVI-u", "MrVI-z"], choices=["MrVI-u", "MrVI-z"])
p.add_argument("--n_hvg", type=int, default=2000, help="0 = keep all genes")
p.add_argument("--max_epochs", type=int, default=400)
p.add_argument("--early_stopping_patience", type=int, default=30)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--train_batch_size", type=int, default=256)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

cfg = json.loads((args.out / "input" / "config.json").read_text())
batch = cfg["batch"] or None
work = args.out / "methods" / "MrVI"
work.mkdir(parents=True, exist_ok=True)
emb_dir = args.out / "embeddings"
emb_dir.mkdir(exist_ok=True)
scvi.settings.seed = args.seed

src = ad.read_h5ad(args.out / "input" / "cells.h5ad")
obs = pd.DataFrame(index=src.obs_names)
obs["bench_sample"] = src.obs["bench_sample"].astype(str).values
if batch:
    obs[batch] = src.obs[batch].astype(str).values
X = sp.csr_matrix(src.layers["raw_counts"], dtype=np.float32)
adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=src.var_names))
del src, X

if args.n_hvg > 0 and adata.n_vars > args.n_hvg:
    if importlib.util.find_spec("skmisc") is None:
        raise SystemExit("seurat_v3 HVG selection needs scikit-misc (pip install scikit-misc)")
    print(f"HVG: {adata.n_vars:,} -> {args.n_hvg} genes (seurat_v3, batch_key={batch})", flush=True)
    sc.pp.highly_variable_genes(adata, n_top_genes=args.n_hvg, flavor="seurat_v3", batch_key=batch, subset=True)

model_dir = work / "model"
if (model_dir / "model.pt").exists():
    print(f"Loading saved model from {model_dir}", flush=True)
    model = MRVI.load(str(model_dir), adata=adata)
else:
    MRVI.setup_anndata(adata, sample_key="bench_sample", batch_key=batch)
    model = MRVI(adata)
    model.train(max_epochs=args.max_epochs, early_stopping=True,
                early_stopping_patience=args.early_stopping_patience,
                plan_kwargs={"lr": args.lr}, batch_size=args.train_batch_size)
    model.save(str(model_dir), overwrite=True)
    hist = model.history.get("elbo_validation", model.history.get("elbo_train"))
    if hist is not None:
        hist.to_csv(work / "training_history.csv")

samples = adata.obs["bench_sample"].values
for name, give_z in (("MrVI-u", False), ("MrVI-z", True)):
    if name not in args.configs:
        continue
    lat = model.get_latent_representation(give_z=give_z, batch_size=512)
    df = pd.DataFrame(lat, index=adata.obs_names, columns=[f"{name[-1]}_{i}" for i in range(lat.shape[1])])
    df.groupby(samples).mean().rename_axis("bench_sample").to_csv(emb_dir / f"{name}.csv")
    print(f"[{name}] {df.shape[1]} dims -> {emb_dir / f'{name}.csv'}", flush=True)

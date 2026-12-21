"""
PULSAR-pbmc and PULSAR-aligned sample embeddings (runs in the `pulsar` env, GPU required).

Steps (same settings as the published runs):
  1. UCE input   raw counts (layers['raw_counts']) + gene symbols, cell index kept for re-alignment
  2. UCE         33-layer UCE cell embeddings (1280-d), batch size 32, fp32, seeded gene sampling
  3. PULSAR      per sample: 1024 cells drawn with replacement, 10 draws, bfloat16 on GPU,
                 [CLS] token (512-d); the sample embedding is the mean over the 10 draws.
                 Models: KuanP/PULSAR-pbmc and KuanP/PULSAR-aligned (HuggingFace, cached offline)

Outputs:
  <out>/methods/PULSAR/uce/...                  UCE output h5ad (kept: it is the slow step)
  <out>/methods/PULSAR/<model>.npz              every draw + mean
  <out>/embeddings/PULSAR-pbmc.csv, PULSAR-aligned.csv
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

MODELS = {"PULSAR-pbmc": "KuanP/PULSAR-pbmc", "PULSAR-aligned": "KuanP/PULSAR-aligned"}
UCE_FILES = {"33l_8ep_1024t_1280.torch": 5_000_000_000, "all_tokens.torch": 2_900_000_000,
             "species_chrom.csv": 4_000_000, "species_offsets.pkl": 100}

p = argparse.ArgumentParser()
p.add_argument("--out", required=True, type=Path, help="benchmark output folder")
p.add_argument("--pulsar_home", required=True, type=Path, help=".tools/PULSAR (with external/UCE)")
p.add_argument("--configs", nargs="+", default=list(MODELS), choices=list(MODELS))
p.add_argument("--models_dir", type=Path, default=None,
               help="folder with KuanP--PULSAR-pbmc/ and KuanP--PULSAR-aligned/ (setup_envs.sh: .tools/hf_models)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--uce_batch_size", type=int, default=32)
p.add_argument("--resample_num", type=int, default=10)
p.add_argument("--sample_cell_num", type=int, default=1024)
args = p.parse_args()

cells_h5ad = args.out / "input" / "cells.h5ad"
work = args.out / "methods" / "PULSAR"
(work / "uce").mkdir(parents=True, exist_ok=True)
emb_dir = args.out / "embeddings"
emb_dir.mkdir(parents=True, exist_ok=True)
uce_dir = (args.pulsar_home / "external" / "UCE").resolve()
counts_h5ad = work / "uce_input.h5ad"
uce_h5ad = work / "uce" / "uce_input_uce_adata.h5ad"

import torch  # noqa: E402

if not torch.cuda.is_available():
    print("WARNING: no CUDA GPU visible. UCE (33 layers) on CPU takes days for a typical dataset.", flush=True)

# ---- 1. UCE input -----------------------------------------------------------
if not uce_h5ad.exists():
    src = ad.read_h5ad(cells_h5ad, backed="r")
    X = sp.csr_matrix(src.layers["raw_counts"][:], dtype=np.float32)
    obs = src.obs[["bench_sample"]].copy()
    obs["pulsar_cell_idx"] = np.arange(src.n_obs)
    ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=src.var_names)).write_h5ad(counts_h5ad)
    del X, src
    print(f"UCE input written: {counts_h5ad}", flush=True)

    # ---- 2. UCE (33 layers) -------------------------------------------------
    for name, min_size in UCE_FILES.items():
        f = uce_dir / "model_files" / name
        if not f.exists() or f.stat().st_size < min_size:
            sys.exit(f"Missing or truncated UCE file {f}: run envs/setup_envs.sh pulsar")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cwd = os.getcwd()
    os.chdir(uce_dir)  # UCE resolves its model files relative to its own folder
    sys.path.insert(0, str(uce_dir))
    sys.argv = ["eval_single_anndata.py", "--adata_path", counts_h5ad.resolve().as_posix(),
                "--dir", (work / "uce").resolve().as_posix() + "/", "--species", "human",
                "--model_loc", "./model_files/33l_8ep_1024t_1280.torch", "--nlayers", "33",
                "--batch_size", str(args.uce_batch_size)]
    print("Running UCE:", " ".join(sys.argv), flush=True)
    runpy.run_path(str(uce_dir / "eval_single_anndata.py"), run_name="__main__")
    os.chdir(cwd)
    for f in (work / "uce").glob("uce_input*"):
        if f != uce_h5ad:
            f.unlink()
    counts_h5ad.unlink(missing_ok=True)

# ---- 3. PULSAR --------------------------------------------------------------
from pulsar.model import PULSAR  # noqa: E402
from pulsar.utils import extract_donor_embeddings_from_h5ad  # noqa: E402

adata = ad.read_h5ad(uce_h5ad)
E = adata.obsm["X_uce"]
assert E.shape[1] == 1280 and np.isfinite(E).all(), "UCE output is not valid"
n_in = ad.read_h5ad(cells_h5ad, backed="r").n_obs
print(f"UCE: {adata.n_obs:,}/{n_in:,} cells kept (cells with no UCE-vocabulary gene are dropped)", flush=True)
adata.obs["bench_sample"] = adata.obs["bench_sample"].astype(str)
device = "cuda" if torch.cuda.is_available() else "cpu"

for cfg in args.configs:
    local = args.models_dir / MODELS[cfg].replace("/", "--") if args.models_dir else None
    src = str(local) if local is not None and (local / "config.json").exists() else MODELS[cfg]
    print(f"[{cfg}] weights: {src}", flush=True)
    model, info = PULSAR.from_pretrained(src, output_loading_info=True)
    assert not info["missing_keys"], info["missing_keys"]
    model = model.to(torch.bfloat16).eval()
    coll = extract_donor_embeddings_from_h5ad(
        adata, model=model, donor_id_key="bench_sample", device=device,
        sample_cell_num=args.sample_cell_num, resample_num=args.resample_num,
        seed=args.seed, use_tqdm=False)
    ids = sorted(coll)
    draws = np.stack([np.stack(coll[i]["embedding"]) for i in ids])  # (n, R, 512)
    mean = draws.mean(1)
    np.savez(work / f"{cfg}.npz", ids=np.array(ids), embeddings=draws, mean=mean)
    pd.DataFrame(mean, index=pd.Index(ids, name="bench_sample"),
                 columns=[f"PULSAR_{k}" for k in range(mean.shape[1])]).to_csv(emb_dir / f"{cfg}.csv")
    print(f"[{cfg}] {len(ids)} samples x {mean.shape[1]} dims -> {emb_dir / f'{cfg}.csv'}", flush=True)
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

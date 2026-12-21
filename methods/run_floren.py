"""
FloREN-ssl and FloREN-softmax sample embeddings (runs in the `floren` env, Python 3.8; GPU recommended).

Runs the FloREN code (src/floren_input.py, then src/floren_training.py) of the FLOREN repository,
cloned by envs/setup_envs.sh at a pinned commit into .tools/FLOREN, with the settings of the
published immune runs:
  floren_input    autoencoder 150 epochs, GRN cutoff 0.7, count layer logcounts
  floren_training 150 epochs, early-stopping patience 100, n_hid 128, 8 heads, 25 sampled graphs
                  per epoch, 32 patients per batch, min_count 0, raw layer raw_counts,
                  supervised head on the disease column
  FloREN-ssl      floren_patient_embeddings/layers/layer_ssl.csv   (self-supervised embedding)
  FloREN-softmax  softmax of layers/layer_class.csv                 (class logits; supervised)
Needs <FLOREN>/data/Prior_Knowledge_PRECISEADS.csv, which setup_envs.sh unpacks.

Outputs: <out>/methods/FloREN/{graphs,run}/..., <out>/embeddings/FloREN-ssl.csv, FloREN-softmax.csv
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--configs", nargs="+", default=["FloREN-ssl", "FloREN-softmax"],
                choices=["FloREN-ssl", "FloREN-softmax"])
ap.add_argument("--floren_home", type=Path, default=Path(__file__).resolve().parents[1] / ".tools" / "FLOREN",
                help="clone of github.com/iclemente99/FLOREN (setup_envs.sh: .tools/FLOREN)")
ap.add_argument("--data_path", type=Path, default=None, help="default: <floren_home>/data")
ap.add_argument("--ae_epochs", type=int, default=150)
ap.add_argument("--gnn_epochs", type=int, default=150)
ap.add_argument("--grn_cutoff", type=float, default=0.7)
ap.add_argument("--patience", type=int, default=100)
ap.add_argument("--n_hid", type=int, default=128)
ap.add_argument("--n_heads", type=int, default=8)
ap.add_argument("--n_batch", type=int, default=25)
ap.add_argument("--batch_patients", type=int, default=32)
ap.add_argument("--min_count", type=int, default=0)
ap.add_argument("--cpu", action="store_true", help="force CPU (default: GPU 0 when available)")
args = ap.parse_args()
REPO = args.floren_home.resolve()
args.data_path = args.data_path or REPO / "data"
if not (REPO / "src" / "floren_training.py").exists():
    sys.exit(f"FloREN code not found in {REPO}: run envs/setup_envs.sh floren (or pass --floren_home)")

cfg = json.loads((args.out / "input" / "config.json").read_text())
cells = (args.out / "input" / "cells.h5ad").resolve()
graphs = (args.out / "methods" / "FloREN" / "graphs").resolve()
run = (args.out / "methods" / "FloREN" / "run").resolve()
emb_dir = args.out / "embeddings"
emb_dir.mkdir(parents=True, exist_ok=True)
if not (args.data_path / "Prior_Knowledge_PRECISEADS.csv").exists():
    sys.exit(f"{args.data_path / 'Prior_Knowledge_PRECISEADS.csv'} not found: run envs/setup_envs.sh floren, "
             f"or python methods/unzip_prior_knowledge.py {REPO}")

import torch  # noqa: E402

cuda = "1" if args.cpu or not torch.cuda.is_available() else "0"   # FloREN: 0 = GPU 0, else CPU
print(f"FloREN on {'GPU 0' if cuda == '0' else 'CPU'}", flush=True)
common = ["--adata_path", str(cells), "--data_path", str(args.data_path.resolve()) + "/",
          "--patient_id", "bench_sample", "--count_layer", "logcounts", "--cuda", cuda]

if not (graphs / ".done").exists():
    graphs.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(REPO / "src" / "floren_input.py"), *common,
                    "--output_path", str(graphs) + "/", "--epochs", str(args.ae_epochs),
                    "--grn_cutoff", str(args.grn_cutoff)], check=True, cwd=REPO)
    (graphs / ".done").touch()

layers = run / "floren_patient_embeddings" / "layers"
if not (layers / "layer_ssl.csv").exists():
    run.mkdir(parents=True, exist_ok=True)
    train = [sys.executable, str(REPO / "src" / "floren_training.py"), *common,
             "--output_path", str(graphs) + "/", "--result_dir", str(run),
             "--epochs", str(args.gnn_epochs), "--metadata_group", cfg["disease"],
             "--raw_layer", "raw_counts", "--min_count", str(args.min_count),
             "--patience", str(args.patience), "--n_hid", str(args.n_hid), "--n_heads", str(args.n_heads),
             "--n_batch", str(args.n_batch), "--batch_patients", str(args.batch_patients)]
    if cfg.get("celltype"):
        train += ["--celltype_col", cfg["celltype"]]
    subprocess.run(train, check=True, cwd=REPO)


def read_layer(name):
    df = pd.read_csv(layers / f"layer_{name}.csv", index_col=0)
    df.index = df.index.astype(str).rename("bench_sample")
    return df.select_dtypes("number")


if "FloREN-ssl" in args.configs:
    read_layer("ssl").to_csv(emb_dir / "FloREN-ssl.csv")
if "FloREN-softmax" in args.configs:
    z = read_layer("class")
    e = np.exp(z.values - z.values.max(1, keepdims=True))
    pd.DataFrame(e / e.sum(1, keepdims=True), index=z.index,
                 columns=[f"p_{i}" for i in range(z.shape[1])]).to_csv(emb_dir / "FloREN-softmax.csv")
print(f"[FloREN] embeddings written to {emb_dir}", flush=True)

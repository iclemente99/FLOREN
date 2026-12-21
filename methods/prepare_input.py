"""
Step 0 of the benchmark: build one standardised cell-level h5ad that every method reads.

Input : any h5ad with raw integer counts (in a layer, in .raw, or in .X) and gene symbols.
Output: <out>/input/cells.h5ad
            X                    = log-normalised counts (library size 1e4, log1p)
            layers["raw_counts"] = raw integer counts (float32 CSR)
            layers["logcounts"]  = same as X (FloREN, SampleCLR and Pseudobulk-XGB read this layer)
            obs                  = the sample id (column "bench_sample"), every label column,
                                   the cell-type column (if given)
        <out>/input/samples.csv  one row per sample: majority value of every label column,
                                 number of distinct values per sample, n_cells
        <out>/input/config.json  the column names used, so every later step reads the same thing

The source file is opened read-only and never modified.

Usage (run_benchmark.py calls this for you):
    python methods/prepare_input.py --h5ad data.h5ad --out results/ \
        --sample donor_id --disease disease --batch batch --labels sex age_group
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

SAMPLE = "bench_sample"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h5ad", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--sample", nargs="+", required=True,
                   help="obs column(s) identifying a sample/donor; several are joined with '_'")
    p.add_argument("--disease", required=True)
    p.add_argument("--batch", default=None)
    p.add_argument("--labels", nargs="*", default=[], help="extra sample-level columns to score (e.g. sex)")
    p.add_argument("--celltype", default=None, help="cell-type column (needed by scFeatures)")
    p.add_argument("--counts", default="auto",
                   help="where the raw counts are: a layer name, 'raw', 'X', or 'auto' "
                        "(layers['raw_counts'] / layers['counts'], then .raw, then .X)")
    p.add_argument("--gene-symbols", default=None,
                   help="var column with gene symbols, if var_names are Ensembl ids")
    p.add_argument("--min-cells", type=int, default=0, help="drop samples with fewer cells")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def pick_counts(a: ad.AnnData, where: str):
    if where == "auto":
        for layer in ("raw_counts", "counts"):
            if layer in a.layers:
                return a.layers[layer], a.var_names, f"layers['{layer}']"
        if a.raw is not None:
            return a.raw.X, a.raw.var_names, ".raw.X"
        return a.X, a.var_names, ".X"
    if where == "raw":
        if a.raw is None:
            raise SystemExit("--counts raw, but the object has no .raw")
        return a.raw.X, a.raw.var_names, ".raw.X"
    if where == "X":
        return a.X, a.var_names, ".X"
    if where not in a.layers:
        raise SystemExit(f"--counts {where}: layer not found; layers = {list(a.layers)}")
    return a.layers[where], a.var_names, f"layers['{where}']"


def majority(obs: pd.DataFrame, col: str) -> tuple[pd.Series, pd.Series]:
    s = obs[col].astype("string")
    g = s.groupby(obs[SAMPLE], observed=True)
    top = g.agg(lambda v: v.dropna().value_counts().index[0] if v.notna().any() else pd.NA)
    return top, g.nunique(dropna=True)


def main():
    args = parse_args()
    in_dir = args.out / "input"
    in_dir.mkdir(parents=True, exist_ok=True)
    cells_path, samples_path, cfg_path = in_dir / "cells.h5ad", in_dir / "samples.csv", in_dir / "config.json"
    labels = list(dict.fromkeys([args.disease] + ([args.batch] if args.batch else []) + args.labels))
    cfg = dict(source=str(args.h5ad.resolve()), sample_cols=args.sample, disease=args.disease,
               batch=args.batch, labels=labels, celltype=args.celltype, counts=args.counts,
               gene_symbols=args.gene_symbols, min_cells=args.min_cells, sample_col=SAMPLE)
    if not args.force and cells_path.exists() and cfg_path.exists():
        if json.loads(cfg_path.read_text()) == cfg:
            print(f"[skip] {cells_path} already prepared with the same settings")
            return
        raise SystemExit(f"{args.out} was prepared from a different input or with different columns. "
                         f"Use a new --out folder (cached method results in {args.out / 'methods'} "
                         f"belong to the old input).")

    print(f"Reading {args.h5ad} ...", flush=True)
    a = ad.read_h5ad(args.h5ad)
    needed = list(dict.fromkeys(args.sample + labels + ([args.celltype] if args.celltype else [])))
    missing = [c for c in needed if c not in a.obs.columns]
    if missing:
        raise SystemExit(f"obs columns not found: {missing}\navailable: {list(a.obs.columns)}")

    X, var_names, source = pick_counts(a, args.counts)
    X = sp.csr_matrix(X, dtype=np.float32)
    probe = X.data[:2_000_000]
    if probe.size and (probe.min() < 0 or not np.allclose(probe, np.round(probe))):
        raise SystemExit(f"{source} does not look like raw integer counts; point --counts at the raw counts")
    var = pd.DataFrame(index=pd.Index(var_names.astype(str)))
    if args.gene_symbols:
        if args.gene_symbols not in a.var.columns:
            raise SystemExit(f"--gene-symbols {args.gene_symbols}: not a var column; var = {list(a.var.columns)}")
        var.index = pd.Index(a.var[args.gene_symbols].astype(str).values)
        var["gene_ids"] = np.asarray(var_names.astype(str))
    elif "gene_ids" in a.var.columns and len(a.var) == len(var):
        var["gene_ids"] = a.var["gene_ids"].astype(str).values
    has_ens = ("gene_ids" in var.columns and var["gene_ids"].str.startswith("ENSG").mean() > 0.5) \
        or var.index.str.startswith("ENSG").mean() > 0.5
    if not has_ens:
        print("NOTE: no Ensembl ids found (var_names with --gene-symbols, or a var['gene_ids'] column). "
              "FloREN's prior knowledge is keyed by Ensembl ids, so FloREN will find no gene-gene edges.",
              flush=True)
    if np.mean(var.index.str.startswith("ENSG")) > 0.5:
        print("WARNING: most var_names look like Ensembl ids. PULSAR (UCE) and scFeatures need gene symbols: "
              "pass --gene-symbols <var column>.", flush=True)

    obs = pd.DataFrame(index=a.obs_names.astype(str))
    sid = a.obs[args.sample[0]].astype(str)
    for c in args.sample[1:]:
        sid = sid + "_" + a.obs[c].astype(str)
    if sid.isin(["nan", "None"]).any():
        raise SystemExit(f"missing values in the sample column(s) {args.sample}")
    obs[SAMPLE] = sid.values
    for c in needed:
        if c not in args.sample or c in labels or c == args.celltype:
            obs[c] = a.obs[c].astype(str).replace({"nan": np.nan}).values
    # an existing cell PCA is kept: SampleCLR uses it as-is and FloREN's GRN step reads it
    # (as in the published runs); without one, SampleCLR computes its own
    obsm = {"X_pca": np.asarray(a.obsm["X_pca"], dtype=np.float32)} if "X_pca" in a.obsm else {}
    del a

    n_cells = obs[SAMPLE].value_counts()
    if args.min_cells > 0:
        keep = obs[SAMPLE].map(n_cells).values >= args.min_cells
        dropped = int((n_cells < args.min_cells).sum())
        print(f"min_cells={args.min_cells}: dropping {dropped} sample(s), {int((~keep).sum()):,} cells")
        obs, X = obs.loc[keep], X[keep]
        obsm = {k: v[keep] for k, v in obsm.items()}
        n_cells = obs[SAMPLE].value_counts()

    # disease must be a sample-level label for the supervised methods
    _, n_dis = majority(obs, args.disease)
    if (n_dis > 1).any():
        raise SystemExit(f"'{args.disease}' varies within {(n_dis > 1).sum()} sample(s) "
                         f"(e.g. {list(n_dis.index[n_dis > 1][:5])}); add columns to --sample")
    if obs[args.disease].isna().any():
        raise SystemExit(f"'{args.disease}' has missing values")

    rs = np.asarray(X.sum(axis=1)).ravel()
    rs[rs == 0] = 1
    L = sp.diags(1e4 / rs) @ X
    L.data = np.log1p(L.data)
    L = sp.csr_matrix(L, dtype=np.float32)

    for c in obs.columns:
        obs[c] = obs[c].astype("category")
    out = ad.AnnData(X=L, obs=obs, var=var, layers={"raw_counts": X, "logcounts": L}, obsm=obsm)
    out.obs_names_make_unique()
    out.var_names_make_unique()
    out.uns["benchmark_input"] = {k: (v if v is not None else "") for k, v in cfg.items()} | {"counts_from": source}
    print(f"Writing {cells_path}: {out.n_obs:,} cells x {out.n_vars:,} genes, "
          f"{obs[SAMPLE].nunique()} samples (counts from {source})", flush=True)
    out.write_h5ad(cells_path)

    samples = pd.DataFrame(index=pd.Index(sorted(n_cells.index), name=SAMPLE))
    samples["n_cells"] = n_cells.reindex(samples.index).values
    for c in labels:
        top, nun = majority(obs, c)
        samples[c] = top.reindex(samples.index).values
        samples[f"n_values__{c}"] = nun.reindex(samples.index).values
        if (nun > 1).any():
            print(f"  note: {(nun > 1).sum()} sample(s) have several '{c}' values; the majority value is scored")
    samples.to_csv(samples_path)
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print("Label summary (samples per value):")
    for c in labels:
        print(f"  {c}: {samples[c].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()

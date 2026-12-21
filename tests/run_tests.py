"""End-to-end test of FLOREN-grn on toy data (CPU, ~1 min).

    python tests/run_tests.py

Toy data: 3 samples x 300 cells x 300 genes (symbols G000..G299). Genes G000-G009 share a latent
program in every cell (a co-expression module); the toy prior links G040-G045. Checks:
  * the bundled prior loads and matches Ensembl ids and symbols
  * the command line runs with the autoencoder and with --embedding expression
  * every sample gets its outputs; prior edges = the toy prior
  * with --embedding expression, the planted module is recovered as data edges
  * --pca, --layer, --samples, --prior none, --save-matrices work
"""
import json
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "out"
sys.path.insert(0, str(ROOT))
from floren_grn.prior import align_prior, load_prior  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


def make_toy():
    rng = np.random.default_rng(0)
    n_s, n_c, n_g = 3, 300, 300
    genes = [f"G{i:03d}" for i in range(n_g)]
    X, obs = [], []
    for s in range(n_s):
        prog = rng.gamma(2.0, 1.0, size=n_c)                       # shared program of the module
        rate = np.full((n_c, n_g), 1.0) * rng.uniform(0.5, 2.0, n_g)
        rate[:, :10] = 0.3 + 1.5 * prog[:, None]
        X.append(rng.poisson(rate))
        obs += [f"sample{s}"] * n_c
    X = np.vstack(X).astype(np.float32)
    lib = X.sum(1, keepdims=True)
    logn = np.log1p(X / lib * 1e4).astype(np.float32)
    a = ad.AnnData(X=sp.csr_matrix(X), obs=pd.DataFrame({"patient": obs}, index=[f"c{i}" for i in range(len(obs))]),
                   var=pd.DataFrame({"gene_ids": [f"ENSGTOY{i:05d}" for i in range(n_g)]}, index=genes),
                   layers={"logcounts": sp.csr_matrix(logn)})
    c = logn - logn.mean(0)
    u, s_, _ = np.linalg.svd(c, full_matrices=False)
    a.obsm["X_pca_harmony"] = (u[:, :10] * s_[:10]).astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(OUT / "toy.h5ad")
    pairs = [(40, 41, 1.2), (41, 42, 0.6), (43, 44, 0.9), (44, 45, 0.45)]
    pd.DataFrame({"gene_a": [f"ENSGTOY{i:05d}" for i, _, _ in pairs], "gene_b": [f"ENSGTOY{j:05d}" for _, j, _ in pairs],
                  "symbol_a": [f"G{i:03d}" for i, _, _ in pairs], "symbol_b": [f"G{j:03d}" for _, j, _ in pairs],
                  "score": [v for _, _, v in pairs]}).to_csv(OUT / "toy_prior.csv", index=False)
    return a


def cli(*args):
    cmd = [sys.executable, str(ROOT / "infer_grn.py"), *map(str, args)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-3000:])
    return r


def module_share(edges):
    d = edges[edges.type == "data"]
    inside = d.gene_a.str[1:].astype(int).lt(10) & d.gene_b.str[1:].astype(int).lt(10)
    return len(d), (inside.mean() if len(d) else 0.0), inside.sum()


print("== bundled prior knowledge")
pk = load_prior()
check("bundled prior loads", len(pk) == 94301, f"{len(pk)} pairs")
var_ens = pd.DataFrame(index=["ENSG00000088888.12", "ENSG00000000003", "ENSG00000106537", "NOTAGENE"])
m, info = align_prior(pk, var_ens, verbose=False)
check("matches Ensembl ids (version suffix ignored)", m[0, 1] == 1.648 and m[1, 2] == 0.487 and m[3].sum() == 0,
      info["matched_by"])
var_sym = pd.DataFrame(index=["MAVS", "TSPAN6", "TSPAN13"])
m2, info2 = align_prior(pk, var_sym, verbose=False)
check("matches gene symbols", np.allclose(m, np.pad(m2, ((0, 1), (0, 1)))), info2["matched_by"])

print("== toy data")
a = make_toy()
print(f"  {a.n_obs} cells x {a.n_vars} genes, 3 samples")

print("== autoencoder embedding (default)")
r = cli("--h5ad", OUT / "toy.h5ad", "--sample", "patient", "--out", OUT / "ae", "--prior", OUT / "toy_prior.csv",
        "--epochs", 60, "--device", "cpu", "--pca", "X_pca_harmony", "--save-matrices", "--save-embeddings")
check("command runs", r.returncode == 0)
if r.returncode == 0:
    summ = pd.read_csv(OUT / "ae" / "summary.csv")
    cfg = json.loads((OUT / "ae" / "run_config.json").read_text())
    check("one network per sample", len(summ) == 3 and all(
        (OUT / "ae" / "networks" / f"sample{s}_{k}").exists() for s in range(3)
        for k in ("edges.csv", "gene_gene_connections.npz", "gene_gene_edge_type.npz", "posterior.csv")))
    check("prior matched by symbol", cfg["prior_match"]["matched_by"] == "var_names as symbol")
    check("prior backbone kept in every sample", (summ.prior_edges == 4).all(), summ.prior_edges.tolist())
    e0 = pd.read_csv(OUT / "ae" / "networks" / "sample0_edges.csv")
    et = sp.load_npz(OUT / "ae" / "networks" / "sample0_gene_gene_edge_type.npz").toarray()
    check("edge list matches the npz", (et == 2).sum() // 2 == (e0.type == "data").sum() and (et == et.T).all())
    check("data edges pass the cutoff", (e0[e0.type == "data"].posterior >= 0.7).all())
    emb = pd.read_csv(OUT / "ae" / "gene_embeddings" / "sample0.csv", index_col=0)
    check("gene embeddings genes x latent", emb.shape == (300, 256), str(emb.shape))
    # informational only: on this tiny synthetic panel the autoencoder embedding rarely reaches the
    # evidence threshold (BF ~ 75); on real data (e.g. 2,000 HVGs) it gives hundreds of edges per sample
    print(f"  INFO  autoencoder data edges per sample: {summ.data_edges.tolist()}")

print("== expression embedding, no prior, one sample, layer X")
r = cli("--h5ad", OUT / "toy.h5ad", "--sample", "patient", "--out", OUT / "expr", "--prior", "none",
        "--embedding", "expression", "--layer", "logcounts", "--pca", "none", "--samples", "sample1", "--device", "cpu")
check("command runs", r.returncode == 0)
if r.returncode == 0:
    summ = pd.read_csv(OUT / "expr" / "summary.csv")
    check("--samples keeps one sample", summ["sample"].tolist() == ["sample1"])
    check("no prior -> no prior edges", (summ.prior_edges == 0).all())
    n, share, k = module_share(pd.read_csv(OUT / "expr" / "networks" / "sample1_edges.csv"))
    check("planted module recovered", k >= 30 and share >= 0.5, f"{k} of 45 module pairs; {share:.0%} of {n} data edges")
    rec = pd.read_csv(OUT / "expr" / "data_edges_across_samples.csv")
    check("edge recurrence table", len(rec) == n)

print(f"\n{'all tests passed' if not failures else f'{len(failures)} FAILED: ' + ', '.join(failures)}")
sys.exit(1 if failures else 0)

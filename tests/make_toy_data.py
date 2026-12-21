"""
Minimal synthetic dataset for the benchmark tests: 24 donors x 80 cells x 300 real human genes.

    python tests/make_toy_data.py <out.h5ad>

* genes: 300 real genes (tests/toy_genes.csv: Ensembl id + symbol), so that UCE/PULSAR, scFeatures
  pathways and FloREN's prior knowledge (keyed by Ensembl id) all find them.
  var_names = Ensembl ids, var['symbol'] = gene symbols  -> run with --gene-symbols symbol
* donors: disease case/control (12/12) x batch b1/b2 x sex F/M, fully crossed
* cells: 4 cell types (T, B, Mono, NK) with marker genes; raw integer counts in layers['counts'],
  normalised counts in layers['lognorm'] and a 20-dim cell PCA in obsm['X_pca_harmony'], to test
  --counts counts --normalized lognorm --pca X_pca_harmony
* signal: an interferon program up in cases, a global shift per batch
Only meant to check that every step runs, not to rank methods.
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
N_DONORS, N_CELLS = 24, 80
CELLTYPES = {"T": ["CD3E", "CD3D", "IL7R", "CCR7", "CD4", "CD8A"],
             "B": ["MS4A1", "CD79A", "CD74", "HLA-DRA"],
             "Mono": ["CD14", "LYZ", "S100A8", "S100A9", "CST3", "FCGR3A"],
             "NK": ["NKG7", "GNLY", "GZMB", "PRF1", "KLRB1"]}
IFN = ["ISG15", "IFI6", "MX1", "IFIT1", "IFIT3", "STAT1", "IRF7"]


def main(out: str):
    rng = np.random.default_rng(0)
    genes = pd.read_csv(HERE / "toy_genes.csv", index_col=0)
    sym = genes["symbol"].tolist()
    pos = {s: i for i, s in enumerate(sym)}
    base = rng.gamma(0.6, 1.5, len(sym))
    batch_shift = {"b1": np.ones(len(sym)), "b2": rng.lognormal(0, 0.4, len(sym))}

    rows, obs = [], []
    for d in range(N_DONORS):
        disease = "case" if d % 2 else "control"
        batch = "b1" if (d // 2) % 2 == 0 else "b2"
        sex = "F" if (d // 4) % 2 == 0 else "M"
        mu_d = base * batch_shift[batch] * rng.lognormal(0, 0.15, len(sym))
        if disease == "case":
            for g in IFN:
                if g in pos:
                    mu_d[pos[g]] *= 6
        for c in range(N_CELLS):
            ct = list(CELLTYPES)[c % 4]
            mu = mu_d.copy()
            for g in CELLTYPES[ct]:
                if g in pos:
                    mu[pos[g]] *= 8
            size = rng.lognormal(0, 0.3)
            rows.append(rng.poisson(mu * size))
            obs.append((f"donor{d:02d}", disease, batch, sex, ct))

    X = sp.csr_matrix(np.asarray(rows, dtype=np.float32))
    o = pd.DataFrame(obs, columns=["donor_id", "disease", "batch", "sex", "cell_type"],
                     index=[f"cell{i:05d}" for i in range(len(obs))])
    var = pd.DataFrame({"symbol": sym}, index=genes.index.astype(str))
    rs = np.asarray(X.sum(axis=1)).ravel()
    norm = sp.csr_matrix(sp.diags(1e4 / np.maximum(rs, 1)) @ X, dtype=np.float32)
    norm.data = np.log1p(norm.data)
    dense = norm.toarray()
    dense -= dense.mean(0)
    u, s, _ = np.linalg.svd(dense, full_matrices=False)
    a = ad.AnnData(X=X.copy(), obs=o, var=var, layers={"counts": X, "lognorm": norm},
                   obsm={"X_pca_harmony": (u[:, :20] * s[:20]).astype(np.float32)})
    a.X.data = np.log1p(a.X.data)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(out)
    print(f"toy data: {a.n_obs} cells x {a.n_vars} genes, {N_DONORS} donors -> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(HERE / "toy" / "toy.h5ad"))

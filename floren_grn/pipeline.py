"""From an AnnData object to one FLOREN gene-gene network per sample."""
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .infer import infer_sample
from .prior import DATA, SYMBOL_COLUMNS, _strip_version, align_prior, load_prior

SEED = 42


def set_seed(seed=SEED):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _dense(m):
    return (m.toarray() if sp.issparse(m) else np.asarray(m)).astype(np.float32)


def _safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name))


def pick_layer(adata, layer):
    """Expression matrix used for the embeddings and the metacells (log-normalised counts)."""
    if layer in (None, "auto"):
        layer = "logcounts" if "logcounts" in adata.layers else "X"
    X = adata.X if layer == "X" else adata.layers[layer] if layer in adata.layers else None
    if X is None:
        raise KeyError(f"layer {layer!r} not found; layers: {list(adata.layers)} (or use 'X')")
    probe = X[: min(500, X.shape[0])]
    vals = probe.data if sp.issparse(probe) else np.asarray(probe).ravel()
    if vals.size and np.all(np.mod(vals[: 100000], 1) == 0) and vals.max() > 20:
        print(f"  WARNING: {layer} looks like raw integer counts; FLOREN expects log-normalised counts "
              "(e.g. scanpy normalize_total + log1p)")
    return layer, X


def gene_symbols(var):
    """Readable gene names for the edge lists: a symbol column of var, else the bundled Ensembl -> symbol
    table; None when var_names already are symbols."""
    for c in SYMBOL_COLUMNS:
        if c in var.columns:
            return var[c].astype(str).values
    ids = _strip_version(var.index)
    if not any(g.startswith("ENS") for g in ids):
        return None
    table = pd.read_csv(DATA / "prior_knowledge_genes.csv.gz", dtype=str).fillna("")
    m = dict(zip(table.gene, table.symbol))
    return np.array([m.get(g, "") for g in ids], dtype=object)


def run(adata, sample_key, out, layer="auto", pca_key="auto", prior_path=None, gene_key=None,
        embedding="ae", latent_dim=256, epochs=1000, ae_cells=None, device="auto", pi_base=0.03,
        pi_max=0.5, cutoff=0.7, n_perm=3, min_meta_frac=0.1, cells_per_metacell=20,
        association="pearson", samples=None, save_matrices=False, save_embeddings=False, seed=SEED):
    import torch
    from .embed import encode_sample, train_gene_ae

    t0 = time.time()
    set_seed(seed)
    out = Path(out)
    (out / "networks").mkdir(parents=True, exist_ok=True)
    if sample_key not in adata.obs:
        raise KeyError(f"--sample {sample_key!r} is not an obs column ({list(adata.obs.columns)})")
    layer, X = pick_layer(adata, layer)
    if pca_key == "auto":
        pca_key = next((k for k in ("X_pca", "PCA") if k in adata.obsm), None)
    elif pca_key in ("none", None):
        pca_key = None
    elif pca_key not in adata.obsm:
        raise KeyError(f"--pca {pca_key!r} not in obsm ({list(adata.obsm)})")
    dev = torch.device("cuda:0" if (device == "auto" and torch.cuda.is_available()) or device == "cuda" else "cpu")

    genes = adata.var_names.astype(str)
    symbols = gene_symbols(adata.var)
    n_genes = len(genes)
    if n_genes > 5000:
        print(f"  NOTE: {n_genes} genes -> dense {n_genes}x{n_genes} matrices per sample; "
              "consider restricting to highly variable genes (--var-subset highly_variable)")
    labels = adata.obs[sample_key].astype(str).values
    inds = np.unique(labels)
    blocks = [np.flatnonzero(labels == s) for s in inds]
    order = np.concatenate(blocks)
    print(f"{adata.n_obs} cells x {n_genes} genes, {len(inds)} samples ({sample_key}); expression: {layer}; "
          f"metacell space: {'obsm[' + repr(pca_key) + ']' if pca_key else 'per-sample PCA of ' + layer}; "
          f"device: {dev}", flush=True)

    pk = load_prior(prior_path) if prior_path != "none" else None
    if pk is None:
        pk_raw, pk_info = np.zeros((n_genes, n_genes)), {"matched_by": None, "genes_in_prior": 0}
        print("  prior knowledge: none (every pair gets pi_base)")
    else:
        pk_raw, pk_info = align_prior(pk, adata.var, gene_key)

    # genes x cells, samples in sorted order (as FLOREN builds it)
    gene_cell = _dense(X[order]).T.copy()
    starts = np.cumsum([0] + [len(b) for b in blocks])

    if embedding == "ae":
        h_n = min(n_genes, latent_dim)
        if ae_cells is not None and ae_cells < gene_cell.shape[1]:
            ae_idx = np.sort(np.random.RandomState(seed).choice(gene_cell.shape[1], size=ae_cells, replace=False))
            gene_cell_ae = gene_cell[:, ae_idx]
            print(f"  autoencoder trained on {ae_cells}/{gene_cell.shape[1]} cells")
        else:
            ae_idx, gene_cell_ae = None, gene_cell
        print(f"training the gene autoencoder ({n_genes} genes x {gene_cell_ae.shape[1]} cells -> {h_n} dims, "
              f"{epochs} epochs)", flush=True)
        model, losses = train_gene_ae(gene_cell_ae, dev, h_n, epochs)
        model.eval()
        pd.DataFrame({"loss": losses}).to_csv(out / "autoencoder_loss.csv", index_label="epoch")

    keep = set(map(str, samples)) if samples else None
    rows, freq = [], {}
    tri = np.triu_indices(n_genes, 1)
    for i, s in enumerate(inds):
        if keep is not None and s not in keep:
            continue
        cells = blocks[i]
        if embedding == "ae":
            a, b = starts[i], starts[i + 1]
            if ae_idx is not None:
                a, b = int(np.searchsorted(ae_idx, a)), int(np.searchsorted(ae_idx, b))
            E = encode_sample(model, gene_cell_ae, a, b, dev)
        else:
            E = gene_cell[:, starts[i]:starts[i + 1]]
        Xp = _dense(X[cells])
        pca = np.asarray(adata.obsm[pca_key])[cells] if pca_key else None
        r = infer_sample(E, Xp, pca, pk_raw, pi_base, pi_max, cutoff, n_perm, min_meta_frac,
                         cells_per_metacell, association, seed)
        et = r["edge_type"]
        sel = et[tri] > 0
        ia, ib = tri[0][sel], tri[1][sel]
        edges = pd.DataFrame({"gene_a": genes[ia], "gene_b": genes[ib],
                              "type": np.where(et[ia, ib] == 1, "prior", "data"),
                              "posterior": r["posterior"][ia, ib].round(6),
                              "log_bf": r["log_bf"][ia, ib].round(4),
                              "prior_knowledge": pk_raw[ia, ib].round(4),
                              "association": r["association"][ia, ib].round(6)})
        if symbols is not None:
            edges.insert(2, "symbol_a", symbols[ia])
            edges.insert(3, "symbol_b", symbols[ib])
        edges = edges.sort_values(["type", "posterior"], ascending=[True, False])
        f = _safe(s)
        edges.to_csv(out / "networks" / f"{f}_edges.csv", index=False)
        sp.save_npz(out / "networks" / f"{f}_gene_gene_connections.npz", sp.csr_matrix((et > 0).astype(np.float32)))
        sp.save_npz(out / "networks" / f"{f}_gene_gene_edge_type.npz", sp.csr_matrix(et))
        if save_matrices:
            for name in ("association", "posterior", "log_bf"):
                pd.DataFrame(r[name], index=genes, columns=genes).to_csv(out / "networks" / f"{f}_{name}.csv")
        if save_embeddings:
            (out / "gene_embeddings").mkdir(exist_ok=True)
            pd.DataFrame(E, index=genes).to_csv(out / "gene_embeddings" / f"{f}.csv")
        d =edges[edges.type == "data"]
        for ga, gb in zip(d.gene_a, d.gene_b):
            freq[(ga, gb)] = freq.get((ga, gb), 0) + 1
        n_prior, n_data = int((et == 1).sum() // 2), int((et == 2).sum() // 2)
        rows.append(dict(sample=s, n_cells=len(cells), informative_genes=int(r["informative"].sum()),
                         prior_edges=n_prior, data_edges=n_data, total_edges=n_prior + n_data))
        print(f"  {s}: {len(cells)} cells, {int(r['informative'].sum())}/{n_genes} informative genes, "
              f"{n_prior} prior + {n_data} data-driven edges", flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    pd.Series(genes, name="gene").to_csv(out / "genes.csv", index=False)
    n_s = max(len(rows), 1)
    pd.DataFrame([(a, b, c, c / n_s) for (a, b), c in freq.items()],
                 columns=["gene_a", "gene_b", "n_samples", "fraction_samples"]) \
        .sort_values("n_samples", ascending=False).to_csv(out / "data_edges_across_samples.csv", index=False)
    cfg = dict(sample=sample_key, layer=layer, pca=pca_key, prior=str(prior_path or "bundled"), gene_key=gene_key,
               prior_match=pk_info, embedding=embedding, latent_dim=latent_dim, epochs=epochs, ae_cells=ae_cells,
               device=str(dev), pi_base=pi_base, pi_max=pi_max, cutoff=cutoff, n_perm=n_perm,
               min_meta_frac=min_meta_frac, cells_per_metacell=cells_per_metacell, association=association,
               seed=seed, n_cells=int(adata.n_obs), n_genes=int(n_genes), samples=len(rows),
               minutes=round((time.time() - t0) / 60, 2))
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2))
    print(f"done in {cfg['minutes']} min -> {out}")
    return summary

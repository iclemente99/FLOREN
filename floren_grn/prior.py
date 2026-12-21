"""Prior-knowledge (PK) gene-gene table.

The table shipped in floren_grn/data/ is the FLOREN prior knowledge (InnateDB + STRING, built by the scripts in
grn_prior_knowledge/) stored as an undirected edge list:

    gene_a, gene_b        Ensembl gene ids
    symbol_a, symbol_b    HGNC symbols ('' when unknown)
    score                 max(PK_ab, PK_ba) of the original 19,899 x 19,899 FLOREN table (0.4 - 3.0)

Only pairs with a score > 0 are stored; every other pair has PK = 0.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
DEFAULT_PRIOR = DATA / "prior_knowledge_edges.csv.gz"
ID_COLUMNS = ("gene_ids", "gene_id", "ensembl_id", "ensembl", "feature_id")
SYMBOL_COLUMNS = ("gene_symbols", "gene_symbol", "symbol", "feature_name", "gene_name", "name")


def load_prior(path=None):
    """Read an edge list (columns gene_a, gene_b, score; optional symbol_a, symbol_b)."""
    path = Path(path) if path else DEFAULT_PRIOR
    pk = pd.read_csv(path, dtype={"gene_a": str, "gene_b": str, "symbol_a": str, "symbol_b": str})
    missing = {"gene_a", "gene_b", "score"} - set(pk.columns)
    if missing:
        raise ValueError(f"{path}: prior-knowledge edge list needs columns gene_a, gene_b, score (missing {missing})")
    return pk.fillna({"symbol_a": "", "symbol_b": ""}) if "symbol_a" in pk.columns else pk


def _strip_version(ids):
    return [str(g).split(".")[0] if str(g).startswith("ENS") else str(g) for g in ids]


def _candidate_keys(var, gene_key):
    """(label, list of gene keys) candidates for the panel, in order of preference."""
    if gene_key is not None:
        if gene_key not in var.columns:
            raise KeyError(f"--gene-key {gene_key!r} is not a column of adata.var ({list(var.columns)})")
        return [(f"var['{gene_key}']", list(var[gene_key].astype(str)))]
    cands = [("var_names", list(var.index.astype(str)))]
    cands += [(f"var['{c}']", list(var[c].astype(str))) for c in ID_COLUMNS + SYMBOL_COLUMNS if c in var.columns]
    return cands


def align_prior(pk, var, gene_key=None, verbose=True):
    """Dense symmetric PK matrix (genes x genes, 0 on the diagonal) aligned to the panel `var`.

    The panel is matched to the PK table by Ensembl id (version suffix ignored) or by symbol, using
    var_names or a var column (gene_ids, feature_name, ...): whichever matches the most PK genes.
    Pass gene_key to force one var column.
    """
    ids = set(pk.gene_a) | set(pk.gene_b)
    syms = (set(pk.symbol_a) | set(pk.symbol_b)) - {""} if "symbol_a" in pk.columns else set()
    best = (0, None, None, None)
    for label, keys in _candidate_keys(var, gene_key):
        k_id = _strip_version(keys)
        n_id = len(set(k_id) & ids)
        n_sym = len(set(keys) & syms)
        if n_id > best[0]:
            best = (n_id, label, "Ensembl id", k_id)
        if n_sym > best[0]:
            best = (n_sym, label, "symbol", keys)
    n_found, label, kind, keys = best
    n = len(var)
    if n_found == 0:
        if verbose:
            print("  WARNING: no panel gene found in the prior-knowledge table: the prior backbone is empty "
                  "(every pair gets pi_base). Use --gene-key to point at a var column with Ensembl ids or symbols.")
        return np.zeros((n, n)), {"matched_by": None, "genes_in_prior": 0}
    a, b = ("gene_a", "gene_b") if kind == "Ensembl id" else ("symbol_a", "symbol_b")
    pos = {}
    for i, g in enumerate(keys):
        pos.setdefault(g, []).append(i)
    pk_raw = np.zeros((n, n))
    sub = pk[pk[a].isin(pos) & pk[b].isin(pos)]
    for ga, gb, s in zip(sub[a], sub[b], sub["score"].astype(float)):
        for i in pos[ga]:
            for j in pos[gb]:
                if i != j:
                    pk_raw[i, j] = pk_raw[j, i] = max(pk_raw[i, j], s)
    info = {"matched_by": f"{label} as {kind}", "genes_in_prior": int(n_found),
            "prior_pairs": int((pk_raw > 0).sum() // 2)}
    if verbose:
        print(f"  prior knowledge: {n_found}/{n} panel genes found ({info['matched_by']}), "
              f"{info['prior_pairs']} prior gene pairs")
    return pk_raw, info

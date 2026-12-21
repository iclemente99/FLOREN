# FLOREN-grn

**Per-sample gene–gene networks from single-cell data, without running the full FLOREN model.**

FLOREN-grn is the gene-regulatory-network step of [FLOREN](https://github.com/iclemente99/FLOREN) as a
standalone tool. Give it an `.h5ad` file and the obs column that names your samples (patients, donors). It
returns one gene–gene network per sample. Each network combines curated prior knowledge (InnateDB + STRING)
with co-expression evidence from that sample's cells, using Bayes' rule.

This branch holds only FLOREN-grn. The code reproduces the gene–gene edges of FLOREN
(`src/floren_input.py` on the FLOREN main branch). On the FLOREN example data it gives bit-for-bit identical
gene embeddings, posteriors and edges (see [Validation](#validation)).

![FLOREN-grn overview](docs/floren_grn_overview.png)

## Install

```bash
git clone -b FLOREN-grn --single-branch https://github.com/iclemente99/FLOREN.git FLOREN-grn
cd FLOREN-grn
pip install .                    # or: pip install -r requirements.txt (then use python infer_grn.py)
```

You need Python ≥ 3.8 with numpy, pandas, scipy, scikit-learn, anndata and PyTorch. A GPU is optional. The
autoencoder uses CUDA when it is available, and runs on CPU otherwise: the 15,724-cell, 2,000-gene example
below takes ~1.5 min on CPU with 30 epochs. With the default 1,000 epochs, a GPU is recommended. For the
CUDA build of PyTorch, see [pytorch.org](https://pytorch.org/get-started/locally/).

## Quick start

```bash
floren-grn --h5ad data.h5ad --sample patient_id --out results/
# without installing:  python infer_grn.py --h5ad data.h5ad --sample patient_id --out results/
```

Typical options:

```bash
floren-grn --h5ad data.h5ad --sample donor_id --out results/ \
    --layer logcounts --pca X_pca_harmony --var-subset highly_variable
```

From Python:

```python
import anndata as ad
from floren_grn.pipeline import run

adata = ad.read_h5ad("data.h5ad")
summary = run(adata, sample_key="patient_id", out="results/", layer="logcounts", pca_key="X_pca")
```

To try it, you can use the FLOREN example (6 RA and control PBMC samples, 2,000 HVGs, stored with Git LFS on main):
`https://media.githubusercontent.com/media/iclemente99/FLOREN/main/data/binvignat_example.h5ad`, run with
`--sample patient_id`.

## Input

| | what | option |
|---|---|---|
| expression | **log-normalised** counts (e.g. `normalize_total` + `log1p`), cells × genes | `--layer` (default `logcounts` if present, else `X`) |
| samples | obs column: one network per value | `--sample` (required) |
| cell space | optional obsm embedding, used only to group each sample's cells into metacells (e.g. a Harmony-corrected PCA) | `--pca` (default `X_pca` if present; `none` = PCA of each sample's cells) |
| genes | Ensembl ids or symbols, in `var_names` or a `var` column; matched to the prior automatically | `--gene-key` to force a column |

Use a gene panel of a few thousand genes (e.g. highly variable genes, with `--var-subset highly_variable`).
Every sample produces dense genes × genes matrices, and FLOREN was designed and validated with 2,000 HVGs.

## Method

For each sample, with gene embeddings *e* and prior knowledge PK, these are the steps in the figure:

| step | | default |
|---|---|---|
| 1 | Prior support: PK′ᵢⱼ = min(1, max(PKᵢⱼ, PKⱼᵢ)) | bundled InnateDB + STRING table |
| 2 | Prior edge probability: πᵢⱼ = π_base + (π_max − π_base)·PK′ᵢⱼ | `--pi-base 0.03`, `--pi-max 0.5` |
| 3 | Gene embeddings: one autoencoder is trained on the genes × cells matrix of all samples. Each sample's genes are encoded with every other sample's cells set to zero (genes × 256). | `--embedding ae`, `--latent-dim 256`, `--epochs 1000` |
| 4 | Association: aᵢⱼ = \|corr(eᵢ, eⱼ)\| | `--association pearson` (or `dcor`) |
| 5 | Calibration: zᵢⱼ = (zᵢ₍ⱼ₎ + zⱼ₍ᵢ₎)/√2, with each gene standardised over its own row. pᵢⱼ is the right tail of a null built by permuting each gene's embedding. | `--n-perm 3` |
| 6 | Bayes factor (Sellke–Bayarri–Berger bound): BFᵢⱼ = 1/(−e·p·ln p). BF = 1 if p ≥ 1/e, or if a gene is detected in fewer than 10% of the sample's k-means metacells. | `--min-meta-frac 0.1`, `--cells-per-metacell 20` |
| 7 | Edge posterior: Pᵢⱼ = σ(logit πᵢⱼ + ln BFᵢⱼ) | |
| 8 | Network: edgeᵢⱼ = [PKᵢⱼ > 0] (type 1, prior backbone) OR [Pᵢⱼ ≥ 0.7] (type 2, data-driven) | `--cutoff 0.7` |

A pair with no prior support needs BF ≈ 75 (p ≲ 5·10⁻⁴) to become an edge. Prior support lowers that bar.
`--embedding expression` skips the autoencoder and uses each gene's expression across the sample's cells as
its embedding. `--prior none` runs on data alone (π = π_base for every pair). `--prior my_prior.csv` uses
your own edge list. It needs columns `gene_a, gene_b, score`; `symbol_a, symbol_b` are optional, and scores
are clipped to [0, 1] in step 2.

Everything is seeded (`--seed 42`), so runs are reproducible.

## Output

```
results/
├── networks/
│   ├── <sample>_edges.csv                     every edge: gene_a, gene_b, symbol_a, symbol_b, type (prior | data),
│   │                                          posterior, log_bf, prior_knowledge, association
│   ├── <sample>_gene_gene_connections.npz     binary adjacency (scipy sparse, genes.csv order), as FLOREN writes it
│   └── <sample>_gene_gene_edge_type.npz       0 none, 1 prior backbone, 2 data-driven
├── summary.csv                                per sample: cells, informative genes, prior / data / total edges
├── data_edges_across_samples.csv              each data-driven edge: number and fraction of samples that have it
├── genes.csv                                  gene order of the .npz matrices
├── autoencoder_loss.csv
└── run_config.json                            every setting, how the genes matched the prior, run time
```

Optional outputs: `--save-matrices` writes dense association / posterior / log_bf matrices per sample, and
`--save-embeddings` writes each sample's gene embeddings.

## Prior knowledge

`floren_grn/data/prior_knowledge_edges.csv.gz` is the FLOREN prior-knowledge table (1.1 MB). It has 94,301 undirected
gene pairs over 13,643 genes, with Ensembl ids and HGNC symbols. Scores range from 0.4 to 3.0: the InnateDB
interaction count plus the mean STRING score. It is the 19,899 × 19,899 FLOREN table stored as an edge list
of its non-zero, symmetrised pairs, so it gives exactly the same PK matrix. The scripts that built it are in
[`grn_prior_knowledge/`](grn_prior_knowledge/):

1. `0.PRECISEADS_feature_selection.py`: selects the gene universe with ReliefF on PRECISESADS whole-blood
   RNA-seq.
2. `1.INNATE_and_STRING_Prior_Knowledge.py`: queries InnateDB (PSICQUIC) and STRING for every pair of those
   genes.

## Validation

* **Same as FLOREN.** On `binvignat_example.h5ad` (6 samples, 15,724 cells, 2,000 genes, 30 autoencoder
  epochs, CPU), FLOREN main's `src/floren_input.py` and FLOREN-grn give identical gene embeddings, posteriors
  and edge types for every sample (max difference 0). That is 588 prior edges plus 192 to 1,251 data-driven
  edges per sample.
* **Biological precision** (FLOREN paper, Sup. Fig. 1c; bottom-right of the figure). The new edges that the
  data add outside the prior were checked against KEGG. 16 of 30 FLOREN edges were in KEGG, against 7–12%
  for Pearson, GENIE3, GRNBoost2 and hdWGCNA.

## Tests

```bash
python tests/run_tests.py
```

Runs in about 1 min on CPU. It checks the bundled prior (Ensembl and symbol matching) and builds a toy
dataset: 3 samples × 300 cells × 300 genes, with a planted 10-gene co-expression module and a toy prior. It
runs the command line with the autoencoder and with `--embedding expression`, with and without a prior,
`--pca`, `--layer` and `--samples`. It checks that every output exists and is consistent, that the prior
backbone is kept, and that the planted module is recovered.

## Use with FLOREN

The `<sample>_gene_gene_connections.npz` and `<sample>_gene_gene_edge_type.npz` files use the names and
format of FLOREN's `connections/` folder. To run the full model, see the
[FLOREN main branch](https://github.com/iclemente99/FLOREN).

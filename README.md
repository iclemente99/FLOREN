# FLOREN: An Interpretable Sample Representation Method to unveil immune networks through Graph Transformers

<p align="center">
  <img src="docs/floren_image.png" width="600">
</p>


## 📥 Setup & Installation

### 1. Clone FLOREN Locally

```bash
git clone https://github.com/iclemente99/FloREN
cd FloREN
```

### 2. HGT Environment

**Option A — uv (recommended, works on Linux HPC & macOS & Windows)**

```bash
# Install uv once (skip if already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create a Python 3.8.10 virtual environment and install all dependencies
uv python install 3.8.10
uv venv hgt_env --python 3.8.10
source hgt_env/bin/activate         # Windows: hgt_env\Scripts\activate
uv pip install -r env/hgt_env.txt
```

**Option B — conda**

```bash
conda env create -f env/hgt_env.yml
conda activate hgt_env
```

> **Note for HPC / SLURM users**: if the cluster filesystem is on a different mount than the cache, add `export UV_LINK_MODE=copy` before running `uv pip install` to avoid hardlink warnings.

> **Key dependencies** that must be present for all features:
> `igraph`, `leidenalg` (GRN Leiden analysis) · `dill` (parallel graph processing) · `torch-geometric` (HGT model) · `scipy>=1.10` (sparse matrix support)

### 3. Unzip Prior Knowledge Reference

```bash
# Linux / macOS
mkdir -p temp
unzip ./data/Prior_Knowledge_PRECISEADS_compI_compII.zip -d temp
unzip temp/*.zip -d temp/inner
mv temp/inner/*.csv ./data/Prior_Knowledge_PRECISEADS.csv

# Windows (PowerShell)
Expand-Archive -Path ".\data\Prior_Knowledge_PRECISEADS_compI_compII.zip" -DestinationPath ".\temp"
Get-ChildItem "temp\*.zip" | ForEach-Object { Expand-Archive -Path $_.FullName -DestinationPath "temp\inner" -Force }
Get-ChildItem "temp\inner\*.csv" | Select-Object -First 1 | Copy-Item -Destination ".\data\Prior_Knowledge_PRECISEADS.csv"
```

---

## Understanding the Input

To run the FLOREN pipeline, the input data must be organized in the `./data/` directory.

### 1. AnnData object (`./data/`)
- **VARS**: Only the genes you want to model (e.g. 2000 HVGs). `adata.var_names` → gene names.
- **MATRIX**: Default layer is `adata.layers['logcounts']` — change `--count_layer` to use another.
- **OBS**: `adata.obs_names` → cell barcodes. Required columns: `patient_id` (sample ID) and a group column (e.g. `disease`) for the supervised task.

### 2. Cell-Cell Connection Matrices (`./data/cell_connections/`)
- One CSV per sample, named after the sample ID in `adata.obs.patient_id`.
- Square `[M × M]` adjacency matrix where M = number of cells in that sample.
- **Optional**: if not provided, the model runs without cell-communication edges.

---

## 🚀 Usage

### Step 1: Build Heterogeneous Graph

Runs autoencoders for gene/cell compression and infers the gene-regulatory network.

```bash
python src/floren_input.py \
  --adata_path    './data/binvignat_example.h5ad' \
  --cell_comm_path './data/cell_connections/' \
  --output_path   './floren_output/' \
  --epochs        150 \
  --grn_cutoff    0.9
```

> `--grn_cutoff` controls how strict the GRN is (0 = all edges, 1 = no edges). For small datasets use 0.5.

### Step 2: Train HGT with Supervised Fine-tuning

Trains the Heterogeneous Graph Transformer, saves patient/cell/gene embeddings and explanations, and builds `plots_att/` (Step 3).

```bash
python src/floren_training.py \
  --adata_path     './data/binvignat_example.h5ad' \
  --result_dir     './floren_output/' \
  --epochs         100 \
  --patient_id     "patient_id" \
  --metadata_group "disease" \
  --min_count      0 \
  --celltype_col   "cell_type"
```

#### Explanations (what the model used to classify)

After training, FLOREN explains how the model builds each patient's graph embedding and prediction, and writes signed scores to `./floren_output/floren_explanations/`. Edge attributions are computed on the full graph. Cell-type knockouts and view-averaged predictions use `--explain_views` (default 200) random node-dropped view pairs, the inputs the classifier saw during training. Gene and cell embeddings are exported from the clean full-graph pass (h_0), in the original adata order.

| File | Content |
|---|---|
| `<patient>_edge_explain.csv` | Per edge `src -> tgt`: `attgrad_full` (attention × gradient on the full graph) |
| `<patient>_node_explain.csv` | Per gene/cell: `attgrad_in_full` / `attgrad_out_full` (edge attributions summed into / out of the node) |
| `<patient>_celltype_knockout_<column>.csv` | Prediction change when each cell type is removed (needs `--celltype_col`) |
| `explain_summary.csv` | Per patient: split, label, predictions from views and full graph (surrogate check) |

All scores are signed: **> 0 pushes the prediction towards class code 1** (`explain_classes.csv` maps codes to names). Node indices follow the original adata order. Useful flags: `--explain_views`, `--explain_ko_views`, `--explain_full_graph False` (if the full graph does not fit in memory with gradients), `--explain_seed`.

#### Runs trained with an earlier FLOREN version

`src/floren_posthoc.py` adds the explanations to finished runs without retraining. It reloads each run's best model and `job_cache/`, then writes `floren_explanations/` exactly as training now does. It also writes gene and cell embeddings in the original adata order (`floren_*_embeddings_ordered/`), because earlier exports listed rows in a shuffled order. Finally it draws the model overview figures (`FLOREN_training.pdf`, `FLOREN_umap.pdf`, `FLOREN_confusion_matrix.pdf`) and runs downstream analyses 4a–4h, and records every step in `posthoc_report.csv`. It reads the model architecture from the saved weights. It also detects how the training views were made: older caches that store `[full graph, view, view]` used connectivity-ranked views, and newer full-graph-only caches used node dropping. Existing outputs are not modified.

```bash
# one run
python src/floren_posthoc.py --result_dir ./old_runs/ds1 --adata_path ./data/ds1.h5ad \
  --patient_id patient_id --metadata_group disease --celltype_col cell_type

# many runs: one row per run, columns = option names without "--"
python src/floren_posthoc.py --manifest runs.csv --device cuda
```

Use `--steps` to run only some steps (e.g. `explain,embeddings` on a GPU node, then `visualization,4a,4b,4c,4d,4e,4f,4g,4h` elsewhere). Use `--skip_existing` to resume a batch.

#### Resuming a killed or interrupted run

FLOREN saves a `checkpoint_latest.pt` at the end of every epoch inside `./floren_output/model/`. If the job is killed (e.g. SLURM OOM or time limit), you can resume exactly where it stopped:

```bash
python src/floren_training.py \
  --adata_path     './data/binvignat_example.h5ad' \
  --result_dir     './floren_output/' \
  --epochs         100 \
  --patient_id     "patient_id" \
  --metadata_group "disease" \
  --min_count      0 \
  --resume
```

The `--resume` flag restores the model weights, optimizer state, learning-rate scheduler, early-stopping counter, and full loss history. Training continues from the epoch after the last completed one. The best-model file is tracked inside the checkpoint, so the correct weights are always used for inference regardless of how many times the run is resumed.

> **Note for SLURM users**: add `--resume` to your job script and submit the same job again after a failure — no other changes are needed.

### Step 3: Attention × gradient readouts (`plots_att/`)

Training ends by writing `./floren_output/plots_att/` with `src/floren_att.py` (turn off with `--plots_att False`). For every patient it runs the full graph once through the trained model and takes one gradient per target logit contrast T:

- **node score** = h_L · ∂T/∂h_L, gradient × input of the final node embedding (the node scores of a patient add up to about T);
- **attgrad** = Σ over layers and heads of α_e · ∂T/∂α_e, per edge;
- **B** = (mean over target patients − mean over reference patients) / 2, so a shift shared by every patient cancels.

| Run | Target T | Folder |
|---|---|---|
| 2 classes | z_case − z_control (control = `--att_reference`, else a control-like class name such as Healthy, HD, Control or normal) | `plots_att/` |
| K classes | z_c − mean(z) for every class c (one-vs-rest; reference = the other K − 1 classes) | `plots_att/<class>/` |

Each target folder holds `<celltype column>/cells_ranking.pdf/.csv` (cell types ranked by B of the per-patient mean and sum node score), `<celltype column>/gene_signature_10.pdf/.csv` (genes by B of their gene → cell attgrad, overall and for the top-3 cell types), `gene_embedding_shift.pdf/.csv` (‖mean target − mean reference final gene embedding‖), `explain_summary.csv` (T on the full graph and averaged over `--att_views` view pairs), `README.txt` and `scores/` (per-patient node scores and gene × cell-type signatures). `plots_att/explain_summary_all.csv` has the logits of every class. `plots_att/` also holds the model overview: `FLOREN_training.pdf` (loss curves), `FLOREN_umap.pdf` (UMAP of every patient embedding layer, coloured by class) and `FLOREN_confusion_matrix.pdf` (true vs predicted class with F1 and ROC-AUC), drawn by `downstream.model_overview`. Cell-type columns: `--att_celltype_cols col1,col2` (default `--celltype_col`).

To rebuild it alone (other cell-type columns, a finished run, or figures only with `--plots_only`; finished patients are skipped, so a rerun resumes):

```bash
python src/floren_att.py   --adata_path     './data/binvignat_example.h5ad'   --result_dir     './floren_output/'   --patient_id     "patient_id"   --metadata_group "disease"   --celltype_cols  "cell_type"
```

**Output folder after Steps 1–3:**

| Folder | Content |
|---|---|
| `model/`, `loss/`, `job_cache/` | best and final model, checkpoint, loss history, patient graphs |
| `floren_patient_embeddings/layers/` | one table per layer (ssl, g/l 32–128, class): patients × dimensions, view-averaged |
| `floren_gene_embeddings/`, `floren_cell_embeddings/` | node embeddings per patient (clean full-graph pass, original adata order) |
| `floren_explanations/` | per-patient node / edge explanations, cell-type knockouts, `explain_summary.csv` |
| `plots_att/` | attention × gradient readouts, their figures and the model overview figures (above) |

No `plots/` or `plots_II/` folder is written by the pipeline.

### Step 4: Downstream Analysis

Optional: `src/downstream.py` provides further analysis functions on the outputs above.
Import them directly in a Python script or Jupyter notebook — no retraining required; the pipeline does not run them.

**Available functions:**

| Function | What it does |
|---|---|
| `cells_attention_ranking` | Ranks cell types by their signed contribution to the classification (> 0 supports the patient's true class). PDF pages: linear, symmetric log, and log with one bar per cell type (mean of all patients) |
| `gene_signatures` | Builds signed per-cell-type gene signatures from gene → cell attributions and plots the top N negative (light blue) and positive (light red) genes. PDF pages: linear, symmetric log, and log with each cell type's dots joined across the gene ranking |
| `differential_abundance_analysis` | Compares model-weighted cell-type abundance (Σ of non-negative per-cell weights) between two or more patient groups (Mann-Whitney / Kruskal-Wallis + FDR, log2 fold change). Extra pages: its decomposition into cell-type proportion × per-cell reliance (`*_decomposition.csv`) and a neighbourhood DA test on the FLOREN cell embeddings (`*_nhood_da.csv`) |
| `run_differential_gene_expression` | Compares gene embedding shift between groups; writes `gene_embedding_distance_results.csv` (distance, pval, padj) and a volcano plot (grey: not significant, dark grey: p < 0.05, red: padj < 0.05) |
| `cell_niches_analysis` | Computes within- and cross-group cell-type niche similarity (cosine, Pearson, Euclidean) |
| `plot_grn_leiden_network` | Builds the attributed gene-gene network per group (whole network with `target_genes=None`), detects Leiden modules on the attribution magnitude (or signed Leiden), plots the strongest modules and writes all modules to `*_modules.csv` |
| `cell_communication_profiling` | Signed cell-type × cell-type communication heatmaps per group (two or more), group differences, and per-cell-type group bar plots |
| `immune_network_plot` | Renders the signed immune network — cell types + top genes — as a publication-ready graph |

`cells_attention_ranking`, `gene_signatures`, `plot_grn_leiden_network` and `cell_communication_profiling` read `floren_output/floren_explanations/`. Each takes `score=` to choose the explanation column and `target="_c<k>"` for multi-class runs.

---

**Example — rank cell types by their contribution:**

```python
import sys
sys.path.insert(0, "src")
from downstream import cells_attention_ranking

saliency = cells_attention_ranking(
    floren_results_path = "./floren_output",
    h5ad_path           = "./data/binvignat_example.h5ad",
    celltype_col        = "cell_type",   # adata.obs column with cell-type labels
    sample_col          = "patient_id",
    agg                 = "mean",        # "mean", "median", or a quantile float
    top_n               = 15,
    score               = "attgrad_full",  # all the cell's edges (left panel); knockouts on the right
)
# saliency is a pd.Series sorted by mean score (> 0 supports the patient's true class)
print(saliency.head(10))
```

Saves `./floren_output/plots/cells_attention_ranking.pdf`.

---

**Example — compare model-weighted cell-type abundance between two patient groups:**

```python
from downstream import differential_abundance_analysis

results_df, all_cells = differential_abundance_analysis(
    floren_results_path = "./floren_output",
    h5ad_path           = "./data/binvignat_example.h5ad",
    group_assignment    = {"patient_A": "Disease", "patient_B": "Control", "patient_C": "Disease"},
    # alternatively, use a substring rule: ("RA", ["RA", "Control"])
    celltype_col        = "cell_type",
    sample_col          = "patient_id",
    agg                 = "sum",         # weighted abundance: sum of |score| over the cells
    scale               = "both",
    weight              = "abs",         # |attgrad_full|; or "positive" / "negative" part
    # reference_group   = "Control",     # >2 groups: compare every group to this one
)
# Each cell weighs w = |attgrad_full| >= 0. Two groups: Mann-Whitney U per cell type;
# more groups: Kruskal-Wallis + pairwise Mann-Whitney. BH-corrected, with log2 fold change.
# The table is also saved next to the PDF as *_results.csv.
significant = results_df[results_df["p_adj"] < 0.05].sort_values("p_adj")
print(significant[["celltype", "comparison", "log2FC", "p_adj"]])
```

Saves `./floren_output/plots/differential_abundance_analysis.pdf`.

---

**Example — cell–cell communication profiling:**

```python
from downstream import cell_communication_profiling

matrices = cell_communication_profiling(
    explain_dir      = "./floren_output/floren_explanations",
    group_assignment = {"patient_A": "Disease", "patient_B": "Control"},
    # alternatively: ("RA", ["RA", "Control"])
    h5ad_path        = "./data/binvignat_example.h5ad",
    celltype_col     = "cell_type",
    sample_col       = "patient_id",
    output_pdf       = "./floren_output/plots/cell_communication_profiling.pdf",
    # reference_group = "Control",   # >2 groups: difference panels vs this group
)
# matrices: {group_label: DataFrame, "<group> - <reference>": difference,
#            "celltype_profile": per-patient sender/receiver table}
```

Saves two PDFs:
- **Heatmaps:** one signed heatmap per group on a shared scale centred at 0, plus difference panels. Cell types are hierarchically clustered, and pairs that never occur are shown in grey.
- **`*_celltype_bars.pdf`:** cell types on the x-axis, one bar per group at the patient mean, and one dot per patient. There is one row for the messages each cell type sends and one for the messages it receives. Page 2 repeats it with a symmetric log y axis.

---

**Example — cell-type niche similarity (cosine + Pearson + Euclidean):**

```python
from downstream import cell_niches_analysis

result = cell_niches_analysis(
    cell_embeddings_dir = "./floren_output/floren_cell_embeddings",
    h5ad_path           = "./data/binvignat_example.h5ad",
    group_assignment    = {"patient_A": "Disease", "patient_B": "Control"},
    patient_col         = "patient_id",
    celltype_col        = "cell_type",
    # metrics default = ("cosine", "euclidean", "pearson") — one PDF page each
)
```

Saves `./floren_output/plots/cell_niches_analysis.pdf` (three pages: cosine, Euclidean, Pearson).

---

**Example — immune network plot (cell types + top genes):**

```python
import numpy as np
import networkx as nx
from downstream import cells_attention_ranking, gene_signatures, immune_network_plot

# 1. Cell-type saliency scores
saliency = cells_attention_ranking(
    floren_results_path = "./floren_output",
    h5ad_path           = "./data/binvignat_example.h5ad",
    celltype_col        = "cell_type",
    sample_col          = "patient_id",
)

# 2. Cell-type × gene signed signature matrix
ct_gene_matrix = gene_signatures(
    floren_results_path = "./floren_output",
    h5ad_path           = "./data/binvignat_example.h5ad",
    gene_names          = list(adata.var_names),
    celltype_col        = "cell_type",
    sample_col          = "patient_id",
    top_n_genes         = 20,
)

# 3. Build bipartite graph: cell types + top 15 genes
top_n      = 15
gene_means = ct_gene_matrix.mean(axis=0)
top_genes  = list(gene_means.abs().sort_values(ascending=False).head(top_n).index)

G = nx.Graph()                      # signed scores; the plot scales them itself
for ct in ct_gene_matrix.index:
    G.add_node(ct, size=float(saliency.get(ct, 0.0)))
for g in top_genes:
    G.add_node(g, size=float(gene_means[g]))

flat   = np.abs(ct_gene_matrix[top_genes].values.flatten())
thresh = float(np.percentile(flat[np.isfinite(flat) & (flat > 0)], 75))
for ct in ct_gene_matrix.index:
    for g in top_genes:
        w = float(ct_gene_matrix.at[ct, g])
        if np.isfinite(w) and abs(w) >= thresh:
            G.add_edge(ct, g, weight=w)

# 4. Plot
immune_network_plot(
    G          = G,
    cell_nodes = list(ct_gene_matrix.index),
    gene_nodes = top_genes,
    layout     = "kamada",   # "kamada", "two_ring", "spring", or "spectral"
    save_path  = "./floren_output/plots/immune_network_plot.pdf",
)
```

Node color encodes the signed score (blue < 0 < red) and node size encodes |score|. Edge color encodes the sign of the weight and edge width encodes |weight|. The PDF is self-contained and publication-ready.

---

---

## 🐍 Python Script Example

If you prefer to run the pipeline from a Python script rather than the terminal, a ready-to-use example is provided at [`examples/run_floren.py`](examples/run_floren.py).

```bash
# run from the repository root
python examples/run_floren.py
```

The script calls Steps 1–3 via `subprocess` (same as the terminal commands above), then imports `downstream.py` functions directly and runs all four downstream analyses. Edit the configuration block at the top to point to your dataset:

```python
DATA           = "./data/your_dataset.h5ad"
OUTPUT         = "./floren_output"
PATIENT_ID     = "patient_id"
METADATA_GROUP = "disease"
GNN_EPOCHS     = 100
```

A commented-out `--resume` block is included for restarting interrupted runs.

---

## ✍️ Citation & Acknowledgements

This work was developed at LBAI-UBO. Please cite accordingly if used in academic research.

> Inigo Clemente-Larramendi, Sophie Hillion, Divi Cornec, Christophe Jamin, Nathan Foulquier. FloREN: Decoding Immune Regulatory Networks through Interpretable Graph Transformer Patient Representations. bioRxiv. https://doi.org/10.64898/2026.07.12.738088 (2026)

## 🖥️ Maintainers

Iñigo Clemente Larramendi — inigo.clementelarramendi@univ-brest.fr

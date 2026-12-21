# FLOREN sample-embedding benchmark

Everything needed to compare FLOREN with the other sample (donor) embedding methods on **your own
single-cell dataset**, in one command.

This branch (`floren-sample-benchmarking`) holds only the benchmark. FLOREN itself lives on the
[`main` branch](https://github.com/iclemente99/FLOREN): `envs/setup_envs.sh` downloads it at a fixed
commit, like every other method, so this branch does not need the main code next to it.

```bash
git clone -b floren-sample-benchmarking https://github.com/iclemente99/FLOREN.git FLOREN-benchmark
cd FLOREN-benchmark
```

Then, from that folder:

```bash
python run_benchmark.py --h5ad data.h5ad --out results/ \
    --sample donor_id --disease disease --batch batch --sex sex --celltype cell_type
```

The command runs every method and configuration below in its own environment. It then scores each
sample embedding with **AMI** and **ASW** for every label column (disease, batch, sex and any
`--labels` you add) and draws the **disease vs batch** figure.

![Overview of the benchmark: one h5ad goes through input preparation, 15 sample embeddings from 8 methods, AMI/ASW scoring per label column, and the disease vs batch figure](docs/benchmark_overview.png)

| Step | What it does | Output |
|---|---|---|
| 0. prepare | standardised copy of the input (raw counts, log-normalised counts, labels) | `results/input/` |
| 1. methods | 15 embeddings from 8 methods (table below) | `results/embeddings/<name>.csv` |
| 2. metrics | AMI + ASW per embedding × label column | `results/metrics/metrics_long.csv`, `metrics_wide.csv` |
| 3. plot | disease (y) vs batch (x), AMI and ASW panels, Nature (NPG) palette | `results/figures/disease_vs_batch.pdf/.png` |

---

## GPU requirements at a glance

| Method | Configurations run by default | GPU | Supervised (uses the disease labels) |
|---|---|---|---|
| **PULSAR** | PULSAR-pbmc, PULSAR-aligned | **required** (UCE 33-layer; on CPU it takes days) | no |
| **SampleCLR** | SampleCLR-unsup, SampleCLR-bc, SampleCLR-bc-sup, SampleCLR-sup | recommended (runs on CPU, slowly) | -sup and -bc-sup |
| **FLOREN** | FLOREN-ssl, FLOREN-softmax | recommended (runs on CPU, slowly) | FLOREN-softmax |
| **MrVI** | MrVI-u, MrVI-z | optional: the pinned environment runs it on **CPU** (see below) | no |
| **CloudPred** | CloudPred | no (CPU) | yes |
| **GloScope** | GloScope | no (CPU, R) | no |
| **scFeatures** | scFeatures (needs `--celltype`) | no (CPU, R) | no |
| **Pseudobulk** | Pseudobulk, Pseudobulk-XGB | no (CPU) | Pseudobulk-XGB (out-of-fold) |

SampleCLR-bc and SampleCLR-bc-sup are skipped when no `--batch` is given, and scFeatures is
skipped when no `--celltype` is given.
To keep GPU hours down, run the CPU methods in a CPU job and the three GPU methods in a GPU job,
both with the same `--out` folder (see [slurm/run_benchmark.sh](slurm/run_benchmark.sh)):

```bash
python run_benchmark.py ... --skip PULSAR SampleCLR FLOREN      # CPU job
python run_benchmark.py ... --methods PULSAR SampleCLR FLOREN   # GPU job
```

---

## 1. Installation (once)

The environments are **not** stored in the repository: they are several GB and specific to
each machine. [envs/setup_envs.sh](envs/setup_envs.sh) rebuilds them from the pinned
specifications in [envs/](envs/), using the same versions as the published runs. It runs on Linux
(or an HPC login node) and on Windows from Git Bash, with internet, `git`, and
[`uv`](https://github.com/astral-sh/uv) (installed automatically if missing). On Windows, SampleCLR
gets the CUDA 13 build of torch 2.14.0 from the PyTorch index, because PyPI's Windows torch is CPU-only.

```bash
module load R/4.5.2          # or any R >= 4.5 on PATH (GloScope + scFeatures)
bash envs/setup_envs.sh            # all environments
bash envs/setup_envs.sh bench r    # or only some
```

For FLOREN, setup also unpacks its prior-knowledge table (`Prior_Knowledge_PRECISEADS.csv`, ~1 GB)
from the zip on the `main` branch, so there is nothing to unzip by hand.

| Environment | Python / R | Pinned from | Method code |
|---|---|---|---|
| `bench` | Python 3.10 | [envs/bench/requirements.txt](envs/bench/requirements.txt) | this folder (prepare, metrics, plot, driver) |
| `pulsar` | Python 3.13, torch 2.8.0+cu128 | [envs/pulsar/uv.lock](envs/pulsar/uv.lock) | [snap-stanford/PULSAR](https://github.com/snap-stanford/PULSAR) @ `7a806fe` + [snap-stanford/UCE](https://github.com/snap-stanford/UCE) @ `9c41600`; UCE 33-layer model files (~14 GB, figshare) and PULSAR weights (HuggingFace) are downloaded |
| `mrvi` | Python 3.10, scvi-tools 1.3.3, JAX 0.6.2 | [envs/mrvi/requirements.txt](envs/mrvi/requirements.txt) | `scvi.external.MRVI` |
| `cloudpred` | Python 3.8, torch 1.13.1 | [envs/cloudpred/requirements.txt](envs/cloudpred/requirements.txt) | [bryanhe/CloudPred](https://github.com/bryanhe/CloudPred) @ `c1126f2` + [cloudpred_compat.patch](envs/cloudpred/cloudpred_compat.patch) (two numpy/sklearn API fixes, same behaviour) |
| `sampleclr` | Python 3.10, torch 2.14.0 (CUDA 13) | [envs/sampleclr/requirements.txt](envs/sampleclr/requirements.txt) | [sampleclr-iclr2026/SampleCLR](https://github.com/sampleclr-iclr2026/SampleCLR) @ `918d812` + [sampleclr_published_runs.patch](envs/sampleclr/sampleclr_published_runs.patch) (discriminator fix needed by the batch-correction modes, seed 123: the code of the published runs) |
| `pseudobulk` | Python 3.10, xgboost 2.0.3, optuna 5.0.0 | [envs/pseudobulk/requirements.txt](envs/pseudobulk/requirements.txt) | this folder |
| `Rlib` | R 4.5 + Bioconductor 3.21 | [envs/r/install_r_pkgs.R](envs/r/install_r_pkgs.R) | GloScope 1.6.0, scFeatures 1.8.0 |
| `floren` | Python 3.8, torch 1.13.1 | `env/hgt_env.yml` of FLOREN `main` (needs conda/mamba) | [iclemente99/FLOREN](https://github.com/iclemente99/FLOREN) `main` @ `4380927` (code + prior-knowledge table) |

`envs/*/freeze_hpc.txt` lists every package of the original HPC environments, for reference.
To use an environment you built yourself, pass it explicitly:
`--python floren=/path/to/hgt_env/bin/python` or `--rscript /path/to/Rscript`.

### Test the installation

[tests/run_tests.sh](tests/run_tests.sh) installs the environments, checks that each one imports its
packages, and runs the **whole pipeline on a tiny synthetic dataset**: 24 donors × 80 cells × 300 real
human genes, made by [tests/make_toy_data.py](tests/make_toy_data.py). The run uses `--quick`, i.e.
2 epochs / 2 Optuna trials and few cells, so the scores mean nothing. Finally it checks that every
configuration wrote an embedding with one finite row per donor, got AMI and ASW for disease, batch and
sex, and that the figure exists. It prints PASS / FAIL / SKIP per configuration, with the end of the
log for each failure.

```bash
bash tests/run_tests.sh                 # install + test everything (run it on a GPU node)
bash tests/run_tests.sh --no-install    # environments already built
bash tests/run_tests.sh MrVI GloScope   # only some methods
```

PULSAR is reported as SKIP when no GPU is visible (or with `--cpu-only`), and FLOREN is skipped when
`envs/setup_envs.sh floren` has not been run. Output goes to `tests/out/`
(git-ignored). `--quick` can also be added to any `run_benchmark.py` call to test your own data.

---

## 2. Input

One cell-level `.h5ad` file with:

* **raw integer counts**: `--counts auto` (the default) checks `layers["raw_counts"]`, then
  `layers["counts"]`, then `.raw.X`, then `.X`. Use `--counts <layer>` to choose one;
* **normalised counts** (optional): `--normalized <layer>` (or `raw` / `X`). By default
  (`--normalized compute`) they are computed from the raw counts: library size 1e4 + log1p;
* **cell PCA** (optional), e.g. Harmony-corrected: `--pca <obsm key>` such as `--pca X_pca_harmony`.
  `--pca auto` (the default) uses `obsm["X_pca"]` if present, and `--pca none` lets each method
  compute its own;
* **gene symbols** as `var_names`, or `--gene-symbols <var column>`. PULSAR (UCE) and scFeatures need symbols;
* **Ensembl ids**: FLOREN's prior knowledge is keyed by Ensembl id. The best input has Ensembl
  `var_names` plus `--gene-symbols <var column>`: both are then kept (symbols as names, Ensembl ids
  in `var['gene_ids']`). A symbol-only object with a `var['gene_ids']` column works too. Without
  Ensembl ids FLOREN finds no gene-gene edges, and step 0 prints a note;
* `obs` columns for the **sample** (`--sample`; several columns are joined, e.g. `--sample ind_cov batch_cov`),
  the **disease** label (must be constant within a sample), and optionally `--batch`, `--sex`,
  `--labels <more columns>` and `--celltype`;

```bash
python run_benchmark.py --h5ad data.h5ad --out results/ --sample donor_id --disease disease \
    --batch batch --sex sex --celltype cell_type \
    --counts counts --normalized logcounts --pca X_pca_harmony
```

Which input each method reads:

| Input | Option | Used by |
|---|---|---|
| raw counts | `--counts` | MrVI, PULSAR (UCE), CloudPred (its own log + PCA), Pseudobulk, SampleCLR and FLOREN (gene selection / raw layer) |
| normalised counts | `--normalized` | Pseudobulk-XGB, GloScope (when there is no PCA), scFeatures, FLOREN, SampleCLR (when there is no PCA) |
| cell PCA | `--pca` | SampleCLR, GloScope, FLOREN (GRN step); without one SampleCLR and GloScope compute a PCA from the normalised counts |

MrVI, PULSAR and CloudPred always start from the raw counts, as their methods require.

The input file is never modified. Step 0 writes `results/input/cells.h5ad` (raw counts in
`layers["raw_counts"]`, normalised counts in `layers["logcounts"]`, the cell PCA in `obsm["X_pca"]`), `samples.csv` (one row per sample with the majority value of each label) and
`config.json`. Re-running with the same `--out` but a different input or different columns
stops with an error: use a new `--out` folder.

All options: `python run_benchmark.py --help`.

---

## 3. Default configuration of every method

The settings match the runs behind the paper figures. Each wrapper is in [methods/](methods/),
and its docstring repeats these settings. Interpretability outputs of the original runs (PULSAR
attention, MrVI DA/DE, CloudPred and SampleCLR cell weights, XGBoost SHAP) are **not**
computed here: only the embeddings are needed for the scores.

### PULSAR: `PULSAR-pbmc`, `PULSAR-aligned` (GPU required)
* Input: raw counts + gene symbols. Cells with no gene in UCE's vocabulary are dropped by UCE.
* UCE **33-layer** model (`33l_8ep_1024t_1280.torch`), batch size 32, fp32 matmuls (TF32 off),
  seed 0 → 1280-d cell embeddings.
* PULSAR per sample: **1024 cells** drawn with replacement, **10 draws**, bfloat16 on GPU,
  [CLS] token (512-d). The sample embedding is the **mean over the 10 draws**.
* Models `KuanP/PULSAR-pbmc` and `KuanP/PULSAR-aligned` (loaded offline from `.tools/hf_cache`).

### MrVI: `MrVI-u`, `MrVI-z` (CPU by default)
* scvi-tools 1.3.3 `MRVI` on **raw counts**. If the object has more than 2000 genes, it uses the
  top **2000 HVGs** (seurat_v3, batch-aware when `--batch` is given).
* `setup_anndata(sample_key=<sample>, batch_key=<batch or none>)`, **max 400 epochs**, early stopping
  (patience 30), lr 1e-3, batch size 256, seed 0.
* MrVI-u / MrVI-z: per-cell latent means `u` (sample-unaware) / `z` (sample-aware), **averaged per sample**.
* GPU: the pinned environment (as on HPC) has a CPU-only torch, so scvi-tools runs MrVI on the
  **CPU**. To use a GPU, install `jax[cuda12]==0.6.2` and a CUDA torch build in the `mrvi` environment.

### CloudPred: `CloudPred` (CPU, supervised)
* CloudPred's own preprocessing (`--transform log --pc`): log1p(raw counts) → power-iteration PCA
  fitted on training cells (**100 dims**, 5 iterations, ≤ 10,000 cells) → centred and scaled by the std
  of the first dimension.
* Donor split per disease class (seed 0): **70% train / 15% validation / 15% test**, with at least
  1 validation and 1 test donor per class.
* Diagonal GMM + polynomial classifier, jointly fine-tuned on the disease label
  (upstream `cloudpred.train` for 2 classes, a port of the same loop for > 2 classes).
  **K ∈ {5, 10, 20}**, chosen by validation loss.
* Embedding = **mean GMM responsibility** of each donor's cells (K dims), for all donors
  (the training donors' disease labels were used to fit it).

### GloScope: `GloScope` (CPU, R)
* Cell space: the **cell PCA** from `--pca` (first 50 dims) when there is one; otherwise the normalised
  counts (`--normalized`) → **top 2000 genes by variance** → **PCA 50** (irlba, centred, not scaled).
* `GloScope::gloscope()` with its defaults (**GMM** densities, **KL** divergence) → sample × sample divergence
  (saved in `results/methods/GloScope/gmm_divergence.csv`).
* Embedding = **2-D `MASS::isoMDS`** of the divergence matrix (what `GloScope::plotMDS(k = 2)` does).
* Environment variables: `N_CORES` (set from `--n-cores`), `N_PCS`, `N_HVG`.

### SampleCLR: `SampleCLR-unsup`, `-bc`, `-bc-sup`, `-sup` (GPU recommended)
| Configuration | Tasks |
|---|---|
| SampleCLR-unsup | none (contrastive only, one stage) |
| SampleCLR-bc | batch correction on `--batch` |
| SampleCLR-bc-sup | batch correction + classification of `--disease` |
| SampleCLR-sup | classification of `--disease` |

* Input: the **cell PCA** from `--pca`, used as-is. Without one: HVG (seurat_v3 on raw counts, top 2000,
  batch-aware) → normalised counts (`--normalized`) → scale (max 10) → **PCA 50** (arpack), computed once
  and shared by all configurations.
* Model `large` ([envs/sampleclr/large.json](envs/sampleclr/large.json)): 16 layers, hidden 128,
  8 aggregator heads, 192-d output, XSampleCLR loss (temperature 0.1).
* **1000–2000 cells** sampled per sample, batch size 32 (lowered to n_samples/2 when there are fewer
  than 32 samples), **100 + 100 epochs** (the supervised / batch configurations: contrastive stage, then joint stage).

### scFeatures: `scFeatures` (CPU, R; needs `--celltype`)
* Normalised counts (`--normalized`; default library size 1e4 + log1p) → `scFeatures(type = "scrna", species = "Homo sapiens")`,
  one call per feature type. A failing type is logged in `results/methods/scFeatures/feature_types.csv` and skipped.
* The **13 scRNA feature types**: proportion_raw, proportion_logit, proportion_ratio, gene_mean_celltype,
  gene_prop_celltype, gene_cor_celltype, pathway_gsva, pathway_mean, pathway_prop, CCI,
  gene_mean_aggregated, gene_prop_aggregated, gene_cor_aggregated. They are concatenated.
* Cells without a cell type are dropped. Environment variables: `FEATURE_TYPES`, `SPECIES`, `N_CORES`.

### Pseudobulk: `Pseudobulk`, `Pseudobulk-XGB` (CPU)
* **Pseudobulk**: mean raw count per gene over each sample's cells.
* **Pseudobulk-XGB** (supervised): features = mean log-normalised expression per sample;
  stratified **K-fold CV** (K = min(5, smallest class)). Per fold: **Optuna TPE, 25 trials** (median
  pruning) scored by weighted F1 with 20-round early stopping (3-fold inner CV below 100 training samples,
  else a 20% hold-out), refit with n_estimators × 1.2 (max 300).
  Embedding = **out-of-fold class probabilities**, so no sample is embedded by a model that saw its label.

### FLOREN: `FLOREN-ssl`, `FLOREN-softmax` (GPU recommended)
* FLOREN `src/floren_input.py`: autoencoder **150 epochs**, GRN cutoff **0.7**, count layer `logcounts`.
* FLOREN `src/floren_training.py`: **150 epochs**, early-stopping patience 100, hidden 128, 8 heads,
  25 sampled graphs per epoch, 32 patients per batch, min_count 0, raw layer `raw_counts`,
  supervised head on `--disease`, cell-type knockouts on `--celltype` when given.
* FLOREN-ssl = self-supervised patient embedding (`layer_ssl.csv`). FLOREN-softmax = softmax of the
  class logits (`layer_class.csv`).
* Runs on GPU 0 when one is visible, otherwise on CPU.

---

## 4. Scores

For every embedding and every label column (samples with a missing label are left out for that label):

* **Preprocessing** (as in the paper): scFeatures → drop constant / non-finite columns, z-score,
  PCA ≤ 50; Pseudobulk → CP10K + log1p, z-score, PCA ≤ 50; every other embedding → PCA to ≤ 50
  dimensions when it has more.
* **AMI**: adjusted mutual information between k-means clusters (k = number of label classes,
  `random_state=42`, `n_init=10`) and the true labels.
* **ASW**: silhouette width of the true label groups (Euclidean).

Both scores are 0 at chance and 1 for perfect separation. A good embedding has a **high disease**
score and a **low batch** score: the top-left corner of the figure.

**Supervised methods** (squares in the figure) see the disease labels during training. Only
Pseudobulk-XGB is embedded out-of-fold. CloudPred, SampleCLR-sup / -bc-sup and FLOREN-softmax
embed donors whose labels they were trained on, exactly as in the published comparison. Their
disease scores are therefore not comparable with those of the unsupervised methods.

---

## 5. Output folder

```
results/
  input/       cells.h5ad, samples.csv, config.json
  methods/     per-method working files (trained models, UCE output, PCA caches, CloudPred split, ...)
  embeddings/  <configuration>.csv     one row per sample (index = sample id)
  metrics/     metrics_long.csv, metrics_wide.csv
  figures/     disease_vs_<nuisance>.pdf / .png
  logs/        one log per step / method
  run_status.csv
```

Re-running the same command **resumes**: finished embeddings are skipped. `--force` rewrites the
selected embeddings but reuses trained models and caches in `methods/`. Delete
`results/methods/<Method>/` to retrain a method from scratch. Other useful options:

```bash
--methods MrVI PULSAR-pbmc   # run only these methods / configurations
--skip PULSAR                # leave some out
--only metrics               # one step: prepare | methods | metrics | plot
--nuisance batch sex         # one figure per x-axis column (default: --batch)
--dry-run                    # print the commands without running them
```

`python metrics.py --out results/` and `python plot.py --out results/`
can also be run on their own (e.g. after adding embeddings computed elsewhere to `results/embeddings/`).

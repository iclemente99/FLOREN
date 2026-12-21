# Manuscript figures

There is one executed notebook per main figure. For every analysis, a notebook explains how it is obtained
(inputs, statistics, encoding), computes or reads the numbers, and draws them as a figure of its own, shown
inline.

| notebook | figure |
|---|---|
| `Fig2.ipynb` | Patient embeddings on simulated data (S1–S7) |
| `Fig3.ipynb` | Ground-truth recovery, S7 differential abundance / expression, SPARE ranking on the immune datasets |
| `Fig4.ipynb` | Rheumatoid arthritis (Binvignat) and multiple sclerosis (Straeten, Schafflick) |
| `Fig5.ipynb` | Systemic lupus erythematosus (Perez) and the knock-out transfer to Nehar-Belaid |

`figlib/` holds the shared drawing helpers:
- `binvignat.py`, `straeten.py`, `perez.py`, `immune.py`, `simulated.py`: the drawing functions;
- `fig2_labels.py`: where the method names sit in the small Fig. 2 scatter plots;
- `show.py`: saves and shows each figure (`show.panel`);
- `compose.py`: vector crops of PDF pages (used by the supplementary figures);
- `config.py`: the data locations.

## Running the notebooks

The notebooks need two kinds of input that live outside this repository:
- the benchmark result tables, the dataset evaluation scripts and their tables (and the analysis scripts whose
  plotting helpers the panels reuse);
- for Fig. 4 and Fig. 5, the trained FLOREN runs and the `.h5ad` objects. From these the notebooks recompute the
  node scores per cell type, patient UMAPs, niches, communication, program activities and the Status trend.

Their locations are set in `paths_local.json`, which is git-ignored so that no local paths are committed:

1. Copy `paths_local.example.json` to `paths_local.json` and fill in the folders.
2. Run a notebook from this folder (`jupyter nbconvert --to notebook --execute --inplace Fig2.ipynb`).

Each figure is also written to `output/<Figure>/<name>.svg` and `.pdf`, cropped to its content; `output/` is
git-ignored.

Requirements: Python 3.10 with matplotlib, pandas, numpy, scipy, networkx, anndata, lxml, pymupdf, Pillow,
IPython and Jupyter (nbconvert).

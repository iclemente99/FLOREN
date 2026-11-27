# Manuscript figures

There is one executed notebook per main figure. Each notebook explains how every panel is obtained (inputs,
statistics, encoding), draws the A4 page, and shows the result inline.

| notebook | figure |
|---|---|
| `Fig2.ipynb` | Patient embeddings on simulated data (S1–S7) |
| `Fig3.ipynb` | Ground-truth recovery, S7 differential abundance / expression, immune datasets, SPARE ranking |
| `Fig4.ipynb` | Rheumatoid arthritis (Binvignat) and multiple sclerosis (Straeten, Schafflick) |
| `Fig5.ipynb` | Systemic lupus erythematosus (Perez) and the knock-out transfer to Nehar-Belaid |

`figlib/` holds the shared drawing helpers:
- `binvignat.py`, `straeten.py`, `perez.py`, `immune.py`: the panel-drawing functions;
- `compose.py`: places vector crops of earlier pages into the SVG and prints it to PDF;
- `show.py`: inline previews;
- `config.py`: the data locations.

## Running the notebooks

The notebooks need two kinds of input that live outside this repository:
- the benchmark result tables, the dataset evaluation scripts and their tables (and the analysis scripts whose
  plotting helpers the panels reuse);
- for Fig. 4 and Fig. 5, the trained FLOREN runs and the `.h5ad` objects. From these the notebooks recompute the
  node scores per cell type, patient UMAPs, niches, communication, program activities and the Status trend. Their locations are set
in `paths_local.json`, which is git-ignored so that no local paths are committed:

1. Copy `paths_local.example.json` to `paths_local.json` and fill in the folders.
2. Run a notebook from this folder (`jupyter nbconvert --to notebook --execute --inplace Fig2.ipynb`).

Each run writes `output/<Figure>.svg` and `.pdf`; `output/` is git-ignored.

Requirements: Python 3.10 with matplotlib, pandas, numpy, scipy, networkx, anndata, lxml, pymupdf, Pillow and
IPython. PDF printing also needs Chrome or Chromium, used headless.

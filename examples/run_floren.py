"""
FLOREN Pipeline — Python Example
=================================
Shows how to run the full pipeline programmatically from a Python script
instead of calling the scripts directly from the terminal.

Usage:
    python examples/run_floren.py

Run from the repository root so that relative paths resolve correctly.
Adjust DATA, OUTPUT, and the parameters below to match your dataset.
"""

import subprocess
import sys
import os

# ── Configuration ─────────────────────────────────────────────────────────────

PYTHON = sys.executable                               # same interpreter that runs this script
DATA   = "./data/binvignat_example.h5ad"              # path to your AnnData h5ad file
OUTPUT = "./floren_output"                            # all outputs land here

PATIENT_ID     = "patient_id"                        # adata.obs column with sample IDs
METADATA_GROUP = "disease"                           # adata.obs column with group labels (e.g. disease vs control)
MIN_COUNT      = 0                                   # min expression threshold for gene-cell edges

AE_EPOCHS  = 150      # autoencoder epochs for graph construction (Step 1)
GNN_EPOCHS = 100      # HGT training epochs (Step 2)
GRN_CUTOFF = 0.9      # gene-regulatory network edge cutoff (0 = all edges, 1 = none)


# ── Step 1 — Build heterogeneous graphs ───────────────────────────────────────
# Runs gene/cell autoencoders and infers the gene-regulatory network.
# Output: embeddings, gene-gene connections, cell names — all in OUTPUT/.

print("\n" + "="*60)
print("  STEP 1 — Graph construction (floren_input.py)")
print("="*60)

subprocess.run(
    [PYTHON, "src/floren_input.py",
     "--adata_path",    DATA,
     "--output_path",   OUTPUT,
     "--epochs",        str(AE_EPOCHS),
     "--grn_cutoff",    str(GRN_CUTOFF),
     # optional: add --cell_comm_path if you have cell-cell communication CSVs
     # "--cell_comm_path", "./data/cell_connections/",
     ],
    check=True,
)


# ── Step 2 — Train HGT ────────────────────────────────────────────────────────
# Trains the Heterogeneous Graph Transformer with a self-supervised contrastive
# objective and a supervised classification head.
# Output: model, patient/cell/gene embeddings, explanations and plots_att/ in OUTPUT/.

print("\n" + "="*60)
print("  STEP 2 — HGT training (floren_training.py)")
print("="*60)

subprocess.run(
    [PYTHON, "src/floren_training.py",
     "--adata_path",     DATA,
     "--output_path",    OUTPUT,
     "--result_dir",     OUTPUT,
     "--epochs",         str(GNN_EPOCHS),
     "--patient_id",     PATIENT_ID,
     "--metadata_group", METADATA_GROUP,
     "--min_count",      str(MIN_COUNT),
     "--celltype_col",   "cell_type",       # cell-type knockouts + plots_att cell-type rankings
     # "--att_reference", "control",        # control class of a binary run (default: control-like name)
     # "--att_celltype_cols", "cell_type,fine_type",   # several annotation levels for plots_att
     ],
    check=True,
)

# ── Step 2 (resume) ───────────────────────────────────────────────────────────
# If the training above was interrupted (e.g. SLURM OOM or time limit),
# uncomment the block below and re-run this script.  FLOREN will pick up
# exactly where it stopped — no changes to the other steps are needed.
#
# subprocess.run(
#     [PYTHON, "src/floren_training.py",
#      "--adata_path",     DATA,
#      "--output_path",    OUTPUT,
#      "--result_dir",     OUTPUT,
#      "--epochs",         str(GNN_EPOCHS),
#      "--patient_id",     PATIENT_ID,
#      "--metadata_group", METADATA_GROUP,
#      "--min_count",      str(MIN_COUNT),
#      "--resume",                             # <-- resume from last checkpoint
#      ],
#     check=True,
# )


# ── Step 3 (optional) — Rebuild plots_att alone ───────────────────────────────
# Step 2 already writes OUTPUT/plots_att/ (attention x gradient readouts of the trained model):
#   binary run   plots_att/            T = z_case - z_control (control = --att_reference, else a control-like name)
#   K classes    plots_att/<class>/    T_c = z_c - mean(z), one-vs-rest per class
#   each: <celltype col>/cells_ranking.pdf/.csv, <celltype col>/gene_signature_10.pdf/.csv,
#         gene_embedding_shift.pdf/.csv, explain_summary.csv, scores/ (per-patient node and edge scores)
# Run floren_att.py to rebuild it (e.g. with other cell-type columns, or --plots_only for figures only).
# Finished patients are skipped, so a rerun resumes.

print("\n" + "="*60)
print("  STEP 3 — plots_att (floren_att.py, figures only)")
print("="*60)

subprocess.run(
    [PYTHON, "src/floren_att.py",
     "--adata_path",     DATA,
     "--result_dir",     OUTPUT,
     "--patient_id",     PATIENT_ID,
     "--metadata_group", METADATA_GROUP,
     "--celltype_cols",  "cell_type",
     "--plots_only",
     ],
    check=True,
)

print("\n" + "="*60)
print("  FLOREN pipeline complete.")
print(f"  Outputs in: {os.path.abspath(OUTPUT)}")
print("    model/ loss/ job_cache/                      trained model, losses, patient graphs")
print("    floren_patient_embeddings/layers/            patient x dims per layer (ssl, g/l 32-128, class)")
print("    floren_gene_embeddings/ floren_cell_embeddings/   node embeddings per patient")
print("    floren_explanations/                         per-patient node / edge explanations + summary")
print("    plots_att/                                   attention x gradient readouts and figures")
print("  The functions in src/downstream.py remain importable for custom analyses.")
print("="*60)

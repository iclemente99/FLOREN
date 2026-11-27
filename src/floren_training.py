################################################################
#
# MODULES
#
################################################################

import gc
import pandas as pd
import numpy as np
import os
import re
import random
import time
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim

import warnings as _warnings
from warnings import filterwarnings
filterwarnings("ignore")

from sklearn.model_selection import train_test_split

def _t2np(t):
    """Tensor → numpy, compatible with numpy 1.x and 2.x."""
    t = t.detach().cpu().float()
    try:
        return t.numpy()
    except RuntimeError:
        return np.asarray(t)

import scanpy as sc
import psutil

from scipy.sparse import load_npz

from reduction_leaky import reduction, apply_AE
from utils import debuginfoStr, build_graph
from sub_sample import sub_sample
from pyHGT.model import GNN
from floren_explain import (augment_subgraph, uniform_view_sampler, make_targets,
                            describe_targets, set_keep_att, explain_patient,
                            write_classes, write_summary)

#---------------------------------------------------------------
#
#         SEED AND DEVICE SETUP
#
#---------------------------------------------------------------

seed = 42
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Arguments
parser = argparse.ArgumentParser(description='Training GNN on gene-cell graph')

# Sampling
parser.add_argument('--n_batch', type=int, default=25, help='Number of batches (sampled graphs) per epoch')
parser.add_argument('--cell_rate', type=float, default=0.1)
parser.add_argument('--gene_rate', type=float, default=0.1)
parser.add_argument('--batch_patients', type=int, default=32,
                    help='Maximum number of patients sampled per training epoch. '
                         'When the training set is larger than this value a random '
                         'subset is drawn at the start of each epoch (without '
                         'replacement), ensuring every patient is seen with equal '
                         'probability over many epochs. Validation always uses all '
                         'patients. Default: 32.')
parser.add_argument('--graph_pruning', type=float, default=1.0,
                    help='Fraction of cells (and highly-connected genes) to retain in the '
                         'cached positive graph. Range (0, 1]. Default 1.0 = full graph. '
                         'When < 1.0, connectivity-biased pruning is applied once at cache '
                         'time: cells are sampled uniformly; genes are ranked by their '
                         'connection count to the sampled cells and the top fraction is kept. '
                         'Changing this value requires clearing the job cache.')

# Result
parser.add_argument('--data_name', type=str, default='FLOREN', help='Dataset name tag')
parser.add_argument('--reduction', type=str, default='AE', help='Feature extraction method: pca, raw, AE')
parser.add_argument('--in_dim', type=int, default=256, help='AE bottleneck dimension')
parser.add_argument('--floren_grn', type=str, default='True', help='Use FLOREN GRN inference')

# HGTSSL
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--n_hid', type=int, default=128, help='GNN hidden dimension')
parser.add_argument('--n_heads', type=int, default=8, help='Number of attention heads')
parser.add_argument('--n_layers', type=int, default=2, help='Number of GNN layers')
parser.add_argument('--dropout', type=float, default=0.0, help='Dropout ratio')
parser.add_argument('--lr', type=float, default=0.0005, help='Learning rate')
parser.add_argument('--batch_size', type=int, help='Number of output nodes for training')
parser.add_argument('--layer_type', type=str, default='hgt', help='GNN layer type')
parser.add_argument('--loss', type=str, default='kl', help='Loss for GAE')
parser.add_argument('--factor', type=float, default=0.5, help='LR scheduler attenuation factor')
parser.add_argument('--rf', type=float, default=0.0, help='Regularization weight')
parser.add_argument('--cuda', type=int, default=1, help='0 = GPU0, else CPU')
parser.add_argument('--rep', type=str, default='T', help='Precision truncation')
parser.add_argument('--AEtype', type=int, default=1, help='AE type: 1=embedding AE, 2=HGT node AE')
parser.add_argument('--optimizer', type=str, default='adamw', help='Optimizer')
parser.add_argument('--test_size', type=float, default=0.2, help='Fraction of data for test set')
parser.add_argument('--val_size', type=float, default=0.2, help='Fraction of data for validation set')
parser.add_argument('--patience', type=int, default=30, help='Epochs without val improvement before early stop')
parser.add_argument('--resume', action='store_true',
                    help='Resume training from checkpoint_latest.pt saved in model_dir')
parser.add_argument('--weight_contrastive', type=float, default=0.1,
                    help='Weight of the self-supervised contrastive loss term')
parser.add_argument('--weight_classification', type=float, default=0.9,
                    help='Weight of the supervised classification loss term. '
                         'Set to 0 to disable the classification objective entirely '
                         '(the MLP head still runs forward but contributes no gradient).')

# Explanations (post-training inference)
parser.add_argument('--explain_views', type=int, default=200,
                    help='Random augmentation view pairs per patient used for Monte Carlo '
                         'explanations and for the averaged patient predictions/embeddings. '
                         'The classifier only ever sees these views during training. '
                         '0 disables the Monte Carlo part (single random view pair, legacy behaviour).')
parser.add_argument('--explain_ko_views', type=int, default=50,
                    help='Number of the Monte Carlo view pairs reused for cell-type knockouts '
                         '(requires --celltype_col).')
parser.add_argument('--explain_full_graph', type=str, default='True',
                    help='Also explain the full graph (deterministic, covers every edge). '
                         'Set False if the full graph does not fit in memory with gradients.')
parser.add_argument('--explain_seed', type=int, default=0,
                    help='Seed for the explanation views; each patient is reseeded with it.')
parser.add_argument('--celltype_col', type=str, default=None,
                    help='adata.obs column with cell types. Enables cell-type knockouts and '
                         'adds the cell type to the node explanation files.')

# Attention x gradient readouts -> <result_dir>/plots_att/ (see floren_att.py)
parser.add_argument('--plots_att', type=str, default='True',
                    help='Build <result_dir>/plots_att/ after training (cell-type rankings, gene signatures, '
                         'gene embedding shift; binary: target vs reference, K classes: one folder per class).')
parser.add_argument('--att_celltype_cols', type=str, default=None,
                    help='Comma-separated adata.obs cell-type columns for plots_att (default: --celltype_col).')
parser.add_argument('--att_reference', type=str, default=None,
                    help='Control class of a binary run for plots_att (default: a control-like class name, '
                         'e.g. Healthy / HD / Control / normal, else the first class).')
parser.add_argument('--att_views', type=int, default=50,
                    help='View pairs for the view-averaged logits in plots_att/explain_summary.csv.')

# Data directories
parser.add_argument('--data_path', default='./data/', type=str, help='Path to FLOREN data')
parser.add_argument('--output_path', default='./floren_output', type=str, help='Path to graph construction outputs')
parser.add_argument('--cell_comm_path', default=None, type=str, help='Path to cell-cell communication matrices')
parser.add_argument('--result_dir', default=None, type=str, help='Path for FLOREN outputs (defaults to output_path)')
parser.add_argument('--patient_id', default='patient_id', type=str,
                    help='adata.obs column with the patient identifier')
parser.add_argument('--metadata_group', default='disease', type=str,
                    help='adata.obs column with the group label')
parser.add_argument('--count_layer', default='logcounts', type=str,
                    help='adata.layer name with log-normalized counts')
parser.add_argument('--min_count', default=0, type=int,
                    help='Minimum expression count to establish a gene-cell edge (exclusive). '
                         'Applied to raw counts when available (see --raw_layer).')
parser.add_argument('--raw_layer', default=None, type=str,
                    help='adata.layers key that holds raw integer counts for min_count thresholding. '
                         'If not set, auto-detects raw counts from adata.raw.X or adata.X. '
                         'Falls back to --count_layer with a warning when min_count > 0.')
parser.add_argument('--adata_path', default='./data/binvignat_example.h5ad', type=str,
                    help='Path to adata object')
parser.add_argument('--job_cache_dir', default=None, type=str,
                    help='Directory for pre-computed subgraph job cache (defaults to result_dir/job_cache)')

args = parser.parse_args()

sample_name = args.data_name
patient_id = args.patient_id
count_layer = args.count_layer
metadata_group = args.metadata_group
min_count = args.min_count

# result_dir falls back to output_path if not explicitly provided
if args.result_dir is None:
    args.result_dir = args.output_path

job_cache_dir = args.job_cache_dir if args.job_cache_dir else os.path.join(args.result_dir, "job_cache")
os.makedirs(job_cache_dir, exist_ok=True)

output_path = args.output_path
embeddings_path = os.path.join(output_path, "embeddings")
connections_path = os.path.join(output_path, "connections")
gene_embeddings_norm_path = os.path.join(embeddings_path, "gene_embeddings_norm")
cell_embeddings_norm_path = os.path.join(embeddings_path, "cell_embeddings_norm")

if args.cuda == 0:
    device = torch.device("cuda:0")
    print("Using CUDA GPU0")
else:
    device = torch.device("cpu")
    print("Using CPU")

# AMP setup
use_amp = (device.type == 'cuda')
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

#---------------------------------------------------------------
#
#                 DATA LOADING
#
#---------------------------------------------------------------

print("Loading adata object")
adata = sc.read_h5ad(args.adata_path)
inds = np.unique(adata.obs[patient_id].values.astype(str))
gene_names = adata.var_names
n_genes = len(adata.var_names)

h_n = min(n_genes, args.in_dim)

#---------------------------------------------------------------
#
#            RAW COUNT SOURCE DETECTION  (for min_count binarization)
#
#  min_count is meant to be a raw-count threshold ("a gene must appear
#  at least N times in a cell to form an edge").  Applying it to log-
#  normalized counts (the default count_layer) gives a meaningless
#  cutoff that does not correspond to any integer raw count.
#
#  Detection priority (evaluated once at startup):
#    1. --raw_layer        explicit user-supplied layer name
#    2. adata.raw.X        standard scanpy raw slot (pre-normalization)
#    3. adata.X            if values are detected as integer counts
#    4. count_layer        fallback; warns when min_count > 0
#
#---------------------------------------------------------------

def _is_integer_like(mat, n_sample: int = 5000) -> bool:
    """Return True if *mat* looks like raw integer counts (no fractional values)."""
    arr = mat.toarray() if hasattr(mat, "toarray") else np.asarray(mat)
    if np.issubdtype(arr.dtype, np.integer):
        return True
    flat = arr.ravel()
    nonzero = flat[flat != 0]
    if len(nonzero) == 0:
        return True   # all-zero matrix → ambiguous, treat as compatible
    sample = nonzero[:n_sample]
    return bool(np.allclose(sample, np.floor(sample), atol=1e-6))


# --- one-time raw-source detection ---
_raw_mode = None      # 'layer' | 'raw_X' | 'adata_X' | 'fallback'
_raw_col_idx = None   # int array: column indices mapping adata.raw.var → adata.var_names

if args.raw_layer is not None:
    if args.raw_layer not in adata.layers:
        raise KeyError(
            f"--raw_layer '{args.raw_layer}' not found in adata.layers. "
            f"Available: {list(adata.layers.keys())}"
        )
    _raw_mode = "layer"
    print(f"min_count thresholding: using explicit layer '{args.raw_layer}'")

elif getattr(adata, "raw", None) is not None and getattr(adata.raw, "X", None) is not None:
    _raw_var = pd.Index(adata.raw.var_names)
    _col_idx = _raw_var.get_indexer(adata.var_names)
    if (_col_idx >= 0).all():
        # Check a single row to test for integer-likeness (avoids loading full matrix)
        _raw_row = adata.raw.X[0, :]
        _raw_row_arr = (_raw_row.toarray() if hasattr(_raw_row, "toarray") else np.asarray(_raw_row)).ravel()
        if _is_integer_like(_raw_row_arr):
            _raw_mode = "raw_X"
            _raw_col_idx = _col_idx
            print("min_count thresholding: using adata.raw.X (raw counts)")
        else:
            print("WARNING: adata.raw.X found but values do not look like integer counts — skipping")
    else:
        _missing = list(adata.var_names[_col_idx < 0])[:5]
        print(f"WARNING: adata.raw.X found but {(_col_idx < 0).sum()} gene(s) in adata.var_names "
              f"are absent from adata.raw.var_names (e.g. {_missing}) — skipping")

if _raw_mode is None:
    if _is_integer_like(adata.X):
        _raw_mode = "adata_X"
        print("min_count thresholding: using adata.X (detected as integer counts)")
    else:
        _raw_mode = "fallback"
        if min_count > 0:
            _warnings.warn(
                f"\n  WARNING: --min_count={min_count} will be applied to the normalized layer "
                f"'{count_layer}' because no raw integer count matrix was found "
                f"(checked: --raw_layer, adata.raw.X, adata.X).\n"
                f"  Values in '{count_layer}' are likely log-normalized, so the threshold "
                f"does NOT correspond to a meaningful raw count cutoff.\n"
                f"  Fix: store raw counts in a layer and pass --raw_layer <name>, or ensure "
                f"adata.raw.X / adata.X contain raw integer counts.",
                UserWarning, stacklevel=1,
            )
        else:
            print(f"min_count thresholding: using normalized layer '{count_layer}' "
                  f"(min_count=0 → 'expressed at all', semantically correct for log-normalized data)")


def _binarize_gene_cell(adata_subset) -> np.ndarray:
    """
    Return a [genes × cells] binary numpy array for *adata_subset*.
    Edge exists (1) if raw count > min_count, absent (0) otherwise.
    Uses the best available count source determined at startup (_raw_mode).
    """
    if _raw_mode == "layer":
        mat = adata_subset.layers[args.raw_layer]

    elif _raw_mode == "raw_X":
        # adata.raw.X rows follow adata.obs order; boolean-index the patient rows
        obs_mask = adata.obs[patient_id].isin(adata_subset.obs[patient_id].unique()).values
        mat = adata.raw.X[obs_mask, :][:, _raw_col_idx]

    elif _raw_mode == "adata_X":
        mat = adata_subset.X

    else:  # 'fallback' — normalized count_layer
        mat = adata_subset.layers[count_layer]

    arr = (mat.toarray() if hasattr(mat, "toarray") else np.asarray(mat)).T.copy()
    arr[arr <= min_count] = 0
    arr[arr > min_count]  = 1
    return arr


#---------------------------------------------------------------
#
#            GENERATE HETEROGENEOUS PATIENT GRAPHS
#
#---------------------------------------------------------------

cell_names = pd.read_csv(os.path.join(output_path, "All_AUC_Cell_names.csv"))
samples_names = []
for name in cell_names['0']:
    samples_names.append(re.split('__', name, 2)[0])

files = list(set(samples_names))
files = [f[1:] if f.startswith("\\") else f for f in files]

patient_graphs = []

print("\nGENERATING PATIENT GRAPHS")
for patient_name in files:
    print(f"    Processing patient: {patient_name}")

    # Gene-cell adjacency: binarize expression matrix by count threshold.
    # _binarize_gene_cell() applies min_count to raw counts (not log-normalized),
    # using the source detected once at startup (_raw_mode).
    adata_subset = adata[adata.obs[patient_id].isin([patient_name])]
    gene_cell = _binarize_gene_cell(adata_subset)

    # Gene-gene adjacency
    npz_path = os.path.join(connections_path, f"{patient_name}_gene_gene_connections.npz")
    csv_path = os.path.join(connections_path, f"{patient_name}_gene_gene_connections.csv")

    if os.path.exists(npz_path):
        genes_f = pd.DataFrame(
            load_npz(npz_path).toarray(),
            index=sorted(gene_names), columns=sorted(gene_names)
        )
    else:
        # Fallback to CSV for backward compatibility
        gene_gene = pd.read_csv(csv_path)
        gene_gene.drop(columns=gene_gene.columns[0], axis=1, inplace=True)
        gene_gene.set_index(gene_gene.columns, inplace=True)
        genes_intrsct = list(set(gene_names) & set(gene_gene.columns))
        genes_f = gene_gene[genes_intrsct]
        genes_f = genes_f.loc[genes_intrsct]
        missing = list(set(gene_names) - set(genes_intrsct))
        genes_f = np.concatenate([np.array(genes_f), np.zeros((genes_f.shape[0], len(missing)))], axis=1)
        genes_f = pd.DataFrame(
            np.concatenate([genes_f, np.zeros((len(missing), genes_f.shape[1]))], axis=0))
        genes_f.columns = genes_intrsct + missing
        genes_f.set_index(genes_f.columns, inplace=True)
        genes_f = genes_f.reindex(sorted(genes_f.columns), axis=1)
        genes_f = genes_f.reindex(sorted(genes_f.index), axis=0)
        np.fill_diagonal(genes_f.values, 0)
        genes_f[genes_f > 0] = 1

    # Cell-cell adjacency
    if args.cell_comm_path is None:
        cells_f = pd.DataFrame(np.zeros([gene_cell.shape[1], gene_cell.shape[1]]))
    else:
        cells_f = pd.read_csv(os.path.join(args.cell_comm_path, f"{patient_name}.csv"))
        cells_f.set_index(cells_f.columns[0], inplace=True)

    # Gene and cell embeddings — kept on CPU
    genes_files = pd.read_csv(os.path.join(gene_embeddings_norm_path, f"{patient_name}_AE_Emb_Genes.csv"))
    genes_files.drop(genes_files.columns[0], axis=1, inplace=True)
    encoded = torch.tensor(genes_files.values, dtype=torch.float32)   # stays on CPU

    cells_files = pd.read_csv(os.path.join(cell_embeddings_norm_path, f"{patient_name}_AE_Emb_Cells.csv"))
    cells_files.drop(cells_files.columns[0], axis=1, inplace=True)
    encoded2 = torch.tensor(cells_files.values, dtype=torch.float32)   # stays on CPU

    graph = build_graph(gene_cell, genes_f, cells_f, encoded, encoded2)

    patient_graphs.append({
        "name": patient_name,
        "graph": graph,
        "cells_idx": cell_names[cell_names['0'].str.contains(patient_name)].index.values
    })

print(f"Built {len(patient_graphs)} patient graphs")
debuginfoStr('Build Graph finished')

################################################################
#
# OUTPUT DIRECTORY SETUP
#
################################################################

file0 = f'sample_{sample_name}_epoch_{args.epochs}_n_hid_{args.n_hid}_nheads_{args.n_heads}_lr_01_n_batch{args.n_batch}'
model_dir = args.result_dir + '/model/'
loss_dir  = args.result_dir + '/loss/'
os.makedirs(model_dir, exist_ok=True)
os.makedirs(loss_dir, exist_ok=True)

checkpoint_path = os.path.join(model_dir, 'checkpoint_latest.pt')

################################################################
#
# TRAIN / VAL / TEST SPLIT
#
################################################################

print("Splitting into training, validation, and test sets")
metadata = adata.obs[[patient_id, metadata_group]]
metadata = metadata.groupby(patient_id).first().reset_index()
metadata["group"] = metadata[metadata_group].astype("category").cat.codes
num_groups = int(metadata['group'].max()) + 1


def stratified_split_graphs(patient_graphs, metadata_df, test_size=0.15, val_size=0.15, random_state=42):
    meta_lookup = dict(zip(metadata_df[patient_id].astype(str), metadata_df["group"]))
    patient_names = [pg["name"] for pg in patient_graphs]
    labels = [meta_lookup[name] for name in patient_names]
    n_classes = len(set(labels))
    # Fall back to non-stratified split if dataset is too small for stratified sampling
    use_stratify = int(len(labels) * test_size) >= n_classes
    train_val_graphs, test_graphs, train_val_labels, test_labels = train_test_split(
        patient_graphs, labels,
        test_size=test_size, stratify=labels if use_stratify else None, random_state=random_state
    )
    relative_val_size = val_size / (1 - test_size)
    use_stratify_val = int(len(train_val_labels) * relative_val_size) >= n_classes
    train_graphs, val_graphs, train_labels, val_labels = train_test_split(
        train_val_graphs, train_val_labels,
        test_size=relative_val_size, stratify=train_val_labels if use_stratify_val else None, random_state=random_state
    )
    return train_graphs, val_graphs, test_graphs


train_graphs, val_graphs, test_graphs = stratified_split_graphs(
    patient_graphs, metadata, test_size=args.test_size, val_size=args.val_size
)
print(f"Train: {len(train_graphs)} | Val: {len(val_graphs)} | Test: {len(test_graphs)}")
debuginfoStr('Graph split finished')

################################################################
#
# MODEL AND OPTIMIZER
#
################################################################

# FIX 2: gradient checkpointing trades recomputation for activation memory.
# For large graphs (thousands of nodes, millions of edges) this can cut backward-pass
# RAM by 50-60% at the cost of ~30% extra forward compute per layer.
gnn = GNN(
    conv_name=args.layer_type,
    in_dim=h_n,
    n_hid=args.n_hid,
    n_heads=args.n_heads,
    n_layers=args.n_layers,
    dropout=args.dropout,
    num_types=2,
    num_relations=7,
    use_RTE=False,
    n_labels=num_groups,
    use_grad_checkpoint=True,
).to(device)

if args.optimizer == 'adamw':
    optimizer = torch.optim.AdamW(gnn.parameters(), lr=args.lr)
elif args.optimizer == 'adam':
    optimizer = torch.optim.Adam(gnn.parameters(), lr=args.lr)
elif args.optimizer == 'sgd':
    optimizer = torch.optim.SGD(gnn.parameters(), lr=args.lr)
elif args.optimizer == 'adagrad':
    optimizer = torch.optim.Adagrad(gnn.parameters(), lr=args.lr)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 'min', factor=args.factor, patience=args.patience, verbose=True)

################################################################
#
# LOSS FUNCTIONS
#
################################################################

contrastive_loss_fn = nn.BCEWithLogitsLoss()
classification_loss_fn = nn.CrossEntropyLoss()

nb_epochs = args.epochs
weight_contrastive = args.weight_contrastive
weight_classification = args.weight_classification

patience = args.patience
counter = 0
best_model_loss = float('inf')

training_losses = []
validation_losses = []
contrastive_losses = []
classification_losses = []
total_losses = []

start_epoch = 0
best_model_path = None   # set when a new best is saved; persisted in checkpoint
if args.resume:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"--resume set but no checkpoint found at {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    gnn.load_state_dict(ckpt['gnn_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])
    scheduler.load_state_dict(ckpt['scheduler_state'])
    start_epoch           = ckpt['epoch'] + 1
    best_model_loss       = ckpt['best_model_loss']
    best_model_path       = ckpt.get('best_model_path')
    counter               = ckpt['counter']
    training_losses       = ckpt['training_losses']
    validation_losses     = ckpt['validation_losses']
    contrastive_losses    = ckpt['contrastive_losses']
    classification_losses = ckpt['classification_losses']
    print(f"Resumed from epoch {start_epoch} | Best val loss so far: {best_model_loss:.4f}")

################################################################
#
# DISK-CACHED SUBGRAPH JOBS
#
################################################################

def _pruned_cache_path(cache_dir, patient_name):
    """Return the .pt path for the training job, encoding graph_pruning in the name.

    Embedding the pruning rate prevents stale-cache collisions when --graph_pruning
    is changed between runs.  Default (1.0) produces '{patient}.pt', which is also
    the full-graph path, so no extra file is written when pruning is not used.
    """
    gp = args.graph_pruning
    if abs(gp - 1.0) < 1e-9:
        return os.path.join(cache_dir, f"{patient_name}.pt")
    return os.path.join(cache_dir, f"{patient_name}_gp{gp:.2f}.pt")


def _full_cache_path(cache_dir, patient_name):
    """Return the .pt path for the full-graph (inference) job — always {patient}.pt."""
    return os.path.join(cache_dir, f"{patient_name}.pt")


def _job_to_tensors(job, graph):
    """Convert a sub_sample() output tuple into the tensors saved in a .pt file."""
    feature, time_info, edge_list, indxs, og_gene_indxs, og_cell_indxs = job
    node_dict   = {}
    node_feature = []
    node_type    = []
    edge_index   = []
    edge_type_l  = []
    edge_time_l  = []
    node_num = 0
    types = graph.get_types()
    for t in types:
        node_dict[t] = [node_num, len(node_dict)]
        node_num += len(feature[t])
    for t in types:
        t_i = node_dict[t][1]
        node_feature.insert(t_i, torch.tensor(feature[t], dtype=torch.float16))
        node_type += [node_dict[t][1] for _ in range(len(feature[t]))]
    edge_dict = {e[2]: i for i, e in enumerate(graph.get_meta_graph())}
    edge_dict['self'] = len(edge_dict)
    for target_type in edge_list:
        for source_type in edge_list[target_type]:
            for relation_type in edge_list[target_type][source_type]:
                for ti, si in edge_list[target_type][source_type][relation_type]:
                    tid = ti + node_dict[target_type][0]
                    sid = si + node_dict[source_type][0]
                    edge_index.append([sid, tid])
                    edge_type_l.append(edge_dict.get(relation_type, 0))
                    edge_time_l.append(120)

    nf  = torch.cat((node_feature[0], node_feature[1]), 0)  # float16 on CPU
    nt  = torch.IntTensor(node_type)
    et  = torch.IntTensor(edge_time_l)
    ei  = torch.LongTensor(edge_index).t()
    ety = torch.IntTensor(edge_type_l)
    return nf, nt, et, ei, ety, og_gene_indxs, og_cell_indxs


def save_jobs_to_disk(graphs, cache_dir):
    """Cache the graph jobs for every patient as .pt files on CPU.

    Two files are written per patient when --graph_pruning < 1.0:
      • {patient}_gp{rate}.pt  — pruned training graph (connectivity-biased):
            cells   : uniform random sample of floor(graph_pruning × n_cells) cells.
            genes   : ranked by connection count to the sampled cells; top
                      floor(graph_pruning × n_genes) retained.
      • {patient}.pt           — full graph, always kept for inference.

    When --graph_pruning == 1.0 only {patient}.pt is written (same file serves both
    purposes, identical to the previous behaviour).

    Both files are generated while the graph objects are still in memory (before the
    RAM-saving free step), so no re-reading of data is needed later.

    The two augmentation views (aug1, aug2) are still generated online during
    training by augment_subgraph(), providing fresh randomness every epoch.

    Skips any file that already exists on disk.
    """
    gp = args.graph_pruning
    use_pruning = gp < 1.0 - 1e-9

    for patient in graphs:
        patient_name  = patient['name']
        train_path    = _pruned_cache_path(cache_dir, patient_name)
        infer_path    = _full_cache_path(cache_dir, patient_name)
        need_train    = not os.path.exists(train_path)
        need_infer    = not os.path.exists(infer_path)

        if not need_train and not need_infer:
            continue

        graph = patient['graph']
        adata_subset = adata[adata.obs[patient_id].isin([patient_name])]
        _layer = adata_subset.layers[count_layer]
        transformed_matrix = (_layer.toarray() if hasattr(_layer, "toarray") else np.asarray(_layer)).T
        gene_cell = transformed_matrix

        n_genes = gene_cell.shape[0]
        n_cells = gene_cell.shape[1]

        # --- Full-graph job (inference) ---
        if need_infer:
            full_job = sub_sample(graph, gene_cell,
                                  n_cells, n_genes,
                                  n_genes, n_cells,
                                  query=True)
            torch.save(list(_job_to_tensors(full_job, graph)), infer_path)

        # --- Pruned job (training) — only when graph_pruning < 1.0 ---
        if use_pruning and need_train:
            sampling_size = max(1, int(n_cells * gp))
            gene_size     = max(1, int(n_genes * gp))
            pruned_job = sub_sample(graph, gene_cell,
                                    sampling_size, gene_size,
                                    n_genes, n_cells,
                                    query=False)
            torch.save(list(_job_to_tensors(pruned_job, graph)), train_path)


def _load_job(cache_path, device):
    """Load a .pt job file and cast tensors to the right dtype/device."""
    nf, nt, et, ei, ety, og_gene_indxs, og_cell_indxs = torch.load(cache_path, map_location='cpu')
    nf  = nf.float().to(device)    # float16 -> float32
    nt  = nt.long().to(device)     # int32   -> int64
    et  = et.long().to(device)     # int32   -> int64
    ei  = ei.to(device)            # already int64
    ety = ety.long().to(device)    # int32   -> int64
    return nf, nt, et, ei, ety, og_gene_indxs, og_cell_indxs


def load_patient_job(patient_name, cache_dir, device):
    """Load the pruned training job for one patient (or the full job when not pruning)."""
    return _load_job(_pruned_cache_path(cache_dir, patient_name), device)


def load_full_patient_job(patient_name, cache_dir, device):
    """Load the full-graph job for one patient — always used for inference."""
    return _load_job(_full_cache_path(cache_dir, patient_name), device)


# Cache the positive-graph job for every patient once before training.
# When --graph_pruning < 1.0 a connectivity-biased subgraph is stored instead of
# the full graph (connectivity-biased gene selection; uniform random cell sampling).
# Subgraph augmentation views are generated online during training (augment_subgraph).
_gp = args.graph_pruning
if abs(_gp - 1.0) < 1e-9:
    print("Caching full-graph jobs to disk...")
else:
    print(f"Caching graph jobs to disk (graph_pruning={_gp:.2f}: "
          f"~{int(_gp*100)}% cells, top-connected ~{int(_gp*100)}% genes)...")
save_jobs_to_disk(patient_graphs, job_cache_dir)
debuginfoStr('Pre-generated jobs for all patients')

# FIX 1+4: free the heavy Graph objects and adata expression layers now that all
# subgraph jobs are safely cached to disk.  save_jobs_to_disk() was the last
# consumer of both; training only needs patient names and the .pt files.
for _p in patient_graphs:
    _p.pop('graph', None)
    _p.pop('cells_idx', None)
del patient_graphs
for _lyr in list(adata.layers.keys()):
    del adata.layers[_lyr]
gc.collect()
debuginfoStr('Graph objects and adata layers freed')

gnn.to(device)


def get_memory_usage():
    process = psutil.Process(os.getpid())
    mem_gb = process.memory_info().rss / (1024 ** 3)
    gpu_mem_gb = 0
    if torch.cuda.is_available():
        gpu_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        torch.cuda.reset_peak_memory_stats()
    return mem_gb, gpu_mem_gb

################################################################
#
# TRAINING LOOP
#
################################################################

print("\nSTARTING FLOREN TRAINING")
loop_start = time.time()
for epoch in range(start_epoch, nb_epochs):
    epoch_start = time.time()
    gnn.train()
    random.shuffle(train_graphs)
    # Patient batching: if the training set is larger than --batch_patients, draw a
    # fresh random subset each epoch.  When the set is smaller it has no effect.
    epoch_patients = train_graphs[:args.batch_patients]
    epoch_contrastive = 0.0
    epoch_classification = 0.0
    epoch_total = 0.0

    for patient in epoch_patients:
        patient_name = patient['name']
        grp = metadata.loc[metadata[patient_id].astype(str) == patient_name, 'group'].values
        if len(grp) == 0:
            raise ValueError(f"Patient {patient_name} not found in metadata")
        group_id = int(grp[0])
        labels_class = torch.tensor([group_id], device=device, dtype=torch.long)

        # Load the cached full-graph (positive/query) job
        nf, nt, et, ei, ety, _, _ = load_patient_job(patient_name, job_cache_dir, device)

        # Generate two fresh random subgraph augmentation views for this training step.
        # Using augment_subgraph() here (instead of pre-computed sub_sample jobs) means
        # the model sees different random node subsets at every epoch, providing proper
        # data augmentation diversity for the contrastive objective.
        aug1 = augment_subgraph(nf, nt, et, ei, ety, args.gene_rate, args.cell_rate)
        aug2 = augment_subgraph(nf, nt, et, ei, ety, args.gene_rate, args.cell_rate)

        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits, ret_class = gnn.forward(
                nf,      nt,      et,      ei,      ety,       # full positive graph
                *aug1,                                          # augmentation view 1
                *aug2,                                          # augmentation view 2
            )

            num_nodes = nf.shape[0]
            lbl_1 = torch.ones(1, num_nodes).to(device)
            lbl_2 = torch.zeros(1, num_nodes).to(device)
            lbl = torch.cat((lbl_1, lbl_2), dim=1)

            contrastive_loss = contrastive_loss_fn(logits, lbl)
            classification_loss = classification_loss_fn(ret_class.view(1, -1), labels_class)
            loss = weight_contrastive * contrastive_loss + weight_classification * classification_loss

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        epoch_contrastive += contrastive_loss.item()
        epoch_classification += classification_loss.item()
        epoch_total += loss.item()

        del nf, nt, et, ei, ety, aug1, aug2
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()

    epoch_contrastive /= len(epoch_patients)
    epoch_classification /= len(epoch_patients)
    epoch_total /= len(epoch_patients)

    training_losses.append(epoch_total)
    contrastive_losses.append(epoch_contrastive)
    classification_losses.append(epoch_classification)
    total_losses.append(epoch_total)

    # Validation
    gnn.eval()
    val_contrastive = 0.0
    val_classification = 0.0
    val_total = 0.0
    val_correct = 0
    val_total_count = 0

    with torch.no_grad():
        for patient in val_graphs:
            patient_name = patient['name']
            grp = metadata.loc[metadata[patient_id] == patient_name, 'group'].values
            if len(grp) == 0:
                raise ValueError(f"Patient {patient_name} not found in metadata")
            group_id = int(grp[0])
            labels_class = torch.tensor([group_id], device=device, dtype=torch.long)

            nf, nt, et, ei, ety, _, _ = load_patient_job(patient_name, job_cache_dir, device)
            aug1 = augment_subgraph(nf, nt, et, ei, ety, args.gene_rate, args.cell_rate)
            aug2 = augment_subgraph(nf, nt, et, ei, ety, args.gene_rate, args.cell_rate)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits, ret_class = gnn.forward(
                    nf, nt, et, ei, ety,
                    *aug1,
                    *aug2,
                )

                num_nodes = nf.shape[0]
                lbl_1 = torch.ones(1, num_nodes).to(device)
                lbl_2 = torch.zeros(1, num_nodes).to(device)
                lbl = torch.cat((lbl_1, lbl_2), dim=1)

                contrastive_loss = contrastive_loss_fn(logits, lbl)
                classification_loss = classification_loss_fn(ret_class.view(1, -1), labels_class)
                loss = weight_contrastive * contrastive_loss + weight_classification * classification_loss

            val_contrastive += contrastive_loss.item()
            val_classification += classification_loss.item()
            val_total += loss.item()

            outputs = torch.softmax(ret_class, dim=-1)
            predicted = torch.argmax(outputs).item()
            true_label = labels_class.item()
            val_correct += (predicted == true_label)
            val_total_count += 1

            del nf, nt, et, ei, ety, aug1, aug2
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            gc.collect()

    val_contrastive /= len(val_graphs)
    val_classification /= len(val_graphs)
    val_total /= len(val_graphs)
    val_acc = val_correct / val_total_count
    validation_losses.append(val_total)

    # Step scheduler on validation loss
    scheduler.step(val_total)

    print(f"Epoch {epoch + 1}/{nb_epochs} | Train loss: {epoch_total:.6f} | "
          f"Train Contr: {epoch_contrastive:.6f} | Train Class: {epoch_classification:.6f} | "
          f"Val loss: {val_total:.6f} | Val acc: {val_acc:.4f} | "
          f"time: {(time.time() - epoch_start) / 60:.1f} min")

    # Early stopping on validation loss
    model0 = f'{args.data_name}_epoch_{args.epochs}_n_hid_{args.n_hid}_nheads_{args.n_heads}_lr_01_n_batch{args.n_batch}'
    if val_total < best_model_loss:
        best_model_loss = val_total
        counter = 0
        best_model_path = os.path.join(model_dir, model0)
        state = {
            'model': gnn.state_dict(),
            'optimizer': scheduler.state_dict(),
            'epoch': epoch
        }
        os.makedirs(model_dir, exist_ok=True)
        torch.save(state, best_model_path)
    else:
        counter += 1
        if counter >= patience:
            print(f"Early stopping at epoch {epoch + 1}. Best val loss: {best_model_loss:.6f}")
            break

    # Save latest checkpoint so training can be resumed if killed
    torch.save({
        'epoch':               epoch,
        'gnn_state':           gnn.state_dict(),
        'optimizer_state':     optimizer.state_dict(),
        'scheduler_state':     scheduler.state_dict(),
        'best_model_loss':     best_model_loss,
        'best_model_path':     best_model_path,
        'counter':             counter,
        'training_losses':     training_losses,
        'validation_losses':   validation_losses,
        'contrastive_losses':  contrastive_losses,
        'classification_losses': classification_losses,
    }, checkpoint_path)

# Save loss history
loss_history = pd.DataFrame({
    "epoch": list(range(1, len(training_losses) + 1)),
    "train_total": training_losses,
    "train_contrastive": contrastive_losses,
    "train_classification": classification_losses,
    "val_total": validation_losses
})
loss_history.to_csv(os.path.join(loss_dir, model0 + ".csv"), index=False)
debuginfoStr('FLOREN training finished')

ram_usage, vram_usage = get_memory_usage()
print(f"Training complete | Best val loss: {best_model_loss:.4f} | "
      f"RAM: {ram_usage:.2f}GB | VRAM: {vram_usage:.2f}GB | "
      f"Time: {(time.time() - loop_start) / 60:.1f} min")

# Save final model checkpoint
state = {'model': gnn.state_dict(), 'optimizer': scheduler.state_dict(), 'epoch': epoch}
final_model0 = f'Final_{args.data_name}_epoch_{args.epochs}_n_hid_{args.n_hid}_nheads_{args.n_heads}_lr_01_n_batch{args.n_batch}'
torch.save(state, model_dir + final_model0)

################################################################
#
# APPLY GNN TO FULL GRAPHS (INFERENCE)
#
################################################################

gene_dir       = args.result_dir + '/floren_gene_embeddings/'
cell_dir       = args.result_dir + '/floren_cell_embeddings/'
patient_emb_dir        = args.result_dir + '/floren_patient_embeddings/'
patient_emb_dir_layers = args.result_dir + '/floren_patient_embeddings/layers/'
os.makedirs(gene_dir, exist_ok=True)
os.makedirs(cell_dir, exist_ok=True)
os.makedirs(patient_emb_dir, exist_ok=True)
os.makedirs(patient_emb_dir_layers, exist_ok=True)

# Load best saved model (use tracked path so resume runs find the original best)
_best_path = best_model_path if best_model_path and os.path.exists(best_model_path) \
             else os.path.join(model_dir, model0)
state = torch.load(_best_path, map_location=lambda storage, loc: storage)
print(f"Loaded best model from {_best_path}")

# Re-instantiate GNN with the same in_dim used during training (h_n)
gnn = GNN(
    conv_name=args.layer_type,
    in_dim=h_n,
    n_hid=args.n_hid,
    n_heads=args.n_heads,
    n_layers=args.n_layers,
    dropout=args.dropout,
    num_types=2,
    num_relations=7,
    n_labels=num_groups,
    use_RTE=False
).to(device)
gnn.load_state_dict(state['model'])
gnn.eval()

all_graphs = train_graphs + val_graphs + test_graphs

################################################################
#
# EXPLANATIONS (see floren_explain.py for what each score means)
#
################################################################

explain_dir = args.result_dir + '/floren_explanations/'
os.makedirs(explain_dir, exist_ok=True)
explain_full_graph = str(args.explain_full_graph).lower() in ('true', '1', 'yes')
explain_supported = args.layer_type == 'hgt' and set_keep_att(gnn)
if not explain_supported:
    print(f"WARNING: explanations need --layer_type hgt (got '{args.layer_type}'); skipping them")

_class_names = [str(c) for c in metadata[metadata_group].astype('category').cat.categories]
explain_targets = make_targets(num_groups, device)
print(describe_targets(_class_names))
write_classes(explain_dir, _class_names)

_split_of = {**{g['name']: 'train' for g in train_graphs},
             **{g['name']: 'val' for g in val_graphs},
             **{g['name']: 'test' for g in test_graphs}}
_sample_view = uniform_view_sampler(args.gene_rate, args.cell_rate)

_explain_summary = []

_layer_accum = {n: {} for n in ['ssl', 'g32', 'l32', 'g64', 'l64', 'g128', 'l128', 'class']}

print("\nSAVING PATIENT REPRESENTATIONS")
for patient in all_graphs:
    patient_name = patient['name']
    print(f"    Saving patient: {patient_name}")
    # Inference always runs on the full graph regardless of --graph_pruning.
    # load_full_patient_job() uses {patient}.pt which is always the complete graph.
    nf, nt, et, ei, ety, og_gene_indxs, og_cell_indxs = load_full_patient_job(patient_name, job_cache_dir, device)
    # Reseed per patient so the views (and the h_n shuffle) are reproducible
    torch.manual_seed(args.explain_seed)
    aug1 = augment_subgraph(nf, nt, et, ei, ety, args.gene_rate, args.cell_rate)
    aug2 = augment_subgraph(nf, nt, et, ei, ety, args.gene_rate, args.cell_rate)

    with torch.no_grad():
        logits, ret_class = gnn.forward(
            nf, nt, et, ei, ety,
            *aug1,
            *aug2,
        )
        # Node embeddings = clean full-graph pass h_0. The DGI corruption h_n is
        # anti-aligned with h_0 and carries no node identity, so it is not mixed in.
        cell_embs = gnn.cells_0
        gene_embs = gnn.genes_0
        emb_nhid = _t2np(gnn.emb_104)
        g_32  = _t2np(gnn.g_32)
        l_32  = _t2np(gnn.l_32)
        g_64  = _t2np(gnn.g_64)
        l_64  = _t2np(gnn.l_64)
        g_128 = _t2np(gnn.g_128)
        l_128 = _t2np(gnn.l_128)

    if explain_supported:
        adata_subset = adata[adata.obs[patient_id].isin([patient_name])]
        grp = metadata.loc[metadata[patient_id].astype(str) == patient_name, 'group'].values
        row, mc = explain_patient(
            gnn, (nf, nt, et, ei, ety), og_gene_indxs, og_cell_indxs,
            adata_subset.var_names, adata_subset.obs_names, n_genes,
            explain_targets, _class_names, explain_dir, patient_name,
            label=_class_names[int(grp[0])] if len(grp) else '',
            split=_split_of.get(patient_name, ''),
            celltypes=({args.celltype_col: adata_subset.obs[args.celltype_col].values}
                       if args.celltype_col is not None else None),
            n_views=args.explain_views, n_ko_views=args.explain_ko_views,
            full_graph=explain_full_graph,
            seed=args.explain_seed, sample_view=_sample_view)
        _explain_summary.append(row)
        if mc is not None:
            # Patient predictions/embeddings: average over the same view pairs instead
            # of a single random pair (outputs: cat, classifier, g_32, l_32, ...).
            (_cat, ret_class, _g32, _l32, _g64, _l64, _g128, _l128) = mc['mlp_mean']
            emb_nhid, g_32, l_32, g_64, l_64, g_128, l_128 = (
                _t2np(x) for x in (_cat, _g32, _l32, _g64, _l64, _g128, _l128))
        del mc

    patient_embedding = np.concatenate(
        [arr.flatten() for arr in [emb_nhid, g_32, l_32, g_64, l_64, g_128, l_128, _t2np(ret_class)]]
    )

    adata_subset = adata[adata.obs[patient_id].isin([patient_name])]

    # Full graph: rows are in job order; put them back in the original obs/var order.
    _og_g = np.asarray(og_gene_indxs, dtype=np.int64)
    _og_c = np.asarray(og_cell_indxs, dtype=np.int64)
    _ce, _ge = _t2np(cell_embs), _t2np(gene_embs)
    cell_embs = np.full((adata_subset.n_obs, _ce.shape[1]), np.nan, dtype=np.float32)
    cell_embs[_og_c] = _ce
    gene_embs = np.full((adata_subset.n_vars, _ge.shape[1]), np.nan, dtype=np.float32)
    gene_embs[_og_g] = _ge
    pd.DataFrame(cell_embs, index=adata_subset.obs_names).to_csv(
        os.path.join(cell_dir, f"{patient_name}_cell_embs.csv"))
    pd.DataFrame(gene_embs, index=adata_subset.var_names).to_csv(
        os.path.join(gene_dir, f"{patient_name}_gene_embs.csv"))

    # Accumulate layer vectors for the /layers/ CSVs (rows=patients, cols=dims)
    _layer_accum['ssl'][patient_name]   = emb_nhid.flatten()
    _layer_accum['g32'][patient_name]   = g_32.flatten()
    _layer_accum['l32'][patient_name]   = l_32.flatten()
    _layer_accum['g64'][patient_name]   = g_64.flatten()
    _layer_accum['l64'][patient_name]   = l_64.flatten()
    _layer_accum['g128'][patient_name]  = g_128.flatten()
    _layer_accum['l128'][patient_name]  = l_128.flatten()
    _layer_accum['class'][patient_name] = _t2np(ret_class).flatten()

    # Keep legacy flat file in root for backwards compatibility
    file_name = f'sample_{patient_name}_epoch_{args.epochs}_n_hid_{args.n_hid}_nheads_{args.n_heads}_lr_01_n_batch{args.n_batch}'
    np.savetxt(os.path.join(patient_emb_dir, f"{file_name}.csv"), patient_embedding, delimiter=",")

    del nf, nt, et, ei, ety, aug1, aug2
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    gc.collect()

print("Saved embeddings and explanations for all patients")

write_summary(_explain_summary, explain_dir, explain_targets)

# Save /layers/ CSVs: one file per layer, rows=patients, columns=embedding dims
for _lname, _rows in _layer_accum.items():
    _df = pd.DataFrame(_rows).T   # patients × dims
    _df.index.name = 'patient'
    _df.to_csv(os.path.join(patient_emb_dir_layers, f"layer_{_lname}.csv"))
print(f"Saved per-layer patient matrices -> {patient_emb_dir_layers}")

################################################################
#
# ATTENTION x GRADIENT READOUTS -> <result_dir>/plots_att/ (floren_att.py)
#
################################################################

if str(args.plots_att).lower() in ('true', '1', 'yes'):
    if args.layer_type != 'hgt':
        print(f"WARNING: plots_att needs --layer_type hgt (got '{args.layer_type}'); skipped")
    else:
        import floren_att
        _att_cols = [c.strip() for c in (args.att_celltype_cols or args.celltype_col or '').split(',') if c.strip()]
        _att_kw = dict(celltype_cols=_att_cols, reference=args.att_reference, views=args.att_views,
                       job_cache_dir=job_cache_dir, adata_path=args.adata_path, overwrite=True)
        _att_obs = adata.obs[list(dict.fromkeys([patient_id, metadata_group] + _att_cols))]
        try:
            floren_att.run_plots_att(args.result_dir, _att_obs, adata.var_names, patient_id, metadata_group,
                                     model=gnn, device=device, **_att_kw)
        except getattr(torch.cuda, "OutOfMemoryError", RuntimeError):
            # full-graph gradients did not fit on the GPU: finish on the CPU; the patients scored before
            # the OOM came from this model (the caches were cleared first) and are kept
            print("plots_att: CUDA out of memory, continuing on the CPU")
            torch.cuda.empty_cache()
            floren_att.run_plots_att(args.result_dir, _att_obs, adata.var_names, patient_id, metadata_group,
                                     model=gnn.cpu(), device=torch.device('cpu'), **dict(_att_kw, overwrite=False))

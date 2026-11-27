################################################################
#
# MODULES
#
################################################################

import pandas as pd
import numpy as np
import os
import itertools
import random
import argparse
import copy

import torch

from warnings import filterwarnings
filterwarnings("ignore")

def _t2np(t):
    """Tensor → numpy, compatible with numpy 1.x and 2.x."""
    t = t.detach().cpu().float()
    try:
        return t.numpy()
    except RuntimeError:
        return np.asarray(t)  # uses __array__ protocol, bypasses torch numpy bridge

from reduction_leaky import reduction, apply_AE
from utils import debuginfoStr, build_graph
from sub_sample import sub_sample

import scipy
import dcor
from statsmodels.stats.multitest import multipletests
from scipy.sparse import csr_matrix, save_npz

import scanpy as sc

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
parser = argparse.ArgumentParser(description='Build heterogeneous graph input for FLOREN')

# Sampling
parser.add_argument('--n_batch', type=int, default=25, help='Number of batch (sampled graphs) for each epoch')
parser.add_argument('--cell_rate', type=float, default=0.9)
parser.add_argument('--gene_rate', type=float, default=0.3)

# Result
parser.add_argument('--data_name', type=str, default='FLOREN', help='The name for dataset')
parser.add_argument('--reduction', type=str, default='AE', help='Feature extraction method: pca, raw, AE')
parser.add_argument('--in_dim', type=int, default=256, help='Number of hidden dimensions (AE bottleneck)')
parser.add_argument('--dc_grn', type=str, default='False',
                    help='If True, use distance correlation for GRN inference (slow); else Pearson')
parser.add_argument('--grn_cutoff', type=float, default=0.7,
                    help='Posterior probability cutoff for data-driven gene-gene edges (prior-knowledge pairs are always kept)')
parser.add_argument('--grn_pi_base', type=float, default=0.03,
                    help='GRN prior edge probability for gene pairs without prior-knowledge support')
parser.add_argument('--grn_pi_max', type=float, default=0.5,
                    help='GRN prior edge probability for gene pairs with maximal prior-knowledge support')
parser.add_argument('--grn_n_perm', type=int, default=3,
                    help='GRN permutations used to calibrate the association null distribution')
parser.add_argument('--grn_min_meta_frac', type=float, default=0.1,
                    help='GRN: genes detected in fewer than this fraction of metacells carry no evidence')
parser.add_argument('--grn_cells_per_metacell', type=int, default=20,
                    help='GRN: average number of cells per k-means metacell')
parser.add_argument('--epochs', type=int, default=1000, help='Number of AE training epochs')
parser.add_argument('--cuda', type=int, default=1, help='0 = GPU0, else CPU')
parser.add_argument('--AEtype', type=int, default=1, help='AEtype: 1=embedding AE, 2=HGT node AE')
parser.add_argument('--optimizer', type=str, default='adamw', help='Optimizer')

# Data directories
parser.add_argument('--data_path', default='./data/', type=str, help='Path to data directory')
parser.add_argument('--output_path', default='./floren_output/', type=str,
                    help='Path to folder for graph construction outputs')
parser.add_argument('--cell_comm_path', default=None, type=str,
                    help='Path to folder with cell-cell communication adjacency matrices')
parser.add_argument('--patient_id', default='patient_id', type=str,
                    help='adata.obs column with the patient identifier')
parser.add_argument('--count_layer', default='logcounts', type=str,
                    help='adata.layer name with the log-normalized counts')
parser.add_argument('--adata_path', default='./data/binvignat_example.h5ad', type=str,
                    help='Path to adata object')
parser.add_argument('--save_intermediate_grn', action='store_true', default=False,
                    help='Save intermediate GRN matrices (correlation, bayesian, prior knowledge) to CSV. Large files.')
parser.add_argument('--ae_cell_subsample', default=None, type=int,
                    help='Randomly subsample this many cells for gene/cell autoencoder training '
                         '(model_gene\'s input width scales with total cells, which can exceed GPU '
                         'memory on very large datasets). Default None = use all cells, unchanged behavior.')

args = parser.parse_args()
sample_name = args.data_name

output_path = args.output_path
embeddings_path = os.path.join(output_path, "embeddings")
gene_embeddings_path = os.path.join(embeddings_path, "gene_embeddings")
cell_embeddings_path = os.path.join(embeddings_path, "cell_embeddings")
connections_path = os.path.join(output_path, "connections")
os.makedirs(gene_embeddings_path, exist_ok=True)
os.makedirs(cell_embeddings_path, exist_ok=True)
os.makedirs(connections_path, exist_ok=True)

if args.cuda == 0:
    device = torch.device("cuda:0")
    print("Using CUDA GPU0")
else:
    device = torch.device("cpu")
    print("Using CPU")

#---------------------------------------------------------------
#
#                 DATA PROCESSING
#
#---------------------------------------------------------------

print("Loading adata object")
adata = sc.read_h5ad(args.adata_path)

gene_names = adata.var_names
n_genes = len(adata.var_names)
patient_id = args.patient_id
count_layer = args.count_layer

h_n = min(n_genes, args.in_dim)

inds = np.unique(adata.obs[patient_id].values.astype(str))

# D1 — PASS 1: count cells per patient and collect names (no data copies)
cells = []
cell_counts = []
for ind in range(len(inds)):
    adata_subset = adata[adata.obs[patient_id].astype(str).isin([inds[ind]])]
    n_c = adata_subset.shape[0]
    patient_name = inds[ind]
    cells.append([patient_name + '__' + col for col in adata_subset.obs_names])
    cell_counts.append(n_c)

total_cells = sum(cell_counts)

# D1 — PASS 2: fill pre-allocated float32 array (eliminates O(n_patients) np.concatenate copies)
gene_cell = np.zeros((n_genes, total_cells), dtype=np.float32)
col = 0
for ind in range(len(inds)):
    adata_subset = adata[adata.obs[patient_id].isin([inds[ind]])]
    _layer = adata_subset.layers[count_layer]
    f_matrix = (_layer.toarray() if hasattr(_layer, "toarray") else np.asarray(_layer)).astype(np.float32).T
    n_c = f_matrix.shape[1]
    gene_cell[:, col:col + n_c] = f_matrix
    col += n_c

print(f"    Total genes: {gene_cell.shape[0]}")
print(f"    Total cells: {gene_cell.shape[1]}")

# I2 — Optional cell subsampling for AE training. model_gene's input width
# equals the number of cells it's trained on (see reduction_leaky.AE), so on
# very large datasets that can blow past GPU memory regardless of batch size.
# Subsampling bounds model_gene's size while cell embeddings (model_cell,
# always dim=n_genes) still get applied to every real cell afterward.
if args.ae_cell_subsample is not None and args.ae_cell_subsample < total_cells:
    _rng = np.random.RandomState(seed)
    ae_cell_idx = np.sort(_rng.choice(total_cells, size=args.ae_cell_subsample, replace=False))
    gene_cell_ae = gene_cell[:, ae_cell_idx]
    print(f"    AE cell subsampling: using {args.ae_cell_subsample}/{total_cells} cells "
          f"for the gene/cell autoencoder")
else:
    ae_cell_idx = None
    gene_cell_ae = gene_cell

#---------------------------------------------------------------
#
#            AUTOENCODER TRAINING
#
#---------------------------------------------------------------

print("\nRUNNING AE")
epochs = args.epochs
if args.reduction == 'AE':
    model_gene, model_cell, losses, losses2 = reduction(args.reduction, gene_cell_ae, device, h_n, epochs=epochs)
    pd.DataFrame(losses).to_csv(os.path.join(embeddings_path, "All_AE_Genes_loss.csv"))
    pd.DataFrame(losses2).to_csv(os.path.join(embeddings_path, "All_AE_Cells_loss.csv"))
else:
    model_gene = None
    model_cell = None
    print("Modify FLOREN to accept your dimensionality reduction method or object")

#---------------------------------------------------------------
#
#            PER-PATIENT EMBEDDINGS
#
#---------------------------------------------------------------

print("Processing samples individually")

all_cells = list(itertools.chain.from_iterable(cells))
pd.DataFrame(all_cells).to_csv(os.path.join(output_path, "All_AUC_Cell_names.csv"))

patient_gene_embeddings = []
patient_cell_embeddings = []
if args.reduction == 'AE':
    cell_encoded = apply_AE(gene_cell, device, h_n, model_cell, cell=True)

    # I1 — Allocate patient_gene_cell once outside the per-patient loop.
    # Sized to match whatever model_gene was actually trained on (full cell
    # count, or the --ae_cell_subsample width) — its input width is fixed at
    # training time, so this buffer must match it exactly.
    patient_gene_cell = np.zeros(gene_cell_ae.shape, dtype=np.float32)

    start_idx = 0
    for i, (patient_cells, n_cells) in enumerate(zip(cells, cell_counts)):
        patient_name = inds[i]
        print(f"    Processing patient: {patient_name}")

        patient_cell_emb = cell_encoded[start_idx:start_idx + n_cells]
        patient_cell_embeddings.append(patient_cell_emb)
        cell_embedding_file = os.path.join(cell_embeddings_path, f"{patient_name}_AE_Emb_Cells.csv")
        pd.DataFrame(_t2np(patient_cell_emb), index=patient_cells).to_csv(cell_embedding_file)
        start_idx += n_cells

        # I1 — fill patient columns, use, then reset (reuses buffer instead of allocating each iteration)
        col_start = start_idx - n_cells
        col_end   = start_idx
        if ae_cell_idx is None:
            sub_start, sub_end = col_start, col_end
        else:
            # This patient's cells are a contiguous block in the full cell
            # ordering; subsampling (via a sorted index) preserves relative
            # order, so this patient's subsampled cells are also contiguous
            # within gene_cell_ae — searchsorted finds that sub-range.
            sub_start = int(np.searchsorted(ae_cell_idx, col_start))
            sub_end   = int(np.searchsorted(ae_cell_idx, col_end))
            if sub_start == sub_end:
                print(f"    WARNING: patient {patient_name} has 0/{n_cells} cells in the AE "
                      f"subsample -- its gene embedding will be all-zero")
            else:
                print(f"    Patient {patient_name}: {sub_end - sub_start}/{n_cells} cells in AE subsample")

        patient_gene_cell[:, sub_start:sub_end] = gene_cell_ae[:, sub_start:sub_end]
        gene_encoded = apply_AE(patient_gene_cell, device, h_n, model_gene, cell=False)
        patient_gene_cell[:, sub_start:sub_end] = 0.0  # reset for next patient

        patient_gene_embeddings.append(gene_encoded)
        gene_embedding_file = os.path.join(gene_embeddings_path, f"{patient_name}_AE_Emb_Genes.csv")
        pd.DataFrame(_t2np(gene_encoded), index=gene_names).to_csv(gene_embedding_file)
else:
    start_idx = 0
    for i, (patient_cells, n_cells) in enumerate(zip(cells, cell_counts)):
        patient_name = inds[i]
        print(f"    Processing patient (raw): {patient_name}")

        patient_cell_emb = torch.tensor(gene_cell[:, start_idx:start_idx + n_cells].T, dtype=torch.float32).to(device)
        patient_cell_embeddings.append(patient_cell_emb)
        cell_embedding_file = os.path.join(cell_embeddings_path, f"{patient_name}_Raw_Emb_Cells.csv")
        pd.DataFrame(_t2np(patient_cell_emb), index=patient_cells).to_csv(cell_embedding_file)

        patient_gene_emb = torch.tensor(gene_cell[:, start_idx:start_idx + n_cells], dtype=torch.float32).to(device)
        patient_gene_embeddings.append(patient_gene_emb)
        gene_embedding_file = os.path.join(gene_embeddings_path, f"{patient_name}_Raw_Emb_Genes.csv")
        pd.DataFrame(_t2np(patient_gene_emb), index=gene_names).to_csv(gene_embedding_file)

        start_idx += n_cells

debuginfoStr('Feature extraction finished')

#---------------------------------------------------------------
#
#            GLOBAL NORMALIZATION OF ALL EMBEDDINGS
#
#---------------------------------------------------------------

gene_embeddings_norm_path = os.path.join(embeddings_path, "gene_embeddings_norm")
cell_embeddings_norm_path = os.path.join(embeddings_path, "cell_embeddings_norm")
os.makedirs(gene_embeddings_norm_path, exist_ok=True)
os.makedirs(cell_embeddings_norm_path, exist_ok=True)

print("Starting GLOBAL normalization of all patient embeddings...")

all_gene_np = [_t2np(emb) for emb in patient_gene_embeddings]
all_cell_np = [_t2np(emb) for emb in patient_cell_embeddings]

all_genes_concat = np.vstack(all_gene_np)
all_cells_concat = np.vstack(all_cell_np)
all_nodes_concat = np.vstack([all_genes_concat, all_cells_concat])

print(f"Total nodes for normalization: {all_nodes_concat.shape[0]}")


def normalize_embeddings(X):
    return (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)


all_nodes_normalized = normalize_embeddings(all_nodes_concat)

total_genes = sum(g.shape[0] for g in all_gene_np)
normalized_genes = all_nodes_normalized[:total_genes, :]
normalized_cells = all_nodes_normalized[total_genes:, :]

normalized_patient_gene_embeddings = []
normalized_patient_cell_embeddings = []

g_idx = 0
c_idx = 0
for i in range(len(patient_gene_embeddings)):
    patient_name = inds[i]

    g_end = g_idx + patient_gene_embeddings[i].shape[0]
    c_end = c_idx + patient_cell_embeddings[i].shape[0]

    gene_tensor = torch.tensor(normalized_genes[g_idx:g_end], dtype=torch.float32).to(device)
    cell_tensor = torch.tensor(normalized_cells[c_idx:c_end], dtype=torch.float32).to(device)

    normalized_patient_gene_embeddings.append(gene_tensor)
    normalized_patient_cell_embeddings.append(cell_tensor)

    pd.DataFrame(_t2np(gene_tensor), index=gene_names).to_csv(
        os.path.join(gene_embeddings_norm_path, f"{patient_name}_AE_Emb_Genes.csv"))
    pd.DataFrame(_t2np(cell_tensor), index=cells[i]).to_csv(
        os.path.join(cell_embeddings_norm_path, f"{patient_name}_AE_Emb_Cells.csv"))

    g_idx = g_end
    c_idx = c_end

print("Global normalization complete.")
debuginfoStr('Global normalization finished')

#---------------------------------------------------------------
#
#            GENE-GENE CONNECTIONS CALCULATION
#
#   Bayesian edge posterior on the patient's AE gene embeddings + prior-knowledge backbone
#   (validated in grn_benchmark/: "Option 4·AE, pi_base 0.03 + PK backbone"):
#     dc_ij   = |corr(e_i, e_j)|  (distance correlation if --dc_grn True)
#     z_ij    = (z_i(j) + z_j(i)) / sqrt(2),  z_i(j) = (dc_ij - mean_i) / sd_i over the FULL row
#     p_ij    = permutation p-value of z_ij (each gene's embedding shuffled independently)
#     BF_ij   = 1 / (-e p ln p)  (Sellke-Bayarri-Berger); BF = 1 if p >= 1/e or a gene is uninformative
#     pi_ij   = pi_base + (pi_max - pi_base) * PK'_ij,   PK' = min(1, max(PK_ij, PK_ji))
#     P_ij    = sigmoid(logit pi_ij + log BF_ij)
#     edge_ij = [PK_ij > 0]  OR  [P_ij >= grn_cutoff]     (type 1 = prior backbone, 2 = data edge)
#
#---------------------------------------------------------------

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def _grn_prior_knowledge(pk_path, adata, gene_names):
    """Symmetric raw prior-knowledge matrix aligned to the panel. The PK table is keyed by
    Ensembl IDs; symbol-keyed panels are mapped through adata.var['gene_ids']."""
    pk = pd.read_csv(pk_path)
    pk.set_index('1', inplace=True)
    pk.index = pk.index.astype(str)
    panel_ids = [str(g) for g in gene_names]
    if not set(panel_ids) & set(pk.columns) and 'gene_ids' in adata.var.columns:
        panel_ids = [str(g).split('.')[0] for g in adata.var['gene_ids']]
        print("    Prior knowledge: panel genes mapped to Ensembl IDs through adata.var['gene_ids']")
    n_found = len(set(panel_ids) & set(pk.columns))
    print(f"    Prior knowledge: {n_found}/{len(panel_ids)} panel genes found in the PK table")
    if n_found == 0:
        print("    WARNING: no panel gene found in the prior-knowledge table -> the PK backbone is empty")
    pk_raw = pk.reindex(index=panel_ids, columns=panel_ids).fillna(0).values.astype(float)
    pk_raw = np.maximum(pk_raw, pk_raw.T)
    np.fill_diagonal(pk_raw, 0)
    return pk_raw


def _grn_association(E):
    """|Pearson r| (or distance correlation) between rows of E; zero-variance rows -> 0."""
    if args.dc_grn == 'True':
        n = E.shape[0]
        A = np.zeros((n, n))
        for a in range(n):
            for b in range(a + 1, n):
                A[a, b] = A[b, a] = dcor.distance_correlation(E[a, :], E[b, :])
        return A
    A = np.absolute(np.nan_to_num(np.corrcoef(E), nan=0.0))
    np.fill_diagonal(A, 0)
    return A


def _grn_row_background_z(dc):
    """z_ij = (z_i(j) + z_j(i)) / sqrt(2), each gene standardised over its full row."""
    n = dc.shape[0]
    off = ~np.eye(n, dtype=bool)
    mean = dc.sum(1) / (n - 1)
    sd = np.sqrt(((dc - mean[:, None]) ** 2 * off).sum(1) / (n - 2))
    ok = sd > 0
    zr = np.zeros_like(dc)
    zr[ok] = (dc[ok] - mean[ok, None]) / sd[ok, None]
    zr[~off] = 0
    return (zr + zr.T) / np.sqrt(2)


def _grn_informative(Xp, pca):
    """Genes detected in >= grn_min_meta_frac of the patient's k-means metacells."""
    k = min(max(30, Xp.shape[0] // args.grn_cells_per_metacell), Xp.shape[0])
    lab = KMeans(n_clusters=k, n_init=3, random_state=seed).fit_predict(pca)
    M = csr_matrix((np.ones(len(lab)), (lab, np.arange(len(lab)))), shape=(k, len(lab)))
    M = scipy.sparse.diags(1.0 / np.asarray(M.sum(1)).ravel()) @ M
    meta = np.asarray(M @ Xp)
    return (meta > 0).mean(0) >= args.grn_min_meta_frac


def _grn_log_bayes_factor(dc, E, informative, rng):
    """Permutation-calibrated Sellke-Bayarri-Berger log Bayes factors (symmetric, 0 on the diagonal)."""
    n = dc.shape[0]
    iu = np.triu_indices(n, 1)
    z = _grn_row_background_z(dc)
    inf_pair = informative[:, None] & informative[None, :]
    m = inf_pair[iu]
    null = []
    for _ in range(args.grn_n_perm):
        E_perm = np.vstack([rng.permutation(E[g, :]) for g in range(n)])
        null.append(_grn_row_background_z(_grn_association(E_perm))[iu][m])
    null = np.sort(np.concatenate(null))
    p = (len(null) - np.searchsorted(null, z[iu], side="left") + 1) / (len(null) + 1)
    p = np.clip(p, 1e-300, 1.0)
    lbf = np.zeros_like(p)
    small = p < np.exp(-1)
    lbf[small] = -np.log(-np.e * p[small] * np.log(p[small]))
    log_bf = np.zeros((n, n))
    log_bf[iu] = lbf
    log_bf = log_bf + log_bf.T
    log_bf[~inf_pair] = 0.0
    return log_bf


prior_knowledge_path = os.path.join(args.data_path, "Prior_Knowledge_PRECISEADS.csv")
pk_raw = _grn_prior_knowledge(prior_knowledge_path, adata, gene_names)
pk_backbone = pk_raw > 0
grn_prior = args.grn_pi_base + (args.grn_pi_max - args.grn_pi_base) * np.clip(pk_raw, 0, 1)
grn_logit_prior = np.log(grn_prior / (1 - grn_prior))
print(f"    Prior knowledge backbone: {int(pk_backbone.sum() // 2)} gene pairs")

grn_pca_key = 'X_pca' if 'X_pca' in adata.obsm else ('PCA' if 'PCA' in adata.obsm else None)
grn_patient_labels = adata.obs[patient_id].astype(str).values

for i in range(len(inds)):
    patient_name = inds[i]
    print(f"    Calculating gene-gene connections for patient: {patient_name}")

    data_corr = _t2np(patient_gene_embeddings[i])                       # genes x latent
    cell_idx = np.flatnonzero(grn_patient_labels == patient_name)
    _layer = adata.layers[count_layer][cell_idx]
    Xp = (_layer.toarray() if hasattr(_layer, "toarray") else np.asarray(_layer)).astype(np.float32)
    if grn_pca_key is not None:
        pca_p = np.asarray(adata.obsm[grn_pca_key])[cell_idx]
    else:
        pca_p = PCA(n_components=min(30, Xp.shape[0] - 1, Xp.shape[1]), random_state=seed).fit_transform(Xp)
    informative = _grn_informative(Xp, pca_p)

    dcorr_matrix = _grn_association(data_corr)
    log_bf = _grn_log_bayes_factor(dcorr_matrix, data_corr, informative, np.random.default_rng(seed))
    posterior = 1.0 / (1.0 + np.exp(-(grn_logit_prior + log_bf)))
    np.fill_diagonal(posterior, 0)

    data_edges = (posterior >= args.grn_cutoff) & ~pk_backbone
    gene_scores = (pk_backbone | data_edges).astype(np.float32)
    np.fill_diagonal(gene_scores, 0)
    edge_type = np.zeros(gene_scores.shape, dtype=np.int8)
    edge_type[pk_backbone] = 1
    edge_type[data_edges] = 2
    print(f"Patient {patient_name}: {int(informative.sum())}/{len(informative)} informative genes; "
          f"{int(pk_backbone.sum() // 2)} prior-knowledge + {int(data_edges.sum() // 2)} data-driven gene-gene edges")
    print(f"Patient {patient_name}: Total gene-gene connections: "
          f"{int(np.sum(gene_scores))} from {gene_scores.shape[0]} genes")

    if args.save_intermediate_grn:
        pd.DataFrame(dcorr_matrix, index=gene_names, columns=gene_names).to_csv(
            os.path.join(connections_path, f"{patient_name}_distance_correlation.csv"))
        pd.DataFrame(posterior, index=gene_names, columns=gene_names).to_csv(
            os.path.join(connections_path, f"{patient_name}_bayesian_probability.csv"))
        pd.DataFrame(grn_prior, index=gene_names, columns=gene_names).to_csv(
            os.path.join(connections_path, f"{patient_name}_prior_knowledge.csv"))

    # Save CSV for backward compatibility
    pd.DataFrame(gene_scores, index=gene_names, columns=gene_names).to_csv(
        os.path.join(connections_path, f"{patient_name}_gene_gene_connections.csv"))

    # E1 — Also save as scipy sparse .npz (much smaller for sparse binarized matrices)
    save_npz(
        os.path.join(connections_path, f"{patient_name}_gene_gene_connections.npz"),
        csr_matrix(gene_scores.astype(np.float32))
    )
    # Edge origin (1 = prior-knowledge backbone, 2 = data-driven), for separate relation types
    save_npz(
        os.path.join(connections_path, f"{patient_name}_gene_gene_edge_type.npz"),
        csr_matrix(edge_type)
    )

debuginfoStr('Gene-gene connections calculation finished')

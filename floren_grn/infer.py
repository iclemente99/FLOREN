"""Bayesian gene-gene edge posterior (FLOREN, src/floren_input.py of the FLOREN main branch).

For one sample with gene embeddings E (genes x latent) and prior-knowledge matrix PK:

    a_ij    = |corr(e_i, e_j)|                     (distance correlation with association='dcor')
    z_ij    = (z_i(j) + z_j(i)) / sqrt(2),          z_i(j) = (a_ij - mean_i) / sd_i over gene i's row
    p_ij    = permutation p-value of z_ij           (null: each gene's embedding shuffled, n_perm times)
    BF_ij   = 1 / (-e p ln p)                       (Sellke-Bayarri-Berger bound; BF = 1 if p >= 1/e
                                                     or a gene is detected in < min_meta_frac of metacells)
    pi_ij   = pi_base + (pi_max - pi_base) * PK'_ij,  PK' = min(1, max(PK_ij, PK_ji))
    P_ij    = sigmoid(logit pi_ij + ln BF_ij)
    edge_ij = [PK_ij > 0]  OR  [P_ij >= cutoff]       (type 1 = prior backbone, type 2 = data-driven)
"""
import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def association(E, method="pearson"):
    """|Pearson r| (or distance correlation) between the rows of E; zero-variance rows -> 0."""
    if method == "dcor":
        import dcor
        n = E.shape[0]
        A = np.zeros((n, n))
        for a in range(n):
            for b in range(a + 1, n):
                A[a, b] = A[b, a] = dcor.distance_correlation(E[a, :], E[b, :])
        return A
    A = np.absolute(np.nan_to_num(np.corrcoef(E), nan=0.0))
    np.fill_diagonal(A, 0)
    return A


def row_background_z(dc):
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


def informative_genes(Xp, pca, min_meta_frac=0.1, cells_per_metacell=20, seed=42):
    """Genes detected in >= min_meta_frac of the sample's k-means metacells (cells x genes Xp)."""
    k = min(max(30, Xp.shape[0] // cells_per_metacell), Xp.shape[0])
    lab = KMeans(n_clusters=k, n_init=3, random_state=seed).fit_predict(pca)
    M = sp.csr_matrix((np.ones(len(lab)), (lab, np.arange(len(lab)))), shape=(k, len(lab)))
    M = sp.diags(1.0 / np.asarray(M.sum(1)).ravel()) @ M
    meta = np.asarray(M @ Xp)
    return (meta > 0).mean(0) >= min_meta_frac


def sample_pca(Xp, seed=42):
    return PCA(n_components=min(30, Xp.shape[0] - 1, Xp.shape[1]), random_state=seed).fit_transform(Xp)


def log_bayes_factor(dc, E, informative, rng, n_perm=3, method="pearson"):
    """Permutation-calibrated Sellke-Bayarri-Berger log Bayes factors (symmetric, 0 on the diagonal)."""
    n = dc.shape[0]
    iu = np.triu_indices(n, 1)
    z = row_background_z(dc)
    inf_pair = informative[:, None] & informative[None, :]
    m = inf_pair[iu]
    null = []
    for _ in range(n_perm):
        E_perm = np.vstack([rng.permutation(E[g, :]) for g in range(n)])
        null.append(row_background_z(association(E_perm, method))[iu][m])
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


def prior_probability(pk_raw, pi_base=0.03, pi_max=0.5):
    return pi_base + (pi_max - pi_base) * np.clip(pk_raw, 0, 1)


def infer_sample(E, Xp, pca, pk_raw, pi_base=0.03, pi_max=0.5, cutoff=0.7, n_perm=3, min_meta_frac=0.1,
                 cells_per_metacell=20, method="pearson", seed=42):
    """One sample's network. Returns a dict of genes x genes matrices and the informative-gene mask."""
    prior = prior_probability(pk_raw, pi_base, pi_max)
    backbone = pk_raw > 0
    informative = informative_genes(Xp, pca if pca is not None else sample_pca(Xp, seed),
                                    min_meta_frac, cells_per_metacell, seed)
    assoc = association(E, method)
    log_bf = log_bayes_factor(assoc, E, informative, np.random.default_rng(seed), n_perm, method)
    posterior = 1.0 / (1.0 + np.exp(-(np.log(prior / (1 - prior)) + log_bf)))
    np.fill_diagonal(posterior, 0)
    data_edges = (posterior >= cutoff) & ~backbone
    edge_type = np.zeros(posterior.shape, dtype=np.int8)
    edge_type[backbone] = 1
    edge_type[data_edges] = 2
    np.fill_diagonal(edge_type, 0)
    return dict(association=assoc, log_bf=log_bf, prior=prior, posterior=posterior, edge_type=edge_type,
                informative=informative)

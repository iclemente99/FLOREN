"""
CloudPred sample embedding (runs in the `cloudpred` env, Python 3.8; CPU only).

The standard (supervised) CloudPred run of the published benchmark, on the disease column:
  * CloudPred's own preprocessing (cloudpred/main.py --transform log --pc):
    log1p(raw counts) -> power-iteration PCA fitted on training cells (100 dims, 5 iterations,
    <= 10,000 cells) -> centre on the training mean -> divide by the std of the first dimension
  * donor split as in CloudPred: per disease class, shuffled with seed 0,
    15% validation / 15% test / 70% training (>= 1 validation and 1 test donor per class if possible)
  * diagonal GMM + polynomial classifier, jointly fine-tuned (cloudpred.cloudpred.train, unchanged
    for 2 classes; a multi-class port of the same loop for > 2 classes);
    K in {5, 10, 20}, chosen by validation loss
  * embedding = mean GMM responsibility of each donor's cells (K dims), for ALL donors
Supervised: the disease labels of the training donors are used to fit the model.

Outputs: <out>/methods/CloudPred/{split.csv, model.pt, selection.json}, <out>/embeddings/CloudPred.csv
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn.metrics
import sklearn.mixture
import torch

import cloudpred
import cloudpred.utils

cp = cloudpred.cloudpred
CENTERS, DIM, SEED = [5, 10, 20], 100, 0
VALID, TEST = 0.15, 0.15
PC_ITERATIONS, PC_SUBSAMPLE, CHUNK = 5, 10000, 200_000


def read_elem(node):
    try:
        from anndata.io import read_elem
    except ImportError:
        from anndata.experimental import read_elem
    return read_elem(node)


def load(path: Path):
    with h5py.File(path, "r") as f:
        obs = read_elem(f["obs"])
        X = read_elem(f["layers"]["raw_counts"])
    return obs, sp.csr_matrix(X, dtype=np.float32)


def cloudpred_split(label_of: pd.Series, seed: int) -> pd.Series:
    random.seed(seed)
    split = {}
    for cls in sorted(label_of.unique()):
        donors = sorted(label_of.index[label_of == cls])
        random.shuffle(donors)
        n = len(donors)
        nv, nt = round(n * VALID), round(n * TEST)
        if n >= 3:
            nv, nt = max(nv, 1), max(nt, 1)
        nv = min(nv, max(n - 1, 0))
        nt = min(nt, max(n - nv - 1, 0))
        for i, d in enumerate(donors):
            split[d] = "valid" if i < nv else ("test" if i < nv + nt else "train")
    return pd.Series(split).reindex(label_of.index)


def cloudpred_space(X, cell_split, seed, dim):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_idx = np.flatnonzero(cell_split == "train")
    valid_idx = np.flatnonzero(cell_split == "valid")
    sub_t = np.sort(np.random.choice(train_idx, min(PC_SUBSAMPLE, len(train_idx)), replace=False))
    sub_v = (np.sort(np.random.choice(valid_idx, min(PC_SUBSAMPLE, len(valid_idx)), replace=False))
             if len(valid_idx) else sub_t)
    pc = cloudpred.utils.train_pca_autoencoder(
        X[sub_t].astype(np.float64).log1p(), None, X[sub_v].astype(np.float64).log1p(), None,
        dim, "log", iterations=PC_ITERATIONS)
    pc = np.asarray(pc)[:, :dim]
    mu = np.zeros(X.shape[1])
    for s in range(0, len(train_idx), CHUNK):
        mu += np.asarray(X[train_idx[s:s + CHUNK]].astype(np.float64).log1p().sum(axis=0)).ravel()
    mu /= len(train_idx)
    shift = mu @ pc
    Z = np.empty((X.shape[0], pc.shape[1]), dtype=np.float64)
    for s in range(0, X.shape[0], CHUNK):
        Z[s:s + CHUNK] = X[s:s + CHUNK].astype(np.float64).log1p().dot(pc) - shift
    mu2 = Z[train_idx].mean(axis=0)
    sigma = float(np.sqrt(np.mean((Z[train_idx] - mu2) ** 2, axis=0))[0])
    # stored as float32 (as in the published runs), used in float64 like cloudpred/main.py
    return ((Z - mu2) / sigma).astype(np.float32).astype(np.float64)


def mixture_from_sklearn(gm):
    K = gm.means_.shape[0]
    comp = [cp.Gaussian(torch.Tensor(gm.means_[i, :]), torch.Tensor(1. / gm.covariances_[i, :])) for i in range(K)]
    return cp.Mixture(comp, gm.weights_)


def _auc(y_true, prob):
    try:
        if prob.shape[1] == 2:
            return float(sklearn.metrics.roc_auc_score(y_true, prob[:, 1]))
        return float(sklearn.metrics.roc_auc_score(y_true, prob, multi_class="ovr", labels=list(range(prob.shape[1]))))
    except ValueError:
        return float("nan")


def evaluate(model, data):
    if not data:
        return {"loss": float("nan"), "accuracy": float("nan"), "auc": float("nan")}
    model.eval()
    with torch.no_grad():
        z = torch.cat([model(torch.Tensor(x)) for x, _ in data])
    y = torch.LongTensor([int(t) for _, t in data])
    prob = torch.softmax(z, dim=1).numpy()
    return {"loss": float(torch.nn.functional.cross_entropy(z, y)),
            "accuracy": float((z.argmax(1) == y).float().mean()), "auc": _auc(y.numpy(), prob)}


def train_multiclass(Xtrain, Xvalid, centers, n_classes):
    """cloudpred.cloudpred.train for > 2 classes: same GMM init, same lr sweep of the polynomial
    layer, then 1000 iterations of one-donor-per-step SGD (lr 1e-4, momentum 0.9) keeping the
    lowest-validation-loss state."""
    gm = sklearn.mixture.GaussianMixture(n_components=centers, covariance_type="diag")
    gm.fit(np.concatenate([x for x, _ in Xtrain]).astype(np.float64))
    mixture = mixture_from_sklearn(gm)
    classifier = cp.DensityClassifier(mixture, centers, n_classes)
    Tt = [torch.Tensor(x) for x, _ in Xtrain]
    Tv = [torch.Tensor(x) for x, _ in Xvalid]
    y = torch.LongTensor([int(t) for _, t in Xtrain])
    yv = torch.LongTensor([int(t) for _, t in Xvalid])
    D = torch.cat([mixture(x).unsqueeze_(0).detach() for x in Tt])
    Dv = torch.cat([mixture(x).unsqueeze_(0).detach() for x in Tv])
    criterion = torch.nn.CrossEntropyLoss()
    for lr in [1e2, 1e1, 1e0, 1e-1, 1e-2, 1e-3]:
        opt = torch.optim.SGD(classifier.pl.parameters(), lr=lr, momentum=0.9)
        best_loss, best_state = float("inf"), copy.deepcopy(classifier.pl.state_dict())
        for _ in range(1000):
            loss = criterion(classifier.pl(D), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            vloss = criterion(classifier.pl(Dv), yv)
            if vloss < best_loss:
                best_loss, best_state = vloss, copy.deepcopy(classifier.pl.state_dict())
        classifier.pl.load_state_dict(best_state)
    opt = torch.optim.SGD(classifier.parameters(), lr=1e-4, momentum=0.9)
    best_res, best_state = {"loss": float("inf")}, copy.deepcopy(classifier.state_dict())
    for _ in range(1000):
        classifier.train()
        for x, t in zip(Tt, y):
            loss = criterion(classifier(x), t.view(1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        res = evaluate(classifier, Xvalid)
        if res["loss"] <= best_res["loss"]:
            best_res, best_state = res, copy.deepcopy(classifier.state_dict())
    classifier.load_state_dict(best_state)
    return classifier, best_res


def responsibilities(mixture, Z):
    out = []
    with torch.no_grad():
        for s in range(0, Z.shape[0], CHUNK):
            x = torch.as_tensor(Z[s:s + CHUNK], dtype=torch.float32)
            logp = torch.cat([c(x).unsqueeze(0) for c in mixture.component])
            shift, _ = torch.max(logp, 0)
            pr = torch.exp(logp - shift) * mixture.weights
            out.append((pr / torch.sum(pr, 0)).T.numpy())
    return np.vstack(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--centers", type=int, nargs="+", default=CENTERS)
    ap.add_argument("--dim", type=int, default=DIM)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    cfg = json.loads((args.out / "input" / "config.json").read_text())
    work = args.out / "methods" / "CloudPred"
    work.mkdir(parents=True, exist_ok=True)
    (args.out / "embeddings").mkdir(exist_ok=True)

    obs, X = load(args.out / "input" / "cells.h5ad")
    sample = obs["bench_sample"].astype(str).values
    label_of = (pd.Series(obs[cfg["disease"]].astype(str).values, index=sample)
                .groupby(level=0).first().sort_index())
    donor_ids = label_of.index.values
    classes = sorted(label_of.unique())
    split = cloudpred_split(label_of, args.seed)
    print(f"{X.shape[0]:,} cells | {len(donor_ids)} donors | classes {classes} | split "
          f"{split.value_counts().to_dict()}", flush=True)
    pd.DataFrame({cfg["disease"]: label_of, "split": split}).rename_axis("bench_sample").to_csv(work / "split.csv")

    code = pd.Categorical(sample, categories=donor_ids).codes
    cell_split = split.values[code].astype(str)
    order = np.argsort(code, kind="stable")
    idx_by = dict(zip(donor_ids, np.split(order, np.cumsum(np.bincount(code, minlength=len(donor_ids)))[:-1])))

    t0 = time.time()
    Z = cloudpred_space(X, cell_split, args.seed, args.dim)
    del X
    print(f"CloudPred space {Z.shape} in {time.time() - t0:.0f}s", flush=True)

    y_of = {d: classes.index(label_of[d]) for d in donor_ids}
    sets = {s: [(Z[idx_by[d]], y_of[d]) for d in donor_ids if split[d] == s] for s in ("train", "valid", "test")}
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    best, best_loss, scores = None, float("inf"), {}
    for K in args.centers:
        if len(classes) == 2:
            model, res = cp.train(sets["train"], sets["valid"], K)
        else:
            model, res = train_multiclass(sets["train"], sets["valid"], K, len(classes))
        scores[K] = float(res["loss"])
        print(f"  K={K:>3}  valid loss {res['loss']:.4f}", flush=True)
        if res["loss"] < best_loss:
            best, best_loss = model, res["loss"]
    test = evaluate(best, sets["test"])
    torch.save(best, work / "model.pt")
    (work / "selection.json").write_text(json.dumps(
        {"valid_loss_per_K": scores, "K": len(best.mixture.component), "test": test, "classes": classes}, indent=2))
    print(f"  selected K={len(best.mixture.component)} | test {test}", flush=True)

    R = responsibilities(best.mixture, Z)
    emb = np.vstack([R[idx_by[d]].mean(axis=0) for d in donor_ids])
    pd.DataFrame(emb, index=pd.Index(donor_ids, name="bench_sample"),
                 columns=[f"component_{i}" for i in range(emb.shape[1])]).to_csv(args.out / "embeddings" / "CloudPred.csv")
    print(f"[CloudPred] {emb.shape} -> {args.out / 'embeddings' / 'CloudPred.csv'}", flush=True)


if __name__ == "__main__":
    main()

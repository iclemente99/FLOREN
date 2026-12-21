"""
AMI and ASW of every sample embedding, for every label column (runs in the `bench` env).

For each <out>/embeddings/<method>.csv (rows = samples) and each label column of
<out>/input/samples.csv (disease, batch, sex, any extra column):
  * samples with a missing label are left out for that label; labels with < 2 classes are skipped
  * preprocessing, as in the published benchmark:
        scFeatures       drop constant / non-finite columns, z-score, PCA (<= 50 PCs)
        Pseudobulk       mean counts -> CP10K + log1p, drop constant genes, z-score, PCA (<= 50 PCs)
        everything else  PCA to <= 50 PCs when the embedding has more dimensions
  * AMI = adjusted mutual information between k-means clusters (k = number of label classes,
          random_state 42, n_init 10) and the true labels
  * ASW = silhouette width of the true label groups (Euclidean)
Both are 0 at chance and 1 at perfect separation (ASW can go down to -1).

Output: <out>/metrics/metrics_long.csv  (method, family, supervised, label, metric, value, n_samples, n_classes)
        <out>/metrics/metrics_wide.csv  (method x label_metric)

Usage:  python metrics.py --out results/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, silhouette_score
from sklearn.preprocessing import LabelEncoder

RS = 42
FEATURES, COUNTS = {"scFeatures"}, {"Pseudobulk"}
SUPERVISED = {"Pseudobulk-XGB", "CloudPred", "SampleCLR-sup", "SampleCLR-bc-sup", "FLOREN-softmax"}


def family(method: str) -> str:
    return method.split("-")[0]


def _pca(X, max_components=50):
    k = min(max_components, X.shape[0] - 1, X.shape[1])
    if k >= X.shape[1]:
        return X
    return PCA(n_components=k, random_state=RS).fit_transform(X)


def _zscore(X):
    X = X[:, np.isfinite(X).all(0)]
    X = X[:, X.std(0) > 0]
    return (X - X.mean(0)) / X.std(0)


def prepare(method: str, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if method in FEATURES:
        return _pca(_zscore(X))
    if method in COUNTS:
        X = np.log1p(X / np.maximum(X.sum(1, keepdims=True), 1e-12) * 1e4)
        return _pca(_zscore(X))
    X = X[:, np.isfinite(X).all(0)]
    return _pca(X)


def score(X: np.ndarray, y: np.ndarray) -> dict:
    if np.allclose(X.std(0), 0):
        return dict(AMI=np.nan, ASW=np.nan)
    k = len(np.unique(y))
    pred = KMeans(n_clusters=k, random_state=RS, n_init=10).fit_predict(X)
    return dict(AMI=adjusted_mutual_info_score(y, pred), ASW=silhouette_score(X, y))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    import json
    cfg = json.loads((args.out / "input" / "config.json").read_text())
    samples = pd.read_csv(args.out / "input" / "samples.csv", index_col=0, dtype=str)
    samples.index = samples.index.astype(str)
    labels = cfg["labels"]
    rows = []
    for f in sorted((args.out / "embeddings").glob("*.csv")):
        method = f.stem
        emb = pd.read_csv(f, index_col=0)
        emb.index = emb.index.astype(str)
        emb = emb.select_dtypes("number")
        missing = samples.index.difference(emb.index)
        if len(missing):
            print(f"  note: {method} has no embedding for {len(missing)} sample(s) (e.g. {list(missing[:3])})")
        common = samples.index.intersection(emb.index)
        X_all = prepare(method, emb.loc[common].values)
        for lab in labels:
            y_raw = samples.loc[common, lab]
            ok = y_raw.notna().values
            y = LabelEncoder().fit_transform(y_raw[ok].values)
            n_cls = len(np.unique(y))
            if n_cls < 2 or n_cls >= ok.sum():
                continue
            for metric, value in score(X_all[ok], y).items():
                rows.append(dict(method=method, family=family(method), supervised=method in SUPERVISED,
                                 label=lab, metric=metric, value=value, n_samples=int(ok.sum()), n_classes=n_cls,
                                 n_dims=X_all.shape[1]))
        print(f"  {method:<20} {len(common)} samples, {X_all.shape[1]} dims after preprocessing")
    if not rows:
        raise SystemExit(f"no embeddings scored in {args.out / 'embeddings'}")
    long = pd.DataFrame(rows)
    out = args.out / "metrics"
    out.mkdir(exist_ok=True)
    long.to_csv(out / "metrics_long.csv", index=False)
    wide = long.pivot_table(index="method", columns=["label", "metric"], values="value")
    wide.columns = [f"{l}_{m}" for l, m in wide.columns]
    wide.round(4).to_csv(out / "metrics_wide.csv")
    print(f"\n{wide.round(3).to_string()}\n\nwritten {out / 'metrics_long.csv'}")


if __name__ == "__main__":
    main()

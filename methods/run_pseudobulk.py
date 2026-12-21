"""
Pseudobulk and Pseudobulk-XGB sample embeddings (runs in the `pseudobulk` env; CPU only).

Pseudobulk      mean RAW count per gene over each sample's cells (n_samples x genes).
                The metrics step turns it into CP10K + log1p, z-scores genes and keeps <= 50 PCs.
Pseudobulk-XGB  supervised on the disease column. Features = mean log-normalised expression per
                sample (layers['logcounts']). Recipe of the published runs:
                  * stratified K-fold CV, K = min(5, samples in the smallest class); folds are
                    re-drawn until every training fold contains every class
                  * per fold: Optuna TPE (25 trials, median pruning) on the training fold, scored
                    by weighted F1 (+ 1e-3 x validation log-loss tie-breaker) with 20-round early
                    stopping; a 3-fold inner CV below 100 training samples, else one 20% hold-out;
                    min_child_weight / gamma ranges scale with the training-set size
                  * refit of the best configuration on the whole training fold, n_estimators x 1.2
                  * embedding = OUT-OF-FOLD class probabilities (n_samples x n_classes), so no
                    sample is embedded by a model that saw its label
                SHAP interpretability of the original runs is left out (not needed for the scores).

Outputs: <out>/embeddings/Pseudobulk.csv, Pseudobulk-XGB.csv, <out>/methods/Pseudobulk/cv_metrics.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import optuna
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

N_FOLDS, RANDOM_SEED, EARLY_STOPPING_ROUNDS, RETRAIN_BOOST_FACTOR = 5, 0, 20, 1.2
INNER_VAL_FRAC, INNER_CV_BELOW_N, MIN_TRAIN_FOR_TUNING, MIN_PER_CLASS_TUNING = 0.20, 100, 10, 3
SEARCH_SPACE = {"max_depth": (2, 6), "learning_rate": (0.01, 0.3), "subsample": (0.5, 1.0),
                "colsample_bytree": (0.5, 1.0), "min_child_weight": (1, 10), "gamma": (0.0, 5.0),
                "reg_alpha": (1e-3, 10.0), "reg_lambda": (1e-3, 10.0)}
FALLBACK_PARAMS = dict(max_depth=3, learning_rate=0.1, subsample=1.0, colsample_bytree=1.0,
                       min_child_weight=1, gamma=0.0, reg_alpha=0.0, reg_lambda=1.0)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def sample_params(trial, n_train):
    mcw_hi = float(np.clip(0.25 * n_train / 4.0, 0.5, SEARCH_SPACE["min_child_weight"][1]))
    gam_hi = float(np.clip(0.03 * n_train, 0.1, SEARCH_SPACE["gamma"][1]))
    return dict(
        max_depth=trial.suggest_int("max_depth", *SEARCH_SPACE["max_depth"]),
        learning_rate=trial.suggest_float("learning_rate", *SEARCH_SPACE["learning_rate"], log=True),
        subsample=trial.suggest_float("subsample", *SEARCH_SPACE["subsample"]),
        colsample_bytree=trial.suggest_float("colsample_bytree", *SEARCH_SPACE["colsample_bytree"]),
        min_child_weight=trial.suggest_float("min_child_weight", 0.05, mcw_hi, log=True),
        gamma=trial.suggest_float("gamma", 0.0, gam_hi),
        reg_alpha=trial.suggest_float("reg_alpha", *SEARCH_SPACE["reg_alpha"], log=True),
        reg_lambda=trial.suggest_float("reg_lambda", *SEARCH_SPACE["reg_lambda"], log=True))


def make_xgb(params, n_classes, n_estimators, n_jobs, early_stopping_rounds=None):
    kw = dict(n_estimators=n_estimators, objective="binary:logistic" if n_classes == 2 else "multi:softprob",
              eval_metric="logloss" if n_classes == 2 else "mlogloss", tree_method="hist",
              random_state=RANDOM_SEED, n_jobs=n_jobs, **params)
    if n_classes > 2:
        kw["num_class"] = n_classes
    if early_stopping_rounds is not None:
        kw["early_stopping_rounds"] = early_stopping_rounds
    return xgb.XGBClassifier(**kw)


def make_splits(y, n_splits, seed):
    K = len(np.unique(y))
    for s in range(seed, seed + 100):
        splits = list(StratifiedKFold(n_splits, shuffle=True, random_state=s).split(np.zeros(len(y)), y))
        if all(len(te) > 0 and len(np.unique(y[tr])) == K for tr, te in splits):
            return splits
    raise RuntimeError("could not build CV folds with every class in every training fold")


def inner_splits(y, seed):
    K = len(np.unique(y))
    if len(y) < INNER_CV_BELOW_N:
        for s in range(seed, seed + 20):
            try:
                sp_ = list(StratifiedKFold(3, shuffle=True, random_state=s).split(np.zeros(len(y)), y))
                if all(len(va) > 0 and len(np.unique(y[tr])) == K for tr, va in sp_):
                    return sp_
            except Exception:
                break
    idx = np.arange(len(y))
    return [train_test_split(idx, test_size=INNER_VAL_FRAC, random_state=seed, stratify=y)]


def tune_fold(X, y, n_classes, n_trials, n_est_max, seed, n_jobs):
    counts = np.bincount(y, minlength=n_classes)
    if counts.min() < MIN_PER_CLASS_TUNING or len(y) < MIN_TRAIN_FOR_TUNING:
        return dict(FALLBACK_PARAMS), max(n_est_max // 3, 10), True
    try:
        splits = inner_splits(y, seed)

        def objective(trial):
            params = sample_params(trial, len(y))
            f1s, iters, lls = [], [], []
            for tr, va in splits:
                m = make_xgb(params, n_classes, n_est_max, n_jobs, EARLY_STOPPING_ROUNDS)
                m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
                f1s.append(f1_score(y[va], m.predict(X[va]), average="weighted", zero_division=0))
                iters.append(int(m.best_iteration))
                lls.append(float(m.best_score))
            trial.set_user_attr("best_iteration", int(round(np.mean(iters))))
            return float(np.mean(f1s)) - 1e-3 * float(np.mean(lls))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                    pruner=optuna.pruners.MedianPruner(n_warmup_steps=5))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        best_iter = study.best_trial.user_attrs["best_iteration"]
        return study.best_params, max(int((best_iter + 1) * RETRAIN_BOOST_FACTOR), 10), False
    except Exception:
        return dict(FALLBACK_PARAMS), max(n_est_max // 3, 10), True


def per_sample_mean(X, codes, n):
    """Mean of the rows of X per sample code, without densifying X."""
    agg = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(n, len(codes)))
    sums = np.asarray((agg @ X).todense() if sp.issparse(X) else agg @ X, dtype=np.float64)
    return (sums / np.bincount(codes, minlength=n)[:, None]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--configs", nargs="+", default=["Pseudobulk", "Pseudobulk-XGB"],
                    choices=["Pseudobulk", "Pseudobulk-XGB"])
    ap.add_argument("--n_trials", type=int, default=25)
    ap.add_argument("--n_estimators_max", type=int, default=300)
    ap.add_argument("--n_jobs", type=int, default=4)
    args = ap.parse_args()

    cfg = json.loads((args.out / "input" / "config.json").read_text())
    work = args.out / "methods" / "Pseudobulk"
    work.mkdir(parents=True, exist_ok=True)
    emb_dir = args.out / "embeddings"
    emb_dir.mkdir(exist_ok=True)
    a = ad.read_h5ad(args.out / "input" / "cells.h5ad")
    sample = a.obs["bench_sample"].astype(str).values
    donor_ids = np.sort(np.unique(sample))
    codes = pd.Categorical(sample, categories=donor_ids).codes
    idx = pd.Index(donor_ids, name="bench_sample")

    if "Pseudobulk" in args.configs:
        pb = per_sample_mean(a.layers["raw_counts"], codes, len(donor_ids))
        pd.DataFrame(pb, index=idx, columns=a.var_names).to_csv(emb_dir / "Pseudobulk.csv")
        print(f"[Pseudobulk] {pb.shape}", flush=True)

    if "Pseudobulk-XGB" in args.configs:
        X = per_sample_mean(a.layers["logcounts"], codes, len(donor_ids))
        lab = pd.Series(a.obs[cfg["disease"]].astype(str).values, index=sample).groupby(level=0).first()
        le = LabelEncoder()
        y = le.fit_transform(lab.reindex(donor_ids).values)
        classes, K = [str(c) for c in le.classes_], len(le.classes_)
        n_splits = int(min(N_FOLDS, np.bincount(y).min()))
        if K < 2 or n_splits < 2:
            raise SystemExit(f"Pseudobulk-XGB needs >= 2 samples in every disease class; counts {np.bincount(y)}")
        proba = np.full((len(y), K), np.nan, dtype=np.float32)
        rows = []
        for fi, (tr, te) in enumerate(make_splits(y, n_splits, RANDOM_SEED)):
            params, n_est, fallback = tune_fold(X[tr], y[tr], K, args.n_trials, args.n_estimators_max,
                                                RANDOM_SEED + fi, args.n_jobs)
            model = make_xgb(params, K, n_est, args.n_jobs).fit(X[tr], y[tr])
            proba[te] = model.predict_proba(X[te])
            pr = proba[te].argmax(1)
            rows.append(dict(fold=fi + 1, n_train=len(tr), n_test=len(te), n_estimators=n_est,
                             tuning_fallback=fallback,
                             f1_weighted=f1_score(y[te], pr, average="weighted", zero_division=0),
                             **{f"param_{k}": v for k, v in params.items()}))
            print(f"  fold {fi + 1}/{n_splits}: weighted F1 {rows[-1]['f1_weighted']:.3f}", flush=True)
        try:
            auc = (roc_auc_score(y, proba[:, 1]) if K == 2 else
                   roc_auc_score(y, proba, multi_class="ovr", labels=list(range(K))))
        except ValueError:
            auc = float("nan")
        pd.DataFrame(rows).to_csv(work / "cv_metrics.csv", index=False)
        pd.DataFrame(proba, index=idx, columns=[f"proba_{c}" for c in classes]).to_csv(emb_dir / "Pseudobulk-XGB.csv")
        print(f"[Pseudobulk-XGB] out-of-fold AUC {auc:.3f} | {proba.shape}", flush=True)


if __name__ == "__main__":
    main()

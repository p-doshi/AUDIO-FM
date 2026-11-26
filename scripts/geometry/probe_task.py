"""Probe features and the cross-validated C path of the accuracy probe (REPRODUCIBILITY.md §4).
All statistics (mean, PCA basis, eigenvalues) come from the training clips only. variants() returns the centred
features ("raw") and the PCA-whitened features ("white_e3": score / sqrt(lam + 1e-3 * mean lam)) among others.
cv_path(): mean 5-fold balanced accuracy of multinomial logistic regression (lbfgs, max_iter 5000) for each C,
warm-started along the C path.
"""
import argparse, json, os, time, warnings
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.exceptions import ConvergenceWarning


def stem(p):
    p = str(p)
    return "/".join(os.path.splitext(p)[0].split("/")[-4:]) if "mimii_raw" in p else os.path.splitext(os.path.basename(p))[0]


def pca(A):
    mu = A.mean(0); C = (A - mu).T @ (A - mu) / len(A)
    w, V = np.linalg.eigh(C); return mu, np.clip(w[::-1], 0, None), V[:, ::-1]


def variants(X, itr, seed):
    d = X.shape[1]; k = d // 2
    mu, lam, V = pca(X[itr]); Xc = X - mu; S = Xc @ V; m = lam.mean()
    sd = X[itr].std(0); keep = sd >= 1e-8
    out = {"raw": Xc, "std": Xc[:, keep] / sd[keep]}
    for tag, e in [("white_e3", 1e-3), ("white_e2", 1e-2), ("white_e4", 1e-4)]:
        out[tag] = S / np.sqrt(lam + e * m)
    out["top"] = S[:, :k]
    out["top_white"] = S[:, :k] / np.sqrt(lam[:k] + 1e-3 * m)
    out["bottom_white"] = S[:, k:] / np.sqrt(lam[k:] + 1e-3 * m)
    Q = np.linalg.qr(np.random.default_rng(1000 + seed).standard_normal((d, k)))[0]
    Z = Xc @ Q; _, lq, Vq = pca(Z[itr]); Zs = Z @ Vq
    out["rand_white"] = Zs / np.sqrt(lq + 1e-3 * lq.mean())
    return out


def cv_path(F, y, folds, grid):
    """mean CV balanced accuracy for each C (warm start along the path within each fold)."""
    def one(tr, va):
        lr = LogisticRegression(C=grid[0], max_iter=5000, warm_start=True); sc, nit = [], []
        for C in grid:
            lr.set_params(C=C); lr.fit(F[tr], y[tr]); sc.append(balanced_accuracy_score(y[va], lr.predict(F[va]))); nit.append(int(lr.n_iter_.max()))
        return sc, nit
    res = Parallel(n_jobs=-1)(delayed(one)(tr, va) for tr, va in folds)
    return np.mean([r[0] for r in res], 0), max(max(r[1]) for r in res)



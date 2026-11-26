"""Label-based transferability estimators on frozen embeddings, Finding 3 split (train clips only, except kNN-ref which is
scored on test). One row per (dataset, model). Features standardised with train statistics (live dims).
  logme      LogME (You et al. 2021), mean over one-vs-rest targets of the per-sample log evidence.
  hscore_sh  shrinkage H-score (Ibrahim et al. 2022): tr(Sigma_LW^-1 Cov(E[f|y])).
  gbc        Gaussian Bhattacharyya coefficient (Pandy et al. 2022): PCA-64, diagonal class Gaussians, -sum_{i!=j} BC_ij.
  transrate  TransRate (Huang et al. 2022): R(Z) - R(Z|Y) with coding rate R = 1/2 logdet(I + Z'Z/(n eps)), eps 1e-4,
             as in the authors' reference implementation.
  knn_ref    10-NN test accuracy using at most 100 labelled train clips per class (label-efficient reference).
Train sets above 4,000 clips are subsampled (stratified, seed 0). Usage: SPLIT_DIR=... python transfer_est.py <emb_dir> <out_csv>"""
import glob, os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import KNeighborsClassifier
import natsplit as NS
assert NS.D, 'set SPLIT_DIR'


def logme(F, y):
    F = F.astype(np.float64); N, D = F.shape; ft = F.T
    v, s, vh = np.linalg.svd(ft @ F, full_matrices=True)
    ev = []
    for c in np.unique(y):
        yy = (y == c).astype(np.float64); a, b = 1., 1.; lam = a / b; tmp = vh @ (ft @ yy)
        for _ in range(11):
            g = (b * s / (a + b * s)).sum(); m = v @ (tmp * b / (a + b * s))
            ade = (m * m).sum(); a = g / ade; bde = ((yy - F @ m) ** 2).sum(); b = (N - g) / bde
            nl = a / b
            if abs(nl - lam) / lam < .01: break
            lam = nl
        e = D / 2 * np.log(a) + N / 2 * np.log(b) - .5 * np.sum(np.log(a + b * s)) - b / 2 * bde - a / 2 * ade - N / 2 * np.log(2 * np.pi)
        ev.append(e / N)
    return float(np.mean(ev))


def hscore_sh(F, y):
    S = LedoitWolf().fit(F).covariance_; M = F.copy()
    for c in np.unique(y): M[y == c] = F[y == c].mean(0)
    return float(np.trace(np.linalg.solve(S, np.cov(M, rowvar=False))))


def gbc(F, y):
    Z = F - F.mean(0); Vt = np.linalg.svd(Z, full_matrices=False)[2][:64]; Z = Z @ Vt.T
    cl = np.unique(y); mu = np.array([Z[y == c].mean(0) for c in cl]); va = np.array([Z[y == c].var(0) + 1e-6 for c in cl])
    tot = 0.
    for i in range(len(cl)):
        S = (va[i] + va) / 2; dm = mu[i] - mu
        DB = .125 * (dm ** 2 / S).sum(1) + .5 * (np.log(S).sum(1) - .5 * (np.log(va[i]).sum() + np.log(va).sum(1)))
        bc = np.exp(-DB); bc[i] = 0; tot += bc.sum()
    return float(-tot)


def transrate(F, y, eps=1e-4):
    def R(Z):
        n, d = Z.shape; return .5 * np.linalg.slogdet(np.eye(d) + Z.T @ Z / (n * eps))[1]
    Z = F - F.mean(0); cl = np.unique(y)
    return float(R(Z) - sum(R(Z[y == c]) for c in cl) / (2 * len(cl)))


def one(f):
    ds, mo = os.path.basename(f)[:-4].split("__")
    if mo == "encodecmae": return None
    z = np.load(f, allow_pickle=True); ids = np.asarray(z["clip_ids"]).astype(str); o = np.argsort(ids, kind="stable")
    X = z["embeddings"].astype(np.float64)[o]; y = np.asarray(z["labels"]).astype(str)[o]
    itr, _, ite = NS.split(ids[o], ds)
    live = X[itr].std(0) > 1e-8; X = X[:, live]; X = (X - X[itr].mean(0)) / X[itr].std(0)
    rng = np.random.default_rng(0)
    if len(itr) > 4000:
        keep = np.concatenate([rng.permutation(itr[y[itr] == c])[:max(2, int(round(4000 * (y[itr] == c).mean())))] for c in np.unique(y[itr])])
    else: keep = itr
    F, yy = X[keep], y[keep]
    ref = np.concatenate([rng.permutation(itr[y[itr] == c])[:100] for c in np.unique(y[itr])]); te = ite[np.isin(y[ite], np.unique(y[itr]))]
    knn = KNeighborsClassifier(10).fit(X[ref], y[ref]).score(X[te], y[te])
    r = dict(dataset=ds, model=mo, n_est=len(keep), logme=logme(F, yy), hscore_sh=hscore_sh(F, yy), gbc=gbc(F, yy), transrate=transrate(F, yy), knn_ref=knn)
    print(r, flush=True); return r


if __name__ == "__main__":
    fs = sorted(glob.glob(f"{sys.argv[1]}/*.npz"))
    pd.DataFrame([x for x in Parallel(n_jobs=int(os.environ.get("NJ", "6")))(delayed(one)(f) for f in fs) if x]).to_csv(sys.argv[2], index=False)

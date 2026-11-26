"""K-ICA and PCA held-out measures for one (dataset, model) on the split of REPRODUCIBILITY.md §1.2.

PCA: fit on the centred training clips; pca_err_r = held-out share outside the top r*d components;
rstar_pca_eps = smallest k/d with held-out residual <= eps (eps .02/.05/.10; primary .05).
ICA: live dimensions (train SD >= 1e-8), train mean, one global RMS scale; FastICA with m = min(d_live, n_train - 1)
components, unit-variance whitening, logcosh, max_iter 400, tol 1e-3, random_state 0. Components ranked by variance
(ica_var_r) and by absolute excess kurtosis (ica_kurt_r; K-ICA is r = 1/4); the top round(r * d_live) mixing columns
are orthonormalised and held-out clips projected onto their span. ICA_RANK_TOL (env) restricts whitening to the
numerical rank (used for PANNs, 1e-10).
"""
import argparse, json, os, re, time, warnings
import numpy as np
from scipy import stats
from sklearn.decomposition import FastICA
warnings.filterwarnings("ignore")
R = [1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2]
EPS = [0.02, 0.05, 0.10]


def stem(s):
    s = re.sub(r"\.(wav|mp3)$", "", s)
    return "/".join(s.split("/")[-4:]) if "mimii_raw" in s else s.split("/")[-1]


ap = argparse.ArgumentParser()
for k in ["emb", "dataset", "model", "out"]: ap.add_argument("--" + k)
ap.add_argument("--split-dir", required=True)
a = ap.parse_args()
z = np.load(a.emb, allow_pickle=True)
ids = np.asarray(z["clip_ids"]).astype(str); o = np.argsort(ids, kind="stable"); ids = ids[o]
X0 = z["embeddings"].astype(np.float64)[o]; n, d = X0.shape
sp = json.load(open(f"{a.split_dir}/split_{a.dataset}.json"))
lab = np.array([sp.get(stem(i), sp.get(i, "x")) for i in ids])
assert (lab != "x").mean() > .99, (a.dataset, float((lab == "x").mean()))
itr, ite = np.where(lab == "tr")[0], np.where(lab == "te")[0]
row = dict(dataset=a.dataset, model=a.model, d=d, n_train=len(itr), n_test=len(ite))

# ---- PCA
mu = X0[itr].mean(0); A, T = X0[itr] - mu, X0[ite] - mu
_, s, Vt = np.linalg.svd(A, full_matrices=False)
proj = T @ Vt.T; tot = (T ** 2).sum()
resid = np.r_[tot, tot - np.cumsum((proj ** 2).sum(0))] / tot
for r in R:
    k = min(max(1, int(round(r * d))), len(resid) - 1); row[f"pca_err_{r:.4g}"] = float(resid[k])
for e in EPS:
    k = np.argmax(resid <= e) if (resid <= e).any() else d; row[f"rstar_pca_{e}"] = float(k / d)
print(json.dumps(row), flush=True)
if os.environ.get("PCA_ONLY"): json.dump(row, open(a.out, "w")); raise SystemExit

# ---- ICA
live = X0[itr].std(0) >= 1e-8; X = X0[:, live]; dl = X.shape[1]
mu = X[itr].mean(0); A_, T_ = X[itr] - mu, X[ite] - mu
sc = np.sqrt((A_ ** 2).sum(1).mean()); A_, T_ = A_ / sc, T_ / sc; tot = (T_ ** 2).sum()
row["d_live"] = dl
t0 = time.time(); m = min(dl, len(itr) - 1)
tol_ = os.environ.get("ICA_RANK_TOL")
if tol_:
    lam_ = np.linalg.svd(A_, compute_uv=False) ** 2; m = min(m, int((lam_ > float(tol_) * lam_[0]).sum())); row["ica_rank_tol"] = float(tol_)
row["ica_m"] = m
ica = FastICA(n_components=m, whiten="unit-variance", max_iter=400, tol=1e-3, random_state=0)
S_tr = ica.fit_transform(A_); Mix = ica.mixing_
row["ica_iter"] = int(ica.n_iter_); row["ica_secs"] = round(time.time() - t0, 1)
row["ica_max_mix_norm"] = float(np.linalg.norm(Mix, axis=0).max())
order_var = np.argsort(-(Mix ** 2).sum(0)); order_kurt = np.argsort(-np.abs(stats.kurtosis(S_tr, axis=0)))
for r in R:
    k = max(1, int(round(r * dl)))
    for name, order in [("ica_var", order_var), ("ica_kurt", order_kurt)]:
        Q, _ = np.linalg.qr(Mix[:, order[:k]]); rec = (T_ @ Q) @ Q.T
        row[f"{name}_{r:.4g}"] = float(((T_ - rec) ** 2).sum() / tot)
json.dump(row, open(a.out, "w")); print(json.dumps(row), flush=True)

"""K-ICA and PCA r* on the Finding 2 split (finding2_frozen_probes.test_mask: Music official FMA test, Speech
per-speaker test, City fold 1, Bird recording index % 5 == 0, Machine stratified 80/20, random_state 0); train = every
non-test clip. Measure definitions as in kica_tail.py.
Usage: MANIFEST_DIR=<repo>/data python kica_tail_f2split.py <emb.npz> <out_dir>
"""
import json, os, re, sys, time
import numpy as np, pandas as pd
from scipy import stats
from sklearn.decomposition import FastICA
from sklearn.model_selection import StratifiedShuffleSplit
MD = os.environ["MANIFEST_DIR"]; R = [1 / 16, 1 / 8, 1 / 4, 1 / 2]; EPS = [.02, .05, .10]
stem = lambda p: re.sub(r"\.(wav|mp3)$", "", str(p).split("/")[-1])


def test_mask(dom, ids, labels):
    if dom in ("fma_genre", "librispeech"):
        m = pd.read_csv(f"{MD}/fma_genre_manifest.csv" if dom == "fma_genre" else f"{MD}/librispeech_speaker_manifest.csv")
        sp = {stem(f): s for f, s in zip(m.file, m.split)}; return np.array([sp.get(stem(i)) == "test" for i in ids])
    if dom == "urbansound8k":
        m = pd.read_csv(f"{MD}/urbansound8k_manifest.csv"); fo = {stem(f): int(x) for f, x in zip(m.file, m.fold)}
        return np.array([fo.get(stem(i)) == 1 for i in ids])
    if dom == "birdclef":
        return np.array([int(re.search(r"/([a-z0-9]+)/(\d+)_\d+\.wav$", i).group(2)) % 5 == 0 for i in ids])
    _, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=0).split(np.zeros(len(labels)), labels))
    tm = np.zeros(len(labels), bool); tm[te] = True; return tm


f, outdir = sys.argv[1], sys.argv[2]; ds, mo = os.path.basename(f)[:-4].split("__"); out = f"{outdir}/{ds}__{mo}.json"
if os.path.exists(out): sys.exit()
z = np.load(f, allow_pickle=True); X0 = z["embeddings"].astype(np.float64); y = z["labels"].astype(int); ids = [str(i) for i in z["clip_ids"]]
te = test_mask(ds, ids, y); itr, ite = np.where(~te)[0], np.where(te)[0]
row = dict(dataset=ds, model=mo, d=X0.shape[1], n_train=len(itr), n_test=len(ite))
# PCA residual curve (centred, unscaled, all d dims), r* = k*/d
mu0 = X0[itr].mean(0); _, sv, Vt = np.linalg.svd(X0[itr] - mu0, full_matrices=False); T0 = X0[ite] - mu0
res = 1 - np.cumsum(((T0 @ Vt.T) ** 2).sum(0)) / (T0 ** 2).sum()
for e in EPS:
    ok = np.where(res <= e)[0]; row[f"pca_rstar_{e:g}"] = (ok[0] + 1) / X0.shape[1] if len(ok) else 1.0
# ICA tail
live = X0[itr].std(0) >= 1e-8; X = X0[:, live]; dl = X.shape[1]; mu = X[itr].mean(0); A_, T_ = X[itr] - mu, X[ite] - mu
s = np.sqrt((A_ ** 2).sum(1).mean()); A_, T_ = A_ / s, T_ / s; tot = (T_ ** 2).sum(); row["d_live"] = dl
for r in R: row[f"pca_tail_live_{r:.4g}"] = float(res[max(1, int(round(r * dl))) - 1]) if dl == X0.shape[1] else np.nan
m = min(dl, len(itr) - 1); tol_ = os.environ.get("ICA_RANK_TOL") if mo == "panns_cnn14" else None
if tol_: lam = np.linalg.svd(A_, compute_uv=False) ** 2; m = min(m, int((lam > float(tol_) * lam[0]).sum()))
t0 = time.time(); ica = FastICA(n_components=m, whiten="unit-variance", max_iter=400, tol=1e-3, random_state=0)
S_tr = ica.fit_transform(A_); Mix = ica.mixing_
row.update(ica_m=m, ica_iter=int(ica.n_iter_), ica_secs=round(time.time() - t0, 1))
ok_var, ok_kurt = np.argsort(-(Mix ** 2).sum(0)), np.argsort(-np.abs(stats.kurtosis(S_tr, axis=0)))
for r in R:
    k = max(1, int(round(r * dl)))
    for name, o in [("ica_var", ok_var), ("ica_kurt", ok_kurt)]:
        Q, _ = np.linalg.qr(Mix[:, o[:k]]); row[f"{name}_{r:.4g}"] = float(((T_ - T_ @ Q @ Q.T) ** 2).sum() / tot)
json.dump(row, open(out, "w")); print(row)

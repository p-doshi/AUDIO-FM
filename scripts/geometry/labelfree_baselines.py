"""Published label-free measures on the training clips of the Finding 3 split (natsplit) and of the Finding 2 split
(kica_tail_f2split test mask). All oriented so that higher = more spread.
  rankme      RankMe (Garrido et al. 2023): exp(-sum p log p), p = s / sum(s) + 1e-7, s = singular values of the raw
              training embedding matrix (live dims, uncentred). rankme_c: the same on train-centred features.
  neg_alpha   alpha-ReQ (Agrawal et al. 2022): -alpha, alpha from OLS of log lambda_k on log k over all k with
              lambda_k > 1e-10 lambda_1, lambda = eigenvalues of the training covariance.
  coding_rate Label-free term of MCR2 (Yu et al. 2020): rows L2-normalised, eps^2 = 0.5, 1/2 logdet(I_d + d/(n eps^2) Z'Z).
  twonn       TwoNN (Facco et al. 2017) on standardised features of a stratified subsample of <= 4000 training clips;
              the paper uses the raw-distance version of labelfree_twonn_raw.py.
Usage: SPLIT_DIR=... MANIFEST_DIR=<repo>/data python labelfree_baselines.py <emb_dir> <out_csv>
"""
import glob, os, re, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import NearestNeighbors
import natsplit as NS
MD = os.environ["MANIFEST_DIR"]
stem = lambda p: re.sub(r"\.(wav|mp3)$", "", str(p).split("/")[-1])


def f2_test_mask(dom, ids, labels):   # same as kica_tail_f2split.test_mask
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


def ent_rank(s):
    p = s / s.sum() + 1e-7; return float(np.exp(-(p * np.log(p)).sum()))


def measures(X, y):
    X = X[:, X.std(0) > 1e-8]; n, d = X.shape; r = {}
    r["rankme"] = ent_rank(np.linalg.svd(X, compute_uv=False))
    s = np.linalg.svd(X - X.mean(0), compute_uv=False); r["rankme_c"] = ent_rank(s)
    lam = s ** 2 / (n - 1); lam = lam[lam > 1e-10 * lam[0]]; k = np.arange(1, len(lam) + 1)
    r["neg_alpha"] = float(np.polyfit(np.log(k), np.log(lam), 1)[0])          # slope = -alpha
    Z = X / np.linalg.norm(X, axis=1, keepdims=True)
    r["coding_rate"] = float(.5 * np.linalg.slogdet(np.eye(d) + d / (n * .5) * Z.T @ Z)[1])
    rng = np.random.default_rng(0)
    if n > 4000:
        keep = np.concatenate([rng.permutation(np.where(y == c)[0])[:max(2, int(round(4000 * (y == c).mean())))] for c in np.unique(y)])
    else: keep = np.arange(n)
    F = (X - X.mean(0)) / X.std(0); F = F[keep]
    dist = NearestNeighbors(n_neighbors=3).fit(F).kneighbors(F)[0]; r1, r2 = dist[:, 1], dist[:, 2]; ok = r1 > 0
    r["twonn"] = float(ok.sum() / np.log(r2[ok] / r1[ok]).sum())
    return r


def one(f):
    ds, mo = os.path.basename(f)[:-4].split("__")
    z = np.load(f, allow_pickle=True); X0 = z["embeddings"].astype(np.float64); ids = np.asarray(z["clip_ids"]).astype(str)
    yl = np.asarray(z["labels"]); out = []
    o = np.argsort(ids, kind="stable"); itr, _, _ = NS.split(ids[o], ds); itr = o[itr]
    out.append(dict(split="finding3", dataset=ds, model=mo, n_train=len(itr), **measures(X0[itr], yl[itr].astype(str))))
    te = f2_test_mask(ds, list(ids), yl.astype(int)); itr = np.where(~te)[0]
    out.append(dict(split="finding2", dataset=ds, model=mo, n_train=len(itr), **measures(X0[itr], yl[itr].astype(str))))
    print(ds, mo, flush=True); return out


if __name__ == "__main__":
    fs = sorted(glob.glob(f"{sys.argv[1]}/*.npz"))
    rows = [r for x in Parallel(n_jobs=int(os.environ.get("NJ", "2")))(delayed(one)(f) for f in fs) for r in x]
    pd.DataFrame(rows).to_csv(sys.argv[2], index=False)

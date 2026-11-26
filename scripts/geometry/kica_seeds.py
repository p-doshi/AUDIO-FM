"""K-ICA across FastICA random seeds.
Measure code is tail_native.py (Finding 3 split) and tail_f2split.py (Finding 2 split) with random_state as the only
change. Seeds 0-4; seed 0 must reproduce the stored primary values. Writes one JSON per (split, dataset, model) with
ica_kurt_<r> and ica_var_<r> per seed.
Usage: python kica_seeds.py <native|f2> <emb.npz> <out_dir>   env: SPLIT_DIR (native), MANIFEST_DIR (f2), ICA_RANK_TOL"""
import json, os, re, sys, time, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.decomposition import FastICA
from sklearn.model_selection import StratifiedShuffleSplit
warnings.filterwarnings("ignore")
R = [1 / 16, 1 / 8, 1 / 4, 1 / 2]; SEEDS = [0, 1, 2, 3, 4]
mode, f, outdir = sys.argv[1:4]
ds, mo = os.path.basename(f)[:-4].split("__"); out = f"{outdir}/{mode}__{ds}__{mo}.json"
if os.path.exists(out): sys.exit()
z = np.load(f, allow_pickle=True)

if mode == "native":  # tail_native.py
    def stem(s):
        s = re.sub(r"\.(wav|mp3)$", "", s)
        return "/".join(s.split("/")[-4:]) if "mimii_raw" in s else s.split("/")[-1]
    ids = np.asarray(z["clip_ids"]).astype(str); o = np.argsort(ids, kind="stable"); ids = ids[o]
    X0 = z["embeddings"].astype(np.float64)[o]
    sp = json.load(open(f"{os.environ['SPLIT_DIR']}/split_{ds}.json"))
    lab = np.array([sp.get(stem(i), sp.get(i, "x")) for i in ids]); assert (lab != "x").mean() > .99
    itr, ite = np.where(lab == "tr")[0], np.where(lab == "te")[0]
else:  # tail_f2split.py
    MD = os.environ["MANIFEST_DIR"]; stem = lambda p: re.sub(r"\.(wav|mp3)$", "", str(p).split("/")[-1])
    X0 = z["embeddings"].astype(np.float64); y = z["labels"].astype(int); ids = [str(i) for i in z["clip_ids"]]
    if ds in ("fma_genre", "librispeech"):
        m_ = pd.read_csv(f"{MD}/fma_genre_manifest.csv" if ds == "fma_genre" else f"{MD}/librispeech_speaker_manifest.csv")
        s_ = {stem(a): b for a, b in zip(m_.file, m_.split)}; te = np.array([s_.get(stem(i)) == "test" for i in ids])
    elif ds == "urbansound8k":
        m_ = pd.read_csv(f"{MD}/urbansound8k_manifest.csv"); fo = {stem(a): int(b) for a, b in zip(m_.file, m_.fold)}
        te = np.array([fo.get(stem(i)) == 1 for i in ids])
    elif ds == "birdclef":
        te = np.array([int(re.search(r"/([a-z0-9]+)/(\d+)_\d+\.wav$", i).group(2)) % 5 == 0 for i in ids])
    else:
        _, t_ = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=0).split(np.zeros(len(y)), y))
        te = np.zeros(len(y), bool); te[t_] = True
    itr, ite = np.where(~te)[0], np.where(te)[0]

live = X0[itr].std(0) >= 1e-8; X = X0[:, live]; dl = X.shape[1]; mu = X[itr].mean(0); A_, T_ = X[itr] - mu, X[ite] - mu
sc = np.sqrt((A_ ** 2).sum(1).mean()); A_, T_ = A_ / sc, T_ / sc; tot = (T_ ** 2).sum()
m = min(dl, len(itr) - 1); tol_ = os.environ.get("ICA_RANK_TOL") if mo == "panns_cnn14" else None
if tol_: lam = np.linalg.svd(A_, compute_uv=False) ** 2; m = min(m, int((lam > float(tol_) * lam[0]).sum()))
row = dict(split=mode, dataset=ds, model=mo, d_live=dl, n_train=len(itr), n_test=len(ite), ica_m=m)
for sd in SEEDS:
    t0 = time.time(); ica = FastICA(n_components=m, whiten="unit-variance", max_iter=400, tol=1e-3, random_state=sd)
    S_tr = ica.fit_transform(A_); Mix = ica.mixing_
    row[f"iter_s{sd}"] = int(ica.n_iter_); row[f"secs_s{sd}"] = round(time.time() - t0, 1)
    ok_var, ok_kurt = np.argsort(-(Mix ** 2).sum(0)), np.argsort(-np.abs(stats.kurtosis(S_tr, axis=0)))
    for r in R:
        k = max(1, int(round(r * dl)))
        for name, o_ in [("ica_var", ok_var), ("ica_kurt", ok_kurt)]:
            Q, _ = np.linalg.qr(Mix[:, o_[:k]]); row[f"{name}_{r:.4g}_s{sd}"] = float(((T_ - T_ @ Q @ Q.T) ** 2).sum() / tot)
    print(sd, row[f"ica_kurt_0.25_s{sd}"], row[f"secs_s{sd}"], flush=True)
json.dump(row, open(out, "w"))

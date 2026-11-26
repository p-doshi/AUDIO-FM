"""TwoNN as used in the paper: maximum-likelihood estimate from second- to first-nearest-neighbour Euclidean
distances on the raw training embeddings (all training clips), on the Finding 3 and Finding 2 splits.
Usage: SPLIT_DIR=... MANIFEST_DIR=<repo>/data python labelfree_twonn_raw.py <emb_dir> <out_csv>
"""
import glob, os, sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.neighbors import NearestNeighbors
import natsplit as NS
from labelfree_baselines import f2_test_mask
def tw(X):
    d = NearestNeighbors(n_neighbors=3).fit(X).kneighbors(X)[0]; r1, r2 = d[:, 1], d[:, 2]; ok = (r1 > 0) & (r2 > r1)
    return float(ok.sum() / np.log(r2[ok] / r1[ok]).sum())
def one(f):
    ds, mo = os.path.basename(f)[:-4].split("__"); z = np.load(f, allow_pickle=True); X = z["embeddings"].astype(np.float64)
    ids = np.asarray(z["clip_ids"]).astype(str); o = np.argsort(ids, kind="stable"); itr = o[NS.split(ids[o], ds)[0]]
    te = f2_test_mask(ds, list(ids), np.asarray(z["labels"]).astype(int))
    return [dict(split="finding3", dataset=ds, model=mo, twonn_raw=tw(X[itr])), dict(split="finding2", dataset=ds, model=mo, twonn_raw=tw(X[~te]))]
pd.DataFrame([r for x in Parallel(n_jobs=2)(delayed(one)(f) for f in sorted(glob.glob(sys.argv[1] + "/*.npz"))) for r in x]).to_csv(sys.argv[2], index=False)

"""Layer-wise analyses (outputs of layerwise_frozen.py in results/robustness/).

A. The relative depth of each model's best kNN and best linear block per domain, and the accuracy gained by reading
   the best block instead of the last one.  -> OUT/layerwise_best_depth.csv
B. Cross-domain stability (Finding 1 test: one-sided model-identity permutation, 10,000 draws, BH over the 10 public
   pairs) of the mid-depth RSA and debiased-CKA matrices, next to the final-embedding RSA.  -> OUT/layerwise_cross_domain.csv
"""
import itertools

import numpy as np
import pandas as pd
from scipy import stats

from common import DOMAIN_NAME, DOMAINS, OUT, RESULTS, bh, read_square
from finding1 import xdomain_p

R = RESULTS / "robustness"
DEPTHS = [0.0, 0.25, 0.5, 0.75, 1.0]


def _wrho(X, Y):
    x = (X - X.mean(1, keepdims=True)).ravel()
    y = (Y - Y.mean(1, keepdims=True)).ravel()
    return np.corrcoef(stats.rankdata(x), stats.rankdata(y))[0, 1]


def part_a():
    d = pd.read_csv(R / "layerwise_probes.csv")
    best = []
    for (ds, m), g in d.groupby(["dataset", "model"]):
        best.append(dict(dataset=ds, model=m, n_layers=g.n_layers.iloc[0],
                         best_knn_depth=g.loc[g.knn.idxmax(), "depth"], best_linear_depth=g.loc[g.linear.idxmax(), "depth"],
                         knn_best_minus_last=g.knn.max() - g.loc[g.depth.idxmax(), "knn"],
                         linear_best_minus_last=g.linear.max() - g.loc[g.depth.idxmax(), "linear"]))
    b = pd.DataFrame(best)
    b.to_csv(OUT / "layerwise_best_depth.csv", index=False)
    print(b.groupby("dataset")[["best_knn_depth", "best_linear_depth", "knn_best_minus_last", "linear_best_minus_last"]].mean().round(3))


def part_b():
    rows = []
    sets = {}
    for metric, src in [("final rsa", "rsa"), ("mid rsa", "layer_mid_rsa"), ("mid dcka", "layer_mid_dcka")]:
        if metric == "final rsa":
            sets[metric] = {DOMAIN_NAME[d]: read_square(RESULTS / "geometry" / "rsa_frozen" / f"rsa_{d}.csv") for d in DOMAINS}
        else:
            sets[metric] = {DOMAIN_NAME[d]: read_square(R / f"{src}_{d}.csv") for d in DOMAINS}
    # one model set for all three measures (EnCodecMAE has no layer-wise run; MIMII has no final-RSA Conformer row)
    common = sorted(set.intersection(*[set(M.index) for D in sets.values() for M in D.values()]))
    for metric, D in sets.items():
        A = {k: M.loc[common, common].values.astype(float) for k, M in D.items()}
        part = []
        for a, b in itertools.combinations(A, 2):
            rho, p = xdomain_p(A[a], A[b], 10000, np.random.default_rng(0))
            part.append(dict(metric=metric, domain_a=a, domain_b=b, n_models=len(common), rho=rho, p_perm=p))
        part = pd.DataFrame(part)
        part["q_bh"] = bh(part.p_perm)
        rows.append(part)
    t = pd.concat(rows)
    t.to_csv(OUT / "layerwise_cross_domain.csv", index=False)
    print(t.pivot_table(index=["domain_a", "domain_b"], columns="metric", values=["rho", "q_bh"]).round(3).to_string())


NATIVE_HEAD = ["ast", "clap", "musicfm", "panns_cnn14"]  # clip embedding is not the mean of the last block


if __name__ == "__main__":
    import sys
    for part in (sys.argv[1:] or ["a", "b"]):
        {"a": part_a, "b": part_b}[part]()

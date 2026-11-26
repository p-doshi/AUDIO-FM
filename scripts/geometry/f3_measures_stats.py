"""Finding 3 statistics for K-ICA, PCA r* and the published label-free measures (runs from results/).

90 (model, domain) pairs. Models ranked within each domain, ranks pooled over domains, Pearson of the pooled ranks.
95% CI from 2,000 model bootstraps; two-sided model-identity permutation p (2,000 draws, the same permutation in every
domain). Partial = the same statistic after residualizing both ranks on the rank of frozen accuracy. Per-domain
Spearman with gain. BH over the four published label-free measures.
Inputs: results/appendix/F3_model_domain_table.csv (frozen, adapted, gain, K-ICA, PCA r*) and
results/appendix/labelfree_measures_per_model.csv (split == "finding3").
Usage: python f3_measures_stats.py <repo results dir> <out csv>
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

RES, OUT = sys.argv[1:3]
K = ["dataset", "model"]
DS = {"Bird": "birdclef", "Music": "fma_genre", "Speech": "librispeech", "Machine": "mimii", "City": "urbansound8k"}
M = pd.read_csv(f"{RES}/appendix/F3_model_domain_table.csv").rename(columns={"ica_kurt_tail_r1_4": "kica", "pca_rstar_eps5pct": "pca_rstar"})
M["dataset"] = M.domain.map(DS)
L = pd.read_csv(f"{RES}/appendix/labelfree_measures_per_model.csv").query("split == 'finding3'")
B = ["rankme", "neg_alpha", "coding_rate", "twonn"]
D = M[K + ["domain", "frozen", "adapted", "gain", "kica", "pca_rstar"]].merge(L[K + B], on=K, how="left")
assert len(D) == 90 and D[B].notna().all().all()
models = np.array(sorted(D.model.unique())); tasks = sorted(D.dataset.unique()); NP = 2000
rng = np.random.default_rng(0)
PERMS = [rng.permutation(len(models)) for _ in range(NP)]
BOOT = [rng.integers(0, len(models), len(models)) for _ in range(NP)]


def G(c): return D.pivot(index="dataset", columns="model", values=c).reindex(index=tasks, columns=models)
def rk(df): return df.rank(axis=1)


def rr(x, y):
    a, b = rk(x).values.ravel(), rk(y).values.ravel(); ok = ~(np.isnan(a) | np.isnan(b))
    return stats.pearsonr(a[ok], b[ok])[0]


def sh(df, i):
    o = df.iloc[:, i].copy(); o.columns = range(len(i)); return o


def resid(v, c):
    ok = ~(np.isnan(v) | np.isnan(c)); out = np.full_like(v, np.nan); Z = np.column_stack([np.ones(ok.sum()), c[ok]])
    out[ok] = v[ok] - Z @ np.linalg.lstsq(Z, v[ok], rcond=None)[0]; return out


def pcor(x, y, c):
    a, b, z = (rk(v).values.ravel() for v in (x, y, c)); u, w = resid(a, z), resid(b, z); ok = ~(np.isnan(u) | np.isnan(w))
    return np.corrcoef(u[ok], w[ok])[0, 1]


gy, fz, ad = G("gain"), G("frozen"), G("adapted"); rows = []
for m in ["kica", "pca_rstar"] + B:
    x = G(m); r0 = rr(x, gy)
    null = np.array([rr(x, sh(gy, p)) for p in PERMS]); bs = [rr(sh(x, b), sh(gy, b)) for b in BOOT]
    row = dict(measure=m, primary=m in ("kica", "pca_rstar"), n=int(D[m].notna().sum()), rho=r0,
               ci=f"[{np.percentile(bs, 2.5):+.2f},{np.percentile(bs, 97.5):+.2f}]", p=(1 + np.sum(np.abs(null) >= abs(r0))) / (NP + 1),
               partial=pcor(x, gy, fz), frozen=rr(x, fz), adapted=rr(x, ad))
    for dom, ds in DS.items():
        s = D[D.dataset == ds]; row[dom] = stats.spearmanr(s[m], s.gain)[0]
    rows.append(row)
O = pd.DataFrame(rows); lf = ~O.primary
O.loc[lf, "q_BH_labelfree"] = stats.false_discovery_control(O.loc[lf, "p"].values)
O.to_csv(OUT, index=False)
pd.set_option("display.width", 250); print(O.round(3).to_string(index=False))

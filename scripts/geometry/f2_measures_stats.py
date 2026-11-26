"""Finding 2 statistics for K-ICA, PCA r* and the published label-free measures (runs from results/).

A. Headline, 94 pairs (finding2_frozen_probes.py population): within-domain demeaned Spearman of each measure with
   kNN accuracy, the kNN - linear gap (linear with max_iter 10,000, tol 1e-6), linear accuracy and the kNN/linear
   ratio; model-identity permutation p (2,000, the same permutation in every domain); partial on log10 parameter count
   with VIF; partial given linear accuracy; per-domain Spearman.
B. kNN grid, 95 pairs: k in {1, 5, 10, 20, 50}, Euclidean on standardized features or cosine on raw embeddings,
   accuracy and balanced accuracy (results/robustness/probes_robust.csv).
C. Diagnostics for the two primaries: discriminative-objective flag as covariate, subgroups, every single-model
   removal, per-model contributions to rho.
D. AST and CLAP (and all supervised or contrastive encoders) vs the masked-modelling encoders on the measure itself,
   demeaned within domain, labels permuted across models (10,000 draws).
Inputs: results/appendix/F2_kica_pca_per_model.csv and results/appendix/labelfree_measures_per_model.csv
(split == "finding2"). Usage: python f2_measures_stats.py <repo results dir> <out dir>
"""
import glob, json, sys
import numpy as np, pandas as pd
from scipy import stats
RES, OUT = sys.argv[1:3]
K = ["dataset", "model"]
tax = pd.read_csv(f"{RES}/models/model_arch_taxonomy.csv")[["model", "type"]]
par = pd.read_csv(f"{RES}/models/model_parameter_counts.csv", usecols=[0, 1]); par["log_params"] = np.log10(par.n_params)
T = pd.read_csv(f"{RES}/appendix/F2_kica_pca_per_model.csv")
LF = pd.read_csv(f"{RES}/appendix/labelfree_measures_per_model.csv").query("split == 'finding2'")
T = T.merge(LF[K + ["rankme", "neg_alpha", "coding_rate", "twonn"]].rename(columns=lambda c: c if c in K else "lf_" + c), on=K, how="left")
MEAS = [c for c in T.columns if c.startswith(("ica_kurt_", "ica_var_", "pca_rstar_", "pca_tail_live_", "lf_"))]
PRIMARY = ["ica_kurt_0.25", "pca_rstar_0.05"]
G = T[K + MEAS].copy()
ALLM = PRIMARY + [m for m in MEAS if m not in PRIMARY]


def dm(d, c): return d[c] - d.groupby("dataset")[c].transform("mean")
def wr(d, x, y): return stats.spearmanr(dm(d, x), dm(d, y))[0]


def perm_p(d, x, y, rng, n=2000, fn=None):
    fn = fn or (lambda q: wr(q, x, y)); obs = fn(d); ms = d.model.unique()
    lut = {(a, b): v for a, b, v in zip(d.dataset, d.model, d[x])}; c = 0
    for _ in range(n):
        mp = dict(zip(ms, rng.permutation(ms)))
        q = d.assign(**{x: [lut.get((a, mp[b]), np.nan) for a, b in zip(d.dataset, d.model)]}).dropna(subset=[x])
        c += abs(fn(q)) >= abs(obs)
    return obs, (c + 1) / (n + 1)


def partial(d, x, y, cov, demean_cov=True):
    rx, ry = stats.rankdata(dm(d, x)), stats.rankdata(dm(d, y))
    Z = np.column_stack([np.ones(len(d))] + [stats.rankdata(dm(d, c) if demean_cov else d[c]) for c in cov])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return stats.spearmanr(res(rx), res(ry))


# A. headline, finding2.py population (94 pairs)
pr = pd.read_csv(f"{RES}/probes/frozen_knn_linear.csv").merge(pd.read_csv(f"{RES}/probes/frozen_linear_iterations.csv")[K + ["lin_conv"]], on=K, how="left")
d = pr.merge(G, on=K).merge(tax, on="model").merge(par, on="model")
d["gap"] = d.knn - d.lin_conv; d["ratio"] = d.knn / d.linear; d["disc"] = d.type.isin(["Supervised/discriminative", "Cross-modal contrastive"]).astype(float)
rng = np.random.default_rng(0); rows = []
for m in ALLM:
    q = d.dropna(subset=[m]); r = dict(measure=m, n=len(q))
    for y in ["knn", "gap", "lin_conv", "ratio"]:
        rho, pp = perm_p(q, m, y, rng); r[f"rho_{y}"] = rho; r[f"p_perm_{y}"] = pp; r[f"p_scipy_{y}"] = stats.spearmanr(dm(q, m), dm(q, y))[1]
    w = q.copy(); [w.__setitem__(c, dm(q, c)) for c in [m, "knn"]]
    pc = partial(w.assign(dataset="all"), m, "knn", ["log_params"], demean_cov=False)  # finding2.py: ranks of demeaned x, y on rank of log params
    r["partial_knn_logparams"], r["partial_p"] = pc[0], pc[1]; r["vif_logparams"] = 1 / (1 - np.corrcoef(w[m], q.log_params)[0, 1] ** 2)
    r["partial_knn_given_linear"] = partial(q, m, "knn", ["lin_conv"])[0]
    for ds, g in q.groupby("dataset"): r[f"knn_{ds}"] = stats.spearmanr(g[m], g.knn)[0]; r[f"gap_{ds}"] = stats.spearmanr(g[m], g.gap)[0]
    rows.append(r); print(m, {k: round(v, 4) for k, v in r.items() if isinstance(v, float) and k.startswith(("rho", "p_perm", "partial"))}, flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/f2_headline.csv", index=False)

# B. kNN grid, robustness_analysis.py part A population (95 pairs)
P = pd.read_csv(f"{RES}/robustness/probes_robust.csv"); lin = P[P.probe == "linear_conv"].set_index(K); rows = []
for (met, k), g in P[P.probe == "knn"].groupby(["metric", "k"]):
    q0 = g.merge(G, on=K)
    for score in ["acc", "bal_acc"]:
        q0 = q0.assign(knn=q0[score], gap=q0[score].values - lin.loc[list(zip(q0.dataset, q0.model)), score].values)
        for m in PRIMARY:
            q = q0.dropna(subset=[m])
            for y in ["knn", "gap"]:
                rho, pp = perm_p(q, m, y, rng); rows.append(dict(measure=m, metric=met, k=int(k), score=score, target=y, n=len(q), rho=rho, p_model_perm=pp))
pd.DataFrame(rows).to_csv(f"{OUT}/f2_knn_grid.csv", index=False)

# C. diagnostics on the headline population, per primary measure
for m in PRIMARY:
    q = d.dropna(subset=[m]); out = []
    for y in ["knn", "gap"]:
        rx, ry = stats.rankdata(dm(q, m)), stats.rankdata(dm(q, y))
        z = (rx - rx.mean()) / rx.std() * (ry - ry.mean()) / ry.std() / len(q); q[f"contrib_{y}"] = z
    q.groupby("model")[["contrib_knn", "contrib_gap"]].sum().sort_values("contrib_knn").to_csv(f"{OUT}/f2_contrib_{m}.csv")
    for name, sub, cov in [("discriminative flag as covariate", q, ["disc"]), ("without AST, CLAP, PANNs, Whisper", q[q.disc == 0], []),
                           ("masked-modelling encoders only", q[q.type.str.startswith("Masked")], [])]:
        for y in ["knn", "gap"]:
            rho, pp = perm_p(sub, m, y, rng, 5000, fn=lambda s, y=y, cov=cov: partial(s, m, y, cov)[0])
            out.append(dict(analysis=name, target=y, n_models=sub.model.nunique(), rho=rho, p_model_perm=pp))
    for mo in sorted(q.model.unique()):
        for y in ["knn", "gap"]:
            rho, pp = perm_p(q[q.model != mo], m, y, rng); out.append(dict(analysis=f"without {mo}", target=y, n_models=q.model.nunique() - 1, rho=rho, p_model_perm=pp))
    pd.DataFrame(out).to_csv(f"{OUT}/f2_paradigm_loo_{m}.csv", index=False)

# D. group test on the measure itself (robustness_targets.py part D form)
rows = []; rec = set(d[d.type.str.startswith("Masked")].model)
defs = {"AST and CLAP": {"ast", "clap"}, "all supervised or contrastive": set(d[d.disc == 1].model)}
for m in PRIMARY:
    q0 = d.dropna(subset=[m]).assign(v=lambda t: dm(t, m))
    for name, disc in defs.items():
        q = q0[q0.model.isin(disc | rec)]; ms = q.model.unique(); flags = np.array([x in disc for x in ms])
        stat = lambda lab: q.v[q.model.map(lab)].mean() - q.v[~q.model.map(lab)].mean()
        obs = stat(dict(zip(ms, flags))); null = [stat(dict(zip(ms, rng.permutation(flags)))) for _ in range(10000)]
        rows.append(dict(measure=m, discriminative=name, n_points=len(q), mean_diff_demeaned=obs, p_model_perm=(1 + np.sum(np.abs(null) >= abs(obs))) / 10001))
pd.DataFrame(rows).to_csv(f"{OUT}/f2_group_test.csv", index=False)
bm = d[d.model.isin(["bird_mae", "audiomae"])].pivot(index="dataset", columns="model", values=PRIMARY)
bm.to_csv(f"{OUT}/f2_birdmae_audiomae.csv"); print(bm.round(3))

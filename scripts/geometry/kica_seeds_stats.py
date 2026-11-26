"""Finding 2 and 3 statistics for K-ICA recomputed with FastICA seeds 0-4 (kica_seeds.py outputs).
Statistics are those of scripts/geometry/f3_measures_stats.py and f2_measures_stats.py (headline only), with the same
permutation and bootstrap draws for every seed, so differences come from the ICA fit alone.
Usage: python kica_seeds_stats.py <kica_seeds json dir> <repo results dir> <out dir>"""
import glob, json, sys
import numpy as np, pandas as pd
from scipy import stats
SD, RES, OUT = sys.argv[1:4]; K = ["dataset", "model"]; SEEDS = [0, 1, 2, 3, 4]; NP = 2000
J = pd.DataFrame([json.load(open(f)) for f in glob.glob(f"{SD}/*.json")])
col = lambda s, r="0.25", n="ica_kurt": f"{n}_{r}_s{s}"
for n in ["ica_kurt", "ica_var"]:
    for r in ["0.0625", "0.125", "0.25", "0.5"]:
        J[f"{n}_{r}_mean"] = J[[col(s, r, n) for s in SEEDS]].mean(1)
VAR = [f"s{s}" for s in SEEDS] + ["mean"]
DS = {"Bird": "birdclef", "Music": "fma_genre", "Speech": "librispeech", "Machine": "mimii", "City": "urbansound8k"}
rows, stab = [], []

# ---- stability of the measure itself
for sp, g in J.groupby("split"):
    v = g[[col(s) for s in SEEDS]].values
    for ds, h in g.groupby("dataset"):
        rk = [stats.spearmanr(h[col(0)], h[col(s)])[0] for s in SEEDS[1:]]
        stab.append(dict(split=sp, dataset=ds, n_models=len(h), median_sd_over_seeds=float(np.median(h[[col(s) for s in SEEDS]].std(1, ddof=1))),
                         max_range_over_seeds=float((h[[col(s) for s in SEEDS]].max(1) - h[[col(s) for s in SEEDS]].min(1)).max()),
                         min_rank_agreement_with_seed0=min(rk), mean_rank_agreement_with_seed0=float(np.mean(rk))))

# ---- Finding 3 (f3_measures_stats.py)
M = pd.read_csv(f"{RES}/appendix/F3_model_domain_table.csv"); M["dataset"] = M.domain.map(DS)
D = M[K + ["frozen", "adapted", "gain", "ica_kurt_tail_r1_4"]].merge(J[J.split == "native"], on=K, how="left")
assert len(D) == 90 and D[col(0)].notna().all()
print("F3 seed 0 vs stored, max |diff|:", float((D[col(0)] - D.ica_kurt_tail_r1_4).abs().max()))
models = np.array(sorted(D.model.unique())); tasks = sorted(D.dataset.unique())
rng = np.random.default_rng(0); PERMS = [rng.permutation(len(models)) for _ in range(NP)]; BOOT = [rng.integers(0, len(models), len(models)) for _ in range(NP)]
Gt = lambda c: D.pivot(index="dataset", columns="model", values=c).reindex(index=tasks, columns=models)
rk = lambda df: df.rank(axis=1)
def rr(x, y):
    a, b = rk(x).values.ravel(), rk(y).values.ravel(); ok = ~(np.isnan(a) | np.isnan(b)); return stats.pearsonr(a[ok], b[ok])[0]
def sh(df, i): o = df.iloc[:, i].copy(); o.columns = range(len(i)); return o
def resid(v, c):
    Z = np.column_stack([np.ones(len(c)), c]); return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
def pcor(x, y, c):
    a, b, z = (rk(v).values.ravel() for v in (x, y, c)); return np.corrcoef(resid(a, z), resid(b, z))[0, 1]
gy, fz = Gt("gain"), Gt("frozen")
for r in ["0.25", "0.125", "0.0625", "0.5"]:
    for v in VAR:
        c = f"ica_kurt_{r}_{v}"; x = Gt(c); r0 = rr(x, gy); null = np.array([rr(x, sh(gy, p)) for p in PERMS]); bs = [rr(sh(x, b), sh(gy, b)) for b in BOOT]
        rows.append(dict(finding="F3 gain", k=f"d*{r}", seed=v, rho=r0, ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                         p=(1 + np.sum(np.abs(null) >= abs(r0))) / (NP + 1), partial=pcor(x, gy, fz)))
        print(rows[-1], flush=True)

# ---- Finding 2 (f2_measures_stats.py part A, kNN and gap)
pr = pd.read_csv(f"{RES}/probes/frozen_knn_linear.csv").merge(pd.read_csv(f"{RES}/probes/frozen_linear_iterations.csv")[K + ["lin_conv"]], on=K, how="left")
T = pd.read_csv(f"{RES}/appendix/F2_kica_pca_per_model.csv")[K + ["ica_kurt_0.25"]]
d = pr.merge(T, on=K).merge(J[J.split == "f2"], on=K); d["gap"] = d.knn - d.lin_conv
print("F2 n =", len(d), "seed 0 vs stored, max |diff|:", float((d[col(0)] - d["ica_kurt_0.25"]).abs().max()))
def dm(q, c): return q[c] - q.groupby("dataset")[c].transform("mean")
def wr(q, x, y): return stats.spearmanr(dm(q, x), dm(q, y))[0]
def perm_p(q, x, y, rng, n=NP):
    obs = wr(q, x, y); ms = q.model.unique(); lut = {(a, b): v for a, b, v in zip(q.dataset, q.model, q[x])}; c = 0
    for _ in range(n):
        mp = dict(zip(ms, rng.permutation(ms)))
        c += abs(wr(q.assign(**{x: [lut.get((a, mp[b]), np.nan) for a, b in zip(q.dataset, q.model)]}).dropna(subset=[x]), x, y)) >= abs(obs)
    return obs, (c + 1) / (n + 1)
for r in ["0.25", "0.125", "0.0625", "0.5"]:
    for v in VAR:
        c = f"ica_kurt_{r}_{v}"; rng = np.random.default_rng(0)  # same draws as the paper's first measure
        for y in ["knn", "gap"]:
            rho, p = perm_p(d, c, y, rng); rows.append(dict(finding=f"F2 {y}", k=f"d*{r}", seed=v, rho=rho, p=p)); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/kica_seeds_stats.csv", index=False)
pd.DataFrame(stab).to_csv(f"{OUT}/kica_seeds_stability.csv", index=False)
J.to_csv(f"{OUT}/kica_seeds_per_model.csv", index=False)

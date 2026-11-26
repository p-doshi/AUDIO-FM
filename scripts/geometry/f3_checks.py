"""Finding 3 checks: paired differences between measures, BH over the label-free family, per-domain CIs, adaptation
condition, embedding width and adaptation-seed noise. Finding 3 statistic as f3_measures_stats.py
(ranks within domain, pooled, Pearson; 2,000 model bootstraps / permutations, rng(0), same draws everywhere).
Usage: python reviewer_checks.py <repo results dir> <out dir>"""
import glob, json, sys
import numpy as np, pandas as pd
from scipy import stats
RES, OUT = sys.argv[1:3]; K = ["dataset", "model"]; NP = 2000; 
DS = {"Bird": "birdclef", "Music": "fma_genre", "Speech": "librispeech", "Machine": "mimii", "City": "urbansound8k"}
M = pd.read_csv(f"{RES}/appendix/F3_model_domain_table.csv").rename(columns={"ica_kurt_tail_r1_4": "kica", "pca_rstar_eps5pct": "pca_rstar"})
M["dataset"] = M.domain.map(DS)
L = pd.read_csv(f"{RES}/appendix/labelfree_measures_per_model.csv").query("split == 'finding3'")
LF = ["rankme", "neg_alpha", "coding_rate", "twonn"]; LB = ["logme", "hscore_sh", "gbc", "transrate", "knn_ref"]
D = M[K + ["domain", "frozen", "adapted", "gain", "kica", "pca_rstar", "log10_params"] + LB].merge(L[K + LF], on=K)
dim = {(a, b): c for a, b, c in pd.read_csv(f"{RES}/appendix/embedding_width.csv")[["dataset", "model", "d"]].itertuples(index=False)}
D["log_d"] = np.log10([dim[(a, b)] for a, b in zip(D.dataset, D.model)])
topk = {"audio_jepa", "audiomae", "musicfm", "panns_cnn14"}; assert topk <= set(D.model)
D["topk"] = D.model.isin(topk).astype(float); assert len(D) == 90
print("top-K models:", sorted(topk), "dims:", sorted(set(np.round(10 ** D.log_d).astype(int))))
models = np.array(sorted(D.model.unique())); tasks = sorted(D.dataset.unique())
rng = np.random.default_rng(0); PERMS = [rng.permutation(len(models)) for _ in range(NP)]; BOOT = [rng.integers(0, len(models), len(models)) for _ in range(NP)]


def piv(df, c, ms): return df.pivot(index="dataset", columns="model", values=c).reindex(index=tasks, columns=ms)
def rr(x, y):
    a, b = x.rank(axis=1).values.ravel(), y.rank(axis=1).values.ravel(); ok = ~(np.isnan(a) | np.isnan(b)); return stats.pearsonr(a[ok], b[ok])[0]
def sh(df, i): o = df.iloc[:, i].copy(); o.columns = range(len(i)); return o
def pcor(x, y, cs):
    a, b = x.rank(axis=1).values.ravel(), y.rank(axis=1).values.ravel()
    Z = np.column_stack([np.ones(len(a))] + [c.rank(axis=1).values.ravel() if isinstance(c, pd.DataFrame) else c for c in cs])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]; return np.corrcoef(res(a), res(b))[0, 1]


rows = []
# (1) paired differences, gain and fine-tuned accuracy
for tgt in ["gain", "adapted"]:
    y = piv(D, tgt, models)
    for ref in ["kica", "pca_rstar"]:
        xr = piv(D, ref, models)
        for o in ["kica", "pca_rstar"] + LF + LB:
            if o == ref: continue
            xo = piv(D, o, models); dlt = rr(xr, y) - rr(xo, y)
            bs = np.array([rr(sh(xr, b), sh(y, b)) - rr(sh(xo, b), sh(y, b)) for b in BOOT])
            rows.append(dict(check="paired difference", target=tgt, measure=ref, other=o, rho_measure=rr(xr, y), rho_other=rr(xo, y), diff=dlt,
                             ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), p=min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1 / NP)))
P = pd.DataFrame(rows); P.to_csv(f"{OUT}/rc_paired_differences.csv", index=False)

# (2) BH over the whole label-free family, gain
gy, fz = piv(D, "gain", models), piv(D, "frozen", models); rows = []
for m in ["kica", "pca_rstar"] + LF:
    x = piv(D, m, models); r0 = rr(x, gy); null = np.array([rr(x, sh(gy, p)) for p in PERMS])
    rows.append(dict(measure=m, rho=r0, p=(1 + np.sum(np.abs(null) >= abs(r0))) / (NP + 1)))
B = pd.DataFrame(rows); B["q_BH_labelfree_family"] = stats.false_discovery_control(B.p.values); B.to_csv(f"{OUT}/rc_bh_labelfree.csv", index=False)

# (3) per-domain Spearman with Fisher-z CI (n = 18), (6) dimension partials, (4) condition
rows = []
for m in ["kica", "pca_rstar"]:
    for dom, ds in DS.items():
        s = D[D.dataset == ds]; r = stats.spearmanr(s[m], s.gain)[0]; se = np.sqrt(1.06 / (len(s) - 3))
        rows.append(dict(measure=m, analysis=f"per-domain {dom}", n=len(s), rho=r, ci_lo=np.tanh(np.arctanh(r) - 1.96 * se), ci_hi=np.tanh(np.arctanh(r) + 1.96 * se)))
    x = piv(D, m, models); ld, lp, tk = piv(D, "log_d", models), piv(D, "log10_params", models), piv(D, "topk", models).values.ravel()
    for name, cs in [("partial | log width d", [ld]), ("partial | log width d and log params", [ld, lp]), ("partial | top-K flag", [tk]),
                     ("partial | frozen and top-K flag", [fz, tk])]:
        rows.append(dict(measure=m, analysis=name, n=90, rho=pcor(x, gy, cs)))
    lora = np.array([mo not in topk for mo in models]); ms = models[lora]; xl, yl = piv(D, m, ms), piv(D, "gain", ms)
    r0 = rr(xl, yl); rg = np.random.default_rng(0)
    bs = [rr(sh(xl, b), sh(yl, b)) for b in (rg.integers(0, len(ms), len(ms)) for _ in range(NP))]
    null = np.array([rr(xl, sh(yl, rg.permutation(len(ms)))) for _ in range(NP)])
    rows.append(dict(measure=m, analysis="LoRA-condition models only", n=int(lora.sum() * 5), rho=r0, ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                     p=(1 + np.sum(np.abs(null) >= abs(r0))) / (NP + 1), partial_frozen=pcor(xl, yl, [piv(D, "frozen", ms)])))
    dm = lambda c: D[c] - D.groupby("dataset")[c].transform("mean")
    for g, flag in [("top-K", 1.0), ("LoRA", 0.0)]:
        sel = D.topk == flag; rows.append(dict(measure=m, analysis=f"mean demeaned value, {g} models", n=int(sel.sum()), rho=np.nan,
                                               value=float(dm(m)[sel].mean()), gain_demeaned=float(dm("gain")[sel].mean())))
pd.DataFrame(rows).to_csv(f"{OUT}/rc_domains_dimension_condition.csv", index=False)

# (4b) seed noise in gain
fr = D.set_index(K).frozen.rename("fr")  # frozen side of the gain = the frozen-embedding probe (F3 table)
ad = pd.read_csv(f"{RES}/appendix/F3_adapted_accuracy_per_seed.csv").rename(columns={"adapted_acc": "acc"})
ad = ad.merge(fr.reset_index(), on=K); ad["g"] = (ad.acc - ad.fr).round(10)  # exact ties stay tied
chk = ad.groupby(K).g.mean().reset_index().merge(D[K + ["gain"]], on=K); print("seed-mean gain vs table, max |diff|:", float((chk.g - chk.gain).abs().max()))
rows = []
for ds, h in ad.groupby("dataset"):
    w = h.pivot(index="model", columns="seed", values="g"); sd = w.std(1, ddof=1)
    pr = [stats.spearmanr(w[a], w[b], nan_policy="omit")[0] for i, a in enumerate(w.columns) for b in w.columns[i + 1:]]
    rows.append(dict(dataset=ds, n_models=len(w), seeds_per_model_min=int(w.notna().sum(1).min()), median_sd_gain_over_seeds=float(sd.median()),
                     sd_of_seed_mean_gain_across_models=float(w.mean(1).std(ddof=1)), median_seed_pair_rank_agreement=float(np.median(pr))))
N = pd.DataFrame(rows)
for s_ in sorted(ad.seed.unique()):
    g1 = ad[ad.seed == s_][K + ["g"]]; E = D[K + ["kica", "pca_rstar"]].merge(g1, on=K); ms = np.array(sorted(E.model.unique()))
    gg = E.pivot(index="dataset", columns="model", values="g").reindex(index=tasks, columns=ms)
    for m in ["kica", "pca_rstar"]:
        N.loc[len(N), ["dataset", "measure", "rho_single_seed_gain", "n_pairs"]] = [f"seed {s_}", m, rr(E.pivot(index="dataset", columns="model", values=m).reindex(index=tasks, columns=ms), gg), len(E)]
N.to_csv(f"{OUT}/rc_seed_noise.csv", index=False)
pd.set_option("display.width", 250)
for f in ["rc_paired_differences", "rc_bh_labelfree", "rc_domains_dimension_condition", "rc_seed_noise"]:
    print(f"\n== {f}"); print(pd.read_csv(f"{OUT}/{f}.csv").round(3).to_string(index=False))

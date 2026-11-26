"""Builds APPENDIX.md from the aggregate tables in results/appendix/ and results/probes/.
Static sections (model roster, Finding 1, RSA figures) are kept in results/appendix/static/.
Usage (from scripts/paper): python make_appendix.py [repo dir] [out md]"""
import glob, json, re, sys
import numpy as np, pandas as pd
import os
REPO = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{REPO}/APPENDIX.md"
A = f"{REPO}/results/appendix"
K = ["dataset", "model"]
DN = {"birdclef": "bird", "fma_genre": "music", "librispeech": "speech", "mimii": "machine", "urbansound8k": "city",
      "Bird": "bird", "Music": "music", "Speech": "speech", "Machine": "machine", "City": "city"}
MN = {"ast": "AST", "audio_jepa": "Audio-JEPA", "audiomae": "AudioMAE", "bird_mae": "Bird-MAE", "clap": "CLAP", "data2vec_audio": "data2vec-audio",
      "encodecmae": "EnCodecMAE", "hubert": "HuBERT", "mert": "MERT", "mms": "MMS", "music2vec": "music2vec", "musicfm": "MusicFM",
      "panns_cnn14": "PANNs (CNN14)", "sew": "SEW", "unispeech_sat": "UniSpeech-SAT", "wav2vec2": "wav2vec 2.0",
      "wav2vec2_conformer": "wav2vec 2.0 Conformer", "wavlm": "WavLM", "whisper": "Whisper"}
DORD = ["bird", "city", "machine", "music", "speech"]


def f(x, d=3):
    if isinstance(x, str): return x
    if x is None or (isinstance(x, float) and np.isnan(x)): return ""
    if isinstance(x, (bool, np.bool_)): return "yes" if x else "no"
    if isinstance(x, (int, np.integer)): return str(x)
    return f"{x:.{d}f}"


def md(df, d=3, right=None):
    cols = list(df.columns); num = {c: pd.api.types.is_numeric_dtype(df[c]) for c in cols}
    dd = {c: (3 if re.match(r"^(p|q)\b|^p |^q |^p$|^q$|q \(|^q_|^p_", str(c)) else d) for c in cols}
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("--:" if num[c] else ":--" for c in cols) + "|"]
    for _, r in df.iterrows(): out.append("| " + " | ".join(f(r[c], dd[c]) for c in cols) + " |")
    return "\n".join(out)


def static(name): return open(f"{A}/static/{name}.md").read().strip("\n")


def mname(m): return MN.get(m, m)
S = []
w = S.append

# ------------------------------------------------------------------------------------------------ header
w("""# ECHO: appendix

This appendix accompanies the paper. It gives the full setup, every per-model value and every robustness check behind the three findings. Source tables are in `results/`; those behind §D to §F are in `results/appendix/`. Vessel results are aggregate statistics only; no vessel audio, labels or per-model vessel values are released.

Notation. K-ICA is the kurtosis-ranked ICA tail at k = d/4 and PCA r* the PCA threshold at ε = 5% (§B.3). ρ is a within-domain rank correlation (§B.4). Model-permutation p permutes model identities, identically in every domain. Higher values of every geometry measure mean more spread.

## Contents

A. Model roster and checkpoints
B. Setup: splits, probes, measures and statistics
C. Cross-domain stability and taxonomy tests (Finding 1)
D. Frozen usability (Finding 2)
E. Adaptation gain (Finding 3)
F. Music
G. Frozen RSA matrices
H. What is not established
""")

# ------------------------------------------------------------------------------------------------ A
w("## A. Model roster and checkpoints\n")
w(static("A_roster") + "\n")

# ------------------------------------------------------------------------------------------------ B
w("""## B. Setup: splits, probes, measures and statistics

### B.1 Splits

| domain | Finding 2 (frozen usability) | Finding 3 (adaptation gain) |
|:--|:--|:--|
| bird | recordings with index % 5 = 0 held out (1,499 test clips) | the same recording-level split |
| city | UrbanSound8K fold 1 held out (873) | fold 1 test, validation from the other folds |
| machine | stratified 80/20 split, all four machine types in train and test (480) | one machine type held out (600 test clips) |
| music | official FMA-small split (800 test clips) | the same split |
| speech | per-speaker held-out utterances (1,505) | the same split |

Music uses the official FMA-small split, in which no artist appears in more than one of train, validation and test (202 test artists, 2,107 train and validation artists, none shared). Finding 2 asks how usable frozen distances are in distribution, so every machine type appears in both its train and test sets. Finding 3 asks how much adaptation improves a task, and uses a held-out machine type. Train is every non-test clip.

### B.2 Probes

Finding 2. Features standardised with the training mean and SD. kNN with k = 10 and Euclidean distance. Linear probe, L2 logistic regression with C = 1 (L-BFGS, 500 iterations for the linear column, 10,000 iterations and tolerance 1e-6 for the column used in the kNN − linear gap). kNN-to-linear ratio = kNN accuracy / linear accuracy.

Finding 3. Gain is the test accuracy of a probe on the adapted encoder minus that of the same probe on the frozen encoder, averaged over adaptation seeds. The probe is an L2 logistic regression on train-centred, PCA-whitened features, with C chosen by 5-fold cross-validation on the training split. Adapted features are recovered from the stored Gram matrices. The primary condition is LoRA for the 14 LoRA-eligible encoders and top-K unfreezing (K = 2 final blocks) for Audio-JEPA, AudioMAE, MusicFM and PANNs. EnCodecMAE is evaluated frozen only, so Finding 3 has 18 encoders and 90 model–domain pairs.

### B.3 Geometry measures

All measures use one embedding per clip and are computed within one domain. Live dimensions have training SD above 1e-8.

| measure | definition |
|:--|:--|
| K-ICA | Centre the training embeddings, scale by one global RMS factor, fit FastICA (one component per live dimension, unit-variance whitening, logcosh, 400 iterations, tolerance 1e-3, seed 0; for PANNs whitening is restricted to the numerical rank). Rank components by absolute excess kurtosis on train, keep the top k = round(d/4), orthonormalise their mixing columns (QR) and project the held-out clips onto that span. K-ICA = held-out sum of squares outside the span / total held-out sum of squares. |
| PCA r* | Fit PCA on the centred training clips. r* = k*/d with k* the smallest number of components that leaves at most 5% of held-out variance unexplained. |
| RankMe (Garrido et al., 2023) | exp(−Σ p log p), p = s / Σ s + 1e-7, s = singular values of the training embedding matrix. |
| α-ReQ (Agrawal et al., 2022) | −α, α from a least-squares fit of log λ_k on log k over all eigenvalues of the training covariance above 1e-10 λ_1. |
| Coding rate (Yu et al., 2020) | ½ log det(I + d/(n ε²) ZᵀZ), Z = L2-normalised training embeddings, ε² = 0.5. |
| TwoNN (Facco et al., 2017) | Maximum-likelihood intrinsic dimension from the ratio of second- to first-nearest-neighbour Euclidean distance on the raw training embeddings. |

The label-free measures above are fitted on training clips of the split of the finding they are used in. K-ICA and PCA r* were declared the two primary measures before their association with gain was computed.

### B.4 Statistics

Finding 2. Spearman ρ over the 94 model–domain pairs of the five public domains (19 encoders; machine lacks the wav2vec 2.0 Conformer probe row), every variable demeaned within domain. p from 2,000 model-identity permutations. Partial correlation on the rank of log10 parameter count, with the variance inflation factor. The kNN grid uses all 95 pairs.

Finding 3. Models are ranked within each domain, ranks are pooled over domains, and ρ is the Pearson correlation of the pooled ranks. 95% CI from 2,000 model bootstraps, p from 2,000 model-identity permutations. Partial ρ at fixed frozen accuracy residualises both ranks on the rank of frozen accuracy. Benjamini–Hochberg (BH) correction within each family of tests, as stated per table.
""")

# ------------------------------------------------------------------------------------------------ C (Finding 1)
w("## C. Cross-domain stability and taxonomy tests (Finding 1)\n\n" + static("C_finding1") + "\n")

# ------------------------------------------------------------------------------------------------ D (Finding 2)
pr = pd.read_csv(f"{REPO}/results/probes/frozen_knn_linear.csv").merge(pd.read_csv(f"{REPO}/results/probes/frozen_linear_iterations.csv")[K + ["lin_conv"]], on=K, how="left")
T2 = pd.read_csv(f"{A}/F2_kica_pca_per_model.csv")[K + ["ica_kurt_0.25", "pca_rstar_0.05"]]
LF = pd.read_csv(f"{A}/labelfree_measures_per_model.csv").rename(columns={"twonn": "twonn_raw"})
L2 = LF[LF.split == "finding2"][K + ["rankme", "neg_alpha", "coding_rate", "twonn_raw"]]
P2 = pr.merge(T2, on=K, how="left").merge(L2, on=K, how="left")
P2["domain"] = P2.dataset.map(DN); P2["Model"] = P2.model.map(mname)
P2 = P2.sort_values(["domain", "Model"])
t = P2[["domain", "Model", "n_test", "linear", "lin_conv", "knn", "ica_kurt_0.25", "pca_rstar_0.05", "rankme", "neg_alpha", "coding_rate", "twonn_raw"]].rename(columns={
    "Model": "model", "lin_conv": "linear (10k it.)", "knn": "kNN", "ica_kurt_0.25": "K-ICA", "pca_rstar_0.05": "PCA r*", "rankme": "RankMe", "neg_alpha": "−α", "coding_rate": "coding rate", "twonn_raw": "TwoNN"})
t["n_test"] = t.n_test.astype(int).astype(str)
H = pd.read_csv(f"{A}/F2_measures_vs_knn_headline.csv").set_index("measure"); HL = pd.read_csv(f"{A}/F2_measures_vs_knn_headline.csv").set_index("measure")
row = lambda h, m, lab: dict(measure=lab, **{"ρ kNN": h.loc[m, "rho_knn"], "p kNN": h.loc[m, "p_perm_knn"], "ρ gap": h.loc[m, "rho_gap"], "p gap": h.loc[m, "p_perm_gap"],
                                             "ρ linear (10k)": h.loc[m, "rho_lin_conv"], "p linear": h.loc[m, "p_perm_lin_conv"], "ρ kNN/linear": h.loc[m, "rho_ratio"], "p ratio": h.loc[m, "p_perm_ratio"],
                                             "partial ρ kNN, log params": h.loc[m, "partial_knn_logparams"], "VIF": h.loc[m, "vif_logparams"]})
head = pd.DataFrame([row(H, "ica_kurt_0.25", "K-ICA"), row(H, "pca_rstar_0.05", "PCA r*"), row(HL, "lf_rankme", "RankMe"), row(HL, "lf_neg_alpha", "α-ReQ (−α)"),
                     row(HL, "lf_coding_rate", "coding rate"), row(HL, "lf_twonn_raw", "TwoNN")])
VL = {"ica_kurt_0.0625": "K-ICA, k = d/16", "ica_kurt_0.125": "K-ICA, k = d/8", "ica_kurt_0.5": "K-ICA, k = d/2", "ica_var_0.0625": "variance-ranked ICA, d/16",
      "ica_var_0.125": "variance-ranked ICA, d/8", "ica_var_0.25": "variance-ranked ICA, d/4", "ica_var_0.5": "variance-ranked ICA, d/2", "pca_rstar_0.02": "PCA r*, ε = 2%",
      "pca_rstar_0.1": "PCA r*, ε = 10%", "pca_tail_live_0.0625": "PCA tail, k = d/16", "pca_tail_live_0.125": "PCA tail, k = d/8", "pca_tail_live_0.25": "PCA tail, k = d/4", "pca_tail_live_0.5": "PCA tail, k = d/2"}
var = pd.DataFrame([row(H, m, l) for m, l in VL.items()])[["measure", "ρ kNN", "p kNN", "ρ gap", "p gap"]]
per = pd.DataFrame([{"measure": lab, **{d: H.loc[m, f"knn_{ds}"] for ds, d in [("birdclef", "bird"), ("urbansound8k", "city"), ("mimii", "machine"), ("fma_genre", "music"), ("librispeech", "speech")]}}
                    for m, lab in [("ica_kurt_0.25", "K-ICA"), ("pca_rstar_0.05", "PCA r*")]])
G = pd.read_csv(f"{A}/F2_measures_knn_grid.csv"); G = G[G.measure.isin(["ica_kurt_0.25", "pca_rstar_0.05"])]
grid = G.pivot_table(index=["metric", "k"], columns=["measure", "score", "target"], values=["rho", "p_model_perm"]).reset_index()
gl = []
for (mt, k), g in G.groupby(["metric", "k"]):
    r = {"metric": {"cosine_raw": "cosine, raw", "euclidean_std": "Euclidean, standardised"}[mt], "k": str(k)}
    for m, lab in [("ica_kurt_0.25", "K-ICA"), ("pca_rstar_0.05", "PCA r*")]:
        for sc in ["acc", "bal_acc"]:
            q = g[(g.measure == m) & (g.score == sc) & (g.target == "knn")].iloc[0]
            r[f"{lab} {'acc' if sc == 'acc' else 'bal. acc'} ρ"] = q.rho; r[f"{lab} {'acc' if sc == 'acc' else 'bal. acc'} p"] = q.p_model_perm
    gl.append(r)
grid = pd.DataFrame(gl)
gap_range = G[G.target == "gap"].groupby("measure").agg(lo=("rho", "min"), hi=("rho", "max"), pmin=("p_model_perm", "min"))
PL = {m: pd.read_csv(f"{A}/F2_paradigm_subgroups_loo_{m}.csv") for m in ["ica_kurt_0.25", "pca_rstar_0.05"]}
sub = pd.DataFrame([{"analysis": a, "n models": str(int(PL["ica_kurt_0.25"].query("analysis == @a and target == 'knn'").n_models.iloc[0])),
                     **{f"{lab} {tg} {s}": PL[m].query("analysis == @a and target == @tg")[c].iloc[0] for m, lab in [("ica_kurt_0.25", "K-ICA"), ("pca_rstar_0.05", "PCA r*")]
                        for tg in ["knn"] for s, c in [("ρ", "rho"), ("p", "p_model_perm")]}}
                    for a in PL["ica_kurt_0.25"].analysis.unique() if not a.startswith("without ") or "," in a])
loo = pd.DataFrame([{"removed model": mname(a.replace("without ", "")), **{f"{lab} kNN {s}": PL[m].query("analysis == @a and target == 'knn'")[c].iloc[0]
                     for m, lab in [("ica_kurt_0.25", "K-ICA"), ("pca_rstar_0.05", "PCA r*")] for s, c in [("ρ", "rho"), ("p", "p_model_perm")]}}
                    for a in PL["ica_kurt_0.25"].analysis.unique() if a.startswith("without ") and "," not in a])
C = pd.read_csv(f"{A}/F2_model_contributions_ica_kurt_0.25.csv").merge(pd.read_csv(f"{A}/F2_model_contributions_pca_rstar_0.05.csv"), on="model", suffixes=(" K-ICA", " PCA r*"))
C["model"] = C.model.map(mname); C = C.rename(columns={"contrib_knn K-ICA": "K-ICA, kNN", "contrib_gap K-ICA": "K-ICA, gap", "contrib_knn PCA r*": "PCA r*, kNN", "contrib_gap PCA r*": "PCA r*, gap"}).sort_values("K-ICA, kNN", ascending=False)
GT = pd.read_csv(f"{A}/F2_group_test_measures.csv"); GT = GT.copy(); GT["measure"] = GT.measure.map({"ica_kurt_0.25": "K-ICA", "pca_rstar_0.05": "PCA r*"})
GT["n_points"] = GT.n_points.astype(str); GT = GT.rename(columns={"discriminative": "discriminative group", "n_points": "points", "mean_diff_demeaned": "difference (demeaned)", "p_model_perm": "p"})
BM = pd.read_csv(f"{A}/F2_birdmae_audiomae_measures.csv", header=[0, 1], index_col=0)
bm = pd.DataFrame({"domain": [DN[d] for d in BM.index], "K-ICA AudioMAE": BM[("ica_kurt_0.25", "audiomae")].values, "K-ICA Bird-MAE": BM[("ica_kurt_0.25", "bird_mae")].values,
                   "PCA r* AudioMAE": BM[("pca_rstar_0.05", "audiomae")].values, "PCA r* Bird-MAE": BM[("pca_rstar_0.05", "bird_mae")].values})
RT = pd.read_csv(f"{A}/F2_ratio_model_level_test.csv"); RT = RT.astype({c: str for c in ["n_disc", "n_reconstruction", "n_points"]}).rename(columns={"discriminative": "discriminative group", "n_disc": "n discriminative",
    "n_reconstruction": "n reconstruction", "n_points": "points", "mean_diff_demeaned_ratio": "difference in demeaned ratio", "p_model_perm": "p"})
RD = pd.read_csv(f"{A}/F2_knn_linear_ratio_by_domain.csv").rename(columns={"best_discriminative_model": "best discriminative model", "its_rank_linear": "rank, linear", "its_rank_knn": "rank, kNN",
    "ratio_ast_clap": "ratio AST + CLAP", "ratio_all_supervised_contrastive": "ratio, four discriminative", "ratio_reconstruction": "ratio, reconstruction"})
RD["domain"] = RD.domain.map(lambda x: DN.get(x, x)); RD["best discriminative model"] = RD["best discriminative model"].map(mname)
RD["rank, linear"] = RD["rank, linear"].astype(int).astype(str); RD["rank, kNN"] = RD["rank, kNN"].astype(int).astype(str)
LG = pd.read_csv(f"{A}/F2_label_grain_multigrain_score_5domains.csv")
lg = LG[["domain", "metric", "rho_coarse_fine", "noise_floor_2p5", "kw_p", "max_abs_shift"]].copy(); lg["domain"] = lg.domain.map(lambda x: {"mimii": "machine"}.get(x, x))
lg["shortfall"] = (lg.noise_floor_2p5 - lg.rho_coarse_fine).clip(lower=0)
lg = lg.rename(columns={"metric": "probe", "rho_coarse_fine": "ρ coarse vs fine", "noise_floor_2p5": "noise floor (2.5%)", "kw_p": "Kruskal–Wallis p", "max_abs_shift": "largest rank shift"})
lg["probe"] = lg.probe.map({"lin_norm": "linear", "knn_norm": "kNN"}); lg = lg[["domain", "probe", "ρ coarse vs fine", "noise floor (2.5%)", "shortfall", "largest rank shift", "Kruskal–Wallis p"]]

w(f"""## D. Frozen usability (Finding 2)

### D.1 Per-model probes and geometry

Splits and probes as in §B.1 and §B.2. Geometry measures fitted on each domain's Finding 2 training clips (§B.3).

{md(t)}

### D.2 Discriminative training and domain relevance

Best discriminative model per domain, its rank on the linear and kNN probes, and the mean kNN-to-linear ratio of AST and CLAP, of all four discriminatively trained encoders, and of the twelve reconstruction encoders.

{md(RD)}

Model-level test of the ratio. Ratio demeaned within domain, difference between group means over all (model, domain) points, group labels permuted across models identically in every domain (10,000 permutations). Reconstruction group = the twelve masked-modelling encoders.

{md(RT, 4)}

Bird-MAE and AudioMAE share paradigm and architecture and differ in pretraining data. Bird-MAE leads AudioMAE by a factor of 1.61 in linear accuracy (0.454 vs 0.282) and 1.91 in kNN accuracy (0.307 vs 0.161) on bird, is within 0.03 on music (linear −0.005, kNN +0.025) and is slightly worse on machine (linear −0.031, kNN −0.067). Their K-ICA and PCA r* values:

{md(bm)}

Bird-MAE's K-ICA is larger on bird, and also on music and machine, where it has no kNN advantage, so the geometry difference between the two models is not specific to the bird domain.

### D.3 K-ICA, PCA r* and published label-free measures against frozen usability

94 pairs, demeaned within domain, model-permutation p (2,000). Partial ρ controls for log10 parameter count.

{md(head)}

K-ICA and PCA r* predict kNN accuracy. Coding rate and RankMe predict it to a similar degree and are more closely related to the kNN − linear gap. K-ICA and PCA r* also track linear accuracy, which weakens their association with the gap. Given linear accuracy, K-ICA's partial association with kNN accuracy is {H.loc['ica_kurt_0.25', 'partial_knn_given_linear']:.2f}. Of these measures only K-ICA and PCA r* also predict adaptation gain (§E.2).

Per domain (Spearman with kNN accuracy):

{md(per, 2)}

### D.4 kNN settings

k ∈ {{1, 5, 10, 20, 50}}, Euclidean distance on standardised features (the Finding 2 setting) and cosine similarity on raw embeddings, accuracy and balanced accuracy, 95 pairs, model-permutation p (2,000).

{md(grid)}

K-ICA predicts kNN accuracy in all 20 settings. Against the kNN − linear gap it ranges from {gap_range.loc['ica_kurt_0.25', 'lo']:.2f} to {gap_range.loc['ica_kurt_0.25', 'hi']:.2f} (smallest p {gap_range.loc['ica_kurt_0.25', 'pmin']:.3f}), and PCA r* from {gap_range.loc['pca_rstar_0.05', 'lo']:.2f} to {gap_range.loc['pca_rstar_0.05', 'hi']:.2f} (smallest p {gap_range.loc['pca_rstar_0.05', 'pmin']:.3f}).

### D.5 Training paradigm, subgroups and single models

Discriminative flag as a covariate (rank-residualised), the fifteen encoders without discriminative training, and the twelve masked-modelling encoders, against kNN accuracy (model-identity permutation, 2,000 draws).

{md(sub)}

Every single-model removal:

{md(loo)}

Per-model contribution to ρ (product of standardised within-domain-demeaned ranks, summed over the model's points; contributions add up to ρ). Positive values lie along the reported direction.

{md(C)}

Do AST and CLAP carry larger values than the twelve reconstruction encoders? Measure demeaned within domain, difference of group means, labels permuted across models (10,000 draws).

{md(GT, 4)}

### D.6 Measure variants

Same population and statistic as §D.3. The primaries are K-ICA at k = d/4 and PCA r* at ε = 5%.

{md(var)}

Variance-ranked ICA at k = d/16 gives the largest associations among the variants. It was not chosen in advance and is reported as secondary.

### D.7 Label granularity

Five coarse-to-fine label hierarchies (speaker sex to speaker, machine type to unit, species to source recording, sound class to source file, genre to artist; fine classes need at least 10 clips). Rank agreement between coarse and fine labels is compared with the 2.5th percentile of the agreement between two random resplits (the noise floor). Whether rank shifts follow training paradigm is tested with a Kruskal–Wallis test.

{md(lg, 3)}

Rank agreement falls below the noise floor in six of ten cells. Outside speech and machine the shortfall is at most 0.004, and no cell shows shifts organised by training paradigm (Kruskal–Wallis p ≥ 0.056).
""")

# ------------------------------------------------------------------------------------------------ E (Finding 3)
MD = pd.read_csv(f"{A}/F3_model_domain_table.csv")
CS = pd.read_csv(f"{A}/F3_conditions_seeds.csv", dtype=str).fillna("")
cond = {(d, m): (sd, c) for d, m, c, sd in zip(CS.domain, CS.model, CS.condition, CS.seeds)}
e1 = MD[["domain", "model", "frozen", "adapted", "gain", "ica_kurt_tail_r1_4", "pca_rstar_eps5pct"]].copy()
e1["domain"] = e1.domain.map(DN); e1["model"] = e1.model.map(mname)
e1["condition"] = [cond.get((d, m), ("", ""))[1] for d, m in zip(e1.domain, e1.model)]; e1["seeds"] = [cond.get((d, m), ("", ""))[0] for d, m in zip(e1.domain, e1.model)]
e1 = e1.sort_values(["domain", "model"])[["domain", "model", "condition", "seeds", "frozen", "adapted", "gain", "ica_kurt_tail_r1_4", "pca_rstar_eps5pct"]].rename(
    columns={"ica_kurt_tail_r1_4": "K-ICA", "pca_rstar_eps5pct": "PCA r*"})
TR = pd.read_csv(f"{A}/F3_transferability_estimators_vs_gain.csv").set_index("measure"); LV = pd.read_csv(f"{A}/F3_labelfree_measures_vs_gain.csv").set_index("measure")
KL = pd.read_csv(f"{A}/F3_class_gaussian_divergence_vs_outcomes.csv")
def kl(outcome, col="rho"): return KL[(KL.measure == "kl_sym_64") & (KL.outcome == outcome)][col].iloc[0]
ADAPT = {"logme": .58, "hscore_sh": .62, "gbc": .45, "transrate": .16, "knn_ref": .72}  # rho vs adapted accuracy, transfer_est stats (journal 2026-11-24)
rows = []
for m, lab in [("logme", "LogME"), ("hscore_sh", "Shrinkage H-score"), ("gbc", "GBC"), ("transrate", "TransRate"), ("knn_ref", "10-NN, 100 labels per class")]:
    r = TR.loc[m]; rows.append(dict(measure=lab, labels="yes", frozen=r.frozen, **{"fine-tuned": ADAPT[m]}, gain=r.rho, CI=r.ci.replace(",", ", "), p=r.p, partial=r.partial, **{d: r[D] for D, d in [("Bird", "bird"), ("City", "city"), ("Machine", "machine"), ("Music", "music"), ("Speech", "speech")]}))
rows.append(dict(measure="Class Gaussian KL (64 PCs)", labels="yes", frozen=kl("frozen"), **{"fine-tuned": kl("fine-tuned")}, gain=kl("gain"), CI=kl("gain", "ci").replace(",", ", "), p=kl("gain", "p"),
                 partial=kl("gain", "partial|frozen"), **{d: kl("gain", D) for D, d in [("Bird", "bird"), ("City", "city"), ("Machine", "machine"), ("Music", "music"), ("Speech", "speech")]}))
for m, lab in [("rankme", "RankMe"), ("neg_alpha", "α-ReQ (−α)"), ("coding_rate", "coding rate"), ("twonn_raw", "TwoNN"), ("pca_rstar_eps5", "PCA r*"), ("ica_kurt_r1/4", "K-ICA")]:
    r = LV.loc[m]; rows.append(dict(measure=lab, labels="no", frozen=r.frozen, **{"fine-tuned": r.adapted}, gain=r.rho, CI=r.ci.replace(",", ", "), p=r.p, partial=r.partial,
                                    **{d: r[D] for D, d in [("Bird", "bird"), ("City", "city"), ("Machine", "machine"), ("Music", "music"), ("Speech", "speech")]}))
E2 = pd.DataFrame(rows)
RB = pd.read_csv(f"{A}/F3_robustness_primary.csv"); RB = RB.set_index("measure")
rob = pd.DataFrame([{"check": c, "K-ICA": a, "PCA r*": b} for c, a, b in [
    ("Fixed-effect pooling of the five per-domain Spearman ρ (Fisher z)", f"{RB.loc['ica_kurt_r1/4','fisher_z_rho']:.2f} {RB.loc['ica_kurt_r1/4','fisher_z_ci']}, p = {RB.loc['ica_kurt_r1/4','fisher_z_p']:.4f}", f"{RB.loc['pca_rstar_eps5','fisher_z_rho']:.2f} {RB.loc['pca_rstar_eps5','fisher_z_ci']}, p = {RB.loc['pca_rstar_eps5','fisher_z_p']:.4f}"),
    ("Heterogeneity across domains (Cochran Q, 4 df)", f"Q = {RB.loc['ica_kurt_r1/4','cochran_Q']:.1f}, p = {RB.loc['ica_kurt_r1/4','Q_p']:.2f}, I² = {RB.loc['ica_kurt_r1/4','I2']:.2f}", f"Q = {RB.loc['pca_rstar_eps5','cochran_Q']:.1f}, p = {RB.loc['pca_rstar_eps5','Q_p']:.2f}, I² = {RB.loc['pca_rstar_eps5','I2']:.2f}"),
    ("Leave one model out, range of ρ", f"{RB.loc['ica_kurt_r1/4','lomo_min']:.2f} (without {mname(RB.loc['ica_kurt_r1/4','lomo_min_model'])}) to {RB.loc['ica_kurt_r1/4','lomo_max']:.2f}", f"{RB.loc['pca_rstar_eps5','lomo_min']:.2f} (without {mname(RB.loc['pca_rstar_eps5','lomo_min_model'])}) to {RB.loc['pca_rstar_eps5','lomo_max']:.2f}"),
    ("Within model across domains (ranks demeaned within model, frozen accuracy as covariate), standardised b", f"{RB.loc['ica_kurt_r1/4','twoway_b']:.2f} {RB.loc['ica_kurt_r1/4','twoway_ci']}, p = {RB.loc['ica_kurt_r1/4','twoway_p']:.3f}", f"{RB.loc['pca_rstar_eps5','twoway_b']:.2f} {RB.loc['pca_rstar_eps5','twoway_ci']}, p = {RB.loc['pca_rstar_eps5','twoway_p']:.3f}"),
    ("Models whose own across-domain Spearman is positive", RB.loc['ica_kurt_r1/4', 'within_model_pos'], RB.loc['pca_rstar_eps5', 'within_model_pos']),
    ("Partial ρ given log10 parameter count", f"{RB.loc['ica_kurt_r1/4','partial_logparams']:.2f}", f"{RB.loc['pca_rstar_eps5','partial_logparams']:.2f}"),
    ("ρ on the 54 FastICA fits that converged before the iteration cap", "0.55, p = 0.003", "")]])
FAM = pd.read_csv(f"{A}/F3_heldout_compressibility_vs_gain.csv")
fam = FAM.sort_values("rho_gain", ascending=False).groupby("family").head(1).sort_values("rho_gain", ascending=False)
fam = fam[["family", "setting", "rho_gain", "ci95_gain", "q_bh_within_family", "partial_rho_given_frozen"]].rename(columns={"rho_gain": "ρ gain", "ci95_gain": "CI", "q_bh_within_family": "q (within family)", "partial_rho_given_frozen": "partial"})
REN = {"ICA, ranked by non-Gaussianity (kurtosis)": "K-ICA (kurtosis-ranked ICA tail)", "ICA, ranked by variance (squared error)": "variance-ranked ICA tail"}
for _d in (fam, ):
    _d["family"] = _d.family.replace(REN); _d["setting"] = _d.setting.str.replace("(native train->test)", "(train → test)", regex=False).str.replace("eps", "ε", regex=False)
famall = FAM[["family", "setting", "n_pairs", "rho_gain", "ci95_gain", "p_perm", "q_bh_within_family", "partial_rho_given_frozen", "Bird", "City", "Machine", "Music", "Speech"]].rename(
    columns={"rho_gain": "ρ gain", "ci95_gain": "CI", "p_perm": "p", "q_bh_within_family": "q", "partial_rho_given_frozen": "partial", "n_pairs": "n"})
famall["n"] = famall.n.astype(int).astype(str); famall["family"] = famall.family.replace(REN)
famall["setting"] = famall.setting.str.replace("(native train->test)", "(train → test)", regex=False).str.replace("eps", "ε", regex=False)
GG = pd.read_csv(f"{A}/F3_global_geometry_vs_gain.csv"); GG = GG.copy()
gg = GG[["family", "setting", "rho_gain", "ci95_lo", "ci95_hi", "p_perm", "rho_frozen_acc", "rho_adapted_acc"]].rename(columns={"rho_gain": "ρ gain", "ci95_lo": "CI low", "ci95_hi": "CI high", "p_perm": "p", "rho_frozen_acc": "ρ frozen", "rho_adapted_acc": "ρ fine-tuned"})
AE = pd.read_csv(f"{A}/F3_autoencoder_depth_and_decoder_retraining_vs_gain.csv")
AE = AE.sort_values(["decoder", "depth"])[["decoder", "depth", "primary", "rho", "ci", "p", "partial", "frozen", "Bird", "City", "Machine", "Music", "Speech", "q_BH_over_primaries"]].rename(
    columns={"rho": "ρ gain", "ci": "CI", "q_BH_over_primaries": "q (4 primaries)"})
AE["depth"] = AE.depth.astype(int).astype(str); AE["primary"] = AE.primary.map({True: "yes", False: "no", 1: "yes", 0: "no"})
MC = pd.read_csv(f"{A}/F3_mechanism_checks_vs_gain.csv")
mc = MC[["measure", "primary", "rho", "ci", "p", "partial", "frozen", "q_BH"]].copy(); mc["primary"] = mc.primary.map({True: "yes", False: "no"})
mc["measure"] = mc.measure.map({"wc_ica_kurt_0.25": "class-conditional K-ICA", "fisher_erank_frac": "head Fisher effective rank / n", "nuis_ratio": "nuisance ratio (between recording / between class)",
    "wc_ica_var_0.25": "class-conditional variance-ranked ICA tail, d/4", "wc_pca_err_0.25": "class-conditional PCA tail, d/4", "fisher_tail": "head Fisher trace outside top K",
    "fisher_trace": "head Fisher trace", "nuis_share": "between-recording share", "between_class": "between-class share", "within_group": "within-recording share", "ica_kurt_0.25": "K-ICA (reference)"}).fillna(mc.measure)
mc = mc.rename(columns={"rho": "ρ gain", "ci": "CI", "q_BH": "q"})
SW = pd.read_csv(f"{A}/F3_class_divergence_family_sweep_vs_gain.csv")
sw = SW[["space", "measure", "rho", "ci", "p", "partial", "frozen", "Music", "seed_stability", "q_BH_all"]].rename(columns={"q_BH_all": "q (42 tests)", "Music": "music"})
KLt = KL[KL.outcome.isin(["gain", "frozen", "fine-tuned"])][["measure", "outcome", "rho", "ci", "p", "partial|frozen", "Bird", "City", "Machine", "Music", "Speech"]].rename(columns={"partial|frozen": "partial"})
CJ = pd.read_csv(f"{A}/F3_cross_domain_js_vs_gain.csv")
DS = pd.read_csv(f"{A}/F3_data_level_separability_by_domain.csv")
ds = DS[["task", "K", "n_test", "ba_cc", "auc_macro", "bhatt_wmean", "mmd2_wmean"]].rename(columns={"task": "domain", "ba_cc": "chance-corrected bal. acc.", "auc_macro": "macro AUC", "bhatt_wmean": "Bhattacharyya distance", "mmd2_wmean": "RBF MMD²"})
ds["domain"] = ds.domain.map(DN); ds = ds.astype({"K": str, "n_test": str})
DA = pd.read_csv(f"{A}/F3_data_level_separability_across_domains.csv")

RC = KS = A
MLAB = {"kica": "K-ICA", "pca_rstar": "PCA r*", "rankme": "RankMe", "neg_alpha": "α-ReQ (−α)", "coding_rate": "coding rate", "twonn": "TwoNN",
        "logme": "LogME", "hscore_sh": "shrinkage H-score", "gbc": "GBC", "transrate": "TransRate", "knn_ref": "kNN reference accuracy"}
PD = pd.read_csv(f"{A}/F3_paired_differences_vs_other_measures.csv")
pdt = PD[PD.measure == "kica"].assign(target=lambda t: t.target.map({"gain": "gain", "adapted": "fine-tuned accuracy"}), other=lambda t: t.other.map(MLAB),
        CI=lambda t: [f"[{a:+.2f}, {b:+.2f}]" for a, b in zip(t.ci_lo, t.ci_hi)])[["target", "other", "rho_measure", "rho_other", "diff", "CI", "p"]].rename(
        columns={"other": "compared with", "rho_measure": "ρ K-ICA", "rho_other": "ρ other", "diff": "difference"})
BHL = pd.read_csv(f"{A}/F3_bh_labelfree_family.csv").assign(measure=lambda t: t.measure.map(MLAB)).rename(columns={"rho": "ρ gain", "q_BH_labelfree_family": "q (6 label-free measures)"})
DC = pd.read_csv(f"{A}/F3_per_domain_condition_width.csv")
pdom = DC[DC.analysis.str.startswith("per-domain")].assign(domain=lambda t: t.analysis.str.replace("per-domain ", "").str.lower(),
        v=lambda t: [f"{r:.2f} [{a:+.2f}, {b:+.2f}]" for r, a, b in zip(t.rho, t.ci_lo, t.ci_hi)]).pivot(index="domain", columns="measure", values="v").reindex(DORD).reset_index()
pdom = pdom[["domain", "kica", "pca_rstar"]].rename(columns={"kica": "K-ICA", "pca_rstar": "PCA r*"})
def dcv(m, a, c="rho"): return DC[(DC.measure == m) & (DC.analysis == a)][c].iloc[0]
lora = {m: f"{dcv(m, 'LoRA-condition models only'):.2f} [{dcv(m, 'LoRA-condition models only', 'ci_lo'):+.2f}, {dcv(m, 'LoRA-condition models only', 'ci_hi'):+.2f}], p = {dcv(m, 'LoRA-condition models only', 'p'):.3f}" for m in ["kica", "pca_rstar"]}
ctab = pd.DataFrame([
    ("14 LoRA-condition encoders only (70 pairs)", lora["kica"], lora["pca_rstar"]),
    ("Partial ρ, LoRA-condition encoders only, at fixed frozen accuracy", f"{dcv('kica', 'LoRA-condition models only', 'partial_frozen'):.2f}", f"{dcv('pca_rstar', 'LoRA-condition models only', 'partial_frozen'):.2f}"),
    ("Partial ρ given the top-K flag (90 pairs)", f"{dcv('kica', 'partial | top-K flag'):.2f}", f"{dcv('pca_rstar', 'partial | top-K flag'):.2f}"),
    ("Partial ρ given frozen accuracy and the top-K flag", f"{dcv('kica', 'partial | frozen and top-K flag'):.2f}", f"{dcv('pca_rstar', 'partial | frozen and top-K flag'):.2f}"),
    ("Mean within-domain-demeaned value, top-K encoders (measure / gain)", f"{dcv('kica', 'mean demeaned value, top-K models', 'value'):+.3f} / {dcv('kica', 'mean demeaned value, top-K models', 'gain_demeaned'):+.3f}", f"{dcv('pca_rstar', 'mean demeaned value, top-K models', 'value'):+.3f} / {dcv('pca_rstar', 'mean demeaned value, top-K models', 'gain_demeaned'):+.3f}"),
    ("Partial ρ given log embedding width", f"{dcv('kica', 'partial | log width d'):.2f}", f"{dcv('pca_rstar', 'partial | log width d'):.2f}"),
    ("Partial ρ given log embedding width and log parameter count", f"{dcv('kica', 'partial | log width d and log params'):.2f}", f"{dcv('pca_rstar', 'partial | log width d and log params'):.2f}"),
], columns=["analysis", "K-ICA", "PCA r*"])
SN = pd.read_csv(f"{A}/F3_adaptation_seed_noise.csv")
snd = SN[SN.measure.isna()].assign(domain=lambda t: t.dataset.map(DN)).set_index("domain").reindex(DORD).reset_index()
snd = snd[["domain", "seeds_per_model_min", "median_sd_gain_over_seeds", "sd_of_seed_mean_gain_across_models", "median_seed_pair_rank_agreement"]].rename(columns={
    "seeds_per_model_min": "min seeds per model", "median_sd_gain_over_seeds": "median SD of gain over seeds", "sd_of_seed_mean_gain_across_models": "SD of mean gain across models",
    "median_seed_pair_rank_agreement": "median rank agreement between seeds"}); snd["min seeds per model"] = snd["min seeds per model"].astype(int).astype(str)
sns = SN[SN.measure.notna()].pivot(index="dataset", columns="measure", values="rho_single_seed_gain")
snn = SN[SN.measure == "kica"].set_index("dataset").n_pairs
sns = pd.DataFrame({"adaptation seed": [x.replace("seed ", "") for x in sns.index], "pairs": [str(int(snn[x])) for x in sns.index], "K-ICA": sns.kica.values, "PCA r*": sns.pca_rstar.values})
KSS = pd.read_csv(f"{A}/kica_fastica_seeds_stats.csv")
k3 = KSS[(KSS.finding == "F3 gain") & (KSS.k == "d*0.25")].assign(CI=lambda t: [f"[{a:+.2f}, {b:+.2f}]" for a, b in zip(t.ci_lo, t.ci_hi)])
kf = lambda y: KSS[(KSS.finding == f"F2 {y}") & (KSS.k == "d*0.25")].set_index("seed")
ksd = pd.DataFrame({"FastICA seed": [x.replace("s", "") if x != "mean" else "mean of 5 fits" for x in k3.seed], "gain ρ": k3.rho.values, "gain CI": k3.CI.values, "gain p": k3.p.values,
                    "gain partial": k3.partial.values, "kNN ρ": kf("knn").loc[k3.seed].rho.values, "kNN p": kf("knn").loc[k3.seed].p.values, "gap ρ": kf("gap").loc[k3.seed].rho.values})
kr = KSS[KSS.seed != "mean"].groupby(["finding", "k"]).rho.agg(["min", "max"]).reset_index()
kr = kr.assign(k=lambda t: t.k.map({"d*0.0625": "d/16", "d*0.125": "d/8", "d*0.25": "d/4", "d*0.5": "d/2"}), finding=lambda t: t.finding.map({"F3 gain": "gain (Finding 3)", "F2 knn": "kNN accuracy (Finding 2)", "F2 gap": "kNN − linear gap (Finding 2)"}))
kr["k"] = pd.Categorical(kr.k, ["d/16", "d/8", "d/4", "d/2"]); kr = kr.sort_values(["finding", "k"]).rename(columns={"finding": "target", "min": "lowest ρ over seeds", "max": "highest ρ over seeds"}); kr["k"] = kr.k.astype(str)
KST = pd.read_csv(f"{A}/kica_fastica_seeds_stability.csv").assign(domain=lambda t: t.dataset.map(DN), split=lambda t: t.split.map({"f2": "Finding 2", "native": "Finding 3"}))
KST["domain"] = pd.Categorical(KST.domain, DORD); KST = KST.sort_values(["split", "domain"]); KST["domain"] = KST.domain.astype(str)
kst = KST[["split", "domain", "median_sd_over_seeds", "max_range_over_seeds", "min_rank_agreement_with_seed0"]].rename(columns={
    "median_sd_over_seeds": "median SD over seeds", "max_range_over_seeds": "largest range over seeds", "min_rank_agreement_with_seed0": "lowest rank agreement with seed 0"})

w(f"""## E. Adaptation gain (Finding 3)

### E.1 Per-model accuracy, gain and primary measures

Frozen and adapted accuracy of the Finding 3 probe (§B.2), gain = adapted − frozen, mean over seeds. K-ICA and PCA r* on the Finding 3 training clips. Seeds: adaptation seeds available for that (model, domain).

{md(e1)}

### E.2 Every measure against frozen accuracy, fine-tuned accuracy and gain

90 pairs. Partial = ρ with gain at fixed frozen accuracy. Per-domain columns: Spearman with gain over the 18 encoders. Transferability estimators use training labels (training clips subsampled to at most 4,000, stratified). BH over the five estimators gives q = 0.75 for each. BH over the four published label-free measures gives q ≥ 0.27.

{md(E2, 2)}

The label-based estimators rank frozen and fine-tuned accuracy and do not rank gain. A model that already separates classes well has little left to gain, so an estimator of separability predicts where a model ends up. The CIs of the published label-free measures include zero, though their paired differences from K-ICA are not significant (§E.3). K-ICA and PCA r* track frozen accuracy weakly, predict gain, and strengthen at fixed frozen accuracy.

Partial correlation with gain per domain at fixed frozen accuracy (n = 18, model-bootstrap CI, BH over the five domains):

| domain | K-ICA | PCA r* |
|:--|:--|:--|
| bird | 0.65 [0.20, 0.87], q 0.014 | 0.48 [0.01, 0.78], q 0.056 |
| city | 0.72 [0.39, 0.90], q 0.005 | 0.66 [0.25, 0.87], q 0.010 |
| machine | 0.52 [−0.01, 0.87], q 0.045 | 0.54 [0.05, 0.86], q 0.056 |
| music | 0.41 [−0.22, 0.78], q 0.115 | 0.49 [−0.09, 0.82], q 0.056 |
| speech | 0.52 [−0.06, 0.85], q 0.045 | 0.47 [−0.17, 0.83], q 0.056 |

### E.3 Robustness of the primary measures

{md(rob)}

The within-model analysis removes each model's mean over domains, so a model-level confound (one model both less compressible and easier to adapt everywhere) cannot produce it. A model gains more in the domains where its own embedding is less compressible. wav2vec 2.0 is the most influential model. Almost all of its variance lies in one or two directions in every domain (r* = 1 or 2 of 1,024 components), so its K-ICA is near 0. Removing it gives the lower end of the leave-one-out range.

Dimension and sample size. Encoders differ in width (512 to 2,048) and domains in training size (1,530 to 7,018 clips). Held-out variance beyond the top 128 or 256 components gives 0.32 [0.01, 0.57] and 0.34 [0.00, 0.59]. The share of the top-512 variance in components 257–512 gives 0.34 [0.01, 0.58], and the held-out tail beyond d/2 fitted on 1,600 training clips in every domain gives 0.35 [0.03, 0.59]. With every domain subsampled to 1,800 training and 600 test clips, per-domain K-ICA values stay within 0.12 of the full-size values (§F).

Two-way specification. Gain, the measure and frozen accuracy are ranked within each domain, then each is demeaned within model, and the demeaned gain is regressed on the demeaned measure and demeaned frozen accuracy by least squares without intercept. b is the standardised coefficient of the measure. p is from 2,000 model-identity permutations, and the CI is a wild cluster bootstrap (Rademacher weights, clusters = models). The unit of inference is the model.

#### Paired comparison with the other measures

Difference between dependent correlations, ρ(K-ICA) − ρ(other), on the same 90 pairs. The CI comes from 2,000 model bootstraps, the same resamples for both measures. p is two-sided, from the bootstrap distribution of the difference.

{md(pdt, 2)}

K-ICA ranks gain better than every label-based estimator, and the CIs of the difference exclude zero. Against the published label-free measures, the difference is positive but its CI includes zero (coding rate p = {PD[(PD.measure == "kica") & (PD.target == "gain") & (PD.other == "coding_rate")].p.iloc[0]:.3f}). K-ICA and PCA r* do not differ. On fine-tuned accuracy, K-ICA is level with LogME, the H-score and the kNN reference.

#### Multiple testing over the label-free measures

BH over all six label-free measures, the two primaries included, with gain as the target (p from 2,000 model permutations).

{md(BHL)}

#### Per-domain correlations

Spearman ρ with gain within each domain (n = 18 encoders), 95% CI from the Fisher z transform with SE = √(1.06 / (n − 3)). The per-domain values do not differ from each other (Cochran Q in the table above).

{md(pdom)}

#### Adaptation condition, embedding width

Fourteen encoders are adapted with LoRA and four with top-K unfreezing (Audio-JEPA, AudioMAE, MusicFM, PANNs). The top-K flag is constant within model across domains.

{md(ctab)}

#### Adaptation seeds

Gain per seed = adapted accuracy of that seed − frozen accuracy. Seeds are 0–4. In speech, 14 encoders have 2 to 4 completed seeds; every other pair has 5.

{md(snd)}

Pooled within-domain ρ of each measure with the gain of one adaptation seed:

{md(sns, 2)}

#### FastICA random seed

K-ICA refitted with FastICA seeds 0–4. Everything else is unchanged, and so are the permutation and bootstrap draws. Seed 0 reproduces the reported values. Gain statistics use the Finding 3 split (90 pairs) and kNN statistics the Finding 2 split (94 pairs, §D.3).

{md(ksd)}

Range over the five seeds at every retained fraction:

{md(kr)}

Stability of the per-model values over the five seeds:

{md(kst)}

A global rescaling of the embeddings leaves K-ICA unchanged, because FastICA whitens the data and kurtosis and the held-out variance ratio are scale-free. The RMS factor only conditions the solver.

### E.4 The held-out compressibility family

Best setting of each compressor family (BH within family). Every setting follows.

{md(fam, 2)}

Every reconstruction-error family points the same way, with partials at fixed frozen accuracy between 0.38 and 0.58. The unused-dictionary share of the sparse autoencoder is not a reconstruction error and runs the other way. Linear and independent-component compressors are the strongest. Nonlinear compressors (autoencoders, kernel PCA, UMAP) are no better and noisier, so the relevant structure is the linear spread of held-out variance.

<details><summary>All settings (88 rows)</summary>

{md(famall, 2)}

</details>

### E.5 Eigenvalue spectrum, held-out evaluation and the ICA–PCA relation

Global spectrum summaries on a fixed random 70% of each domain's clips, with no held-out step:

{md(gg, 2)}

Encoders whose eigenvalues decay more slowly gain more, and the in-sample PCA tail carries the same signal. Measuring the tail on clips the subspace was not fitted to sharpens it (held-out PCA tail at k = d/4 0.37, PCA r* 0.38), because a held-out clip shows how much variation the leading training directions fail to anticipate.

K-ICA and PCA r* describe the same structure.
- Of the 50 most kurtotic independent components, 98% place most of their energy in the top 50 principal components (median PC index 5).
- At k = d/4 the kurtosis-ranked ICA subspace and the PCA subspace overlap by 0.70 (median over pairs; median principal-angle cosine 0.93).
- The two measures rank models within a domain at 0.94 to 0.97.
- Kurtosis ranking adds a little over ranking ICA components by variance (0.41 against 0.35). It selects the sparse, structured directions inside the principal core.

### E.6 Autoencoders: depth and decoder retraining

One compression ratio (k = d/4), three seeds per fit, depth L = number of linear encoder layers, decoder mirrored. Joint = encoder and decoder trained together; retrained = a new decoder trained on the frozen encoder; linear = ridge read-out of the frozen code. BH over the four primaries.

{md(AE, 3)}

Deeper autoencoders reconstruct worse, but they order the 90 pairs nearly the same way (Spearman between depths 0.85 to 0.96) and predict gain at 0.27 to 0.32 whatever the decoder. A linear read-out of the code does as well as the nonlinear decoder. Every depth stays below K-ICA and PCA r*.

### E.7 Mechanism checks

Class-conditional K-ICA subtracts each clip's class training centroid before the fit (labels used; a diagnostic, not a predictor). Head Fisher spectrum = empirical Fisher of the frozen linear-softmax head on test clips. Nuisance ratio = between-recording-within-class over between-class variance. BH over the three primaries.

{md(mc, 2)}

- The class-conditional K-ICA ranks models as the pooled K-ICA does (0.95 to 1.0 per domain) and keeps its association with gain (0.39, partial 0.59). The signal lives in within-class variation.
- The head Fisher spectrum points the same way, weakly. The Fisher of the encoder parameters, which adaptation changes, is not computed.
- How much of the embedding is spent on recording identity tracks frozen accuracy (−0.46) and does not predict gain.

### E.8 Class separation and divergence

Gaussian class divergence (Ledoit–Wolf class Gaussians in the top 64 or 32 training PCs) against gain, frozen and fine-tuned accuracy:

{md(KLt, 2)}

Divergence-family sweep (three spaces fitted on one half of the training recordings and evaluated on the other; Hellinger, Rényi α = 0.25 and 0.5, sliced Wasserstein-2; four aggregations; class-balanced, 3 seeds), 42 variants, BH over all 42:

{md(sw, 2)}

All 42 variants correlate negatively with gain (−0.05 to −0.29), none survives correction, and at fixed frozen accuracy they lie between −0.09 and 0.18. They track frozen accuracy at 0.31 to 0.68.

Cross-domain divergence between each target domain's embeddings and an equal mixture of the other four domains, per model:

{md(CJ, 2)}

### E.9 Data-level separability

A fixed 168-dimensional log-mel and MFCC representation of the raw audio, model-free, one value per domain:

{md(ds, 3)}

Per model, Spearman across the five domains between data separability and gain, averaged over the 18 models:

{md(DA, 2)}

With five domains the across-domain question has almost no power, and whether domains with better-separated classes gain more is not established.
""")

# ------------------------------------------------------------------------------------------------ F (Music)
MN_ = pd.read_csv(f"{A}/F3_matched_sample_size_by_domain.csv"); mn = MN_.copy(); mn["task"] = mn.task.map(DN)
mn["measure"] = mn.measure.map({"ica_kurt_1_4": "K-ICA", "pca_tail_1_4": "PCA tail, d/4", "rstar_5": "PCA r*"}); mn["n_train"] = mn.n_train.astype(str)
mn = mn.rename(columns={"task": "domain", "n_train": "n train", "rho_full": "ρ full size", "rho_matched": "ρ matched", "ci_matched": "CI matched", "rho_matched_seed_range": "range over subsample seeds",
    "subsample_rank_reliability": "rank reliability over subsamples", "rank_agree_full_vs_matched": "rank agreement full vs matched"})
JS = pd.read_csv(f"{A}/F3_data_level_js.csv")
w(f"""## F. Music

Music is the one domain where neither primary measure predicts gain (K-ICA −0.02, PCA r* 0.07; every compressibility variant between −0.28 and 0.13). This section collects every test of why.

### F.1 Gain in music

Gain barely varies across models in music. Mean gain is 0.4 points and the between-model SD is 2.6 points, the smallest of the five domains (§E.1). At fixed frozen accuracy both primaries turn positive (K-ICA 0.41 [−0.22, 0.78], PCA r* 0.49 [−0.09, 0.82]), the same sign and similar size as in the other domains, without reaching significance (§E.2).

### F.2 Sample size

Every domain subsampled to 1,800 training and 600 test clips, several subsample seeds:

{md(mn, 2)}

Music stays null at matched size (−0.14) and the other domains move by at most 0.12.

### F.3 Basis

A K-ICA basis fitted on one domain's training clips and scored on another domain's test clips. Bases fitted on any domain give −0.21 to 0.14 against music gain. The music-fitted basis predicts gain in the other domains (0.31 to 0.57; bird 0.57, speech 0.46, machine 0.43). Music clips compress like any others, and it is music gain that does not follow. How specialised a model is to a domain (in-domain minus cross-domain error) does not predict gain (−0.11 and −0.07).

### F.4 Raw audio

Model-free measures on the raw-audio features (§E.9) and nearest-neighbour bounds on the same features, held-out test clips against training clips:

| domain | 1-NN Bayes-error lower bound | Bhattacharyya distance | held-out JS lower bound |
|:--|--:|--:|--:|
| bird | 0.60 | 19.5 | {JS.set_index('task').loc['Bird','js_lr']:.2f} |
| city | 0.30 | 23.7 | {JS.set_index('task').loc['City','js_lr']:.2f} |
| machine | 0.40 (chance 0.5) | 15.2 | {JS.set_index('task').loc['Machine','js_lr']:.2f} |
| music | 0.52 | 6.0 | {JS.set_index('task').loc['Music','js_lr']:.2f} |
| speech | 0.015 | 138 | {JS.set_index('task').loc['Speech','js_lr']:.2f} |

The JS lower bound is (H(Y) − held-out cross-entropy) / H(Y) of a calibrated multinomial logistic regression; negative values mean the classifier does worse than the class prior on held-out clips (bird and machine, where test recordings or machine types are unseen). Music is not the hardest domain by the Bayes-error bound, and its genres are the least separable by Bhattacharyya distance. Among genre pairs the closest are Experimental/Instrumental (normalised JS lower bound 0.20) and Experimental/Pop (0.21), the farthest Folk/Hip-Hop (0.69).

### F.5 Embeddings

- Frozen 1-NN accuracy does not predict music gain (−0.26).
- All 42 class-divergence variants (§E.8) fail on music (−0.51 to 0.22).
- Genres overlap in every encoder. Median nearest-centroid accuracy over the 8 genres is 0.48, against 0.73 for city with 10 classes (bird 0.31, machine 0.50, speech 0.93).
- The class-conditional K-ICA gives 0.06 on music, and 0.59 at fixed frozen accuracy.

### F.6 Reading

Adaptation moves music accuracy little and inconsistently across models, which leaves little variance for any frozen measure to explain. At equal frozen accuracy the direction matches the other domains. Sample size, the choice of basis, raw-audio separability and class divergence in the embeddings do not explain the music result, and whether the relation is absent in music or only masked is not established.
""")

# ------------------------------------------------------------------------------------------------ G, H
w("## G. Frozen RSA matrices\n\n" + static("G_rsa") + "\n")
w("""## H. What is not established

- Mechanism. The checks in §E.7 place the signal in within-class held-out variation. They do not show that adaptation uses that variation.
- Generality. One adaptation recipe per model (LoRA or top-K unfreezing), linear probes, five public domains and 18 adapted encoders. Attention-based heads, other adapters, full fine-tuning and phonetic speech tasks are untested.
- Music (§F).
- Domain-level relations (§E.9). With five domains nothing across domains can be established.
- Selection. About 100 measure variants were scored. K-ICA and PCA r* were declared primary in advance, and other families are corrected within family only. The strongest secondary results (PCA tail, variance-ranked ICA) agree with the primaries.
- BatchNorm. MusicFM and PANNs are adapted by top-K unfreezing and contain BatchNorm layers whose running statistics update during training, so their adapted embeddings can shift in layers that are not unfrozen. Leaving out either model keeps ρ within the leave-one-out range of §E.3.
- Finding 2. The AST and CLAP ratio contrast rests on two models and weakens when PANNs and Whisper join the discriminative group (p = 0.19). The associations are between models within domains and do not show that changing a model's geometry would change its kNN accuracy.
""")
open(OUT, "w").write("\n".join(S)); print("written", OUT, sum(len(s) for s in S))

"""Finding 2: discriminative training and domain relevance.

Input: results/probes/frozen_knn_linear.csv (per dataset x model frozen linear and kNN test accuracy, written by
finding2_frozen_probes.py), results/models/model_arch_taxonomy.csv.

Reports:
- per-domain ranks of the best discriminatively trained model on linear and kNN accuracy
- mean kNN/linear ratio per domain of AST and CLAP, of all supervised or contrastive models (AST, CLAP, PANNs, Whisper)
  and of the masked-modelling models (the model-level test of the ratio is robustness_targets.py part D)
- Bird-MAE / AudioMAE accuracy ratios (same architecture and objective, different training domain)
The geometry statistics of Finding 2 are in scripts/geometry/f2_measures_stats.py.
Output: OUT/finding2_summary.csv, OUT/finding2_per_domain.csv
"""
import numpy as np
import pandas as pd
from scipy import stats

from common import DOMAIN_NAME, OUT, RESULTS


def main():
    pr = pd.read_csv(RESULTS / "probes" / "frozen_knn_linear.csv")
    tax = pd.read_csv(RESULTS / "models" / "model_arch_taxonomy.csv")[["model", "type"]]
    par = pd.read_csv(RESULTS / "models" / "model_parameter_counts.csv", usecols=[0, 1])
    lc = pd.read_csv(RESULTS / "probes" / "frozen_linear_iterations.csv")[["dataset", "model", "lin_conv"]]
    pr = pr.merge(lc, on=["dataset", "model"], how="left")
    d = pr[pr.dataset.isin(DOMAIN_NAME)].merge(tax, on="model").merge(par, on="model")
    d["discriminative"] = d.type.isin(["Supervised/discriminative", "Cross-modal contrastive"])
    d["reconstruction"] = d.type.str.startswith("Masked")
    d["ratio"] = d.knn / d.linear
    d["gap"] = d.knn - d.lin_conv
    d["log_params"] = np.log10(d.n_params)

    per = []
    for ds, q in d.groupby("dataset"):
        q = q.assign(rank_linear=q.linear.rank(ascending=False), rank_knn=q.knn.rank(ascending=False))
        best_disc = q[q.discriminative].sort_values("rank_linear").iloc[0]
        per.append(dict(domain=DOMAIN_NAME[ds], best_discriminative_model=best_disc.model,
                        its_rank_linear=best_disc.rank_linear, its_rank_knn=best_disc.rank_knn,
                        ratio_ast_clap=q[q.model.isin(["ast", "clap"])].ratio.mean(),
                        ratio_all_supervised_contrastive=q[q.discriminative].ratio.mean(),
                        ratio_reconstruction=q[q.reconstruction].ratio.mean()))
    per = pd.DataFrame(per)
    s = {}
    per.to_csv(OUT / "finding2_per_domain.csv", index=False)

    for ds in ["birdclef", "fma_genre", "mimii"]:
        b = d[(d.dataset == ds) & (d.model == "bird_mae")].iloc[0]
        a = d[(d.dataset == ds) & (d.model == "audiomae")].iloc[0]
        s[f"{DOMAIN_NAME[ds]}_birdmae_over_audiomae_linear"] = b.linear / a.linear
        s[f"{DOMAIN_NAME[ds]}_birdmae_over_audiomae_knn"] = b.knn / a.knn
        s[f"{DOMAIN_NAME[ds]}_birdmae_minus_audiomae_linear"] = b.linear - a.linear
        s[f"{DOMAIN_NAME[ds]}_birdmae_minus_audiomae_knn"] = b.knn - a.knn
    s["n_rows"] = len(d)
    out = pd.Series(s)
    out.to_csv(OUT / "finding2_summary.csv", header=["value"])
    print(per.to_string(index=False))
    print(out.to_string())


if __name__ == "__main__":
    main()

# Paper analyses: Findings 1 and 2, robustness, appendix

These scripts read aggregate inputs from `results/` and write to `results/paper_outputs/` (override with `ECHO_RESULTS` /
`ECHO_OUT`). Run from this directory. The geometry measures, the gain probe and the Finding 2–3 statistics are in
`scripts/geometry/` (see its README).

| Script | Needs | Produces | Paper |
|---|---|---|---|
| `finding2_frozen_probes.py` | frozen embeddings | `results/probes/frozen_knn_linear.csv`, `frozen_linear_iterations.csv` | Finding 2 probes |
| `finding1.py` | `results/geometry/rsa_frozen/` (+ `ECHO_VESSEL_RSA` for the vessel matrix) | cross-domain stability, taxonomy Mantel tests, leave-one-out | Finding 1 |
| `finding2.py` | `results/probes/`, `results/models/` | per-domain ranks, kNN/linear ratios, Bird-MAE/AudioMAE ratios | Finding 2 |
| `robustness_frozen.py` | frozen embeddings | `results/robustness/probes_robust.csv`, `sim_*.csv` | kNN k / metric, balanced accuracy, CKA, debiased CKA, mutual k-NN |
| `robustness_analysis.py` | `results/robustness/` | `robust_cross_domain*.csv`, `robust_centrality.csv` | Finding 1 under other similarity measures |
| `robustness_targets.py` | `results/` | `robust_cross_domain_subsets.csv`, `robust_ratio_groups.csv` | Finding 1 within pretraining cohorts; model-level kNN/linear ratio test |
| `layerwise_extract.py` | audio, pretrained checkpoints | per-block embeddings (not released) | every block of 18 encoders |
| `layerwise_frozen.py` | per-block embeddings | `results/robustness/layerwise_probes.csv`, `layer_mid_*.csv` | per-block kNN and linear accuracy; mid-depth RSA and debiased CKA |
| `layerwise_analysis.py` | `results/robustness/` | `layerwise_best_depth.csv`, `layerwise_cross_domain.csv` | best depth per model, Finding 1 at mid depth |
| `make_appendix.py` | `results/appendix/`, `results/probes/` | `APPENDIX.md` | appendix |

Everything except the rows that need embeddings or audio runs on a laptop from the files in `results/`:

```
cd scripts/paper
python finding1.py && python finding2.py && python robustness_analysis.py && python robustness_targets.py \
  && python layerwise_analysis.py && python make_appendix.py
```

Finding 1 takes about 30 min on 16 CPU cores; the rest take under 2 min each.

The vessel domain is analysed with the same code on a restricted server. Its inputs are not distributed; the aggregate
statistics it contributes are in `results/finding1/` and `additional_results/`.

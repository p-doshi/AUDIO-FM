# Geometry measures and gain probe

Code behind K-ICA, PCA r*, the published label-free measures, the label-based transferability estimators, the accuracy
probe used for adaptation gain, and the statistics of Findings 2 and 3. Specification: REPRODUCIBILITY.md §4–§7.

| Script | Needs | Produces |
|---|---|---|
| `natsplit.py` | `split_<dataset>.json` files (`SPLIT_DIR`) | train / val / test indices of REPRODUCIBILITY.md §1.2 |
| `probe_task.py`, `gain_probe.py` | frozen embeddings, adapted Gram matrices (not distributed) | frozen and adapted accuracy per seed; gain |
| `kica_tail.py` | frozen embeddings (not distributed) | K-ICA and PCA r* on the Finding 3 split |
| `kica_tail_f2split.py` | frozen embeddings, `data/*_manifest.csv` | K-ICA and PCA r* on the Finding 2 split |
| `labelfree_baselines.py`, `labelfree_twonn_raw.py` | frozen embeddings | RankMe, α-ReQ, coding rate, TwoNN on both splits |
| `transfer_est.py` | frozen embeddings and labels | LogME, shrinkage H-score, GBC, TransRate, 10-NN with 100 labels per class |
| `f2_measures_stats.py` | `results/` | Finding 2 statistics (headline, kNN grid, diagnostics, group test) |
| `f3_measures_stats.py` | `results/` | Finding 3 statistics for K-ICA, PCA r* and the label-free measures |
| `f3_checks.py` | `results/` | paired differences between measures, BH over the label-free family, per-domain CIs, adaptation condition, embedding width, adaptation-seed noise |
| `kica_seeds.py` | frozen embeddings (not distributed) | K-ICA with FastICA seeds 0–4 on both splits, one JSON per pair (collected in `results/appendix/kica_fastica_seeds_per_model.csv`) |
| `kica_seeds_stats.py` | `kica_seeds.py` outputs, `results/` | Finding 2 and 3 statistics for each FastICA seed, stability of the per-model values |

The two statistics scripts run on a laptop from the aggregate tables in `results/appendix/`:

```
cd scripts/geometry
python f2_measures_stats.py ../../results out_f2
python f3_measures_stats.py ../../results f3_measures.csv
python f3_checks.py ../../results out_f3
```

The aggregate tables of the secondary Finding 3 analyses (compressor families, autoencoder depth, mechanism checks,
class divergence, data-level separability, music) are in `results/appendix/`.

### C.1 Main test

Spearman ρ between two domains' 19 × 19 frozen RSA matrices (171 model pairs), one-sided model-identity permutation test (10,000 permutations), BH over the 15 pairs. LOO: range of ρ when each model is removed.

| domain A   | domain B   |     rho |   p_perm |   q_bh |   loo_min |   loo_max | model whose removal gives the minimum   |
|:-----------|:-----------|--------:|---------:|-------:|----------:|----------:|:----------------------------------------|
| music      | bird       |  0.8148 |   0.0001 | 0.0004 |    0.7770 |    0.8779 | data2vec_audio                          |
| city       | bird       |  0.6141 |   0.0001 | 0.0004 |    0.5255 |    0.6737 | data2vec_audio                          |
| bird       | machine    |  0.6379 |   0.0001 | 0.0004 |    0.5804 |    0.7602 | music2vec                               |
| bird       | vessel     |  0.6443 |   0.0001 | 0.0004 |    0.5362 |    0.7227 | data2vec_audio                          |
| music      | city       |  0.6271 |   0.0002 | 0.0005 |    0.5542 |    0.6831 | data2vec_audio                          |
| machine    | vessel     |  0.6585 |   0.0002 | 0.0005 |    0.5663 |    0.7213 | music2vec                               |
| music      | machine    |  0.5166 |   0.0015 | 0.0032 |    0.4631 |    0.6436 | wav2vec2                                |
| music      | vessel     |  0.4751 |   0.0036 | 0.0067 |    0.3248 |    0.5678 | data2vec_audio                          |
| city       | vessel     |  0.3857 |   0.0131 | 0.0199 |    0.2584 |    0.4572 | data2vec_audio                          |
| city       | speech     |  0.4161 |   0.0133 | 0.0199 |    0.3671 |    0.4923 | hubert                                  |
| city       | machine    |  0.3993 |   0.0146 | 0.0199 |    0.2541 |    0.4970 | wav2vec2                                |
| music      | speech     |  0.2181 |   0.1260 | 0.1575 |    0.0879 |    0.3170 | audiomae                                |
| bird       | speech     |  0.1056 |   0.2678 | 0.3090 |   -0.0439 |    0.2199 | audiomae                                |
| speech     | machine    | -0.0997 |   0.6794 | 0.7032 |   -0.1858 |    0.0265 | wav2vec2                                |
| speech     | vessel     | -0.1061 |   0.7032 | 0.7032 |   -0.1616 |   -0.0502 | musicfm                                 |

Leave-one-model-out with BH within each roster (5,000 permutations): no removal makes a speech pair significant; removing AST or wav2vec 2.0 drops city–machine below significance and removing data2vec-audio drops city–vessel; every other removal leaves all 11 pairs significant (`results/finding1/cross_domain_leave_one_out.txt`).

![Cross-domain stability](figures/F1_xdomain.png)

Taxonomy alignment: Mantel r between each domain's RSA matrix and a same-group indicator, one-sided permutation p (200,000 permutations), 95% bootstrap CI over models. None of the 12 tests survives BH at q = 0.05.

| domain   | taxonomy        |   n_models |   mantel_r |   p_perm |   ci_lo |   ci_hi | bh_survives   |
|:---------|:----------------|-----------:|-----------:|---------:|--------:|--------:|:--------------|
| City     | domain+paradigm |         19 |     0.2728 |   0.0295 | -0.0012 |  0.5875 | False         |
| City     | breadth         |         19 |     0.0453 |   0.3076 | -0.1911 |  0.3789 | False         |
| Speech   | domain+paradigm |         19 |     0.3108 |   0.0216 |  0.0843 |  0.5434 | False         |
| Speech   | breadth         |         19 |     0.0981 |   0.1732 | -0.2117 |  0.4443 | False         |
| Music    | domain+paradigm |         19 |     0.2853 |   0.0207 | -0.0264 |  0.6137 | False         |
| Music    | breadth         |         19 |     0.2002 |   0.0256 | -0.0847 |  0.5403 | False         |
| Bird     | domain+paradigm |         19 |     0.1707 |   0.1075 | -0.0841 |  0.4915 | False         |
| Bird     | breadth         |         19 |     0.2360 |   0.0108 | -0.0201 |  0.5335 | False         |
| Vessel   | domain+paradigm |         19 |     0.1680 |   0.1419 | -0.1040 |  0.4626 | False         |
| Vessel   | breadth         |         19 |     0.2160 |   0.0252 | -0.0895 |  0.5357 | False         |
| Machine  | domain+paradigm |         19 |    -0.0046 |   0.4964 | -0.2564 |  0.3600 | False         |
| Machine  | breadth         |         19 |     0.2021 |   0.0322 | -0.0891 |  0.5131 | False         |

Group definitions (`audio_comp/pipelines/breadth_hypothesis_check.py`; models not listed form singleton groups):

| grouping              | group                          | models                                                                                |
|:----------------------|:-------------------------------|:--------------------------------------------------------------------------------------|
| domain + paradigm     | masked_modeling_speech         | HuBERT, wav2vec 2.0, WavLM, UniSpeech-SAT, SEW, wav2vec 2.0 Conformer, MMS            |
| domain + paradigm     | masked_modeling_music          | MERT, MusicFM                                                                         |
| domain + paradigm     | data2vec_music                 | music2vec                                                                             |
| domain + paradigm     | data2vec_speech                | data2vec-audio                                                                        |
| domain + paradigm     | contrastive_general            | CLAP                                                                                  |
| domain + paradigm     | jepa_general                   | Audio-JEPA                                                                            |
| domain + paradigm     | reconstruction_bioacoustic     | Bird-MAE                                                                              |
| domain + paradigm     | supervised_cnn_general         | PANNs (CNN14)                                                                         |
| domain + paradigm     | supervised_transformer_general | AST                                                                                   |
| domain + paradigm     | reconstruction_general         | AudioMAE                                                                              |
| domain + paradigm     | supervised_asr_speech          | Whisper                                                                               |
| domain + paradigm     | masked_codec_general           | EnCodecMAE                                                                            |
| training-data breadth | narrow_speech                  | HuBERT, wav2vec 2.0, WavLM, data2vec-audio, UniSpeech-SAT, SEW, wav2vec 2.0 Conformer |
| training-data breadth | narrow_music                   | MERT, MusicFM                                                                         |
| training-data breadth | narrow_bioacoustic             | Bird-MAE                                                                              |
| training-data breadth | broad_mixed                    | Audio-JEPA, CLAP, PANNs (CNN14), AST, AudioMAE, EnCodecMAE                            |
| training-data breadth | broad_speech                   | MMS, Whisper                                                                          |
| training-data breadth | self_distillation_narrow_music | music2vec                                                                             |

### C.2 Other similarity measures

The Finding 1 test (Spearman between two domains' model × model matrices, one-sided model-identity permutation, 10,000 permutations, BH over the 10 public pairs) for linear CKA, debiased linear CKA (unbiased HSIC estimator, Song et al., 2012) and mutual k-NN overlap (fraction of shared 10 nearest neighbours per clip, cosine, averaged over clips), next to RSA. The vessel domain is not included. MIMII lacks the Conformer RSA row, so the RSA comparison uses 18 models.

| domain_a   | domain_b   |   rsa ρ |   rsa q |   cka ρ |   cka q |   dcka ρ |   dcka q |   mknn ρ |   mknn q |
|:-----------|:-----------|--------:|--------:|--------:|--------:|---------:|---------:|---------:|---------:|
| bird       | machine    |  0.6379 |  0.0003 |  0.5587 |  0.0047 |   0.5571 |   0.0050 |   0.9322 |   0.0001 |
| bird       | speech     |  0.1056 |  0.2975 |  0.2133 |  0.1368 |   0.2155 |   0.1329 |   0.7347 |   0.0004 |
| city       | bird       |  0.6141 |  0.0003 |  0.6661 |  0.0003 |   0.6647 |   0.0003 |   0.9704 |   0.0001 |
| city       | machine    |  0.3993 |  0.0209 |  0.5475 |  0.0047 |   0.5454 |   0.0050 |   0.8861 |   0.0001 |
| city       | speech     |  0.4161 |  0.0209 |  0.5017 |  0.0060 |   0.5016 |   0.0059 |   0.7676 |   0.0001 |
| music      | bird       |  0.8148 |  0.0003 |  0.8173 |  0.0003 |   0.8157 |   0.0003 |   0.9102 |   0.0001 |
| music      | city       |  0.6271 |  0.0005 |  0.7304 |  0.0003 |   0.7274 |   0.0003 |   0.8969 |   0.0001 |
| music      | machine    |  0.5166 |  0.0030 |  0.5958 |  0.0025 |   0.5946 |   0.0027 |   0.8526 |   0.0001 |
| music      | speech     |  0.2181 |  0.1575 |  0.2904 |  0.0719 |   0.2903 |   0.0716 |   0.6818 |   0.0004 |
| speech     | machine    | -0.0997 |  0.6794 | -0.0412 |  0.5690 |  -0.0419 |   0.5704 |   0.6799 |   0.0013 |

Cross-domain ρ under debiased and standard linear CKA differ by at most 0.003 in any pair, so finite-sample bias does not change the comparison at these sample sizes (2,400 to 10,026 clips). Mutual k-NN overlap makes every pair significant, including the speech pairs; an additive per-model term (each model's mean similarity to the others) explains 57–90% of the variance of each mutual k-NN matrix.

### C.3 Model main effect removed (exploratory)

Each matrix is double-centred (row and column means removed, diagonal excluded) before the same test, so only pair-specific affinity beyond each model's overall level of agreement remains. Centrality: Spearman across models between two domains' per-model mean similarity to the other models.

| domain_a   | domain_b   |   rsa ρ |   rsa q |   dcka ρ |   dcka q |   mknn ρ |   mknn q |   dcka centrality ρ |   mknn centrality ρ |   rsa centrality ρ |
|:-----------|:-----------|--------:|--------:|---------:|---------:|---------:|---------:|--------------------:|--------------------:|-------------------:|
| bird       | machine    |  0.5358 |  0.0002 |   0.3812 |   0.0003 |   0.8193 |   0.0002 |              0.5088 |              0.9088 |             0.6018 |
| bird       | speech     |  0.3192 |  0.0004 |   0.2349 |   0.0072 |   0.4039 |   0.0028 |              0.3193 |              0.6912 |             0.1912 |
| city       | bird       |  0.5044 |  0.0002 |   0.3756 |   0.0003 |   0.8769 |   0.0002 |            nan      |            nan      |           nan      |
| city       | machine    |  0.3191 |  0.0006 |   0.2561 |   0.0039 |   0.6420 |   0.0002 |              0.4351 |              0.8368 |             0.2193 |
| city       | speech     |  0.3572 |  0.0002 |   0.3813 |   0.0005 |   0.4414 |   0.0026 |              0.6351 |              0.7386 |             0.5737 |
| music      | bird       |  0.5778 |  0.0002 |   0.5781 |   0.0003 |   0.8030 |   0.0002 |            nan      |            nan      |           nan      |
| music      | city       |  0.4831 |  0.0002 |   0.3279 |   0.0030 |   0.7663 |   0.0002 |            nan      |            nan      |           nan      |
| music      | machine    |  0.2792 |  0.0019 |   0.3022 |   0.0016 |   0.6676 |   0.0002 |            nan      |            nan      |           nan      |
| music      | speech     |  0.3668 |  0.0004 |   0.2138 |   0.0115 |   0.2661 |   0.0090 |              0.2895 |              0.6386 |             0.3807 |
| speech     | machine    |  0.2457 |  0.0026 |   0.2155 |   0.0101 |   0.3761 |   0.0026 |            nan      |            nan      |           nan      |

With the per-model term removed, all 10 pairs are significant under every measure, including the speech pairs. What differs in speech is which models are central: per-model centrality in speech correlates weakly with the other domains, with data2vec-audio, music2vec and wav2vec 2.0 more central and AudioMAE, EnCodecMAE, CLAP and Bird-MAE less central than elsewhere.

### C.4 Pretraining cohorts

The Finding 1 test restricted to the 10 encoders not pretrained on speech and to the 9 speech-pretrained encoders (HuBERT, wav2vec 2.0, WavLM, UniSpeech-SAT, SEW, wav2vec 2.0 Conformer, MMS, data2vec-audio, Whisper), for RSA and linear CKA; BH over the 10 public pairs within each subset and measure.

| domain_a   | domain_b   |   rsa not speech-pretrained ρ |   rsa not speech-pretrained q |   rsa speech-pretrained ρ |   rsa speech-pretrained q |   cka not speech-pretrained ρ |   cka not speech-pretrained q |   cka speech-pretrained ρ |   cka speech-pretrained q |
|:-----------|:-----------|------------------------------:|------------------------------:|--------------------------:|--------------------------:|------------------------------:|------------------------------:|--------------------------:|--------------------------:|
| music      | city       |                         0.576 |                         0.000 |                     0.858 |                     0.001 |                         0.797 |                         0.001 |                     0.736 |                     0.016 |
| music      | bird       |                         0.900 |                         0.000 |                     0.850 |                     0.001 |                         0.908 |                         0.001 |                     0.902 |                     0.002 |
| music      | speech     |                         0.383 |                         0.121 |                     0.427 |                     0.127 |                         0.412 |                         0.102 |                     0.776 |                     0.007 |
| music      | machine    |                         0.396 |                         0.121 |                     0.598 |                     0.058 |                         0.236 |                         0.223 |                     0.736 |                     0.017 |
| city       | bird       |                         0.492 |                         0.006 |                     0.789 |                     0.002 |                         0.746 |                         0.003 |                     0.560 |                     0.050 |
| city       | speech     |                         0.303 |                         0.110 |                     0.551 |                     0.078 |                         0.616 |                         0.003 |                     0.731 |                     0.009 |
| city       | machine    |                         0.321 |                         0.090 |                     0.735 |                     0.021 |                         0.227 |                         0.223 |                     0.891 |                     0.003 |
| bird       | speech     |                         0.202 |                         0.245 |                     0.219 |                     0.251 |                         0.235 |                         0.220 |                     0.628 |                     0.022 |
| bird       | machine    |                         0.564 |                         0.038 |                     0.613 |                     0.055 |                         0.358 |                         0.168 |                     0.611 |                     0.040 |
| speech     | machine    |                        -0.248 |                         0.841 |                     0.540 |                     0.078 |                        -0.213 |                         0.810 |                     0.658 |                     0.022 |

Under RSA no speech pair survives correction in either cohort (q ≥ 0.08), so the RSA speech reorganization is not produced by the speech-pretrained models alone. With 9 or 10 models the test has less power: 4 of the 12 non-speech RSA cells (two cohorts × six pairs) also miss q < 0.05. Under linear CKA the speech-pretrained cohort agrees with speech in 4 of 4 speech pairs, so for these models the CKA view of speech is closer to the other domains than the RSA view.

### C.5 Layer-wise analyses

Every encoder block's output was captured with forward hooks during the adapter's own forward pass (same clips, preprocessing and checkpoints as the final embeddings) and mean-pooled over time (and frequency for CNN feature maps), giving one embedding per clip and block for 18 models (EnCodecMAE's wrapper does not expose its blocks) in the five public domains (`scripts/paper/layerwise_extract.py`). Blocks are the transformer or conformer layers (CLAP: the blocks of its last Swin stage; PANNs: its top-level modules, of which those with fewer than 16 dimensions are skipped). Checks per (model, domain): the adapter output reproduces the cached embeddings (Spearman between correlation-distance RDMs on 500 clips, 0.997–1.000) and the mean-pooled last block agrees with the adapter output (0.61–1.00; lowest for AST, CLAP and MusicFM, whose clip embedding is not a plain mean of the last block). Per block: kNN accuracy (k = 10, Euclidean, standardized features) and linear accuracy (logistic regression, C = 1, at most 500 iterations) on the Finding 2 splits (§B.1) (`scripts/paper/layerwise_frozen.py`; analysis `scripts/paper/layerwise_analysis.py`). Relative depth = block index / (number of blocks − 1). Per-block values: `results/robustness/layerwise_probes.csv`.

Relative depth of each model's best block for kNN and for linear accuracy, and the accuracy gained by reading the best block instead of the last one, averaged over models per domain:

| domain   |   best_knn_depth |   best_linear_depth |   knn_best_minus_last |   linear_best_minus_last |
|:---------|-----------------:|--------------------:|----------------------:|-------------------------:|
| bird     |            0.424 |               0.412 |                 0.048 |                    0.054 |
| music    |            0.414 |               0.331 |                 0.053 |                    0.033 |
| speech   |            0.247 |               0.309 |                 0.186 |                    0.077 |
| machine  |            0.346 |               0.282 |                 0.059 |                    0.066 |
| city     |            0.554 |               0.441 |                 0.052 |                    0.059 |

Cross-domain stability (Finding 1 test, BH over the 10 public pairs) of the model × model matrices computed at relative depth 0.5 (RSA and debiased linear CKA), next to the final-embedding RSA, on one common model set:

| domain_a   | domain_b   |   final rsa ρ |   final rsa q |   mid rsa ρ |   mid rsa q |   mid dcka ρ |   mid dcka q |
|:-----------|:-----------|--------------:|--------------:|------------:|------------:|-------------:|-------------:|
| music      | city       |         0.620 |         0.001 |       0.667 |       0.000 |        0.522 |        0.013 |
| music      | bird       |         0.790 |         0.000 |       0.772 |       0.000 |        0.868 |        0.001 |
| music      | speech     |         0.317 |         0.073 |       0.494 |       0.005 |        0.218 |        0.158 |
| music      | machine    |         0.487 |         0.008 |       0.286 |       0.054 |        0.272 |        0.144 |
| city       | bird       |         0.615 |         0.000 |       0.683 |       0.001 |        0.565 |        0.010 |
| city       | speech     |         0.456 |         0.017 |       0.533 |       0.010 |        0.708 |        0.002 |
| city       | machine    |         0.410 |         0.020 |       0.240 |       0.105 |        0.211 |        0.158 |
| bird       | speech     |         0.220 |         0.146 |       0.459 |       0.014 |        0.236 |        0.158 |
| bird       | machine    |         0.618 |         0.000 |       0.455 |       0.009 |        0.264 |        0.144 |
| speech     | machine    |        -0.020 |         0.518 |      -0.018 |       0.500 |       -0.001 |        0.491 |
# ECHO: appendix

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

## A. Model roster and checkpoints

Pretrained checkpoints used for every model (Hugging Face identifiers unless stated). No adapted weights are distributed. The adaptation pipeline stores clip × clip RDM and Gram matrices, from which adapted features are recovered (REPRODUCIBILITY.md §4).

| model                 | training paradigm                     |   params (M) | adaptation   | checkpoint                                                                       |
|:----------------------|:--------------------------------------|-------------:|:-------------|:---------------------------------------------------------------------------------|
| AST                   | Supervised/discriminative             |         86.2 | LoRA, ALLoRA | MIT/ast-finetuned-audioset-10-10-0.4593                                          |
| Audio-JEPA            | Joint-embedding and self-distillation |         85.4 | top-K        | ltuncay/Audio-JEPA, JEPA.ckpt                                                    |
| AudioMAE              | Masked modeling and reconstruction    |        111.7 | top-K        | facebookresearch/AudioMAE, pretrained.pth (ViT-B/16, README-linked Google Drive) |
| Bird-MAE              | Masked modeling and reconstruction    |         85.5 | LoRA, ALLoRA | DBD-research-group/Bird-MAE-Base                                                 |
| CLAP                  | Cross-modal contrastive               |        193.9 | LoRA, ALLoRA | laion/larger_clap_general                                                        |
| data2vec-audio        | Joint-embedding and self-distillation |         93.2 | LoRA, ALLoRA | facebook/data2vec-audio-base                                                     |
| EnCodecMAE            | Masked modeling and reconstruction    |        100.6 | frozen only  | habla-liaa/encodecmae, model ec-ec-large_st                                      |
| HuBERT                | Masked modeling and reconstruction    |        315.4 | LoRA, ALLoRA | facebook/hubert-large-ll60k                                                      |
| MERT                  | Masked modeling and reconstruction    |        315.4 | LoRA, ALLoRA | m-a-p/MERT-v1-330M                                                               |
| MMS                   | Masked modeling and reconstruction    |        315.4 | LoRA, ALLoRA | facebook/mms-300m                                                                |
| music2vec             | Joint-embedding and self-distillation |         93.2 | LoRA, ALLoRA | m-a-p/music2vec-v1                                                               |
| MusicFM               | Masked modeling and reconstruction    |        328.9 | top-K        | minzwon/MusicFM, pretrained_msd.pt                                               |
| PANNs (CNN14)         | Supervised/discriminative             |         81.8 | top-K        | Zenodo 3987831, Cnn14_mAP=0.431.pth                                              |
| SEW                   | Masked modeling and reconstruction    |         40.7 | LoRA, ALLoRA | asapp/sew-tiny-100k                                                              |
| UniSpeech-SAT         | Masked modeling and reconstruction    |         94.4 | LoRA, ALLoRA | microsoft/unispeech-sat-base                                                     |
| wav2vec 2.0           | Masked modeling and reconstruction    |        315.4 | LoRA, ALLoRA | facebook/wav2vec2-large-lv60                                                     |
| wav2vec 2.0 Conformer | Masked modeling and reconstruction    |        618.6 | LoRA, ALLoRA | facebook/wav2vec2-conformer-rel-pos-large                                        |
| WavLM                 | Masked modeling and reconstruction    |         94.4 | LoRA, ALLoRA | microsoft/wavlm-base-plus                                                        |
| Whisper               | Supervised/discriminative             |         20.6 | LoRA, ALLoRA | openai/whisper-base                                                              |

## B. Setup: splits, probes, measures and statistics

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

## C. Cross-domain stability and taxonomy tests (Finding 1)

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

## D. Frozen usability (Finding 2)

### D.1 Per-model probes and geometry

Splits and probes as in §B.1 and §B.2. Geometry measures fitted on each domain's Finding 2 training clips (§B.3).

| domain | model | n_test | linear | linear (10k it.) | kNN | K-ICA | PCA r* | RankMe | −α | coding rate | TwoNN |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| bird | AST | 1499 | 0.442 | 0.468 | 0.354 | 0.246 | 0.513 | 434.867 | -1.555 | 139.324 | 10.262 |
| bird | Audio-JEPA | 1499 | 0.196 | 0.178 | 0.086 | 0.013 | 0.036 | 26.479 | -3.918 | 12.611 | 7.691 |
| bird | AudioMAE | 1499 | 0.282 | 0.282 | 0.161 | 0.110 | 0.167 | 81.026 | -1.897 | 13.009 | 10.236 |
| bird | Bird-MAE | 1499 | 0.454 | 0.442 | 0.307 | 0.125 | 0.303 | 123.836 | -1.851 | 17.900 | 8.672 |
| bird | CLAP | 1499 | 0.322 | 0.333 | 0.226 | 0.074 | 0.182 | 165.002 | -3.011 | 68.152 | 9.595 |
| bird | EnCodecMAE | 1499 | 0.286 | 0.308 | 0.192 | 0.051 | 0.116 | 280.370 | -1.993 | 74.507 | 7.015 |
| bird | HuBERT | 1499 | 0.337 | 0.360 | 0.241 | 0.035 | 0.069 | 225.523 | -1.999 | 52.991 | 11.900 |
| bird | MERT | 1499 | 0.292 | 0.298 | 0.201 | 0.041 | 0.081 | 238.919 | -1.869 | 46.647 | 6.939 |
| bird | MMS | 1499 | 0.350 | 0.352 | 0.184 | 0.041 | 0.086 | 55.005 | -2.137 | 11.507 | 8.181 |
| bird | MusicFM | 1499 | 0.295 | 0.293 | 0.150 | 0.046 | 0.126 | 320.985 | -2.006 | 90.444 | 10.326 |
| bird | PANNs (CNN14) | 1499 | 0.317 | 0.334 | 0.243 | 0.085 | 0.091 | 249.359 | -3.786 | 83.477 | 9.243 |
| bird | SEW | 1499 | 0.254 | 0.262 | 0.181 | 0.032 | 0.080 | 54.760 | -2.691 | 17.958 | 6.414 |
| bird | UniSpeech-SAT | 1499 | 0.243 | 0.254 | 0.188 | 0.057 | 0.132 | 219.631 | -2.590 | 83.041 | 11.508 |
| bird | WavLM | 1499 | 0.318 | 0.329 | 0.209 | 0.018 | 0.052 | 120.396 | -2.792 | 48.244 | 8.849 |
| bird | Whisper | 1499 | 0.362 | 0.368 | 0.195 | 0.074 | 0.148 | 21.212 | -1.998 | 6.157 | 9.896 |
| bird | data2vec-audio | 1499 | 0.106 | 0.113 | 0.090 | 0.008 | 0.007 | 60.344 | -2.282 | 27.675 | 10.702 |
| bird | music2vec | 1499 | 0.151 | 0.171 | 0.109 | 0.064 | 0.168 | 205.039 | -1.723 | 41.390 | 18.282 |
| bird | wav2vec 2.0 | 1499 | 0.243 | 0.259 | 0.152 | 0.000 | 0.001 | 1.841 | -2.151 | 4.866 | 10.089 |
| bird | wav2vec 2.0 Conformer | 1499 | 0.256 | 0.269 | 0.179 | 0.047 | 0.100 | 206.993 | -2.713 | 64.041 | 15.200 |
| city | AST | 873 | 0.835 | 0.855 | 0.844 | 0.235 | 0.504 | 439.179 | -1.539 | 147.224 | 6.305 |
| city | Audio-JEPA | 873 | 0.656 | 0.661 | 0.551 | 0.006 | 0.027 | 30.646 | -3.914 | 15.162 | 7.153 |
| city | AudioMAE | 873 | 0.733 | 0.731 | 0.612 | 0.131 | 0.188 | 127.365 | -1.819 | 19.129 | 10.403 |
| city | Bird-MAE | 873 | 0.785 | 0.809 | 0.773 | 0.082 | 0.195 | 115.749 | -1.917 | 19.745 | 7.615 |
| city | CLAP | 873 | 0.816 | 0.811 | 0.802 | 0.074 | 0.180 | 184.683 | -2.915 | 87.425 | 7.081 |
| city | EnCodecMAE | 873 | 0.698 | 0.688 | 0.641 | 0.103 | 0.177 | 353.934 | -1.910 | 102.903 | 5.556 |
| city | HuBERT | 873 | 0.661 | 0.679 | 0.617 | 0.058 | 0.082 | 244.565 | -1.946 | 59.075 | 10.940 |
| city | MERT | 873 | 0.683 | 0.687 | 0.593 | 0.299 | 0.558 | 485.548 | -1.586 | 92.988 | 6.320 |
| city | MMS | 873 | 0.652 | 0.651 | 0.656 | 0.047 | 0.047 | 121.612 | -1.974 | 20.180 | 6.966 |
| city | MusicFM | 873 | 0.711 | 0.738 | 0.665 | 0.056 | 0.142 | 343.902 | -1.995 | 104.098 | 8.437 |
| city | PANNs (CNN14) | 873 | 0.789 | 0.803 | 0.755 | 0.070 | 0.110 | 312.556 | -4.605 | 135.578 | 5.939 |
| city | SEW | 873 | 0.623 | 0.625 | 0.526 | 0.024 | 0.070 | 43.099 | -2.750 | 15.064 | 5.831 |
| city | UniSpeech-SAT | 873 | 0.620 | 0.622 | 0.603 | 0.060 | 0.135 | 228.108 | -2.531 | 86.052 | 9.560 |
| city | WavLM | 873 | 0.643 | 0.648 | 0.613 | 0.049 | 0.069 | 148.602 | -2.667 | 56.615 | 8.319 |
| city | Whisper | 873 | 0.686 | 0.722 | 0.656 | 0.056 | 0.127 | 23.185 | -1.989 | 6.750 | 9.123 |
| city | data2vec-audio | 873 | 0.480 | 0.495 | 0.384 | 0.013 | 0.008 | 79.501 | -2.125 | 32.064 | 9.713 |
| city | music2vec | 873 | 0.560 | 0.552 | 0.471 | 0.160 | 0.384 | 360.771 | -1.847 | 81.278 | 14.908 |
| city | wav2vec 2.0 | 873 | 0.685 | 0.695 | 0.550 | 0.000 | 0.002 | 3.033 | -2.651 | 6.526 | 9.188 |
| city | wav2vec 2.0 Conformer | 873 | 0.651 | 0.662 | 0.551 | 0.096 | 0.143 | 265.547 | -2.566 | 78.287 | 14.804 |
| machine | AST | 480 | 0.927 | 0.935 | 0.921 | 0.114 | 0.188 | 280.167 | -1.964 | 85.395 | 12.067 |
| machine | Audio-JEPA | 480 | 0.854 | 0.856 | 0.781 | 0.007 | 0.022 | 17.932 | -4.049 | 10.770 | 8.485 |
| machine | AudioMAE | 480 | 0.940 | 0.944 | 0.917 | 0.048 | 0.082 | 54.422 | -2.244 | 13.899 | 10.035 |
| machine | Bird-MAE | 480 | 0.908 | 0.917 | 0.850 | 0.064 | 0.118 | 63.430 | -2.057 | 13.219 | 11.990 |
| machine | CLAP | 480 | 0.894 | 0.896 | 0.885 | 0.036 | 0.100 | 96.870 | -3.128 | 39.395 | 10.143 |
| machine | EnCodecMAE | 480 | 0.933 | 0.950 | 0.894 | 0.018 | 0.043 | 140.659 | -2.328 | 45.581 | 7.931 |
| machine | HuBERT | 480 | 0.825 | 0.833 | 0.829 | 0.020 | 0.031 | 123.395 | -2.355 | 34.691 | 10.586 |
| machine | MERT | 480 | 0.952 | 0.956 | 0.873 | 0.038 | 0.062 | 139.168 | -2.174 | 31.048 | 7.793 |
| machine | MMS | 480 | 0.927 | 0.929 | 0.858 | 0.026 | 0.046 | 24.973 | -2.487 | 8.839 | 8.060 |
| machine | MusicFM | 480 | 0.927 | 0.929 | 0.890 | 0.029 | 0.060 | 174.558 | -2.381 | 51.452 | 9.176 |
| machine | PANNs (CNN14) | 480 | 0.887 | 0.877 | 0.871 | 0.025 | 0.029 | 158.016 | -3.677 | 55.507 | 9.594 |
| machine | SEW | 480 | 0.848 | 0.854 | 0.810 | 0.012 | 0.039 | 20.361 | -3.400 | 10.988 | 6.000 |
| machine | UniSpeech-SAT | 480 | 0.863 | 0.871 | 0.808 | 0.029 | 0.065 | 135.316 | -2.933 | 54.937 | 9.749 |
| machine | WavLM | 480 | 0.881 | 0.883 | 0.825 | 0.005 | 0.021 | 56.016 | -3.170 | 29.977 | 7.559 |
| machine | Whisper | 480 | 0.873 | 0.877 | 0.844 | 0.057 | 0.088 | 14.413 | -2.205 | 5.954 | 11.272 |
| machine | data2vec-audio | 480 | 0.740 | 0.752 | 0.698 | 0.005 | 0.007 | 36.974 | -2.799 | 23.125 | 8.014 |
| machine | music2vec | 480 | 0.840 | 0.840 | 0.854 | 0.041 | 0.068 | 151.438 | -2.067 | 38.352 | 11.522 |
| machine | wav2vec 2.0 | 480 | 0.863 | 0.867 | 0.754 | 0.000 | 0.002 | 1.603 | -2.491 | 4.350 | 7.515 |
| music | AST | 800 | 0.476 | 0.468 | 0.539 | 0.229 | 0.499 | 472.415 | -1.435 | 166.975 | 9.776 |
| music | Audio-JEPA | 800 | 0.427 | 0.431 | 0.376 | 0.034 | 0.091 | 119.088 | -3.610 | 43.935 | 9.334 |
| music | AudioMAE | 800 | 0.441 | 0.445 | 0.407 | 0.088 | 0.188 | 184.457 | -1.778 | 29.265 | 20.385 |
| music | Bird-MAE | 800 | 0.436 | 0.427 | 0.432 | 0.108 | 0.245 | 138.400 | -1.777 | 19.975 | 17.412 |
| music | CLAP | 800 | 0.546 | 0.542 | 0.588 | 0.072 | 0.174 | 190.794 | -2.900 | 91.279 | 9.674 |
| music | EnCodecMAE | 800 | 0.491 | 0.484 | 0.466 | 0.067 | 0.128 | 334.116 | -1.963 | 94.077 | 9.454 |
| music | HuBERT | 800 | 0.417 | 0.414 | 0.338 | 0.056 | 0.108 | 273.053 | -1.861 | 59.895 | 10.417 |
| music | MERT | 800 | 0.420 | 0.422 | 0.383 | 0.100 | 0.229 | 349.302 | -1.717 | 61.893 | 13.253 |
| music | MMS | 800 | 0.430 | 0.435 | 0.393 | 0.069 | 0.145 | 49.019 | -1.977 | 9.091 | 11.549 |
| music | MusicFM | 800 | 0.479 | 0.468 | 0.495 | 0.076 | 0.167 | 373.071 | -2.012 | 117.044 | 10.025 |
| music | PANNs (CNN14) | 800 | 0.446 | 0.448 | 0.497 | 0.078 | 0.102 | 316.404 | -3.591 | 133.547 | 11.140 |
| music | SEW | 800 | 0.388 | 0.393 | 0.338 | 0.036 | 0.086 | 47.499 | -2.630 | 14.816 | 12.369 |
| music | UniSpeech-SAT | 800 | 0.396 | 0.403 | 0.315 | 0.054 | 0.133 | 217.507 | -2.489 | 74.592 | 12.600 |
| music | WavLM | 800 | 0.399 | 0.410 | 0.325 | 0.024 | 0.082 | 154.309 | -2.643 | 53.630 | 12.364 |
| music | Whisper | 800 | 0.445 | 0.435 | 0.439 | 0.076 | 0.182 | 53.864 | -1.672 | 9.486 | 19.383 |
| music | data2vec-audio | 800 | 0.334 | 0.326 | 0.321 | 0.014 | 0.012 | 110.194 | -1.870 | 34.112 | 12.757 |
| music | music2vec | 800 | 0.438 | 0.432 | 0.451 | 0.086 | 0.247 | 261.254 | -1.471 | 47.124 | 14.964 |
| music | wav2vec 2.0 | 800 | 0.361 | 0.362 | 0.343 | 0.000 | 0.002 | 1.776 | -2.239 | 4.620 | 13.080 |
| music | wav2vec 2.0 Conformer | 800 | 0.385 | 0.383 | 0.321 | 0.040 | 0.100 | 225.853 | -2.632 | 67.765 | 12.233 |
| speech | AST | 1505 | 0.927 | 0.966 | 0.795 | 0.130 | 0.319 | 344.664 | -1.611 | 83.580 | 17.996 |
| speech | Audio-JEPA | 1505 | 0.760 | 0.823 | 0.353 | 0.009 | 0.027 | 46.672 | -3.688 | 18.757 | 13.103 |
| speech | AudioMAE | 1505 | 0.640 | 0.716 | 0.274 | 0.076 | 0.181 | 172.521 | -1.722 | 25.918 | 20.889 |
| speech | Bird-MAE | 1505 | 0.969 | 0.989 | 0.897 | 0.069 | 0.178 | 71.663 | -1.730 | 11.382 | 19.976 |
| speech | CLAP | 1505 | 0.981 | 0.992 | 0.968 | 0.115 | 0.240 | 209.330 | -2.764 | 88.422 | 13.488 |
| speech | EnCodecMAE | 1505 | 0.997 | 0.999 | 0.997 | 0.058 | 0.157 | 352.655 | -1.878 | 91.721 | 17.031 |
| speech | HuBERT | 1505 | 0.935 | 0.977 | 0.869 | 0.290 | 0.496 | 590.306 | -1.625 | 193.232 | 24.961 |
| speech | MERT | 1505 | 0.938 | 0.965 | 0.902 | 0.193 | 0.309 | 307.334 | -1.922 | 43.806 | 13.365 |
| speech | MMS | 1505 | 0.965 | 0.991 | 0.898 | 0.073 | 0.101 | 44.238 | -1.940 | 8.373 | 13.624 |
| speech | MusicFM | 1505 | 0.952 | 0.970 | 0.873 | 0.028 | 0.082 | 227.534 | -1.962 | 47.940 | 19.049 |
| speech | PANNs (CNN14) | 1505 | 0.728 | 0.774 | 0.494 | 0.026 | 0.030 | 122.787 | -3.635 | 33.309 | 18.519 |
| speech | SEW | 1505 | 0.938 | 0.963 | 0.858 | 0.023 | 0.086 | 23.920 | -2.666 | 8.589 | 13.408 |
| speech | UniSpeech-SAT | 1505 | 0.963 | 0.976 | 0.885 | 0.068 | 0.173 | 214.987 | -2.164 | 48.288 | 20.214 |
| speech | WavLM | 1505 | 0.924 | 0.962 | 0.811 | 0.050 | 0.103 | 192.142 | -2.291 | 48.929 | 23.799 |
| speech | Whisper | 1505 | 0.897 | 0.955 | 0.456 | 0.075 | 0.205 | 47.217 | -1.546 | 7.733 | 30.783 |
| speech | data2vec-audio | 1505 | 0.708 | 0.783 | 0.443 | 0.135 | 0.389 | 273.901 | -1.405 | 38.047 | 35.065 |
| speech | music2vec | 1505 | 0.754 | 0.775 | 0.601 | 0.190 | 0.479 | 350.497 | -1.936 | 59.813 | 26.360 |
| speech | wav2vec 2.0 | 1505 | 0.958 | 0.980 | 0.666 | 0.000 | 0.002 | 2.656 | -2.879 | 6.032 | 10.693 |
| speech | wav2vec 2.0 Conformer | 1505 | 0.926 | 0.981 | 0.723 | 0.045 | 0.070 | 139.935 | -2.542 | 33.071 | 16.129 |

### D.2 Discriminative training and domain relevance

Best discriminative model per domain, its rank on the linear and kNN probes, and the mean kNN-to-linear ratio of AST and CLAP, of all four discriminatively trained encoders, and of the twelve reconstruction encoders.

| domain | best discriminative model | rank, linear | rank, kNN | ratio AST + CLAP | ratio, four discriminative | ratio, reconstruction |
|:--|:--|:--|:--|--:|--:|--:|
| bird | AST | 2 | 1 | 0.752 | 0.702 | 0.652 |
| music | CLAP | 1 | 1 | 1.103 | 1.077 | 0.899 |
| speech | CLAP | 2 | 2 | 0.922 | 0.758 | 0.857 |
| machine | AST | 5 | 1 | 0.992 | 0.983 | 0.944 |
| city | AST | 1 | 1 | 0.997 | 0.977 | 0.909 |

Model-level test of the ratio. Ratio demeaned within domain, difference between group means over all (model, domain) points, group labels permuted across models identically in every domain (10,000 permutations). Reconstruction group = the twelve masked-modelling encoders.

| discriminative group | n discriminative | n reconstruction | points | difference in demeaned ratio | p |
|:--|:--|:--|:--|--:|--:|
| AST and CLAP | 2 | 12 | 73 | 0.0927 | 0.029 |
| all supervised or contrastive | 4 | 12 | 84 | 0.0436 | 0.186 |

Bird-MAE and AudioMAE share paradigm and architecture and differ in pretraining data. Bird-MAE leads AudioMAE by a factor of 1.61 in linear accuracy (0.454 vs 0.282) and 1.91 in kNN accuracy (0.307 vs 0.161) on bird, is within 0.03 on music (linear −0.005, kNN +0.025) and is slightly worse on machine (linear −0.031, kNN −0.067). Their K-ICA and PCA r* values:

| domain | K-ICA AudioMAE | K-ICA Bird-MAE | PCA r* AudioMAE | PCA r* Bird-MAE |
|:--|--:|--:|--:|--:|
| bird | 0.110 | 0.125 | 0.167 | 0.303 |
| music | 0.088 | 0.108 | 0.188 | 0.245 |
| speech | 0.076 | 0.069 | 0.181 | 0.178 |
| machine | 0.048 | 0.064 | 0.082 | 0.118 |
| city | 0.131 | 0.082 | 0.188 | 0.195 |

Bird-MAE's K-ICA is larger on bird, and also on music and machine, where it has no kNN advantage, so the geometry difference between the two models is not specific to the bird domain.

### D.3 K-ICA, PCA r* and published label-free measures against frozen usability

94 pairs, demeaned within domain, model-permutation p (2,000). Partial ρ controls for log10 parameter count.

| measure | ρ kNN | p kNN | ρ gap | p gap | ρ linear (10k) | p linear | ρ kNN/linear | p ratio | partial ρ kNN, log params | VIF |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| K-ICA | 0.360 | 0.019 | 0.200 | 0.102 | 0.303 | 0.039 | 0.234 | 0.068 | 0.359 | 1.000 |
| PCA r* | 0.336 | 0.033 | 0.197 | 0.119 | 0.301 | 0.046 | 0.212 | 0.106 | 0.342 | 1.006 |
| RankMe | 0.344 | 0.033 | 0.289 | 0.016 | 0.205 | 0.225 | 0.321 | 0.018 | 0.339 | 1.061 |
| α-ReQ (−α) | 0.161 | 0.360 | 0.070 | 0.583 | 0.163 | 0.343 | 0.109 | 0.423 | 0.155 | 1.006 |
| coding rate | 0.388 | 0.017 | 0.359 | 0.002 | 0.242 | 0.148 | 0.398 | 0.002 | 0.371 | 1.031 |
| TwoNN | -0.218 | 0.148 | -0.031 | 0.809 | -0.281 | 0.041 | -0.052 | 0.683 | -0.215 | 1.024 |

K-ICA and PCA r* predict kNN accuracy. Coding rate and RankMe predict it to a similar degree and are more closely related to the kNN − linear gap. K-ICA and PCA r* also track linear accuracy, which weakens their association with the gap. Given linear accuracy, K-ICA's partial association with kNN accuracy is 0.16. Of these measures only K-ICA and PCA r* also predict adaptation gain (§E.2).

Per domain (Spearman with kNN accuracy):

| measure | bird | city | machine | music | speech |
|:--|--:|--:|--:|--:|--:|
| K-ICA | 0.54 | 0.30 | 0.65 | 0.68 | 0.15 |
| PCA r* | 0.40 | 0.36 | 0.63 | 0.61 | 0.10 |

### D.4 kNN settings

k ∈ {1, 5, 10, 20, 50}, Euclidean distance on standardised features (the Finding 2 setting) and cosine similarity on raw embeddings, accuracy and balanced accuracy, 95 pairs, model-permutation p (2,000).

| metric | k | K-ICA acc ρ | K-ICA acc p | K-ICA bal. acc ρ | K-ICA bal. acc p | PCA r* acc ρ | PCA r* acc p | PCA r* bal. acc ρ | PCA r* bal. acc p |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| cosine, raw | 1 | 0.369 | 0.013 | 0.363 | 0.023 | 0.338 | 0.035 | 0.341 | 0.046 |
| cosine, raw | 5 | 0.365 | 0.019 | 0.351 | 0.023 | 0.338 | 0.028 | 0.332 | 0.041 |
| cosine, raw | 10 | 0.359 | 0.014 | 0.369 | 0.013 | 0.336 | 0.034 | 0.351 | 0.029 |
| cosine, raw | 20 | 0.356 | 0.023 | 0.353 | 0.024 | 0.334 | 0.031 | 0.341 | 0.031 |
| cosine, raw | 50 | 0.361 | 0.014 | 0.359 | 0.019 | 0.336 | 0.031 | 0.346 | 0.034 |
| Euclidean, standardised | 1 | 0.329 | 0.026 | 0.322 | 0.037 | 0.317 | 0.031 | 0.315 | 0.048 |
| Euclidean, standardised | 5 | 0.352 | 0.019 | 0.344 | 0.023 | 0.326 | 0.038 | 0.329 | 0.037 |
| Euclidean, standardised | 10 | 0.358 | 0.018 | 0.356 | 0.016 | 0.335 | 0.033 | 0.345 | 0.031 |
| Euclidean, standardised | 20 | 0.353 | 0.021 | 0.352 | 0.019 | 0.333 | 0.038 | 0.343 | 0.032 |
| Euclidean, standardised | 50 | 0.355 | 0.015 | 0.351 | 0.019 | 0.338 | 0.023 | 0.346 | 0.033 |

K-ICA predicts kNN accuracy in all 20 settings. Against the kNN − linear gap it ranges from 0.14 to 0.20 (smallest p 0.101), and PCA r* from 0.12 to 0.21 (smallest p 0.082).

### D.5 Training paradigm, subgroups and single models

Discriminative flag as a covariate (rank-residualised), the fifteen encoders without discriminative training, and the twelve masked-modelling encoders, against kNN accuracy (model-identity permutation, 2,000 draws).

| analysis | n models | K-ICA knn ρ | K-ICA knn p | PCA r* knn ρ | PCA r* knn p |
|:--|:--|--:|--:|--:|--:|
| discriminative flag as covariate | 19 | 0.309 | 0.033 | 0.300 | 0.046 |
| without AST, CLAP, PANNs, Whisper | 15 | 0.229 | 0.185 | 0.230 | 0.178 |
| masked-modelling encoders only | 12 | 0.326 | 0.068 | 0.385 | 0.042 |

Every single-model removal:

| removed model | K-ICA kNN ρ | K-ICA kNN p | PCA r* kNN ρ | PCA r* kNN p |
|:--|--:|--:|--:|--:|
| AST | 0.288 | 0.062 | 0.250 | 0.115 |
| Audio-JEPA | 0.307 | 0.048 | 0.295 | 0.054 |
| AudioMAE | 0.398 | 0.013 | 0.372 | 0.024 |
| Bird-MAE | 0.347 | 0.026 | 0.303 | 0.059 |
| CLAP | 0.340 | 0.025 | 0.291 | 0.067 |
| data2vec-audio | 0.369 | 0.014 | 0.338 | 0.031 |
| EnCodecMAE | 0.379 | 0.009 | 0.345 | 0.033 |
| HuBERT | 0.367 | 0.020 | 0.326 | 0.043 |
| MERT | 0.392 | 0.013 | 0.349 | 0.035 |
| MMS | 0.365 | 0.019 | 0.359 | 0.028 |
| music2vec | 0.464 | 0.002 | 0.433 | 0.005 |
| MusicFM | 0.379 | 0.013 | 0.350 | 0.027 |
| PANNs (CNN14) | 0.350 | 0.024 | 0.354 | 0.025 |
| SEW | 0.349 | 0.021 | 0.325 | 0.045 |
| UniSpeech-SAT | 0.358 | 0.025 | 0.333 | 0.039 |
| wav2vec 2.0 | 0.296 | 0.054 | 0.274 | 0.079 |
| wav2vec 2.0 Conformer | 0.363 | 0.019 | 0.323 | 0.042 |
| WavLM | 0.361 | 0.019 | 0.336 | 0.037 |
| Whisper | 0.376 | 0.017 | 0.367 | 0.021 |

Per-model contribution to ρ (product of standardised within-domain-demeaned ranks, summed over the model's points; contributions add up to ρ). Positive values lie along the reported direction.

| model | K-ICA, kNN | K-ICA, gap | PCA r*, kNN | PCA r*, gap |
|:--|--:|--:|--:|--:|
| AST | 0.099 | 0.058 | 0.101 | 0.059 |
| Audio-JEPA | 0.075 | 0.058 | 0.070 | 0.055 |
| wav2vec 2.0 | 0.070 | 0.072 | 0.069 | 0.070 |
| data2vec-audio | 0.048 | -0.022 | 0.050 | -0.027 |
| CLAP | 0.038 | 0.030 | 0.056 | 0.044 |
| PANNs (CNN14) | 0.037 | 0.036 | 0.005 | 0.010 |
| Bird-MAE | 0.022 | -0.016 | 0.039 | -0.002 |
| HuBERT | 0.020 | 0.027 | 0.022 | 0.031 |
| SEW | 0.013 | -0.006 | 0.010 | -0.003 |
| MERT | 0.011 | -0.001 | 0.006 | -0.004 |
| WavLM | 0.005 | 0.005 | 0.002 | -0.002 |
| wav2vec 2.0 Conformer | 0.002 | 0.014 | 0.011 | 0.026 |
| Whisper | -0.000 | -0.007 | -0.009 | -0.016 |
| UniSpeech-SAT | -0.002 | -0.008 | -0.001 | -0.000 |
| AudioMAE | -0.005 | -0.027 | -0.005 | -0.021 |
| EnCodecMAE | -0.008 | -0.009 | -0.004 | -0.004 |
| MMS | -0.009 | -0.017 | -0.024 | -0.032 |
| MusicFM | -0.013 | -0.010 | -0.012 | -0.017 |
| music2vec | -0.043 | 0.025 | -0.049 | 0.031 |

Do AST and CLAP carry larger values than the twelve reconstruction encoders? Measure demeaned within domain, difference of group means, labels permuted across models (10,000 draws).

| measure | discriminative group | points | difference (demeaned) | p |
|:--|:--|:--|--:|--:|
| K-ICA | AST and CLAP | 69 | 0.0724 | 0.055 |
| K-ICA | all supervised or contrastive | 79 | 0.0371 | 0.161 |
| PCA r* | AST and CLAP | 69 | 0.1684 | 0.034 |
| PCA r* | all supervised or contrastive | 79 | 0.0792 | 0.147 |

### D.6 Measure variants

Same population and statistic as §D.3. The primaries are K-ICA at k = d/4 and PCA r* at ε = 5%.

| measure | ρ kNN | p kNN | ρ gap | p gap |
|:--|--:|--:|--:|--:|
| K-ICA, k = d/16 | 0.425 | 0.003 | 0.273 | 0.033 |
| K-ICA, k = d/8 | 0.418 | 0.004 | 0.261 | 0.032 |
| K-ICA, k = d/2 | 0.282 | 0.071 | 0.138 | 0.260 |
| variance-ranked ICA, d/16 | 0.528 | 0.000 | 0.372 | 0.004 |
| variance-ranked ICA, d/8 | 0.481 | 0.000 | 0.315 | 0.007 |
| variance-ranked ICA, d/4 | 0.405 | 0.009 | 0.252 | 0.041 |
| variance-ranked ICA, d/2 | 0.274 | 0.078 | 0.134 | 0.292 |
| PCA r*, ε = 2% | 0.339 | 0.036 | 0.182 | 0.149 |
| PCA r*, ε = 10% | 0.374 | 0.012 | 0.223 | 0.080 |
| PCA tail, k = d/16 | 0.414 | 0.008 | 0.219 | 0.091 |
| PCA tail, k = d/8 | 0.365 | 0.031 | 0.185 | 0.149 |
| PCA tail, k = d/4 | 0.280 | 0.095 | 0.111 | 0.377 |
| PCA tail, k = d/2 | 0.206 | 0.254 | 0.052 | 0.695 |

Variance-ranked ICA at k = d/16 gives the largest associations among the variants. It was not chosen in advance and is reported as secondary.

### D.7 Label granularity

Five coarse-to-fine label hierarchies (speaker sex to speaker, machine type to unit, species to source recording, sound class to source file, genre to artist; fine classes need at least 10 clips). Rank agreement between coarse and fine labels is compared with the 2.5th percentile of the agreement between two random resplits (the noise floor). Whether rank shifts follow training paradigm is tested with a Kruskal–Wallis test.

| domain | probe | ρ coarse vs fine | noise floor (2.5%) | shortfall | largest rank shift | Kruskal–Wallis p |
|:--|:--|--:|--:|--:|--:|--:|
| bird | linear | 0.980 | 0.971 | 0.000 | 2.000 | 0.185 |
| bird | kNN | 0.991 | 0.979 | 0.000 | 1.000 | 0.112 |
| city | linear | 0.948 | 0.952 | 0.004 | 3.000 | 0.950 |
| city | kNN | 0.966 | 0.968 | 0.002 | 3.000 | 0.083 |
| machine | linear | 0.807 | 0.718 | 0.000 | 7.500 | 0.105 |
| machine | kNN | 0.840 | 0.889 | 0.049 | 7.000 | 0.277 |
| music | linear | 0.955 | 0.959 | 0.004 | 4.000 | 0.375 |
| music | kNN | 0.972 | 0.961 | 0.000 | 3.000 | 0.327 |
| speech | linear | 0.834 | 0.899 | 0.066 | 7.000 | 0.107 |
| speech | kNN | 0.813 | 0.966 | 0.153 | 5.000 | 0.056 |

Rank agreement falls below the noise floor in six of ten cells. Outside speech and machine the shortfall is at most 0.004, and no cell shows shifts organised by training paradigm (Kruskal–Wallis p ≥ 0.056).

## E. Adaptation gain (Finding 3)

### E.1 Per-model accuracy, gain and primary measures

Frozen and adapted accuracy of the Finding 3 probe (§B.2), gain = adapted − frozen, mean over seeds. K-ICA and PCA r* on the Finding 3 training clips. Seeds: adaptation seeds available for that (model, domain).

| domain | model | condition | seeds | frozen | adapted | gain | K-ICA | PCA r* |
|:--|:--|:--|:--|--:|--:|--:|--:|--:|
| bird | AST | LoRA | 5 | 0.432 | 0.533 | 0.102 | 0.238 | 0.518 |
| bird | Audio-JEPA | top-K | 5 | 0.200 | 0.113 | -0.087 | 0.012 | 0.036 |
| bird | AudioMAE | top-K | 5 | 0.285 | 0.519 | 0.234 | 0.111 | 0.168 |
| bird | Bird-MAE | LoRA | 5 | 0.446 | 0.500 | 0.054 | 0.125 | 0.306 |
| bird | CLAP | LoRA | 5 | 0.370 | 0.473 | 0.103 | 0.076 | 0.182 |
| bird | HuBERT | LoRA | 5 | 0.334 | 0.377 | 0.043 | 0.039 | 0.069 |
| bird | MERT | LoRA | 5 | 0.296 | 0.411 | 0.114 | 0.041 | 0.080 |
| bird | MMS | LoRA | 5 | 0.352 | 0.398 | 0.046 | 0.044 | 0.086 |
| bird | MusicFM | top-K | 5 | 0.343 | 0.290 | -0.053 | 0.046 | 0.127 |
| bird | PANNs (CNN14) | top-K | 5 | 0.323 | 0.458 | 0.136 | 0.083 | 0.092 |
| bird | SEW | LoRA | 5 | 0.266 | 0.263 | -0.003 | 0.030 | 0.080 |
| bird | UniSpeech-SAT | LoRA | 5 | 0.258 | 0.333 | 0.075 | 0.053 | 0.133 |
| bird | WavLM | LoRA | 5 | 0.342 | 0.297 | -0.046 | 0.018 | 0.052 |
| bird | Whisper | LoRA | 5 | 0.346 | 0.328 | -0.018 | 0.071 | 0.148 |
| bird | data2vec-audio | LoRA | 5 | 0.133 | 0.138 | 0.005 | 0.008 | 0.007 |
| bird | music2vec | LoRA | 5 | 0.160 | 0.205 | 0.044 | 0.066 | 0.168 |
| bird | wav2vec 2.0 | LoRA | 5 | 0.244 | 0.240 | -0.005 | 0.000 | 0.001 |
| bird | wav2vec 2.0 Conformer | LoRA | 5 | 0.270 | 0.310 | 0.040 | 0.046 | 0.100 |
| city | AST | LoRA | 5 | 0.839 | 0.865 | 0.026 | 0.236 | 0.509 |
| city | Audio-JEPA | top-K | 5 | 0.611 | 0.659 | 0.048 | 0.007 | 0.027 |
| city | AudioMAE | top-K | 5 | 0.711 | 0.820 | 0.109 | 0.141 | 0.189 |
| city | Bird-MAE | LoRA | 5 | 0.801 | 0.817 | 0.016 | 0.078 | 0.197 |
| city | CLAP | LoRA | 5 | 0.817 | 0.841 | 0.024 | 0.073 | 0.180 |
| city | HuBERT | LoRA | 5 | 0.669 | 0.704 | 0.035 | 0.058 | 0.082 |
| city | MERT | LoRA | 5 | 0.611 | 0.762 | 0.151 | 0.297 | 0.564 |
| city | MMS | LoRA | 5 | 0.676 | 0.698 | 0.022 | 0.049 | 0.047 |
| city | MusicFM | top-K | 5 | 0.696 | 0.697 | 0.002 | 0.058 | 0.143 |
| city | PANNs (CNN14) | top-K | 5 | 0.784 | 0.806 | 0.023 | 0.066 | 0.111 |
| city | SEW | LoRA | 5 | 0.607 | 0.681 | 0.074 | 0.024 | 0.070 |
| city | UniSpeech-SAT | LoRA | 5 | 0.643 | 0.706 | 0.063 | 0.060 | 0.135 |
| city | WavLM | LoRA | 5 | 0.659 | 0.657 | -0.002 | 0.048 | 0.069 |
| city | Whisper | LoRA | 5 | 0.745 | 0.765 | 0.021 | 0.054 | 0.127 |
| city | data2vec-audio | LoRA | 5 | 0.489 | 0.609 | 0.120 | 0.012 | 0.008 |
| city | music2vec | LoRA | 5 | 0.507 | 0.682 | 0.175 | 0.159 | 0.397 |
| city | wav2vec 2.0 | LoRA | 5 | 0.647 | 0.603 | -0.044 | 0.000 | 0.002 |
| city | wav2vec 2.0 Conformer | LoRA | 5 | 0.627 | 0.675 | 0.048 | 0.094 | 0.144 |
| machine | AST | LoRA | 5 | 0.522 | 0.545 | 0.024 | 0.168 | 0.430 |
| machine | Audio-JEPA | top-K | 5 | 0.458 | 0.529 | 0.071 | 0.007 | 0.017 |
| machine | AudioMAE | top-K | 5 | 0.452 | 0.518 | 0.066 | 0.055 | 0.141 |
| machine | Bird-MAE | LoRA | 5 | 0.433 | 0.506 | 0.074 | 0.070 | 0.195 |
| machine | CLAP | LoRA | 5 | 0.523 | 0.526 | 0.003 | 0.050 | 0.154 |
| machine | HuBERT | LoRA | 5 | 0.503 | 0.474 | -0.029 | 0.022 | 0.029 |
| machine | MERT | LoRA | 5 | 0.522 | 0.546 | 0.024 | 0.075 | 0.223 |
| machine | MMS | LoRA | 5 | 0.513 | 0.520 | 0.007 | 0.045 | 0.129 |
| machine | MusicFM | top-K | 5 | 0.552 | 0.514 | -0.039 | 0.040 | 0.102 |
| machine | PANNs (CNN14) | top-K | 5 | 0.527 | 0.478 | -0.049 | 0.024 | 0.056 |
| machine | SEW | LoRA | 5 | 0.537 | 0.551 | 0.014 | 0.016 | 0.061 |
| machine | UniSpeech-SAT | LoRA | 5 | 0.527 | 0.535 | 0.008 | 0.032 | 0.095 |
| machine | WavLM | LoRA | 5 | 0.453 | 0.440 | -0.013 | 0.006 | 0.023 |
| machine | Whisper | LoRA | 5 | 0.478 | 0.506 | 0.029 | 0.085 | 0.148 |
| machine | data2vec-audio | LoRA | 5 | 0.551 | 0.464 | -0.086 | 0.004 | 0.005 |
| machine | music2vec | LoRA | 5 | 0.497 | 0.507 | 0.009 | 0.045 | 0.139 |
| machine | wav2vec 2.0 | LoRA | 5 | 0.526 | 0.492 | -0.034 | 0.000 | 0.002 |
| machine | wav2vec 2.0 Conformer | LoRA | 5 | 0.498 | 0.512 | 0.013 | 0.028 | 0.045 |
| music | AST | LoRA | 5 | 0.559 | 0.571 | 0.013 | 0.240 | 0.501 |
| music | Audio-JEPA | top-K | 5 | 0.445 | 0.447 | 0.002 | 0.038 | 0.091 |
| music | AudioMAE | top-K | 5 | 0.491 | 0.455 | -0.037 | 0.083 | 0.188 |
| music | Bird-MAE | LoRA | 5 | 0.490 | 0.495 | 0.005 | 0.103 | 0.246 |
| music | CLAP | LoRA | 5 | 0.587 | 0.574 | -0.013 | 0.076 | 0.174 |
| music | HuBERT | LoRA | 5 | 0.452 | 0.434 | -0.017 | 0.058 | 0.109 |
| music | MERT | LoRA | 5 | 0.487 | 0.519 | 0.031 | 0.103 | 0.229 |
| music | MMS | LoRA | 5 | 0.487 | 0.475 | -0.013 | 0.069 | 0.145 |
| music | MusicFM | top-K | 5 | 0.556 | 0.523 | -0.033 | 0.078 | 0.168 |
| music | PANNs (CNN14) | top-K | 5 | 0.537 | 0.534 | -0.003 | 0.076 | 0.103 |
| music | SEW | LoRA | 5 | 0.406 | 0.423 | 0.018 | 0.035 | 0.086 |
| music | UniSpeech-SAT | LoRA | 5 | 0.395 | 0.446 | 0.051 | 0.049 | 0.133 |
| music | WavLM | LoRA | 5 | 0.425 | 0.439 | 0.013 | 0.024 | 0.082 |
| music | Whisper | LoRA | 5 | 0.512 | 0.509 | -0.002 | 0.079 | 0.182 |
| music | data2vec-audio | LoRA | 5 | 0.375 | 0.407 | 0.032 | 0.014 | 0.012 |
| music | music2vec | LoRA | 5 | 0.495 | 0.552 | 0.057 | 0.082 | 0.249 |
| music | wav2vec 2.0 | LoRA | 5 | 0.425 | 0.401 | -0.024 | 0.000 | 0.002 |
| music | wav2vec 2.0 Conformer | LoRA | 5 | 0.412 | 0.409 | -0.003 | 0.041 | 0.100 |
| speech | AST | LoRA | 4 | 0.963 | 0.998 | 0.035 | 0.131 | 0.322 |
| speech | Audio-JEPA | top-K | 5 | 0.808 | 0.841 | 0.033 | 0.009 | 0.027 |
| speech | AudioMAE | top-K | 5 | 0.755 | 0.987 | 0.232 | 0.080 | 0.182 |
| speech | Bird-MAE | LoRA | 4 | 0.991 | 0.987 | -0.004 | 0.068 | 0.180 |
| speech | CLAP | LoRA | 4 | 0.994 | 0.998 | 0.005 | 0.117 | 0.240 |
| speech | HuBERT | LoRA | 4 | 0.955 | 1.000 | 0.045 | 0.277 | 0.506 |
| speech | MERT | LoRA | 4 | 0.946 | 0.998 | 0.052 | 0.185 | 0.317 |
| speech | MMS | LoRA | 2 | 0.989 | 0.999 | 0.010 | 0.072 | 0.103 |
| speech | MusicFM | top-K | 5 | 0.980 | 0.971 | -0.009 | 0.028 | 0.082 |
| speech | PANNs (CNN14) | top-K | 4 | 0.785 | 0.979 | 0.194 | 0.027 | 0.030 |
| speech | SEW | LoRA | 3 | 0.968 | 0.990 | 0.022 | 0.023 | 0.086 |
| speech | UniSpeech-SAT | LoRA | 3 | 0.988 | 0.999 | 0.011 | 0.070 | 0.173 |
| speech | WavLM | LoRA | 4 | 0.970 | 0.979 | 0.010 | 0.058 | 0.104 |
| speech | Whisper | LoRA | 3 | 0.981 | 0.948 | -0.032 | 0.073 | 0.205 |
| speech | data2vec-audio | LoRA | 4 | 0.707 | 0.971 | 0.264 | 0.127 | 0.400 |
| speech | music2vec | LoRA | 3 | 0.714 | 0.803 | 0.090 | 0.189 | 0.497 |
| speech | wav2vec 2.0 | LoRA | 4 | 0.962 | 0.908 | -0.054 | 0.000 | 0.002 |
| speech | wav2vec 2.0 Conformer | LoRA | 3 | 0.987 | 0.988 | 0.001 | 0.045 | 0.070 |

### E.2 Every measure against frozen accuracy, fine-tuned accuracy and gain

90 pairs. Partial = ρ with gain at fixed frozen accuracy. Per-domain columns: Spearman with gain over the 18 encoders. Transferability estimators use training labels (training clips subsampled to at most 4,000, stratified). BH over the five estimators gives q = 0.75 for each. BH over the four published label-free measures gives q ≥ 0.27.

| measure | labels | frozen | fine-tuned | gain | CI | p | partial | bird | city | machine | music | speech |
|:--|:--|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|
| LogME | yes | 0.61 | 0.58 | -0.17 | [-0.40, +0.07] | 0.206 | 0.12 | 0.30 | -0.44 | 0.21 | -0.36 | -0.58 |
| Shrinkage H-score | yes | 0.58 | 0.62 | -0.08 | [-0.36, +0.21] | 0.557 | 0.23 | 0.30 | -0.28 | 0.08 | -0.23 | -0.26 |
| GBC | yes | 0.41 | 0.45 | -0.04 | [-0.24, +0.19] | 0.754 | 0.16 | 0.26 | -0.35 | 0.39 | -0.12 | -0.40 |
| TransRate | yes | 0.07 | 0.16 | 0.07 | [-0.23, +0.34] | 0.646 | 0.11 | 0.34 | 0.05 | -0.22 | -0.17 | 0.37 |
| 10-NN, 100 labels per class | yes | 0.75 | 0.72 | -0.14 | [-0.39, +0.19] | 0.323 | 0.30 | 0.53 | -0.49 | -0.13 | -0.27 | -0.33 |
| Class Gaussian KL (64 PCs) | yes | 0.27 | 0.26 | -0.01 | [-0.25, +0.27] | 0.967 | 0.13 | 0.18 | -0.24 | 0.23 | -0.03 | -0.17 |
| RankMe | no | 0.17 | 0.35 | 0.21 | [-0.16, +0.52] | 0.183 | 0.31 | 0.45 | 0.29 | -0.20 | 0.02 | 0.47 |
| α-ReQ (−α) | no | 0.06 | 0.25 | 0.25 | [-0.03, +0.45] | 0.109 | 0.31 | 0.28 | 0.26 | 0.33 | 0.19 | 0.20 |
| coding rate | no | 0.22 | 0.32 | 0.10 | [-0.23, +0.44] | 0.507 | 0.22 | 0.29 | 0.14 | -0.31 | 0.06 | 0.35 |
| TwoNN | no | -0.30 | -0.21 | 0.18 | [-0.06, +0.41] | 0.200 | 0.06 | -0.01 | 0.19 | 0.24 | 0.22 | 0.28 |
| PCA r* | no | 0.24 | 0.59 | 0.38 | [+0.09, +0.60] | 0.004 | 0.54 | 0.52 | 0.31 | 0.54 | 0.07 | 0.45 |
| K-ICA | no | 0.23 | 0.61 | 0.41 | [+0.12, +0.62] | 0.001 | 0.58 | 0.65 | 0.37 | 0.57 | -0.02 | 0.47 |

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

| check | K-ICA | PCA r* |
|:--|:--|:--|
| Fixed-effect pooling of the five per-domain Spearman ρ (Fisher z) | 0.43 [+0.23, +0.60], p = 0.0001 | 0.39 [+0.17, +0.57], p = 0.0006 |
| Heterogeneity across domains (Cochran Q, 4 df) | Q = 5.3, p = 0.26, I² = 0.24 | Q = 2.7, p = 0.61, I² = 0.00 |
| Leave one model out, range of ρ | 0.33 (without wav2vec 2.0) to 0.46 | 0.29 (without wav2vec 2.0) to 0.43 |
| Within model across domains (ranks demeaned within model, frozen accuracy as covariate), standardised b | 0.30 [+0.19, +0.41], p = 0.002 | 0.23 [+0.12, +0.35], p = 0.010 |
| Models whose own across-domain Spearman is positive | 12/18 | 12/18 |
| Partial ρ given log10 parameter count | 0.41 | 0.37 |
| ρ on the 54 FastICA fits that converged before the iteration cap | 0.55, p = 0.003 |  |

The within-model analysis removes each model's mean over domains, so a model-level confound (one model both less compressible and easier to adapt everywhere) cannot produce it. A model gains more in the domains where its own embedding is less compressible. wav2vec 2.0 is the most influential model. Almost all of its variance lies in one or two directions in every domain (r* = 1 or 2 of 1,024 components), so its K-ICA is near 0. Removing it gives the lower end of the leave-one-out range.

Dimension and sample size. Encoders differ in width (512 to 2,048) and domains in training size (1,530 to 7,018 clips). Held-out variance beyond the top 128 or 256 components gives 0.32 [0.01, 0.57] and 0.34 [0.00, 0.59]. The share of the top-512 variance in components 257–512 gives 0.34 [0.01, 0.58], and the held-out tail beyond d/2 fitted on 1,600 training clips in every domain gives 0.35 [0.03, 0.59]. With every domain subsampled to 1,800 training and 600 test clips, per-domain K-ICA values stay within 0.12 of the full-size values (§F).

Two-way specification. Gain, the measure and frozen accuracy are ranked within each domain, then each is demeaned within model, and the demeaned gain is regressed on the demeaned measure and demeaned frozen accuracy by least squares without intercept. b is the standardised coefficient of the measure. p is from 2,000 model-identity permutations, and the CI is a wild cluster bootstrap (Rademacher weights, clusters = models). The unit of inference is the model.

#### Paired comparison with the other measures

Difference between dependent correlations, ρ(K-ICA) − ρ(other), on the same 90 pairs. The CI comes from 2,000 model bootstraps, the same resamples for both measures. p is two-sided, from the bootstrap distribution of the difference.

| target | compared with | ρ K-ICA | ρ other | difference | CI | p |
|:--|:--|--:|--:|--:|:--|--:|
| gain | PCA r* | 0.41 | 0.38 | 0.03 | [-0.04, +0.13] | 0.431 |
| gain | RankMe | 0.41 | 0.21 | 0.20 | [-0.04, +0.48] | 0.117 |
| gain | α-ReQ (−α) | 0.41 | 0.25 | 0.16 | [-0.02, +0.36] | 0.097 |
| gain | coding rate | 0.41 | 0.10 | 0.31 | [-0.00, +0.60] | 0.053 |
| gain | TwoNN | 0.41 | 0.18 | 0.23 | [-0.11, +0.55] | 0.197 |
| gain | LogME | 0.41 | -0.17 | 0.58 | [+0.31, +0.84] | 0.001 |
| gain | shrinkage H-score | 0.41 | -0.08 | 0.49 | [+0.26, +0.71] | 0.001 |
| gain | GBC | 0.41 | -0.04 | 0.45 | [+0.15, +0.72] | 0.004 |
| gain | TransRate | 0.41 | 0.07 | 0.34 | [+0.03, +0.63] | 0.029 |
| gain | kNN reference accuracy | 0.41 | -0.14 | 0.55 | [+0.23, +0.76] | 0.001 |
| fine-tuned accuracy | PCA r* | 0.61 | 0.59 | 0.02 | [-0.05, +0.12] | 0.572 |
| fine-tuned accuracy | RankMe | 0.61 | 0.35 | 0.26 | [+0.06, +0.49] | 0.009 |
| fine-tuned accuracy | α-ReQ (−α) | 0.61 | 0.25 | 0.36 | [+0.04, +0.68] | 0.018 |
| fine-tuned accuracy | coding rate | 0.61 | 0.32 | 0.29 | [+0.02, +0.60] | 0.041 |
| fine-tuned accuracy | TwoNN | 0.61 | -0.21 | 0.82 | [+0.51, +1.04] | 0.001 |
| fine-tuned accuracy | LogME | 0.61 | 0.58 | 0.03 | [-0.28, +0.35] | 0.831 |
| fine-tuned accuracy | shrinkage H-score | 0.61 | 0.62 | -0.01 | [-0.30, +0.27] | 0.986 |
| fine-tuned accuracy | GBC | 0.61 | 0.45 | 0.16 | [-0.21, +0.55] | 0.391 |
| fine-tuned accuracy | TransRate | 0.61 | 0.16 | 0.45 | [+0.13, +0.78] | 0.004 |
| fine-tuned accuracy | kNN reference accuracy | 0.61 | 0.72 | -0.11 | [-0.38, +0.14] | 0.418 |

K-ICA ranks gain better than every label-based estimator, and the CIs of the difference exclude zero. Against the published label-free measures, the difference is positive but its CI includes zero (coding rate p = 0.053). K-ICA and PCA r* do not differ. On fine-tuned accuracy, K-ICA is level with LogME, the H-score and the kNN reference.

#### Multiple testing over the label-free measures

BH over all six label-free measures, the two primaries included, with gain as the target (p from 2,000 model permutations).

| measure | ρ gain | p | q (6 label-free measures) |
|:--|--:|--:|--:|
| K-ICA | 0.409 | 0.001 | 0.006 |
| PCA r* | 0.376 | 0.004 | 0.013 |
| RankMe | 0.205 | 0.183 | 0.240 |
| α-ReQ (−α) | 0.251 | 0.109 | 0.218 |
| coding rate | 0.104 | 0.507 | 0.507 |
| TwoNN | 0.183 | 0.200 | 0.240 |

#### Per-domain correlations

Spearman ρ with gain within each domain (n = 18 encoders), 95% CI from the Fisher z transform with SE = √(1.06 / (n − 3)). The per-domain values do not differ from each other (Cochran Q in the table above).

| domain | K-ICA | PCA r* |
|:--|:--|:--|
| bird | 0.65 [+0.25, +0.86] | 0.52 [+0.05, +0.80] |
| city | 0.37 [-0.13, +0.72] | 0.31 [-0.20, +0.69] |
| machine | 0.57 [+0.13, +0.82] | 0.54 [+0.08, +0.81] |
| music | -0.02 [-0.49, +0.46] | 0.07 [-0.42, +0.53] |
| speech | 0.47 [-0.01, +0.78] | 0.45 [-0.04, +0.76] |

#### Adaptation condition, embedding width

Fourteen encoders are adapted with LoRA and four with top-K unfreezing (Audio-JEPA, AudioMAE, MusicFM, PANNs). The top-K flag is constant within model across domains.

| analysis | K-ICA | PCA r* |
|:--|:--|:--|
| 14 LoRA-condition encoders only (70 pairs) | 0.51 [+0.20, +0.72], p = 0.002 | 0.53 [+0.20, +0.73], p = 0.001 |
| Partial ρ, LoRA-condition encoders only, at fixed frozen accuracy | 0.61 | 0.63 |
| Partial ρ given the top-K flag (90 pairs) | 0.41 | 0.37 |
| Partial ρ given frozen accuracy and the top-K flag | 0.58 | 0.54 |
| Mean within-domain-demeaned value, top-K encoders (measure / gain) | -0.016 / +0.011 | -0.048 / +0.011 |
| Partial ρ given log embedding width | 0.40 | 0.35 |
| Partial ρ given log embedding width and log parameter count | 0.41 | 0.37 |

#### Adaptation seeds

Gain per seed = adapted accuracy of that seed − frozen accuracy. Seeds are 0–4. In speech, 14 encoders have 2 to 4 completed seeds; every other pair has 5.

| domain | min seeds per model | median SD of gain over seeds | SD of mean gain across models | median rank agreement between seeds |
|:--|:--|--:|--:|--:|
| bird | 5 | 0.019 | 0.077 | 0.908 |
| city | 5 | 0.016 | 0.056 | 0.882 |
| machine | 5 | 0.026 | 0.042 | 0.516 |
| music | 5 | 0.010 | 0.026 | 0.772 |
| speech | 2 | 0.003 | 0.089 | 0.993 |

Pooled within-domain ρ of each measure with the gain of one adaptation seed:

| adaptation seed | pairs | K-ICA | PCA r* |
|:--|:--|--:|--:|
| 0 | 90 | 0.39 | 0.37 |
| 1 | 87 | 0.42 | 0.41 |
| 2 | 77 | 0.43 | 0.40 |
| 3 | 90 | 0.29 | 0.25 |
| 4 | 85 | 0.36 | 0.33 |

#### FastICA random seed

K-ICA refitted with FastICA seeds 0–4. Everything else is unchanged, and so are the permutation and bootstrap draws. Seed 0 reproduces the reported values. Gain statistics use the Finding 3 split (90 pairs) and kNN statistics the Finding 2 split (94 pairs, §D.3).

| FastICA seed | gain ρ | gain CI | gain p | gain partial | kNN ρ | kNN p | gap ρ |
|:--|--:|:--|--:|--:|--:|--:|--:|
| 0 | 0.409 | [+0.12, +0.62] | 0.001 | 0.577 | 0.360 | 0.019 | 0.200 |
| 1 | 0.403 | [+0.10, +0.62] | 0.002 | 0.576 | 0.373 | 0.016 | 0.207 |
| 2 | 0.398 | [+0.10, +0.61] | 0.002 | 0.569 | 0.363 | 0.018 | 0.205 |
| 3 | 0.397 | [+0.11, +0.61] | 0.002 | 0.563 | 0.369 | 0.015 | 0.205 |
| 4 | 0.407 | [+0.11, +0.62] | 0.002 | 0.580 | 0.363 | 0.018 | 0.207 |
| mean of 5 fits | 0.409 | [+0.12, +0.62] | 0.001 | 0.580 | 0.367 | 0.018 | 0.205 |

Range over the five seeds at every retained fraction:

| target | k | lowest ρ over seeds | highest ρ over seeds |
|:--|:--|--:|--:|
| gain (Finding 3) | d/16 | 0.367 | 0.391 |
| gain (Finding 3) | d/8 | 0.377 | 0.384 |
| gain (Finding 3) | d/4 | 0.397 | 0.409 |
| gain (Finding 3) | d/2 | 0.362 | 0.365 |
| kNN accuracy (Finding 2) | d/16 | 0.424 | 0.429 |
| kNN accuracy (Finding 2) | d/8 | 0.412 | 0.423 |
| kNN accuracy (Finding 2) | d/4 | 0.360 | 0.373 |
| kNN accuracy (Finding 2) | d/2 | 0.279 | 0.285 |
| kNN − linear gap (Finding 2) | d/16 | 0.273 | 0.283 |
| kNN − linear gap (Finding 2) | d/8 | 0.249 | 0.264 |
| kNN − linear gap (Finding 2) | d/4 | 0.200 | 0.207 |
| kNN − linear gap (Finding 2) | d/2 | 0.138 | 0.145 |

Stability of the per-model values over the five seeds:

| split | domain | median SD over seeds | largest range over seeds | lowest rank agreement with seed 0 |
|:--|:--|--:|--:|--:|
| Finding 2 | bird | 0.001 | 0.024 | 0.996 |
| Finding 2 | city | 0.001 | 0.025 | 0.993 |
| Finding 2 | machine | 0.000 | 0.005 | 0.998 |
| Finding 2 | music | 0.002 | 0.019 | 0.968 |
| Finding 2 | speech | 0.001 | 0.012 | 0.996 |
| Finding 3 | bird | 0.001 | 0.017 | 0.996 |
| Finding 3 | city | 0.001 | 0.032 | 0.983 |
| Finding 3 | machine | 0.001 | 0.012 | 1.000 |
| Finding 3 | music | 0.002 | 0.034 | 0.981 |
| Finding 3 | speech | 0.000 | 0.017 | 0.998 |

A global rescaling of the embeddings leaves K-ICA unchanged, because FastICA whitens the data and kurtosis and the held-out variance ratio are scale-free. The RMS factor only conditions the solver.

### E.4 The held-out compressibility family

Best setting of each compressor family (BH within family). Every setting follows.

| family | setting | ρ gain | CI | q (within family) | partial |
|:--|:--|--:|:--|--:|--:|
| K-ICA (kurtosis-ranked ICA tail) | r = 1/4 | 0.41 | [+0.12,+0.62] | 0.006 | 0.58 |
| PCA threshold r* | ε = 5% | 0.38 | [+0.09,+0.60] | 0.012 | 0.54 |
| PCA tail held-out (k = r*live d) | r = 1/4 | 0.37 | [+0.07,+0.60] | 0.027 | 0.54 |
| variance-ranked ICA tail | r = 1/4 | 0.35 | [+0.04,+0.59] | 0.040 | 0.55 |
| PCA tail held-out (k = r*d) | r = 1/4 | 0.35 | [+0.05,+0.59] | 0.044 | 0.50 |
| PCA-JS (control) | k = 128 | 0.35 | [+0.04,+0.58] | 0.024 | 0.44 |
| Control: sample size | held-out d/2 (n=1600) | 0.35 | [+0.03,+0.59] | 0.016 | 0.46 |
| Covariance tail beyond d/2 (held-out) | held-out (train → test) | 0.34 | [+0.02,+0.58] | 0.022 | 0.45 |
| Control: dimension | past K=256 held-out | 0.34 | [+0.00,+0.59] | 0.024 | 0.47 |
| Cross-domain AE (r = 1/2) | cross-in | 0.33 | [+0.10,+0.54] | 0.050 | 0.41 |
| ICA-JS, kurtosis-ranked subspace | k = 128 | 0.31 | [+0.04,+0.52] | 0.046 | 0.38 |
| Sparse AE, variance-based error | k = 1/32 d | 0.30 | [-0.02,+0.57] | 0.048 | 0.48 |
| ICA-JS, variance-ranked subspace | k = 128 | 0.30 | [+0.03,+0.52] | 0.050 | 0.42 |
| UMAP + 15-NN reconstruction | 15-NN, no compression | 0.30 | [+0.01,+0.56] | 0.047 | 0.46 |
| AE squared error | r = 1/2 | 0.29 | [-0.03,+0.55] | 0.073 | 0.44 |
| AE threshold r* | ε = 5% | 0.29 | [-0.03,+0.55] | 0.065 | 0.48 |
| AE cosine error (cosine-trained) | r = 1/4 | 0.28 | [-0.06,+0.54] | 0.141 | 0.47 |
| Other tail summaries | kernel-PCA tail d/2 | 0.26 | [-0.05,+0.53] | 0.060 | 0.44 |
| Sparse AE, cosine error | k = 1/32 d | 0.25 | [-0.08,+0.53] | 0.117 | 0.45 |
| AE cosine error (MSE-trained) | r = 1/4 | 0.24 | [-0.09,+0.50] | 0.141 | 0.40 |
| Sparse AE, unused dictionary share | k = 1/2 d | -0.22 | [-0.50,+0.10] | 0.129 | -0.40 |

Every reconstruction-error family points the same way, with partials at fixed frozen accuracy between 0.38 and 0.58. The unused-dictionary share of the sparse autoencoder is not a reconstruction error and runs the other way. Linear and independent-component compressors are the strongest. Nonlinear compressors (autoencoders, kernel PCA, UMAP) are no better and noisier, so the relevant structure is the linear spread of held-out variance.

<details><summary>All settings (88 rows)</summary>

| family | setting | n | ρ gain | CI | p | q | partial | Bird | City | Machine | Music | Speech |
|:--|:--|:--|--:|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| AE squared error | r = 1/64 | 89 | 0.27 | [-0.03,+0.55] | 0.052 | 0.075 | 0.46 | 0.31 | 0.24 | 0.40 | 0.09 | 0.32 |
| AE squared error | r = 1/32 | 89 | 0.27 | [-0.04,+0.54] | 0.062 | 0.075 | 0.46 | 0.34 | 0.22 | 0.42 | -0.01 | 0.36 |
| AE squared error | r = 1/16 | 89 | 0.25 | [-0.05,+0.51] | 0.078 | 0.078 | 0.45 | 0.44 | 0.18 | 0.39 | -0.08 | 0.33 |
| AE squared error | r = 1/8 | 89 | 0.29 | [-0.02,+0.53] | 0.036 | 0.073 | 0.48 | 0.52 | 0.15 | 0.37 | -0.01 | 0.37 |
| AE squared error | r = 1/4 | 89 | 0.29 | [-0.04,+0.55] | 0.033 | 0.073 | 0.46 | 0.56 | 0.13 | 0.35 | -0.01 | 0.38 |
| AE squared error | r = 1/2 | 89 | 0.29 | [-0.03,+0.55] | 0.032 | 0.073 | 0.44 | 0.56 | 0.14 | 0.36 | -0.03 | 0.41 |
| AE cosine error (MSE-trained) | r = 1/64 | 90 | 0.21 | [-0.10,+0.51] | 0.141 | 0.141 | 0.41 | 0.35 | 0.12 | 0.39 | 0.04 | 0.16 |
| AE cosine error (MSE-trained) | r = 1/32 | 90 | 0.22 | [-0.08,+0.49] | 0.128 | 0.141 | 0.43 | 0.40 | 0.10 | 0.36 | -0.05 | 0.29 |
| AE cosine error (MSE-trained) | r = 1/16 | 90 | 0.23 | [-0.06,+0.49] | 0.096 | 0.141 | 0.44 | 0.47 | 0.13 | 0.37 | -0.08 | 0.28 |
| AE cosine error (MSE-trained) | r = 1/8 | 90 | 0.23 | [-0.08,+0.48] | 0.104 | 0.141 | 0.43 | 0.50 | 0.07 | 0.30 | -0.04 | 0.30 |
| AE cosine error (MSE-trained) | r = 1/4 | 90 | 0.24 | [-0.09,+0.50] | 0.089 | 0.141 | 0.40 | 0.51 | 0.05 | 0.31 | -0.08 | 0.40 |
| AE cosine error (MSE-trained) | r = 1/2 | 90 | 0.22 | [-0.10,+0.49] | 0.106 | 0.141 | 0.37 | 0.58 | 0.07 | 0.23 | -0.17 | 0.41 |
| AE cosine error (cosine-trained) | r = 1/64 | 90 | 0.19 | [-0.12,+0.49] | 0.201 | 0.201 | 0.40 | 0.37 | 0.08 | 0.43 | 0.02 | 0.03 |
| AE cosine error (cosine-trained) | r = 1/32 | 90 | 0.19 | [-0.11,+0.48] | 0.198 | 0.201 | 0.41 | 0.39 | 0.10 | 0.41 | -0.07 | 0.11 |
| AE cosine error (cosine-trained) | r = 1/16 | 90 | 0.21 | [-0.10,+0.49] | 0.142 | 0.201 | 0.43 | 0.45 | 0.13 | 0.41 | -0.07 | 0.15 |
| AE cosine error (cosine-trained) | r = 1/8 | 90 | 0.26 | [-0.06,+0.52] | 0.070 | 0.141 | 0.47 | 0.47 | 0.17 | 0.41 | 0.02 | 0.23 |
| AE cosine error (cosine-trained) | r = 1/4 | 90 | 0.28 | [-0.06,+0.54] | 0.049 | 0.141 | 0.47 | 0.52 | 0.17 | 0.41 | 0.00 | 0.30 |
| AE cosine error (cosine-trained) | r = 1/2 | 90 | 0.27 | [-0.10,+0.56] | 0.059 | 0.141 | 0.45 | 0.53 | 0.19 | 0.30 | -0.07 | 0.38 |
| AE threshold r* | ε = 2% | 89 | 0.20 | [-0.10,+0.50] | 0.165 | 0.165 | 0.39 | 0.59 | 0.12 | 0.26 | -0.19 | 0.28 |
| AE threshold r* | ε = 5% | 89 | 0.29 | [-0.03,+0.55] | 0.028 | 0.065 | 0.48 | 0.52 | 0.19 | 0.29 | -0.01 | 0.42 |
| AE threshold r* | ε = 10% | 89 | 0.27 | [-0.01,+0.51] | 0.043 | 0.065 | 0.44 | 0.36 | 0.24 | 0.40 | -0.06 | 0.40 |
| Sparse AE, variance-based error | k = 1/64 d | 90 | 0.30 | [-0.02,+0.56] | 0.029 | 0.048 | 0.48 | 0.43 | 0.21 | 0.38 | 0.06 | 0.41 |
| Sparse AE, variance-based error | k = 1/32 d | 90 | 0.30 | [-0.02,+0.57] | 0.029 | 0.048 | 0.48 | 0.47 | 0.24 | 0.36 | 0.05 | 0.39 |
| Sparse AE, variance-based error | k = 1/16 d | 90 | 0.29 | [-0.03,+0.56] | 0.036 | 0.048 | 0.47 | 0.50 | 0.23 | 0.36 | -0.02 | 0.37 |
| Sparse AE, variance-based error | k = 1/8 d | 90 | 0.27 | [-0.05,+0.53] | 0.048 | 0.048 | 0.47 | 0.52 | 0.18 | 0.37 | -0.08 | 0.37 |
| Sparse AE, variance-based error | k = 1/4 d | 90 | 0.29 | [-0.01,+0.54] | 0.037 | 0.048 | 0.48 | 0.56 | 0.17 | 0.37 | -0.05 | 0.39 |
| Sparse AE, variance-based error | k = 1/2 d | 90 | 0.28 | [-0.02,+0.52] | 0.042 | 0.048 | 0.46 | 0.55 | 0.17 | 0.38 | -0.08 | 0.38 |
| Sparse AE, cosine error | k = 1/64 d | 90 | 0.22 | [-0.10,+0.50] | 0.116 | 0.117 | 0.42 | 0.44 | 0.09 | 0.34 | 0.02 | 0.23 |
| Sparse AE, cosine error | k = 1/32 d | 90 | 0.25 | [-0.08,+0.53] | 0.071 | 0.117 | 0.45 | 0.46 | 0.11 | 0.40 | 0.02 | 0.25 |
| Sparse AE, cosine error | k = 1/16 d | 90 | 0.23 | [-0.09,+0.51] | 0.106 | 0.117 | 0.44 | 0.48 | 0.07 | 0.36 | -0.04 | 0.27 |
| Sparse AE, cosine error | k = 1/8 d | 90 | 0.22 | [-0.09,+0.49] | 0.112 | 0.117 | 0.43 | 0.48 | 0.14 | 0.30 | -0.04 | 0.22 |
| Sparse AE, cosine error | k = 1/4 d | 90 | 0.22 | [-0.10,+0.49] | 0.117 | 0.117 | 0.42 | 0.47 | 0.11 | 0.33 | -0.08 | 0.29 |
| Sparse AE, cosine error | k = 1/2 d | 90 | 0.23 | [-0.09,+0.49] | 0.102 | 0.117 | 0.42 | 0.50 | 0.15 | 0.33 | -0.13 | 0.32 |
| Sparse AE, unused dictionary share | k = 1/2 d | 90 | -0.22 | [-0.50,+0.10] | 0.129 | 0.129 | -0.40 | -0.56 | -0.16 | -0.29 | 0.13 | -0.20 |
| Sparse AE, unused dictionary share | k = 1/16 d | 90 | -0.27 | [-0.52,+0.04] | 0.055 | 0.111 | -0.43 | -0.44 | -0.17 | -0.49 | 0.02 | -0.26 |
| PCA tail held-out (k = r*d) | r = 1/64 | 90 | 0.26 | [-0.02,+0.54] | 0.059 | 0.059 | 0.45 | 0.35 | 0.20 | 0.41 | 0.04 | 0.31 |
| PCA tail held-out (k = r*d) | r = 1/32 | 90 | 0.28 | [+0.01,+0.53] | 0.050 | 0.059 | 0.47 | 0.46 | 0.22 | 0.47 | -0.08 | 0.35 |
| PCA tail held-out (k = r*d) | r = 1/16 | 90 | 0.30 | [+0.02,+0.53] | 0.035 | 0.053 | 0.49 | 0.46 | 0.24 | 0.50 | -0.09 | 0.36 |
| PCA tail held-out (k = r*d) | r = 1/8 | 90 | 0.33 | [+0.03,+0.57] | 0.017 | 0.044 | 0.53 | 0.53 | 0.28 | 0.51 | -0.01 | 0.36 |
| PCA tail held-out (k = r*d) | r = 1/4 | 90 | 0.35 | [+0.05,+0.59] | 0.013 | 0.044 | 0.50 | 0.46 | 0.24 | 0.55 | 0.09 | 0.41 |
| PCA tail held-out (k = r*d) | r = 1/2 | 90 | 0.34 | [+0.02,+0.58] | 0.022 | 0.044 | 0.45 | 0.38 | 0.24 | 0.54 | 0.13 | 0.40 |
| PCA tail held-out (k = r*live d) | r = 1/64 | 90 | 0.25 | [-0.02,+0.52] | 0.067 | 0.067 | 0.46 | 0.45 | 0.20 | 0.31 | -0.01 | 0.33 |
| PCA tail held-out (k = r*live d) | r = 1/32 | 90 | 0.28 | [+0.01,+0.53] | 0.046 | 0.055 | 0.48 | 0.55 | 0.19 | 0.43 | -0.13 | 0.35 |
| PCA tail held-out (k = r*live d) | r = 1/16 | 90 | 0.30 | [+0.03,+0.53] | 0.026 | 0.040 | 0.51 | 0.56 | 0.24 | 0.47 | -0.13 | 0.36 |
| PCA tail held-out (k = r*live d) | r = 1/8 | 90 | 0.35 | [+0.05,+0.58] | 0.008 | 0.027 | 0.56 | 0.64 | 0.27 | 0.50 | -0.02 | 0.38 |
| PCA tail held-out (k = r*live d) | r = 1/4 | 90 | 0.37 | [+0.07,+0.60] | 0.009 | 0.027 | 0.54 | 0.63 | 0.22 | 0.49 | 0.05 | 0.46 |
| PCA tail held-out (k = r*live d) | r = 1/2 | 90 | 0.34 | [+0.00,+0.58] | 0.022 | 0.040 | 0.48 | 0.51 | 0.21 | 0.43 | 0.13 | 0.41 |
| PCA threshold r* | ε = 2% | 90 | 0.36 | [+0.04,+0.59] | 0.011 | 0.012 | 0.51 | 0.46 | 0.27 | 0.54 | 0.06 | 0.45 |
| PCA threshold r* | ε = 5% | 90 | 0.38 | [+0.09,+0.60] | 0.004 | 0.012 | 0.54 | 0.52 | 0.31 | 0.54 | 0.07 | 0.45 |
| PCA threshold r* | ε = 10% | 90 | 0.33 | [+0.04,+0.56] | 0.012 | 0.012 | 0.51 | 0.47 | 0.31 | 0.49 | -0.02 | 0.40 |
| variance-ranked ICA tail | r = 1/64 | 90 | 0.16 | [-0.10,+0.42] | 0.259 | 0.259 | 0.33 | 0.44 | -0.01 | 0.23 | 0.07 | 0.09 |
| variance-ranked ICA tail | r = 1/32 | 90 | 0.25 | [-0.05,+0.53] | 0.076 | 0.091 | 0.45 | 0.49 | 0.15 | 0.25 | 0.04 | 0.33 |
| variance-ranked ICA tail | r = 1/16 | 90 | 0.29 | [+0.00,+0.54] | 0.036 | 0.054 | 0.51 | 0.60 | 0.22 | 0.32 | -0.04 | 0.36 |
| variance-ranked ICA tail | r = 1/8 | 90 | 0.32 | [+0.04,+0.55] | 0.020 | 0.040 | 0.54 | 0.62 | 0.29 | 0.36 | -0.07 | 0.38 |
| variance-ranked ICA tail | r = 1/4 | 90 | 0.35 | [+0.04,+0.59] | 0.011 | 0.040 | 0.55 | 0.65 | 0.24 | 0.43 | 0.02 | 0.43 |
| variance-ranked ICA tail | r = 1/2 | 90 | 0.34 | [+0.02,+0.58] | 0.018 | 0.040 | 0.49 | 0.51 | 0.22 | 0.42 | 0.11 | 0.42 |
| K-ICA (kurtosis-ranked ICA tail) | r = 1/64 | 90 | 0.29 | [+0.07,+0.48] | 0.021 | 0.021 | 0.41 | 0.40 | 0.12 | 0.47 | 0.11 | 0.33 |
| K-ICA (kurtosis-ranked ICA tail) | r = 1/32 | 90 | 0.31 | [+0.08,+0.52] | 0.012 | 0.014 | 0.47 | 0.42 | 0.24 | 0.44 | 0.06 | 0.39 |
| K-ICA (kurtosis-ranked ICA tail) | r = 1/16 | 90 | 0.38 | [+0.13,+0.59] | 0.002 | 0.006 | 0.54 | 0.53 | 0.36 | 0.60 | -0.05 | 0.47 |
| K-ICA (kurtosis-ranked ICA tail) | r = 1/8 | 90 | 0.38 | [+0.11,+0.58] | 0.003 | 0.006 | 0.57 | 0.64 | 0.37 | 0.54 | -0.14 | 0.48 |
| K-ICA (kurtosis-ranked ICA tail) | r = 1/4 | 90 | 0.41 | [+0.12,+0.62] | 0.001 | 0.006 | 0.58 | 0.65 | 0.37 | 0.57 | -0.02 | 0.47 |
| K-ICA (kurtosis-ranked ICA tail) | r = 1/2 | 90 | 0.36 | [+0.05,+0.61] | 0.010 | 0.014 | 0.52 | 0.56 | 0.29 | 0.45 | 0.08 | 0.44 |
| UMAP + 15-NN reconstruction | k = 1/64 d | 90 | 0.27 | [-0.01,+0.54] | 0.047 | 0.047 | 0.44 | 0.43 | 0.14 | 0.27 | 0.12 | 0.40 |
| UMAP + 15-NN reconstruction | k = 1/32 d | 90 | 0.27 | [-0.02,+0.54] | 0.047 | 0.047 | 0.44 | 0.42 | 0.15 | 0.27 | 0.12 | 0.40 |
| UMAP + 15-NN reconstruction | k = 1/16 d | 90 | 0.27 | [-0.01,+0.54] | 0.047 | 0.047 | 0.44 | 0.43 | 0.14 | 0.27 | 0.12 | 0.40 |
| UMAP + 15-NN reconstruction | k = 1/8 d | 90 | 0.27 | [-0.02,+0.54] | 0.047 | 0.047 | 0.44 | 0.42 | 0.15 | 0.27 | 0.12 | 0.40 |
| UMAP + 15-NN reconstruction | k = 1/4 d | 90 | 0.27 | [-0.01,+0.54] | 0.047 | 0.047 | 0.44 | 0.43 | 0.14 | 0.27 | 0.12 | 0.40 |
| UMAP + 15-NN reconstruction | k = 1/2 d | 90 | 0.27 | [-0.01,+0.54] | 0.046 | 0.047 | 0.44 | 0.43 | 0.15 | 0.27 | 0.12 | 0.40 |
| UMAP + 15-NN reconstruction | 15-NN, no compression | 90 | 0.30 | [+0.01,+0.56] | 0.028 | 0.047 | 0.46 | 0.45 | 0.22 | 0.30 | 0.11 | 0.41 |
| Other tail summaries | kernel-PCA tail d/2 | 90 | 0.26 | [-0.05,+0.53] | 0.045 | 0.060 | 0.44 | 0.50 | 0.20 | 0.32 | -0.00 | 0.30 |
| Other tail summaries | kernel-PCA tail d/8 | 90 | 0.24 | [-0.07,+0.52] | 0.060 | 0.060 | 0.44 | 0.47 | 0.18 | 0.32 | 0.03 | 0.21 |
| Covariance tail beyond d/2 (held-out) | held-out (train → test) | 90 | 0.34 | [+0.02,+0.58] | 0.022 | 0.022 | 0.45 | 0.38 | 0.24 | 0.54 | 0.13 | 0.40 |
| Control: dimension | past K=128 held-out | 90 | 0.32 | [+0.01,+0.57] | 0.024 | 0.024 | 0.47 | 0.54 | 0.23 | 0.35 | -0.03 | 0.50 |
| Control: dimension | past K=256 held-out | 90 | 0.34 | [+0.00,+0.59] | 0.017 | 0.024 | 0.47 | 0.56 | 0.22 | 0.35 | 0.05 | 0.51 |
| Control: dimension | dim-matched 512 held-out | 90 | 0.34 | [+0.01,+0.58] | 0.016 | 0.024 | 0.48 | 0.57 | 0.22 | 0.35 | 0.01 | 0.53 |
| Control: sample size | held-out d/2 (n=1600) | 90 | 0.35 | [+0.03,+0.59] | 0.016 | 0.016 | 0.46 | 0.35 | 0.29 | 0.54 | 0.14 | 0.43 |
| Cross-domain AE (r = 1/2) | in-domain | 90 | 0.29 | [-0.03,+0.55] | 0.030 | 0.051 | 0.43 | 0.56 | 0.16 | 0.36 | -0.03 | 0.41 |
| Cross-domain AE (r = 1/2) | cross-in | 90 | 0.33 | [+0.10,+0.54] | 0.019 | 0.050 | 0.41 | 0.43 | 0.23 | 0.31 | -0.19 | 0.87 |
| Cross-domain AE (r = 1/2) | cross-out | 90 | 0.32 | [+0.05,+0.56] | 0.020 | 0.050 | 0.38 | 0.36 | 0.24 | 0.38 | 0.17 | 0.44 |
| Cross-domain AE (r = 1/2) | specialisation in | 90 | -0.11 | [-0.35,+0.15] | 0.453 | 0.567 | -0.14 | -0.29 | -0.12 | -0.25 | 0.15 | -0.02 |
| Cross-domain AE (r = 1/2) | specialisation out | 90 | -0.07 | [-0.27,+0.18] | 0.605 | 0.605 | -0.15 | -0.21 | 0.03 | -0.13 | 0.22 | -0.25 |
| ICA-JS, kurtosis-ranked subspace | k = 64 | 90 | 0.27 | [+0.03,+0.47] | 0.048 | 0.048 | 0.35 | 0.63 | 0.29 | 0.20 | -0.28 | 0.52 |
| ICA-JS, kurtosis-ranked subspace | k = 128 | 90 | 0.31 | [+0.04,+0.52] | 0.023 | 0.046 | 0.38 | 0.63 | 0.30 | 0.17 | -0.15 | 0.57 |
| ICA-JS, variance-ranked subspace | k = 64 | 90 | 0.26 | [+0.01,+0.48] | 0.050 | 0.050 | 0.41 | 0.64 | 0.21 | 0.22 | -0.24 | 0.47 |
| ICA-JS, variance-ranked subspace | k = 128 | 90 | 0.30 | [+0.03,+0.52] | 0.029 | 0.050 | 0.42 | 0.67 | 0.30 | 0.18 | -0.10 | 0.44 |
| PCA-JS (control) | k = 64 | 90 | 0.28 | [+0.01,+0.50] | 0.035 | 0.035 | 0.41 | 0.61 | 0.27 | 0.30 | -0.12 | 0.35 |
| PCA-JS (control) | k = 128 | 90 | 0.35 | [+0.04,+0.58] | 0.012 | 0.024 | 0.44 | 0.68 | 0.29 | 0.28 | 0.02 | 0.48 |

</details>

### E.5 Eigenvalue spectrum, held-out evaluation and the ICA–PCA relation

Global spectrum summaries on a fixed random 70% of each domain's clips, with no held-out step:

| family | setting | ρ gain | CI low | CI high | p | ρ frozen | ρ fine-tuned |
|:--|:--|--:|--:|--:|--:|--:|--:|
| Global spectrum | participation ratio | 0.19 | -0.10 | 0.47 | 0.201 | 0.30 | 0.48 |
| Global spectrum | participation ratio / d | 0.22 | -0.05 | 0.49 | 0.129 | 0.23 | 0.45 |
| Global spectrum | spectral entropy | 0.26 | -0.01 | 0.53 | 0.072 | 0.29 | 0.56 |
| Global spectrum | entropy / log d | 0.29 | 0.02 | 0.54 | 0.044 | 0.27 | 0.56 |
| Global spectrum | exp(entropy) / d | 0.28 | 0.01 | 0.53 | 0.055 | 0.26 | 0.54 |
| Global spectrum | stable rank | 0.20 | -0.10 | 0.48 | 0.170 | 0.27 | 0.45 |
| Global spectrum | stable rank / d | 0.20 | -0.08 | 0.47 | 0.173 | 0.22 | 0.42 |
| Global spectrum | power-law alpha (ranks 2 to d/2) | -0.33 | -0.58 | -0.04 | 0.028 | -0.11 | -0.43 |
| Global spectrum | effective rank | 0.26 | -0.01 | 0.53 | 0.072 | 0.29 | 0.56 |
| Other tail summaries | PCA tail d/2, in-sample | 0.30 | -0.00 | 0.55 | 0.046 | 0.18 | 0.45 |
| Other tail summaries | rank-weighted tail | 0.30 | 0.01 | 0.55 | 0.040 | 0.27 | 0.57 |
| Other tail summaries | Gini of eigenvalues | -0.30 | -0.55 | -0.01 | 0.037 | -0.26 | -0.57 |
| Other tail summaries | elbow position | 0.24 | -0.02 | 0.49 | 0.092 | 0.27 | 0.55 |
| Other tail summaries | tail beyond elbow | 0.35 | 0.05 | 0.58 | 0.015 | 0.21 | 0.54 |

Encoders whose eigenvalues decay more slowly gain more, and the in-sample PCA tail carries the same signal. Measuring the tail on clips the subspace was not fitted to sharpens it (held-out PCA tail at k = d/4 0.37, PCA r* 0.38), because a held-out clip shows how much variation the leading training directions fail to anticipate.

K-ICA and PCA r* describe the same structure.
- Of the 50 most kurtotic independent components, 98% place most of their energy in the top 50 principal components (median PC index 5).
- At k = d/4 the kurtosis-ranked ICA subspace and the PCA subspace overlap by 0.70 (median over pairs; median principal-angle cosine 0.93).
- The two measures rank models within a domain at 0.94 to 0.97.
- Kurtosis ranking adds a little over ranking ICA components by variance (0.41 against 0.35). It selects the sparse, structured directions inside the principal core.

### E.6 Autoencoders: depth and decoder retraining

One compression ratio (k = d/4), three seeds per fit, depth L = number of linear encoder layers, decoder mirrored. Joint = encoder and decoder trained together; retrained = a new decoder trained on the frozen encoder; linear = ridge read-out of the frozen code. BH over the four primaries.

| decoder | depth | primary | ρ gain | CI | p | partial | frozen | Bird | City | Machine | Music | Speech | q (4 primaries) |
|:--|:--|:--|--:|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| jointly trained | 1 | yes | 0.283 | [-0.03,+0.53] | 0.049 | 0.478 | 0.303 | 0.560 | 0.158 | 0.311 | 0.068 | 0.319 | 0.049 |
| jointly trained | 2 | no | 0.287 | [-0.04,+0.54] | 0.034 | 0.452 | 0.253 | 0.558 | 0.152 | 0.352 | -0.006 | 0.381 |  |
| jointly trained | 3 | yes | 0.284 | [-0.04,+0.55] | 0.033 | 0.427 | 0.217 | 0.509 | 0.224 | 0.317 | -0.071 | 0.443 | 0.049 |
| jointly trained | 4 | yes | 0.272 | [-0.03,+0.54] | 0.044 | 0.426 | 0.238 | 0.490 | 0.179 | 0.325 | -0.105 | 0.474 | 0.049 |
| linear (ridge) on frozen encoder | 1 | no | 0.292 | [-0.02,+0.54] | 0.044 | 0.489 | 0.303 | 0.564 | 0.179 | 0.313 | 0.068 | 0.337 |  |
| linear (ridge) on frozen encoder | 2 | no | 0.316 | [-0.01,+0.57] | 0.020 | 0.481 | 0.247 | 0.606 | 0.201 | 0.352 | -0.005 | 0.426 |  |
| linear (ridge) on frozen encoder | 3 | no | 0.312 | [+0.01,+0.57] | 0.016 | 0.458 | 0.217 | 0.538 | 0.245 | 0.321 | -0.084 | 0.540 |  |
| linear (ridge) on frozen encoder | 4 | no | 0.280 | [-0.02,+0.54] | 0.040 | 0.437 | 0.242 | 0.554 | 0.232 | 0.265 | -0.136 | 0.486 |  |
| retrained minus joint | 1 | no | -0.100 | [-0.30,+0.10] | 0.442 | -0.207 | -0.196 | -0.383 | 0.053 | -0.185 | 0.218 | -0.203 |  |
| retrained minus joint | 2 | no | -0.048 | [-0.31,+0.22] | 0.705 | -0.064 | -0.022 | -0.259 | -0.059 | 0.226 | 0.008 | -0.156 |  |
| retrained minus joint | 3 | no | -0.229 | [-0.47,+0.08] | 0.091 | -0.245 | 0.018 | -0.315 | -0.125 | -0.249 | 0.061 | -0.517 |  |
| retrained minus joint | 4 | no | -0.180 | [-0.45,+0.09] | 0.168 | -0.310 | -0.219 | -0.401 | 0.067 | -0.298 | 0.171 | -0.439 |  |
| retrained on frozen encoder | 1 | no | 0.288 | [-0.03,+0.53] | 0.046 | 0.483 | 0.302 | 0.560 | 0.179 | 0.313 | 0.068 | 0.319 |  |
| retrained on frozen encoder | 2 | yes | 0.306 | [-0.02,+0.56] | 0.023 | 0.469 | 0.246 | 0.564 | 0.189 | 0.375 | 0.020 | 0.381 | 0.049 |
| retrained on frozen encoder | 3 | no | 0.291 | [-0.03,+0.55] | 0.029 | 0.443 | 0.231 | 0.531 | 0.222 | 0.317 | -0.077 | 0.463 |  |
| retrained on frozen encoder | 4 | no | 0.288 | [-0.02,+0.55] | 0.031 | 0.447 | 0.244 | 0.486 | 0.179 | 0.329 | -0.037 | 0.484 |  |

Deeper autoencoders reconstruct worse, but they order the 90 pairs nearly the same way (Spearman between depths 0.85 to 0.96) and predict gain at 0.27 to 0.32 whatever the decoder. A linear read-out of the code does as well as the nonlinear decoder. Every depth stays below K-ICA and PCA r*.

### E.7 Mechanism checks

Class-conditional K-ICA subtracts each clip's class training centroid before the fit (labels used; a diagnostic, not a predictor). Head Fisher spectrum = empirical Fisher of the frozen linear-softmax head on test clips. Nuisance ratio = between-recording-within-class over between-class variance. BH over the three primaries.

| measure | primary | ρ gain | CI | p | partial | frozen | q |
|:--|:--|--:|:--|--:|--:|--:|--:|
| class-conditional K-ICA | yes | 0.39 | [+0.10,+0.60] | 0.004 | 0.59 | 0.29 | 0.012 |
| head Fisher effective rank / n | yes | 0.25 | [-0.04,+0.52] | 0.044 | 0.22 | -0.12 | 0.067 |
| nuisance ratio (between recording / between class) | yes | 0.10 | [-0.25,+0.37] | 0.500 | -0.13 | -0.46 | 0.500 |
| class-conditional variance-ranked ICA tail, d/4 | no | 0.33 | [+0.03,+0.57] | 0.020 | 0.56 | 0.33 |  |
| class-conditional PCA tail, d/4 | no | 0.33 | [+0.03,+0.57] | 0.026 | 0.50 | 0.26 |  |
| head Fisher trace outside top K | no | 0.30 | [+0.01,+0.53] | 0.011 | 0.26 | -0.15 |  |
| head Fisher trace | no | 0.04 | [-0.26,+0.32] | 0.797 | -0.15 | -0.38 |  |
| between-recording share | no | -0.12 | [-0.36,+0.14] | 0.321 | -0.10 | 0.06 |  |
| between-class share | no | -0.09 | [-0.36,+0.23] | 0.516 | 0.10 | 0.41 |  |
| within-recording share | no | 0.16 | [-0.12,+0.39] | 0.247 | 0.04 | -0.29 |  |
| K-ICA (reference) | no | 0.41 | [+0.12,+0.62] | 0.001 | 0.58 | 0.23 |  |

- The class-conditional K-ICA ranks models as the pooled K-ICA does (0.95 to 1.0 per domain) and keeps its association with gain (0.39, partial 0.59). The signal lives in within-class variation.
- The head Fisher spectrum points the same way, weakly. The Fisher of the encoder parameters, which adaptation changes, is not computed.
- How much of the embedding is spent on recording identity tracks frozen accuracy (−0.46) and does not predict gain.

### E.8 Class separation and divergence

Gaussian class divergence (Ledoit–Wolf class Gaussians in the top 64 or 32 training PCs) against gain, frozen and fine-tuned accuracy:

| measure | outcome | rho | ci | p | partial | Bird | City | Machine | Music | Speech |
|:--|:--|--:|:--|--:|--:|--:|--:|--:|--:|--:|
| kl_sym_64 | gain | -0.01 | [-0.25,+0.27] | 0.967 | 0.13 | 0.18 | -0.24 | 0.23 | -0.03 | -0.17 |
| kl_sym_64 | frozen | 0.27 | [+0.08,+0.43] | 0.042 |  | 0.69 | 0.04 | -0.23 | 0.72 | 0.12 |
| kl_sym_64 | fine-tuned | 0.26 | [-0.01,+0.50] | 0.063 |  | 0.48 | -0.07 | 0.11 | 0.75 | 0.01 |
| kl_sym_32 | gain | -0.04 | [-0.26,+0.22] | 0.769 | 0.09 | 0.15 | -0.32 | 0.26 | -0.10 | -0.19 |
| kl_sym_32 | frozen | 0.27 | [+0.06,+0.43] | 0.050 |  | 0.65 | 0.15 | -0.33 | 0.74 | 0.12 |
| kl_sym_32 | fine-tuned | 0.23 | [-0.02,+0.49] | 0.100 |  | 0.43 | 0.01 | -0.01 | 0.73 | 0.00 |
| qda_acc_64 | gain | -0.15 | [-0.43,+0.22] | 0.282 | 0.23 | 0.32 | -0.38 | -0.05 | -0.30 | -0.36 |
| qda_acc_64 | frozen | 0.71 | [+0.54,+0.81] | 0.000 |  | 0.84 | 0.84 | 0.26 | 0.89 | 0.71 |
| qda_acc_64 | fine-tuned | 0.58 | [+0.34,+0.73] | 0.000 |  | 0.66 | 0.73 | 0.18 | 0.85 | 0.48 |

Divergence-family sweep (three spaces fitted on one half of the training recordings and evaluated on the other; Hellinger, Rényi α = 0.25 and 0.5, sliced Wasserstein-2; four aggregations; class-balanced, 3 seeds), 42 variants, BH over all 42:

| space | measure | rho | ci | p | partial | frozen | music | seed_stability | q (42 tests) |
|:--|:--|--:|:--|--:|--:|--:|--:|--:|--:|
| pca64 | sw2_minpair | -0.29 | [-0.49,-0.05] | 0.024 | -0.09 | 0.51 | -0.51 | 0.47 | 0.272 |
| pca16 | hell_ovr_wmean | -0.27 | [-0.49,-0.01] | 0.031 | -0.04 | 0.56 | -0.20 | 0.77 | 0.272 |
| pca16 | hell_ovr_umean | -0.28 | [-0.50,-0.01] | 0.034 | -0.04 | 0.57 | -0.18 | 0.77 | 0.272 |
| pca16 | hell_umean | -0.27 | [-0.50,+0.03] | 0.046 | -0.01 | 0.62 | -0.25 | 0.77 | 0.272 |
| pca16 | sw2_minpair | -0.26 | [-0.49,+0.03] | 0.058 | -0.04 | 0.54 | -0.31 | 0.63 | 0.272 |
| pca16 | hell_wmean | -0.25 | [-0.48,+0.06] | 0.061 | 0.02 | 0.60 | -0.25 | 0.76 | 0.272 |
| lda20 | hell_ovr_wmean | -0.24 | [-0.38,-0.03] | 0.065 | 0.07 | 0.67 | -0.38 | 0.79 | 0.272 |
| pca64 | ren0.5_minpair | -0.23 | [-0.47,+0.06] | 0.089 | 0.07 | 0.66 | -0.07 | 0.79 | 0.272 |
| lda20 | hell_ovr_umean | -0.22 | [-0.37,+0.01] | 0.096 | 0.10 | 0.67 | -0.36 | 0.79 | 0.272 |
| pca16 | sw2_wmean | -0.22 | [-0.43,+0.01] | 0.098 | 0.01 | 0.52 | -0.19 | 0.72 | 0.272 |
| lda20 | hell_wmean | -0.22 | [-0.41,+0.05] | 0.101 | 0.07 | 0.63 | -0.42 | 0.83 | 0.272 |
| lda20 | sw2_umean | -0.21 | [-0.38,+0.04] | 0.106 | 0.12 | 0.68 | -0.42 | 0.79 | 0.272 |
| pca64 | ren0.25_minpair | -0.22 | [-0.46,+0.08] | 0.108 | 0.09 | 0.65 | -0.07 | 0.78 | 0.272 |
| lda20 | hell_umean | -0.21 | [-0.41,+0.05] | 0.109 | 0.08 | 0.63 | -0.42 | 0.84 | 0.272 |
| pca64 | hell_umean | -0.21 | [-0.41,+0.04] | 0.117 | 0.07 | 0.60 | -0.14 | 0.81 | 0.272 |
| pca16 | hell_minpair | -0.22 | [-0.47,+0.10] | 0.124 | 0.06 | 0.61 | -0.13 | 0.63 | 0.272 |
| lda20 | sw2_minpair | -0.21 | [-0.46,+0.10] | 0.125 | 0.02 | 0.53 | -0.39 | 0.57 | 0.272 |
| pca64 | hell_wmean | -0.20 | [-0.41,+0.04] | 0.132 | 0.07 | 0.59 | -0.14 | 0.81 | 0.272 |
| pca16 | sw2_umean | -0.20 | [-0.43,+0.04] | 0.135 | 0.03 | 0.51 | -0.19 | 0.75 | 0.272 |
| lda20 | sw2_wmean | -0.20 | [-0.40,+0.09] | 0.136 | 0.12 | 0.66 | -0.41 | 0.78 | 0.272 |
| lda20 | ren0.5_umean | -0.18 | [-0.35,+0.05] | 0.144 | 0.09 | 0.59 | -0.40 | 0.81 | 0.272 |
| lda20 | ren0.25_umean | -0.18 | [-0.34,+0.05] | 0.152 | 0.08 | 0.56 | -0.39 | 0.81 | 0.272 |
| pca16 | ren0.25_minpair | -0.20 | [-0.46,+0.12] | 0.158 | 0.08 | 0.61 | -0.13 | 0.63 | 0.272 |
| pca16 | ren0.5_minpair | -0.21 | [-0.46,+0.11] | 0.159 | 0.07 | 0.61 | -0.13 | 0.63 | 0.272 |
| lda20 | ren0.5_wmean | -0.18 | [-0.35,+0.08] | 0.162 | 0.10 | 0.58 | -0.40 | 0.80 | 0.272 |
| lda20 | ren0.25_wmean | -0.17 | [-0.34,+0.07] | 0.174 | 0.10 | 0.57 | -0.39 | 0.80 | 0.281 |
| pca64 | hell_minpair | -0.18 | [-0.41,+0.11] | 0.189 | 0.13 | 0.63 | -0.07 | 0.79 | 0.294 |
| pca16 | ren0.5_wmean | -0.16 | [-0.44,+0.14] | 0.225 | 0.03 | 0.43 | -0.18 | 0.73 | 0.336 |
| pca64 | hell_ovr_umean | -0.16 | [-0.35,+0.08] | 0.240 | 0.11 | 0.56 | -0.00 | 0.80 | 0.336 |
| pca64 | hell_ovr_wmean | -0.16 | [-0.35,+0.08] | 0.242 | 0.11 | 0.56 | -0.00 | 0.79 | 0.336 |
| pca16 | ren0.5_umean | -0.15 | [-0.43,+0.15] | 0.249 | 0.04 | 0.43 | -0.18 | 0.73 | 0.336 |
| pca16 | ren0.25_wmean | -0.15 | [-0.43,+0.14] | 0.256 | 0.04 | 0.41 | -0.13 | 0.73 | 0.336 |
| pca16 | ren0.25_umean | -0.14 | [-0.42,+0.15] | 0.278 | 0.05 | 0.42 | -0.13 | 0.73 | 0.353 |
| lda20 | ren0.25_minpair | -0.13 | [-0.35,+0.14] | 0.310 | 0.17 | 0.59 | -0.38 | 0.74 | 0.383 |
| lda20 | ren0.5_minpair | -0.13 | [-0.35,+0.14] | 0.326 | 0.17 | 0.60 | -0.38 | 0.74 | 0.391 |
| lda20 | hell_minpair | -0.11 | [-0.33,+0.17] | 0.387 | 0.18 | 0.57 | -0.38 | 0.74 | 0.451 |
| pca64 | ren0.5_wmean | -0.07 | [-0.34,+0.24] | 0.594 | 0.11 | 0.37 | 0.03 | 0.81 | 0.675 |
| pca64 | ren0.5_umean | -0.06 | [-0.34,+0.25] | 0.623 | 0.12 | 0.38 | 0.03 | 0.81 | 0.681 |
| pca64 | sw2_wmean | -0.07 | [-0.25,+0.13] | 0.634 | 0.08 | 0.31 | 0.22 | 0.59 | 0.681 |
| pca64 | ren0.25_wmean | -0.06 | [-0.32,+0.24] | 0.654 | 0.12 | 0.36 | 0.03 | 0.81 | 0.681 |
| pca64 | ren0.25_umean | -0.06 | [-0.33,+0.26] | 0.664 | 0.11 | 0.36 | 0.03 | 0.82 | 0.681 |
| pca64 | sw2_umean | -0.05 | [-0.25,+0.16] | 0.695 | 0.10 | 0.31 | 0.18 | 0.62 | 0.695 |

All 42 variants correlate negatively with gain (−0.05 to −0.29), none survives correction, and at fixed frozen accuracy they lie between −0.09 and 0.18. They track frozen accuracy at 0.31 to 0.68.

Cross-domain divergence between each target domain's embeddings and an equal mixture of the other four domains, per model:

| measure | primary | n | rho | ci | p | partial | frozen | Bird | Music | Speech | Machine | City | q_BH |
|:--|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| js_gauss_k16 | yes | 90 | 0.02 | [-0.18,+0.21] | 0.884 | 0.16 | 0.27 | 0.30 | -0.10 | -0.35 | 0.44 | -0.19 | 0.884 |
| js_clf | yes | 90 | -0.03 | [-0.25,+0.19] | 0.803 | 0.11 | 0.31 | 0.11 | -0.51 | 0.02 | 0.46 | -0.25 | 0.884 |
| js_gauss_k64 | no | 90 | 0.06 | [-0.13,+0.24] | 0.644 | 0.19 | 0.26 | 0.36 | 0.03 | -0.44 | 0.37 | -0.21 |  |

### E.9 Data-level separability

A fixed 168-dimensional log-mel and MFCC representation of the raw audio, model-free, one value per domain:

| domain | K | n_test | chance-corrected bal. acc. | macro AUC | Bhattacharyya distance | RBF MMD² |
|:--|:--|:--|--:|--:|--:|--:|
| bird | 50 | 1499 | 0.225 | 0.809 | 19.497 | 0.108 |
| music | 8 | 800 | 0.266 | 0.747 | 6.035 | 0.115 |
| speech | 240 | 1439 | 0.961 | 0.998 | 137.876 | 0.613 |
| machine | 2 | 600 | -0.280 | 0.466 | 15.191 | -0.011 |
| city | 10 | 873 | 0.595 | 0.909 | 23.696 | 0.252 |

Per model, Spearman across the five domains between data separability and gain, averaged over the 18 models:

| measure | primary | outcome | mean_rho | ci | n_pos | n_neg | task_rho | exact_p | q_BH_primary |
|:--|--:|:--|--:|:--|--:|--:|--:|--:|--:|
| ba_cc | yes | gain | 0.24 | [-0.01,+0.48] | 13 | 5 | 0.60 | 0.35 | 0.350 |
| ba_cc | yes | gain_norm | 0.45 | [+0.18,+0.69] | 14 | 3 | 0.70 | 0.23 | 0.350 |
| ba_cc | yes | frozen | 0.77 | [+0.70,+0.83] | 18 | 0 | 0.70 | 0.23 | 0.350 |
| ba_cc | yes | final | 0.76 | [+0.72,+0.81] | 18 | 0 | 0.70 | 0.23 | 0.350 |
| auc_macro | yes | gain | 0.34 | [+0.09,+0.57] | 14 | 4 | 0.80 | 0.13 | 0.350 |
| auc_macro | yes | gain_norm | 0.52 | [+0.24,+0.76] | 14 | 4 | 0.90 | 0.08 | 0.350 |
| auc_macro | yes | frozen | 0.63 | [+0.58,+0.68] | 18 | 0 | 0.60 | 0.35 | 0.350 |
| auc_macro | yes | final | 0.66 | [+0.63,+0.69] | 18 | 0 | 0.60 | 0.35 | 0.350 |
| f1_macro | no | gain | 0.13 | [-0.09,+0.35] | 9 | 6 | 0.60 | 0.35 |  |
| f1_macro | no | gain_norm | 0.37 | [+0.13,+0.58] | 14 | 3 | 0.70 | 0.23 |  |
| f1_macro | no | frozen | 0.94 | [+0.91,+0.98] | 18 | 0 | 1.00 | 0.02 |  |
| f1_macro | no | final | 0.94 | [+0.91,+0.97] | 18 | 0 | 1.00 | 0.02 |  |
| brier_skill | no | gain | 0.34 | [+0.09,+0.57] | 14 | 4 | 0.80 | 0.13 |  |
| brier_skill | no | gain_norm | 0.52 | [+0.24,+0.76] | 14 | 4 | 0.90 | 0.08 |  |
| brier_skill | no | frozen | 0.63 | [+0.58,+0.68] | 18 | 0 | 0.60 | 0.35 |  |
| brier_skill | no | final | 0.66 | [+0.63,+0.69] | 18 | 0 | 0.60 | 0.35 |  |
| nll_skill | no | gain | 0.34 | [+0.09,+0.57] | 14 | 4 | 0.80 | 0.13 |  |
| nll_skill | no | gain_norm | 0.52 | [+0.24,+0.76] | 14 | 4 | 0.90 | 0.08 |  |
| nll_skill | no | frozen | 0.63 | [+0.58,+0.68] | 18 | 0 | 0.60 | 0.35 |  |
| nll_skill | no | final | 0.66 | [+0.63,+0.69] | 18 | 0 | 0.60 | 0.35 |  |
| ece | no | gain | -0.09 | [-0.34,+0.17] | 7 | 8 | -0.20 | 0.78 |  |
| ece | no | gain_norm | -0.30 | [-0.52,-0.06] | 4 | 14 | -0.40 | 0.52 |  |
| ece | no | frozen | -0.61 | [-0.69,-0.53] | 0 | 18 | -0.50 | 0.45 |  |
| ece | no | final | -0.58 | [-0.66,-0.51] | 0 | 18 | -0.50 | 0.45 |  |
| fisher_per_dim | no | gain | -0.02 | [-0.17,+0.13] | 8 | 8 | 0.30 | 0.68 |  |
| fisher_per_dim | no | gain_norm | 0.10 | [-0.07,+0.26] | 9 | 5 | 0.40 | 0.52 |  |
| fisher_per_dim | no | frozen | 0.44 | [+0.33,+0.54] | 17 | 1 | 0.60 | 0.35 |  |
| fisher_per_dim | no | final | 0.46 | [+0.37,+0.54] | 18 | 0 | 0.60 | 0.35 |  |
| silhouette | no | gain | -0.27 | [-0.46,-0.07] | 5 | 12 | -0.30 | 0.68 |  |
| silhouette | no | gain_norm | -0.12 | [-0.27,+0.05] | 3 | 13 | -0.10 | 0.95 |  |
| silhouette | no | frozen | 0.42 | [+0.33,+0.49] | 17 | 1 | 0.50 | 0.45 |  |
| silhouette | no | final | 0.39 | [+0.31,+0.44] | 17 | 1 | 0.50 | 0.45 |  |
| bhatt_wmean | no | gain | 0.33 | [+0.12,+0.53] | 14 | 4 | 0.90 | 0.08 |  |
| bhatt_wmean | no | gain_norm | 0.51 | [+0.25,+0.74] | 14 | 4 | 1.00 | 0.02 |  |
| bhatt_wmean | no | frozen | 0.66 | [+0.63,+0.68] | 18 | 0 | 0.70 | 0.23 |  |
| bhatt_wmean | no | final | 0.69 | [+0.65,+0.74] | 18 | 0 | 0.70 | 0.23 |  |
| bhatt_bayes_bound | no | gain | -0.07 | [-0.21,+0.08] | 6 | 12 | -0.50 | 0.45 |  |
| bhatt_bayes_bound | no | gain_norm | -0.28 | [-0.48,-0.06] | 4 | 14 | -0.70 | 0.23 |  |
| bhatt_bayes_bound | no | frozen | -0.68 | [-0.76,-0.59] | 0 | 18 | -0.80 | 0.13 |  |
| bhatt_bayes_bound | no | final | -0.70 | [-0.77,-0.63] | 0 | 18 | -0.80 | 0.13 |  |
| mmd2_wmean | no | gain | 0.24 | [-0.01,+0.48] | 13 | 5 | 0.60 | 0.35 |  |
| mmd2_wmean | no | gain_norm | 0.45 | [+0.18,+0.69] | 14 | 3 | 0.70 | 0.23 |  |
| mmd2_wmean | no | frozen | 0.77 | [+0.70,+0.83] | 18 | 0 | 0.70 | 0.23 |  |
| mmd2_wmean | no | final | 0.76 | [+0.72,+0.81] | 18 | 0 | 0.70 | 0.23 |  |
| mi_ross_lda_norm | no | gain | 0.09 | [-0.17,+0.34] | 8 | 7 | 0.20 | 0.78 |  |
| mi_ross_lda_norm | no | gain_norm | 0.30 | [+0.06,+0.52] | 14 | 4 | 0.40 | 0.52 |  |
| mi_ross_lda_norm | no | frozen | 0.61 | [+0.53,+0.69] | 18 | 0 | 0.50 | 0.45 |  |
| mi_ross_lda_norm | no | final | 0.58 | [+0.51,+0.66] | 18 | 0 | 0.50 | 0.45 |  |

With five domains the across-domain question has almost no power, and whether domains with better-separated classes gain more is not established.

## F. Music

Music is the one domain where neither primary measure predicts gain (K-ICA −0.02, PCA r* 0.07; every compressibility variant between −0.28 and 0.13). This section collects every test of why.

### F.1 Gain in music

Gain barely varies across models in music. Mean gain is 0.4 points and the between-model SD is 2.6 points, the smallest of the five domains (§E.1). At fixed frozen accuracy both primaries turn positive (K-ICA 0.41 [−0.22, 0.78], PCA r* 0.49 [−0.09, 0.82]), the same sign and similar size as in the other domains, without reaching significance (§E.2).

### F.2 Sample size

Every domain subsampled to 1,800 training and 600 test clips, several subsample seeds:

| domain | measure | n train | ρ full size | ρ matched | CI matched | range over subsample seeds | rank reliability over subsamples | rank agreement full vs matched |
|:--|:--|:--|--:|--:|:--|:--|--:|--:|
| bird | K-ICA | 1800 | 0.65 | 0.65 | [+0.26,+0.89] | +0.64..+0.68 | 0.99 | 0.98 |
| bird | PCA tail, d/4 | 1800 | 0.63 | 0.64 | [+0.27,+0.87] | +0.60..+0.67 | 0.99 | 0.99 |
| bird | PCA r* | 1800 | 0.52 | 0.55 | [+0.10,+0.82] | +0.51..+0.56 | 0.99 | 1.00 |
| city | K-ICA | 1800 | 0.37 | 0.26 | [-0.30,+0.73] | +0.26..+0.27 | 1.00 | 0.94 |
| city | PCA tail, d/4 | 1800 | 0.22 | 0.22 | [-0.36,+0.69] | +0.22..+0.27 | 0.99 | 0.99 |
| city | PCA r* | 1800 | 0.31 | 0.27 | [-0.34,+0.72] | +0.27..+0.33 | 1.00 | 1.00 |
| machine | K-ICA | 1800 | 0.57 | 0.57 | [+0.08,+0.85] | +0.57..+0.57 | 1.00 | 1.00 |
| machine | PCA tail, d/4 | 1800 | 0.49 | 0.49 | [-0.05,+0.81] | +0.49..+0.49 | 1.00 | 1.00 |
| machine | PCA r* | 1800 | 0.54 | 0.54 | [+0.04,+0.83] | +0.54..+0.54 | 1.00 | 1.00 |
| music | K-ICA | 1800 | -0.02 | -0.14 | [-0.56,+0.31] | -0.15..-0.10 | 0.96 | 0.94 |
| music | PCA tail, d/4 | 1800 | 0.05 | 0.05 | [-0.49,+0.56] | +0.03..+0.07 | 0.98 | 0.98 |
| music | PCA r* | 1800 | 0.07 | 0.06 | [-0.47,+0.56] | +0.06..+0.07 | 1.00 | 1.00 |
| speech | K-ICA | 1800 | 0.47 | 0.45 | [+0.01,+0.76] | +0.45..+0.45 | 1.00 | 0.97 |
| speech | PCA tail, d/4 | 1800 | 0.46 | 0.47 | [-0.04,+0.81] | +0.46..+0.47 | 1.00 | 1.00 |
| speech | PCA r* | 1800 | 0.45 | 0.46 | [-0.05,+0.81] | +0.44..+0.46 | 1.00 | 0.99 |

Music stays null at matched size (−0.14) and the other domains move by at most 0.12.

### F.3 Basis

A K-ICA basis fitted on one domain's training clips and scored on another domain's test clips. Bases fitted on any domain give −0.21 to 0.14 against music gain. The music-fitted basis predicts gain in the other domains (0.31 to 0.57; bird 0.57, speech 0.46, machine 0.43). Music clips compress like any others, and it is music gain that does not follow. How specialised a model is to a domain (in-domain minus cross-domain error) does not predict gain (−0.11 and −0.07).

### F.4 Raw audio

Model-free measures on the raw-audio features (§E.9) and nearest-neighbour bounds on the same features, held-out test clips against training clips:

| domain | 1-NN Bayes-error lower bound | Bhattacharyya distance | held-out JS lower bound |
|:--|--:|--:|--:|
| bird | 0.60 | 19.5 | -0.08 |
| city | 0.30 | 23.7 | 0.31 |
| machine | 0.40 (chance 0.5) | 15.2 | -0.65 |
| music | 0.52 | 6.0 | 0.14 |
| speech | 0.015 | 138 | 0.98 |

The JS lower bound is (H(Y) − held-out cross-entropy) / H(Y) of a calibrated multinomial logistic regression; negative values mean the classifier does worse than the class prior on held-out clips (bird and machine, where test recordings or machine types are unseen). Music is not the hardest domain by the Bayes-error bound, and its genres are the least separable by Bhattacharyya distance. Among genre pairs the closest are Experimental/Instrumental (normalised JS lower bound 0.20) and Experimental/Pop (0.21), the farthest Folk/Hip-Hop (0.69).

### F.5 Embeddings

- Frozen 1-NN accuracy does not predict music gain (−0.26).
- All 42 class-divergence variants (§E.8) fail on music (−0.51 to 0.22).
- Genres overlap in every encoder. Median nearest-centroid accuracy over the 8 genres is 0.48, against 0.73 for city with 10 classes (bird 0.31, machine 0.50, speech 0.93).
- The class-conditional K-ICA gives 0.06 on music, and 0.59 at fixed frozen accuracy.

### F.6 Reading

Adaptation moves music accuracy little and inconsistently across models, which leaves little variance for any frozen measure to explain. At equal frozen accuracy the direction matches the other domains. Sample size, the choice of basis, raw-audio separability and class divergence in the embeddings do not explain the music result, and whether the relation is absent in music or only masked is not established.

## G. Frozen RSA matrices

![rsa_frozen_music](figures/appendix/rsa_frozen_music.png)

![rsa_frozen_city](figures/appendix/rsa_frozen_city.png)

![rsa_frozen_bird](figures/appendix/rsa_frozen_bird.png)

![rsa_frozen_speech](figures/appendix/rsa_frozen_speech.png)

![rsa_frozen_machine](figures/appendix/rsa_frozen_machine.png)

## H. What is not established

- Mechanism. The checks in §E.7 place the signal in within-class held-out variation. They do not show that adaptation uses that variation.
- Generality. One adaptation recipe per model (LoRA or top-K unfreezing), linear probes, five public domains and 18 adapted encoders. Attention-based heads, other adapters, full fine-tuning and phonetic speech tasks are untested.
- Music (§F).
- Domain-level relations (§E.9). With five domains nothing across domains can be established.
- Selection. About 100 measure variants were scored. K-ICA and PCA r* were declared primary in advance, and other families are corrected within family only. The strongest secondary results (PCA tail, variance-ranked ICA) agree with the primaries.
- BatchNorm. MusicFM and PANNs are adapted by top-K unfreezing and contain BatchNorm layers whose running statistics update during training, so their adapted embeddings can shift in layers that are not unfrozen. Leaving out either model keeps ρ within the leave-one-out range of §E.3.
- Finding 2. The AST and CLAP ratio contrast rests on two models and weakens when PANNs and Whisper join the discriminative group (p = 0.19). The associations are between models within domains and do not show that changing a model's geometry would change its kNN accuracy.

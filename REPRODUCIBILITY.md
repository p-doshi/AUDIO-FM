# ECHO: reproducibility and implementation details

This document gives the full experimental specification behind the paper: datasets and probe-set
composition, splits, model configuration, adaptation hyper-parameters, the accuracy probe, the geometry
metrics and every statistical test. The paper's main text gives the essentials and points here for the rest.

Conventions used throughout:

- **Domain** is one of six audio domains: music, speech, city (urban) sound, bird sound, machine sound and vessel sound.
- **Pool** is the set of clips used for a domain. Every per-domain quantity (geometry, RSA, probe accuracy) is
  computed on that domain's pool.
- **Condition** is one of: frozen, LoRA, ALLoRA, top-*K*.
- **Seeds** are 0–4 for every adapted condition. Frozen extraction is deterministic and has no seed.

---

## 1. Datasets and probe-set composition

### 1.1 Overview

| Domain | Source | Pool (clips) | Classes | Label | Sample rate | Crop | Class skew (max:min) |
|---|---|---:|---:|---|---|---|---|
| Music | FMA-small | 7,997 | 8 | genre | 44.1 kHz | first 10 s | 1:1 |
| Speech | LibriSpeech (train-clean-100 speakers) | 10,026 | 251 | speaker identity | 16 kHz | first 10 s | 1.5:1 |
| City | UrbanSound8K | 8,732 | 10 | sound class | mixed (8–192 kHz) | none (clips ≤ 4 s) | 2.7:1 |
| Bird | BirdCLEF 2025 mini (`mteb/birdclef25-mini`) | 6,335 | 50 | species | 32 kHz | 5 s chunks | 7.2:1 |
| Machine | MIMII, 6 dB tier | 2,400 | 2 | normal / abnormal | 16 kHz | none | 1:1 |
| Vessel | restricted-access underwater recordings | 2,463 | 6 | vessel class | withheld | withheld | withheld |

- Native sample rates are not normalized across domains. Each clip is read at its true rate and resampled to the
  rate each encoder expects (`read_mono` / `read_batch_skip_bad` in `audio_comp/pipelines/generic_lora_trainer.py`).
- Music and speech clips are cropped to their first 10 s (`MAX_CLIP_DURATION_S`). The same crop is used for
  extraction and for adaptation.
- Music has 7,997 clips instead of 8,000 because three FMA-small MP3s cannot be decoded. They are dropped for
  every model.

### 1.2 Per-domain construction and the split used for accuracy and gain

Accuracy and gain use one fixed train/validation/test split per domain. The same split is used for every
model, condition and seed.

| Domain | Split rule | Train | Val | Test |
|---|---|---:|---:|---:|
| Music | FMA-small's official split (`data/fma_genre_manifest.csv`, column `split`). No artist appears in more than one of train, validation and test (2,107 train and validation artists, 202 test artists). | 6,397 | 800 | 800 |
| Speech | 70/15/15 split stratified per speaker. Splits are disjoint at the utterance level; all 251 speakers appear in every split (closed-set identification). | 7,018 | 1,503 | 1,505 |
| City | Test = UrbanSound8K fold 1. A fixed 15% of folds 2–10 is held out for validation (seed 0). | 6,681 | 1,178 | 873 |
| Bird | Test = recording-level fold 0. Each species has 20 source recordings, assigned round-robin to 5 folds (4 recordings per species per fold), so no test recording contributes training clips. A fixed 15% of the training pool is held out for validation (seed 0). | 4,111 | 725 | 1,499 |
| Machine | Leave-one-machine-type-out: test = fan, train = pump, slider and valve. A fixed 15% of the training pool is held out for selecting *C* (seed 0). | 1,530 | 270 | 600 |

Per-domain details:

- **Machine pool.** The 2,400 clips are 300 per (machine type, condition) for 4 machine types × {normal,
  abnormal}. They are sampled with a fixed seed (`CLIP_POOL_SEED = 0`), so pool membership does not depend on
  the run seed. All 8 groups have at least 456 clips available.
- **Bird.** Each recording is cut into consecutive 5 s chunks (`xares_eval/birdclef/build_manifest.py`). Clips
  from one recording are near-duplicates, which is why folds are assigned at the recording level.
- **City.** The pool is all 8,732 UrbanSound8K clips.

### 1.3 Vessel domain

The vessel recordings are used under a data-sharing agreement and are not distributed. We release no raw audio,
labels, per-clip outputs or per-seed values for this domain; we report only aggregate statistics.

The analysis code is the same as for the public domains. Vessel experiments run separately on a restricted
server, and only model-level aggregates leave it.

### 1.4 Other probe material in this repository

- `data/probe_set_manifest.csv` is a shared multi-domain probe set built by `audio_comp.data.build_probe_set`
  (seed 42, `configs/categories.yaml`). It is used for exploratory analyses only. All results in the paper use
  the per-domain pools above.
- `additional_results/` holds aggregate tables for analyses outside the paper. Its README describes them.

---

## 2. Models

### 2.1 Checkpoints

The 19 checkpoints and their training-paradigm grouping are listed in `README.md` (section *Models*). Each
model has one adapter in `audio_comp/models/`, registered by name.

### 2.2 Clip embedding

- Each clip gives one fixed-size vector, the mean over time of the encoder's final hidden-state sequence
  (`audio_comp/models/_util.py: mean_pool`).
- Four models use their native clip-level pooling instead: AST, CLAP, PANNs and Bird-MAE.
- MusicFM is read at its intermediate layer 7 (`get_latent(layer_ix=7)`).
- Embeddings are stored as float32. All downstream computation is in float64.

### 2.3 Adaptation eligibility

| Condition | Models |
|---|---|
| LoRA and ALLoRA | AST, Bird-MAE, CLAP, data2vec-audio, HuBERT, MERT, MMS, music2vec, SEW, UniSpeech-SAT, wav2vec 2.0, wav2vec 2.0 Conformer, WavLM, Whisper (14) |
| Top-*K* unfreezing | PANNs (no attention layers), Audio-JEPA, AudioMAE, MusicFM (preprocessing that cannot be wrapped for adapter injection) (4) |
| Frozen only | EnCodecMAE |

Results are always compared within one condition. Conditions are never pooled.

---

## 3. Adaptation

All adaptation runs train a linear classification head on the pooled embedding with cross-entropy, using the
split in §1.2.

| Setting | Value |
|---|---|
| Optimizer | AdamW, learning rate 1e-4 |
| Batch size | 16 (wav2vec 2.0 Conformer: 4, for memory) |
| Epochs | up to 8, early stopping on validation accuracy (patience 3); the best-validation state is kept |
| Seeds | 0, 1, 2, 3, 4 (seed sets `torch`, `numpy` and the training order) |
| LoRA | rank 8, α = 16, dropout 0.05 (`peft`) |
| LoRA targets | attention query and value projections: `q_proj`/`v_proj` (wav2vec2-family, HuBERT, WavLM, UniSpeech-SAT, SEW, MMS, data2vec-audio, MERT, music2vec, AST, Whisper); `linear_q`/`linear_v` (wav2vec 2.0 Conformer); fused `qkv` (Bird-MAE); `audio_model.*.(query\|value)` (CLAP audio tower) |
| ALLoRA | rank 8, η = 8.0, same target modules as LoRA (`audio_comp/pipelines/allora.py`, `allora_model_configs.py`) |
| Top-*K* | the last *K* = 2 blocks plus the final projection or norm are unfrozen. PANNs: `conv_block5–6` + `fc1`. Audio-JEPA and AudioMAE: last 2 transformer blocks + `norm` (the AudioMAE decoder is not used). MusicFM: last 2 of 12 conformer layers (layers 10–11). |

Notes on top-*K* and outputs:

- MusicFM's embedding is read at layer 7, before the unfrozen layers. Its top-*K* adapted embedding therefore
  differs from the frozen one only through the classification objective's effect on layers it cannot reach.
  Read MusicFM top-*K* results with this in mind.
- After training, the adapted encoder embeds the domain's full pool (train, val and test, in loader order). The
  run then stores the clip × clip correlation-distance RDM and the Gram matrix *E Eᵀ* for each
  (domain, condition, model, seed).
- Top-*K* target names are in `audio_comp/pipelines/topk_unfreeze_configs.py`. LoRA targets are in
  `audio_comp/pipelines/lora_model_configs.py`.

---

## 4. Accuracy probe and adaptation gain

Frozen and adapted accuracy use the same probe on the split of §1.2.

**Features.** The adapted encoder is stored as its uncentred Gram matrix *K = E Eᵀ* over the domain's pool. Features
are recovered as *U Λ^½* from the top eigenpairs (eigenvalues above 10⁻⁶ λ_max), which equals *E* up to an orthogonal
rotation. The frozen encoder goes through the same route. Features are centred on the training mean and PCA-whitened
with training statistics, *x ↦ score / √(λ + 10⁻³ · mean λ)*, which is rotation-invariant.

**Probe.**

- Multinomial L2 logistic regression (scikit-learn, L-BFGS, `max_iter = 5000`).
- *C* is chosen by 5-fold stratified cross-validation on the training split over 15 log-spaced values in
  [10⁻⁴, 10³] (balanced accuracy); if the best value is at a grid edge the grid is extended by two decades on that side.
  The probe is refit on the whole training split and scored on test. The cross-validation seed equals the adaptation seed.
- The probe is fit separately for each (domain, model, condition, seed).

**Gain** is *A*_adapted − *A*_frozen on the test split, averaged over adaptation seeds.

- The adaptation condition used for gain is LoRA for the 14 LoRA-eligible models and top-*K* for the other 4.
- Adapted checkpoints that are numerically identical to the frozen encoder are excluded.
- **Code:** `scripts/geometry/probe_task.py`, `scripts/geometry/gain_probe.py`; per-model values in
  `results/appendix/F3_model_domain_table.csv`.

---

## 5. Frozen usability probes (Finding 2)

- **Split:** the test split of §1.2, except Machine, which uses a stratified 80/20 split so that every machine type
  appears in train and test. Train is every non-test clip.
- **Features:** standardized with a scaler fit on train.
- **kNN:** *k* = 10, Euclidean distance on standardized features.
- **Linear:** logistic regression, *C* = 1, L-BFGS (`max_iter = 500`, `tol = 1e-3`) for the accuracies quoted in the
  text, and the same model with `max_iter = 10000`, `tol = 1e-6` for the kNN − linear gap.
- **kNN-to-linear ratio:** kNN accuracy / linear accuracy, demeaned within domain. The difference between the mean of
  AST and CLAP and the mean of the twelve masked-modelling encoders over all (model, domain) points is tested by
  permuting group labels across models, identically in every domain (10,000 permutations). The same test with all
  four supervised or contrastive models (AST, CLAP, PANNs, Whisper) is also reported.
- **Geometry vs. kNN accuracy, the kNN − linear gap and linear accuracy:** K-ICA, PCA *r**, RankMe, α-ReQ, coding
  rate and TwoNN (§6), fitted on the Finding 2 training clips. Spearman ρ pooled over the 94 (model, domain) rows after
  demeaning every variable within domain; two-sided model-identity permutation *p* (2,000 draws). Partial correlation
  controlling for log parameter count: the ranks of the demeaned measure and kNN accuracy are residualized on the
  rank of log parameter count (not demeaned, since it is a model property), with the variance inflation factor.
- **Diagnostics:** a discriminative-objective flag as covariate, subgroups without the discriminatively trained
  encoders, every single-model removal, per-model contributions to ρ, and the AST and CLAP vs. reconstruction
  difference on the measure itself (10,000 permutations).
- **Code:** `scripts/paper/finding2_frozen_probes.py` (probes), `scripts/geometry/kica_tail_f2split.py` (K-ICA and
  PCA *r** on this split), `scripts/geometry/labelfree_baselines.py` and `labelfree_twonn_raw.py` (published label-free
  measures), `scripts/geometry/f2_measures_stats.py` (statistics, runs from `results/`).
- **Label grain:** five coarse-to-fine label hierarchies:
  - speaker sex → speaker identity
  - machine type → unit
  - bird species → source recording
  - sound class → source file
  - genre → artist

  Fine classes need at least 10 clips. Model rankings under coarse and fine labels are compared with the
  agreement between two random resplits. Whether the change is organized by training paradigm is tested with a
  pre-specified Kruskal–Wallis test. Code and aggregate output are in `scripts/additional_analyses/multigrain_ext_*.py`
  and `additional_results/multigrain/`.

---

## 6. Geometry metrics

All metrics are computed within one domain from the frozen clip embeddings of §2.2. RDM, RSA and CKA use the domain's full pool. The held-out and label-free measures are fitted on the training clips of the split of the finding they are used in (§1.2 for Finding 3, §5 for Finding 2).

| Metric | Definition | Implementation |
|---|---|---|
| RDM | *RDM*ᵢⱼ = 1 − Pearson(*zᵢ*, *zⱼ*) | `audio_comp/geometry/rdm.py` (`scipy.spatial.distance.pdist`, `metric="correlation"`) |
| RSA | Spearman ρ between the upper triangles (*i < j*) of two models' RDMs on the same clips in the same order | `audio_comp/geometry/rsa.py` |
| Linear CKA | ‖*Yᵀ X*‖²_F / (‖*Xᵀ X*‖_F ‖*Yᵀ Y*‖_F) on column-centred embeddings; secondary measure only | `audio_comp/geometry/cka.py` |
| K-ICA | Training clips centred and scaled by one global RMS factor; FastICA with one component per live dimension (training SD > 1e-8), unit-variance whitening, logcosh, 400 iterations, tolerance 1e-3, seed 0 (for PANNs whitening is restricted to the numerical rank). Components ranked by absolute excess kurtosis; the top *k* = round(*d*/4) mixing columns orthonormalised; K-ICA = share of held-out sum of squares outside their span | `scripts/geometry/kica_tail.py`, `kica_tail_f2split.py` |
| PCA *r** | *k**/*d*, *k** the smallest number of training principal components that leaves at most 5% of held-out variance unexplained | same scripts |
| RankMe | exp(−Σ *p* log *p*), *p* = *s* / Σ *s* + 10⁻⁷, *s* = singular values of the training embedding matrix | `scripts/geometry/labelfree_baselines.py` |
| α-ReQ | −α from a least-squares fit of log λ_*k* on log *k* over training-covariance eigenvalues above 10⁻¹⁰ λ₁ | same |
| Coding rate | ½ log det(*I* + *d* / (*n* ε²) *Zᵀ Z*), *Z* = L2-normalized training embeddings, ε² = 0.5 | same |
| TwoNN intrinsic dimension | maximum-likelihood estimate from the ratio of second- to first-nearest-neighbour Euclidean distance on raw training embeddings; compared only between models within one domain | `scripts/geometry/labelfree_twonn_raw.py` |

- Clips that fail to decode for any model are dropped for all models. Embeddings are realigned by clip path
  before any cross-model comparison.
- Machine clip file names repeat across machine, unit and condition, so machine clips are keyed by their last
  four path components.

---

## 7. Statistical analyses

Every analysis below is implemented in `scripts/paper/` (see its README for the run order); full result tables are
in `APPENDIX.md`.

### Finding 1: cross-domain stability of model similarity

- **Matrices.** Each domain gives a 19 × 19 RSA matrix (§6).
- **Stability.** For each of the 15 domain pairs, stability is the Spearman ρ between the two matrices' upper
  triangles (171 model pairs).
- **Significance.** Each model enters 18 of the 171 pairs, so the pairs are not independent. Significance comes
  from a one-sided permutation test that shuffles model identities (rows and columns together) in one matrix
  and keeps the other fixed. It uses 10,000 permutations with `numpy.random.default_rng(0)`, and
  *p* = (1 + #{null ≥ observed}) / (1 + permutations).
- **Correction.** Benjamini–Hochberg (BH) over the 15 pairs at *q* = 0.05.
- **Robustness.** The test is repeated with each model removed in turn: 19 rosters of 18 models, 5,000
  permutations each, with BH applied separately within each roster.

### Finding 1: taxonomy alignment

- **Groupings.** Two groupings of the 19 models, defined in `audio_comp/pipelines/breadth_hypothesis_check.py`:
  1. Training domain and paradigm (`DOMAIN_PARADIGM_GROUPS`).
  2. Training-data breadth, domain-specific vs. mixed (`BREADTH_GROUPS`).
- **Statistic.** The Mantel statistic is the Pearson correlation between a domain's RSA upper triangle and a
  same-group indicator.
- **Test.** One-sided model-identity permutation test (200,000 permutations, rng 0); 95% CI from 10,000 bootstrap
  resamples of models. BH over the 12 domain × grouping tests. Leave-one-model-out: 10,000 permutations per roster.
- **Code:** `scripts/paper/finding1.py` (both Finding 1 analyses; the vessel matrix is passed with `ECHO_VESSEL_RSA`).

### Finding 3: held-out compressibility and adaptation gain

- **Population.** 18 adapted encoders × 5 public domains = 90 (model, domain) pairs; gain as in §4.
- **Statistic.** Models are ranked within each domain, the ranks are pooled, and ρ is the Pearson correlation of the
  pooled ranks. 95% CI from 2,000 model bootstraps; two-sided model-identity permutation *p* (2,000 draws, the same
  permutation in every domain). Partial ρ at fixed frozen accuracy residualizes both ranks on the rank of frozen accuracy.
- **Primary measures.** K-ICA and PCA *r** (§6), fitted on the training clips of §1.2, declared primary before their
  association with gain was computed.
- **Comparators.** LogME, shrinkage H-score, GBC (64 PCs, diagonal class Gaussians), TransRate (ε = 1e-4) and 10-NN
  accuracy with 100 labelled clips per class, on standardized training clips (subsampled to at most 4,000, stratified);
  class-Gaussian divergence in the top 64 training PCs; RankMe, α-ReQ, coding rate and TwoNN. BH within each family.
- **Robustness.** Fixed-effect pooling of the per-domain Spearman ρ (Fisher *z*) with Cochran's *Q*; leave one model
  out; a within-model analysis (ranks demeaned within model, frozen accuracy as covariate, permutation *p* and wild
  cluster bootstrap CI); partial ρ given log parameter count; the subset of FastICA fits that converged before the
  iteration cap; matched sample size (1,800 train and 600 test clips in every domain).
- **Code:** `scripts/geometry/kica_tail.py` (measures), `scripts/geometry/transfer_est.py` (estimators),
  `scripts/geometry/f3_measures_stats.py` (statistics, runs from `results/`). Aggregate tables for the robustness and
  secondary analyses (compressor families, autoencoder depth, mechanism checks, class divergence, data-level
  separability, music) are in `results/appendix/` and APPENDIX.md §E–§F.

### Robustness checks for Findings 1 and 2

- **kNN settings.** k ∈ {1, 5, 10, 20, 50}; Euclidean distance on standardized features (Finding 2 setting) or cosine
  similarity on raw embeddings. Scored by accuracy and balanced (macro) accuracy; 95 pairs; within-domain Spearman with
  model-identity permutation *p* (2,000 draws).
- **Similarity measures.** Per domain, 19 × 19 matrices of linear CKA, debiased linear CKA (unbiased HSIC estimator of
  Song et al., 2012, computed in feature space) and mutual k-NN overlap (k = 10, cosine, self excluded; mean over clips
  of the fraction of shared neighbours). Cross-domain stability with the Finding 1 test, BH over the 10 public pairs.
- **Exploratory model-effect removal.** Each matrix double-centred (diagonal excluded) before the same test; centrality =
  Spearman across models of per-model mean similarity between two domains.
- **Pretraining cohorts.** The Finding 1 test within the speech-pretrained and the other encoders
  (`scripts/paper/robustness_targets.py` part C).
- **Layer-wise analyses.** `scripts/paper/layerwise_extract.py` runs each adapter's own forward pass on the cached
  clips and captures every block with forward hooks (transformer/conformer layers; CLAP: last Swin stage; PANNs:
  top-level modules), mean-pooled over time (and frequency), float16; 18 models (EnCodecMAE's wrapper exposes no
  blocks), five public domains. `scripts/paper/layerwise_frozen.py`: per block kNN (k = 10, Euclidean, standardized) and
  logistic regression (C = 1, max_iter 500, tol 1e-3) on the §5 splits; RSA and debiased CKA at relative depth 0.5.
  `scripts/paper/layerwise_analysis.py`: best depth per model and the Finding 1 test at mid depth.

## 8. Exclusions and missing cells

| Item | Treatment |
|---|---|
| EnCodecMAE | frozen analyses only (no adaptation) |
| Speech, LoRA | some seeds missing (truncated checkpoints); gain is the mean over available seeds (APPENDIX.md §E.1 lists the count) |
| Music | 3 undecodable FMA-small files dropped for all models |

---

## 9. Software and compute

- **Software.**
  - Python ≥ 3.11. Dependencies are listed in `pyproject.toml`.
  - PyTorch, torchaudio and torchvision are installed separately.
  - Hugging Face `transformers` and `peft` are used for checkpoints and LoRA.
  - `scikit-learn` provides the probes and FastICA, `scipy` the statistics.
- **Models without Hugging Face checkpoints.** Setup scripts are in `scripts/setup_*.sh`.
- **Execution.** `audio_comp` is used through `PYTHONPATH` (see `README.md`, *Setup*). Jobs ran on Slurm GPU
  clusters; submission templates are in `scripts/slurm/`.
- **Randomness.**
  - Everything is seeded: clip-pool sampling and validation hold-outs use seed 0, adaptation uses seeds 0–4,
    and every permutation and bootstrap uses `numpy.random.default_rng(0)`.

---

## 10. What is and is not distributed

| Artifact | Status |
|---|---|
| Code for extraction, adaptation, geometry and statistics | this repository (`audio_comp/`, `scripts/paper/`, `scripts/geometry/`) |
| Pretrained checkpoints | public; identifiers and files in `APPENDIX.md` §A and `audio_comp/models/` |
| Adapted model weights | never saved: the adaptation pipeline keeps only the clip × clip RDM and Gram matrix per run |
| Aggregate inputs to every paper analysis (RSA/CKA matrices, frozen probes, per-model measures and gains, result tables) | `results/` |
| Full results tables and figures | `APPENDIX.md` |
| Clip manifests for the public domains | `data/*_manifest.csv` (the speech speaker manifest is built from LibriSpeech by `xares_eval/librispeech_speaker/build_manifest.py`) |
| Aggregate results for analyses outside the paper | `additional_results/` |
| Raw audio | not redistributed; download from the sources in `README.md` |
| Per-clip RDMs and Gram matrices (≈ 512 GB) | not distributed; regenerated by the adaptation pipeline |
| Any vessel artifact (audio, labels, per-clip or per-seed outputs) | not distributed (§1.3) |

# Additional results (not in the paper)

## mls_crosslingual/
Cross-model RSA on Multilingual LibriSpeech speaker clips (German 4,000, French 3,599, Italian 2,261, Dutch 1,272, Polish 355 clips;
19 models; frozen embeddings; RDM = correlation distance, RSA = Spearman between RDM upper triangles).

- `<language>_rsa_matrix.csv`: the 19×19 RSA matrix per language.
- `mls_summary_with_BH.csv`: tests per language, with Benjamini–Hochberg q computed within each family:
  - **Agreement with the English (LibriSpeech) RSA structure:** Spearman ρ = 0.54–0.60, permutation p ≤ 0.003. All 5 of 5 survive BH.
  - **Taxonomy alignment (Mantel r, domain+paradigm and breadth groupings, as in Finding 1):** 10 tests, smallest p = 0.018.
    **None of the 10 survives BH correction.** Treat the per-language taxonomy pattern as descriptive only.

## multigrain/
`multigrain_score_5domains.csv`: the pre-registered frozen multi-grain probe, scored for five hierarchies:
speech (sex → speaker), machine (type → unit), bird (species → source recording), city (class → source), music (genre → artist).
Fine classes need at least 10 clips. The pre-registered criterion is not met in any domain: no Kruskal–Wallis test of
organization by training paradigm reaches p < 0.05. In bird, the source-recording level is close to near-duplicate matching,
because clips cut from one recording are near-duplicates.

## Code
- `scripts/additional_analyses/mls_crossling_rsa.py --language <lang>`: per-language RSA matrix and summary.
- `scripts/additional_analyses/multigrain_ext_probe.py` and `multigrain_ext_score.py`: multi-grain probe and scoring.
- Paths come from `AUDIO_COMP_ROOT` (repo root, default `~/audio_comp`) and `AUDIO_COMP_SCRATCH` (embeddings, default `~/scratch/audio_comp`).
- The BH columns and the exact n = 4 permutation p values are computed from these outputs as described above.

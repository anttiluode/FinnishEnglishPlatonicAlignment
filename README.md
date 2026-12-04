# FinnishEnglishPlatonicAlignment

**Completed experiment — 4 December 2026.** A rotation fitted on known English–Finnish word pairs transfers held-out causal steering directions between two separately trained language models, substantially outperforming static unembedding and shuffled controls. The receiving models remain frozen.

**Question.** Do predominantly English and Finnish language models share *J-space* geometry (the directions in their internal states that control word predictions), despite different architectures, tokenizers and training corpora? Can those directions be transferred across languages?

This is a direct, step-by-step test of Murphy & Brostow, *The Platonic Representation Hypothesis in Jacobian-Space* (arXiv 2611.33304, Nov 2026). The paper only tests English. Here the two models also use different primary languages. Training-corpus language isolation is imperfect (see limitations below).

It replaces the detour in `AutomatedRosettaStone`. That repo drifted into co-occurrence counting, which is the old 2013–2018 bilingual-embedding method and the very thing the paper regresses *out*. Here co-occurrence appears only as a control.

## Result, run 1 (4 Dec 2026, RTX 3060) — full tables in [`runs/default/REPORT.md`](runs/default/REPORT.md)

Pythia-410M (English) vs gpt2-large-finnish. 5,340 one-to-one single-token pairs; the rotation is fitted on 4,547, with a stem-disjoint holdout of 200 pairs, of which 150 are used for causal steering. All core stages completed on real pretrained models. GW matching was deliberately not run: dictionary discovery is not the question of this experiment.

**1. The fuel gauge passes.** Each model steered by its own J-vector puts the word at top-1 for 99–100% of words, with side-effect ρ 0.78–0.94. The paper reports 92–100% and ≈0.70.

**2. Map-free geometry: J-space beats static unembedding, random-block and co-occurrence controls at both depths.**

| kernel | CKA, 53% | CKA, 87% |
|---|---|---|
| J-space | 0.376 | 0.370 |
| static unembedding (J=I) | 0.175 | 0.175 |
| random blocks | 0.133 | 0.157 |
| co-occurrence PPMI (3,371 pairs) | 0.031 | 0.031 |
| J minus unembedding | 0.282 | 0.254 |
| J minus PPMI (3,371 pairs) | 0.380 | 0.383 |
| K_S | 0.071 | 0.349 |

- Regressing out PPMI leaves J-space at 0.38; regressing out the unembedding leaves 0.25–0.28.
- Split-half J-lens reliability: 0.973 (EN) and 0.975 (FI) at 53% depth, 0.997 in both at 87%. All exceed the pre-specified 0.95 threshold.
- On the same 1,598 words, clipped activation CKA falls from 0.564 to 0.290 between the two depths, while J-space CKA changes from 0.409 to 0.432. At middle depth activations align better; at late depth J-space aligns better. This suggests a possible separation between shared states and shared output-control geometry, but two layers do not establish a mechanism.
- Absolute agreement is about half the paper's English–English 0.78.

**3. Causal transfer across languages: a held-out word's vector, rotated, steers the other model to the translation.**

| | EN→FI 53% | EN→FI 87% | FI→EN 53% | FI→EN 87% |
|---|---|---|---|---|
| rotation: target top-1 by log-probability increase among 5,340 | 46% | 38% | 54% | 55% |
| rotation: side-effect ρ | 0.50 | 0.40 | 0.55 | 0.45 |
| ridge (best linear map): side-effect ρ | 0.52 | 0.45 | 0.59 | 0.56 |
| J=I rotation: top-1 / ρ | 7% / 0.07 | 12% / 0.12 | 25% / 0.24 | 35% / 0.29 |
| shuffled rotation / random direction | 0% / ≈0 | 0% / ≈0 | 0% / ≈0 | 0% / ≈0 |

- The median rank of the translation by log-probability increase is 1–2 out of 5,340. Target lift is 8.57–11.52 nats across the four rotation conditions. This is a steering metric, not unrestricted translation accuracy or top-1 generated-token accuracy.
- The rotation keeps 80–96% of ridge's side-effect agreement; the paper reports ≈92% within English.

**Reading.** This run supports the paper's J-space alignment hypothesis across two predominantly monolingual models in different languages. A single fitted map per direction and depth carries held-out steering directions and partially preserves their non-target side effects. The advantage over static unembedding and random blocks is evidence that trained computation contributes to the alignment, beyond vocabulary geometry alone. The bilingual dictionary supplies the fitting correspondences; the experiment does not discover a dictionary from scratch.

**Not established:**
- Pythia's Pile includes some Finnish (EuroParl), so a little shared exposure exists.
- This is one model pair, one seed and 150 test words.
- Side-effect agreement (0.40–0.55) is lower than the paper's English–English 0.72–0.78.
- K_S at 53% depth is anomalously low (0.07), probably outlier dimensions dominating the covariance. Not investigated.

## Run history and geometry fix

The initial English J-lens took 6.4 minutes on the RTX 3060; the random-block lenses took 1.1 minutes (EN) and 3.1 minutes (FI). The Finnish checkpoint download stalled repeatedly before succeeding. The initial CPU geometry implementation also stalled: it formed dense matrix products for every HSIC permutation, at cubic cost. The corrected implementation uses equivalent trace/row-sum identities and reuses permutation-invariant quantities, retaining the original metrics and permutation count. The reported validation agrees with the previous implementation to numerical precision and completes a full-size comparison in about 10 seconds. No lenses had to be recomputed. See the repository history for the fix.

## Next: biological signals

The companion [PlatonicBrain](https://github.com/anttiluode/PlatonicBrain) project extends the work of [PlatonicSense](https://github.com/anttiluode/PlatonicSense) toward human EEG, inspired by [Sabi Brain-LLM](https://mind.sabi.com/about). Its initial experiment maps a frozen EEG encoder's activations into Qwen. The proposed follow-up is to train a small semantic attention readout on the frozen EEG encoder, extract its own J-directions, verify both recognition and causal self-steering, and test held-out alignment to English and Finnish J-spaces. Raw EEG, untrained encoders, static readout and shuffled correspondence are important controls, with held-out people and concepts where applicable. These are future experiments, not biological results of this repository; a decoder's Jacobian is not the brain's own Jacobian.

## Models

| side | default | alternative |
|---|---|---|
| English | `EleutherAI/pythia-410m` (GPT-NeoX, 24 blocks, d=1024) | `EleutherAI/pythia-1b` |
| Finnish | `Finnish-NLP/gpt2-large-finnish` (GPT-2 arch, 774M, Finnish byte-BPE) | `TurkuNLP/gpt3-finnish-large` (BLOOM arch, 881M) |

The two models come from different families and architectures, and each has its own tokenizer. Both sit in the paper's ≥~400M regime: J-space alignment climbs up to ~1B and own-vector steering is validated from 410M.

Leakage, stated honestly:
- The Pile, which Pythia was trained on, includes EuroParl, which contains some Finnish. It is a small share, but not zero.
- The Finnish model's data was cleaned of non-Finnish text, which is not a guarantee.

## What each stage tests

Paper numbers below are English LM vs English LM (late layers, 87% depth).

| stage | what it measures | paper number | what would kill it |
|---|---|---|---|
| `vocab` | EN–FI pairs (MUSE `en-fi` dictionary) that are **single tokens in each model's own tokenizer**, one-to-one, stem-disjoint fit/test split, plus unmatched distractor words | 13,369 shared English words | too few pairs |
| `lens` | J-lens `J_l` at 53% and 87% depth (paper Eq. 1). Readout `u_t = P(g ⊙ w_t)` with final-norm gain folded in (Eq. S2), so `v_t = J_l^T u_t`. Also hidden covariance, norms, activation means, co-occurrence | – | split-half CKA < 0.95 means more passages are needed |
| `selfsteer` | **Fuel gauge** (Sec. B): steer each model with its *own* `v_s`. Does the word go to top-1, and do the side effects follow the first-order prediction `v_t·v̂_s`? | top-1 92–100%, ρ≈0.70 | if this fails, nothing downstream means anything |
| `geometry` | Map-free: debiased CKA, mutual 10-NN and Gram correlation between the EN and FI kernels over translation pairs, with shuffled nulls | J 0.78, K_S 0.91 | – |
| ↳ controls | static unembeddings `J=I`; random blocks (blocks re-initialized, trained embeddings kept); J with `K_U` regressed out; J with co-occurrence PPMI regressed out; raw and clipped activations | J=I 0.64, random 0.57, J−PPMI 0.72 | J-space no better than J=I or random blocks |
| `transfer` | Anchored rotation (orthogonal Procrustes, Eq. 8) EN→FI and FI→EN. Steers the receiver at positions p≥16 of 16 prompts and scores target lift plus **side-effect Spearman** against the receiver's own vector. Compared with whitened rotation, ridge, J=I rotation, shuffled rotation and a random direction | rotation 0.72–0.78, ridge 0.78–0.85, J=I 0.68 | rotation ≈ J=I rotation, or ≈ shuffled |
| `gw` (optional, not run) | **Not in the paper: exploratory dictionary matching.** Zero-anchor Gromov–Wasserstein with distractors on both sides and the Finnish order shuffled; all choices label-free. Then a **few-anchor** curve (k = 10, 25, 50, 100, all) with label-free refinement. The same pipeline runs on J=I | – | J-space ≤ J=I |

## Run it (Windows, RTX 3060)

```
pip install -r requirements.txt
python run.py vocab
python run.py passages
python run.py lens
python run.py selfsteer      <- look at this before going on
python run.py random
python run.py geometry
python run.py transfer
python run.py report         -> runs\default\REPORT.md
```

The commands above reproduce the completed core experiment without GW. The optional `python run.py gw` is a separate dictionary-matching experiment, deliberately omitted from run 1. `python run.py all` also runs GW, so use the explicit stages above to reproduce run 1. The report automatically skips absent GW results. Each stage saves its output under `runs/<name>/`, so you can rerun any single stage.

- Change models with `--en_model` / `--fi_model` and give the run a new `--name`.
- If you hit out-of-memory, lower `--chunk` (default 16).
- If the split-half reliability in the report is below 0.95, raise `--n_lens` (default 48; the paper used 256).
- `lens` is the long stage. My estimate for the default pair is roughly half an hour to an hour in total; the script prints the real ETA after the first passage.
- The optimized geometry implementation avoids the original cubic-time permutation bottleneck. Steering and transfer runtimes depend on the hardware and model sizes.
- `datasets` downloads WikiText-103 (English, the paper's lens corpus) and Finnish Wikipedia by streaming. Use `--en_text file.txt` / `--fi_text file.txt` to supply local text instead. If the MUSE download fails, use `--dict_path` with an `english finnish` per-line file.

## Pre-run sandbox validation (historical; real-model results above)

- **The J-lens is exact.** `tests/test_jacobian.py` checks the paper's Eq. S3: the same small push at every position changes `Σ_p' u·h_L,p'` by `T·(J^T u)·δ`. Measured against float64 finite differences on GPT-2 and GPT-NeoX blocks, at both lens depths, the relative error is ≤ 5e-7.
- **The pipeline runs end to end** on a toy two-language world (`tests/make_toy.py`):
  - Two made-up languages share 160 concepts.
  - A tiny GPT-2 is trained on one language and a tiny GPT-NeoX on the other.
  - Results:
    - geometry CKA 0.77–0.81 against a null of 0.01;
    - self-steer side-effect ρ 0.98;
    - rotated side effects ρ 0.73–0.78 against a shuffled rotation at 0.05.
  - **In the toy, J-space ≈ J=I ≈ random blocks.** Four tiny layers add nothing beyond the unembedding, and the controls show exactly that. The real models have to beat those rows.
- **GW calibration.** `tests/test_gw.py` hides a relabeling plus noise, with 50 distractors per side. The annealed solver:
  - recovers **100%** at kernel CKA ≥ 0.95;
  - falls to chance by CKA ≈ 0.88;
  - stays at chance on unrelated geometry.

  The paper's cross-family J-space CKA is 0.78, with K_S at 0.91, so **pure zero-anchor matching probably fails on real models**. K_S is the one to watch. This is why the few-anchor curve exists: the original Rosetta Stone had a parallel text too.

## Honest ledger

**From the paper (replication, not discovery):**
- the J-lens;
- kernels, CKA and the controls;
- Procrustes, whitening and ridge;
- steering and side effects.

**Extension tested here:**
- cross-language J-space geometry and causal transfer between two separately trained models with different tokenizers and architectures;
- stronger alignment than the tested static and random-block baselines, with held-out steering and side-effect measurements.

**Implemented but not tested on these real models:** zero-anchor and few-anchor matching on J-space against J=I. GW is outside the completed experiment.

**Prior art for the matching step:**
- cross-lingual embedding alignment (Mikolov 2013, Xing 2015, Conneau 2018 MUSE);
- GW word translation (Alvarez-Melis & Jaakkola 2018).

The contribution is the observed cross-language extension of the paper's experiment, not a new alignment algorithm. A broader novelty claim would require a literature review and independent replication.

## Files

```
run.py            stages + CLI
fepa/arch.py      blocks / final norm / folded readout, architecture-agnostic
fepa/jlens.py     J-lens (batched cotangents, plain autograd), hidden stats, random-block control
fepa/geometry.py  kernels, debiased CKA, mutual k-NN, regress-out, K_S, PPMI
fepa/maps.py      Procrustes, whitened rotation, ridge
fepa/steer.py     steering + double-centered side-effect scoring
fepa/gw.py        annealed entropic GW, CSLS, label-free refinement
fepa/report.py    REPORT.md
tests/            Jacobian finite-difference check, GW calibration, toy world
```

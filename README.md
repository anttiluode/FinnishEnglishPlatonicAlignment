# FinnishEnglishPlatonicAlignment

**Question.** Take a language model that has only read English and one that has only read Finnish. Do their *J-spaces* (how each model's inner states push its word predictions) have the same shape, so that one rotation carries a word's steering vector from one model into the other? And can that shape alone find the dictionary?

This is a direct, step-by-step test of Murphy & Brostow, *The Platonic Representation Hypothesis in Jacobian-Space* (arXiv 2611.33304, Nov 2026). The paper only tests English. Here the two "minds" also speak different languages and never saw each other's text.

It replaces the detour in `AutomatedRosettaStone`. That repo drifted into co-occurrence counting, which is the old 2013–2018 bilingual-embedding method and the very thing the paper regresses *out*. Here co-occurrence appears only as a control.

## Result, run 1 (4 Dec 2026, RTX 3060) — full tables in [`runs/default/REPORT.md`](runs/default/REPORT.md)

Pythia-410M (English) vs gpt2-large-finnish. 5,340 one-to-one single-token pairs; the rotation is fitted on 4,547 and tested on 150 stem-disjoint held-out words. GW matching was deliberately not run.

**1. The fuel gauge passes.** Each model steered by its own J-vector puts the word at top-1 for 99–100% of words, with side-effect ρ 0.78–0.94. The paper reports 92–100% and ≈0.70.

**2. Map-free geometry: J-space beats every control.**

| kernel | CKA, 53% | CKA, 87% |
|---|---|---|
| J-space | 0.38 | 0.37 |
| static unembedding (J=I) | 0.18 | 0.18 |
| random blocks | 0.13 | 0.16 |
| co-occurrence PPMI | 0.03 | 0.03 |

- Regressing out PPMI leaves J-space at 0.38; regressing out the unembedding leaves 0.25–0.28.
- On the same 1,598 words at 87% depth, J-space (0.43) beats clipped activations (0.29). The paper (English vs English) found the reverse.
- Absolute agreement is about half the paper's English–English 0.78.

**3. Causal transfer across languages: a held-out word's vector, rotated, steers the other model to the translation.**

| | EN→FI 53% | EN→FI 87% | FI→EN 53% | FI→EN 87% |
|---|---|---|---|---|
| rotation: exact top-1 among 5,340 | 46% | 38% | 54% | 55% |
| rotation: side-effect ρ | 0.50 | 0.40 | 0.55 | 0.45 |
| ridge (best linear map): side-effect ρ | 0.52 | 0.45 | 0.59 | 0.56 |
| J=I rotation: top-1 / ρ | 7% / 0.07 | 12% / 0.12 | 25% / 0.24 | 35% / 0.29 |
| shuffled rotation / random direction | 0% / ≈0 | 0% / ≈0 | 0% / ≈0 | 0% / ≈0 |

- The median rank of the translation is 1–2 out of 5,340.
- The rotation keeps 80–96% of ridge's side-effect agreement; the paper reports ≈92% within English.

**Reading.** The paper's claim holds across two monolingual models in two languages: one rotation, fitted on words, carries held-out steering directions between them. The layers add most of it, because the static-unembedding rotation is far weaker.

**Not established:**
- Pythia's Pile includes some Finnish (EuroParl), so a little shared exposure exists.
- This is one model pair, one seed and 150 test words.
- Side-effect agreement (0.40–0.55) is lower than the paper's English–English 0.72–0.78.
- K_S at 53% depth is anomalously low (0.07), probably outlier dimensions dominating the covariance. Not investigated.

> Earlier status: the code was verified on a CPU sandbox without a GPU or Hugging Face access (see *Verified so far*).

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
| `gw` | **Not in the paper: the Rosetta step.** Zero-anchor Gromov–Wasserstein with distractors on both sides and the Finnish order shuffled; all choices label-free. Then a **few-anchor** curve (k = 10, 25, 50, 100, all) with label-free refinement. The same pipeline runs on J=I | – | J-space ≤ J=I |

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
python run.py gw
python run.py report         -> runs\default\REPORT.md
```

Or `python run.py all`. Each stage saves its output under `runs/<name>/`, so you can rerun any single stage.

- Change models with `--en_model` / `--fi_model` and give the run a new `--name`.
- If you hit out-of-memory, lower `--chunk` (default 16).
- If the split-half reliability in the report is below 0.95, raise `--n_lens` (default 48; the paper used 256).
- `lens` is the long stage. My estimate for the default pair is roughly half an hour to an hour in total; the script prints the real ETA after the first passage.
- Everything else takes minutes.
- `datasets` downloads WikiText-103 (English, the paper's lens corpus) and Finnish Wikipedia by streaming. Use `--en_text file.txt` / `--fi_text file.txt` to supply local text instead. If the MUSE download fails, use `--dict_path` with an `english finnish` per-line file.

## Verified so far (sandbox: CPU only, no Hugging Face)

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

**New here:**
- the two languages, with two monolingual models that each use their own tokenizer;
- running the zero-anchor and few-anchor matching on J-space against the J=I control.

**Prior art for the matching step:**
- cross-lingual embedding alignment (Mikolov 2013, Xing 2015, Conneau 2018 MUSE);
- GW word translation (Alvarez-Melis & Jaakkola 2018).

What would be new is the result of the experiment, not the tools, and only if J-space beats the controls.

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

# Run `default`: EleutherAI/pythia-410m (EN)  vs  Finnish-NLP/gpt2-large-finnish (FI)

5340 one-to-one EN-FI pairs, single tokens in each model's own tokenizer; fit 4547, held-out 200 (stem-disjoint).

## 1. Map-free geometry (no rotation fitted)

Debiased CKA between the English kernel and the Finnish kernel over the same concept pairs. `null95` = 95th percentile with Finnish labels shuffled. Paper, between English LM families: J-space 0.78 (87% depth), J=I 0.64, random blocks 0.57, K_S 0.91, J minus PPMI 0.72.

| kernel | depth | n | CKA | null95 | mutual 10-NN | null95 | Gram r |
|---|---|---|---|---|---|---|---|
| unembedding (J=I) | - | 5340 | 0.175 | 0.000 | 0.175 | 0.000 | 0.175 |
| co-occurrence PPMI | - | 3371 | 0.031 | 0.001 | 0.004 | 0.001 | 0.047 |
| J_space | 0.53 | 5340 | 0.376 | 0.000 | 0.289 | 0.000 | 0.376 |
| K_S | 0.53 | 5340 | 0.071 | 0.000 | 0.128 | 0.000 | 0.071 |
| J_minus_unembedding | 0.53 | 5340 | 0.282 | 0.000 | 0.035 | 0.000 | 0.282 |
| J_minus_PPMI | 0.53 | 3371 | 0.380 | 0.001 | 0.300 | 0.000 | 0.383 |
| activations_raw | 0.53 | 1598 | 0.555 | 0.001 | 0.339 | 0.001 | 0.555 |
| activations_clipped | 0.53 | 1598 | 0.564 | 0.001 | 0.345 | 0.001 | 0.564 |
| J_space_same_words_as_activations | 0.53 | 1598 | 0.409 | 0.002 | 0.312 | 0.002 | 0.413 |
| random_blocks_J | 0.53 | 5340 | 0.133 | 0.000 | 0.152 | 0.000 | 0.133 |
| random_blocks_K_S_on_trained_states | 0.53 | 5340 | 0.005 | 0.000 | 0.039 | 0.000 | 0.005 |
| J_space | 0.87 | 5340 | 0.370 | 0.000 | 0.306 | 0.000 | 0.370 |
| K_S | 0.87 | 5340 | 0.349 | 0.000 | 0.161 | 0.000 | 0.349 |
| J_minus_unembedding | 0.87 | 5340 | 0.254 | 0.000 | 0.061 | 0.000 | 0.254 |
| J_minus_PPMI | 0.87 | 3371 | 0.383 | 0.001 | 0.313 | 0.000 | 0.386 |
| activations_raw | 0.87 | 1598 | 0.211 | 0.001 | 0.152 | 0.001 | 0.211 |
| activations_clipped | 0.87 | 1598 | 0.290 | 0.001 | 0.184 | 0.000 | 0.289 |
| J_space_same_words_as_activations | 0.87 | 1598 | 0.432 | 0.002 | 0.326 | 0.001 | 0.433 |
| random_blocks_J | 0.87 | 5340 | 0.157 | 0.000 | 0.169 | 0.000 | 0.157 |
| random_blocks_K_S_on_trained_states | 0.87 | 5340 | 0.042 | 0.001 | 0.037 | 0.000 | 0.042 |

- depth 0.53: split-half lens reliability CKA EN 0.973, FI 0.975 (want > 0.95; if lower, raise --n_lens). Procrustes similarity on fit pairs 0.506 vs shuffled 0.247 (paper: 0.77 vs 0.40).
- depth 0.87: split-half lens reliability CKA EN 0.997, FI 0.997 (want > 0.95; if lower, raise --n_lens). Procrustes similarity on fit pairs 0.528 vs shuffled 0.336 (paper: 0.77 vs 0.40).

## 2. Fuel gauge: each model steered by its OWN J-lens vector (paper Sec. B)

Paper: top-1 for 92-100% of words at 53% depth; side-effect Spearman ~0.70 vs 0.01-0.04 shuffled.

| model | depth | top-1 (shift) | top-1 (abs) | target lift (nats) | median rank | side-effect rho | shuffled |
|---|---|---|---|---|---|---|---|
| en | 0.53 | 0.99 | 0.99 | 14.60 | 1 | 0.78 | 0.00 |
| en | 0.87 | 1.00 | 1.00 | 15.70 | 1 | 0.91 | -0.00 |
| fi | 0.53 | 1.00 | 1.00 | 16.65 | 1 | 0.78 | 0.00 |
| fi | 0.87 | 1.00 | 1.00 | 16.77 | 1 | 0.94 | 0.00 |

## 3. Anchored rotation across languages: steer one model with the other's vector

A held-out English word's J-lens vector, rotated into the Finnish model (and the reverse). Side-effect rho = Spearman of double-centered log-prob shifts on all non-target words vs the receiver's own vector. Paper (English LM -> English LM): rotation 0.72-0.78, ridge 0.78-0.85, J=I 0.68, shuffled ~0.

**en->fi, depth 0.53** (fit 4547, test 150, whitening eta 0.4, ridge lam0 1.0)

| map | top-1 (shift) | target lift (nats) | median rank | side-effect rho |
|---|---|---|---|---|
| receiver_own_vector | 1.00 | 16.33 | 1 | 1.00 |
| rotation | 0.46 | 8.72 | 2 | 0.50 |
| whitened_rotation | 0.45 | 8.84 | 2 | 0.50 |
| ridge_best_linear | 0.41 | 8.85 | 2 | 0.52 |
| shuffled_rotation | 0.00 | 1.98 | 2500 | -0.00 |
| unembedding_rotation_J=I | 0.07 | 3.56 | 50 | 0.07 |
| random_direction | 0.00 | 1.79 | 2221 | 0.00 |

**en->fi, depth 0.87** (fit 4547, test 150, whitening eta 1.0, ridge lam0 10.0)

| map | top-1 (shift) | target lift (nats) | median rank | side-effect rho |
|---|---|---|---|---|
| receiver_own_vector | 1.00 | 16.77 | 1 | 1.00 |
| rotation | 0.38 | 11.52 | 2 | 0.40 |
| whitened_rotation | 0.38 | 11.52 | 2 | 0.40 |
| ridge_best_linear | 0.36 | 12.14 | 2 | 0.45 |
| shuffled_rotation | 0.00 | 2.21 | 2708 | -0.02 |
| unembedding_rotation_J=I | 0.12 | 7.23 | 4 | 0.12 |
| random_direction | 0.00 | 2.15 | 2786 | -0.00 |

**fi->en, depth 0.53** (fit 4547, test 150, whitening eta 0.2, ridge lam0 1.0)

| map | top-1 (shift) | target lift (nats) | median rank | side-effect rho |
|---|---|---|---|---|
| receiver_own_vector | 0.99 | 14.51 | 1 | 1.00 |
| rotation | 0.54 | 8.57 | 1 | 0.55 |
| whitened_rotation | 0.49 | 8.59 | 2 | 0.55 |
| ridge_best_linear | 0.46 | 8.87 | 2 | 0.59 |
| shuffled_rotation | 0.00 | 1.20 | 3218 | -0.00 |
| unembedding_rotation_J=I | 0.25 | 4.98 | 5 | 0.24 |
| random_direction | 0.00 | 1.26 | 2706 | -0.02 |

**fi->en, depth 0.87** (fit 4547, test 150, whitening eta 0.4, ridge lam0 10.0)

| map | top-1 (shift) | target lift (nats) | median rank | side-effect rho |
|---|---|---|---|---|
| receiver_own_vector | 1.00 | 15.70 | 1 | 1.00 |
| rotation | 0.55 | 10.92 | 1 | 0.45 |
| whitened_rotation | 0.57 | 11.40 | 1 | 0.50 |
| ridge_best_linear | 0.53 | 12.05 | 1 | 0.56 |
| shuffled_rotation | 0.00 | 0.71 | 3286 | -0.03 |
| unembedding_rotation_J=I | 0.35 | 8.11 | 2 | 0.29 |
| random_direction | 0.00 | 1.03 | 2828 | -0.01 |

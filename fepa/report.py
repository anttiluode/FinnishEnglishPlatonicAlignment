"""Turn the JSON results into REPORT.md, with the paper's numbers alongside."""
from __future__ import annotations

import json
from pathlib import Path


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _f(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def write_report(rd: Path, cfg: dict):
    L = []
    L.append(f"# Run `{cfg['name']}`: {cfg['en_model']} (EN)  vs  {cfg['fi_model']} (FI)\n")
    V = _load(rd / "vocab.json")
    if V:
        L.append(f"{len(V['pairs'])} one-to-one EN-FI pairs, single tokens in each model's own tokenizer; "
                 f"fit {len(V['fit'])}, held-out {len(V['test'])} (stem-disjoint).\n")

    G = _load(rd / "geometry.json")
    if G:
        L.append("## 1. Map-free geometry (no rotation fitted)\n")
        L.append("Debiased CKA between the English kernel and the Finnish kernel over the same concept pairs. "
                 "`null95` = 95th percentile with Finnish labels shuffled. Paper, between English LM families: "
                 "J-space 0.78 (87% depth), J=I 0.64, random blocks 0.57, K_S 0.91, J minus PPMI 0.72.\n")
        L.append("| kernel | depth | n | CKA | null95 | mutual 10-NN | null95 | Gram r |")
        L.append("|---|---|---|---|---|---|---|---|")

        def row(name, depth, c):
            L.append(f"| {name} | {depth} | {c['n']} | {_f(c['cka'])} | {_f(c['cka_null95'])} | "
                     f"{_f(c['mknn'])} | {_f(c['mknn_null95'])} | {_f(c['gram'])} |")
        row("unembedding (J=I)", "-", G["unembedding_J=I"])
        row("co-occurrence PPMI", "-", G["cooccurrence_PPMI"])
        for d, r in G["depths"].items():
            for key in ["J_space", "K_S", "J_minus_unembedding", "J_minus_PPMI", "activations_raw",
                        "activations_clipped", "J_space_same_words_as_activations", "random_blocks_J",
                        "random_blocks_K_S_on_trained_states"]:
                if key in r:
                    row(key, d, r[key])
        L.append("")
        for d, r in G["depths"].items():
            L.append(f"- depth {d}: split-half lens reliability CKA EN {_f(r['split_half_cka_en'])}, "
                     f"FI {_f(r['split_half_cka_fi'])} (want > 0.95; if lower, raise --n_lens). "
                     f"Procrustes similarity on fit pairs {_f(r['procrustes_similarity_fit'])} vs shuffled "
                     f"{_f(r['procrustes_similarity_shuffled'])} (paper: 0.77 vs 0.40).")
        L.append("")

    for side in ["en", "fi"]:
        S = _load(rd / f"selfsteer_{side}.json")
        if S:
            if side == "en":
                L.append("## 2. Fuel gauge: each model steered by its OWN J-lens vector (paper Sec. B)\n")
                L.append("Paper: top-1 for 92-100% of words at 53% depth; side-effect Spearman ~0.70 vs 0.01-0.04 shuffled.\n")
                L.append("| model | depth | top-1 (shift) | top-1 (abs) | target lift (nats) | median rank | side-effect rho | shuffled |")
                L.append("|---|---|---|---|---|---|---|---|")
            for d, r in S.items():
                L.append(f"| {side} | {d} | {_f(r['top1_by_shift'], 2)} | {_f(r['top1_by_logprob'], 2)} | "
                         f"{_f(r['target_lift_nats'], 2)} | {_f(r['median_target_rank'], 0)} | "
                         f"{_f(r['side_effect_spearman'], 2)} | {_f(r['side_effect_spearman_shuffled_words'], 2)} |")
    L.append("")

    T = _load(rd / "transfer.json")
    if T:
        L.append("## 3. Anchored rotation across languages: steer one model with the other's vector\n")
        L.append("A held-out English word's J-lens vector, rotated into the Finnish model (and the reverse). "
                 "Side-effect rho = Spearman of double-centered log-prob shifts on all non-target words vs the "
                 "receiver's own vector. Paper (English LM -> English LM): rotation 0.72-0.78, ridge 0.78-0.85, "
                 "J=I 0.68, shuffled ~0.\n")
        for direc, dd in T.items():
            for d, r in dd.items():
                L.append(f"**{direc}, depth {d}** (fit {r['n_fit']}, test {r['n_test']}, "
                         f"whitening eta {r['_eta']}, ridge lam0 {r['_lam0']})\n")
                L.append("| map | top-1 (shift) | target lift (nats) | median rank | side-effect rho |")
                L.append("|---|---|---|---|---|")
                for name, m in r.items():
                    if name.startswith("_") or not isinstance(m, dict):
                        continue
                    L.append(f"| {name} | {_f(m['top1_by_shift'], 2)} | {_f(m['target_lift_nats'], 2)} | "
                             f"{_f(m['median_target_rank'], 0)} | {_f(m.get('side_effect_spearman'), 2)} |")
                L.append("")

    W = _load(rd / "gw.json")
    if W:
        L.append("## 4. Zero-anchor matching (not in the paper)\n")
        L.append("Gromov-Wasserstein on the two kernels, with unmatched distractor words on both sides and the "
                 "Finnish order shuffled; hyperparameters chosen by the GW objective only. Then label-free "
                 "Procrustes + CSLS refinement. p@1 = share of English words whose top Finnish match is the "
                 "dictionary translation.\n")
        L.append("| N pairs | kernel | chance | GW p@1 | GW p@10 | refined p@1 (last) | seeds |")
        L.append("|---|---|---|---|---|---|---|")
        for N, r in W.items():
            if not N.isdigit():
                continue
            for kind, m in r.items():
                if not isinstance(m, dict):
                    continue
                ref = m.get("refined_p@1") or [None]
                L.append(f"| {N} | {kind} | {_f(r['chance_p@1'], 4)} | {_f(m.get('gw_p@1'))} | "
                         f"{_f(m.get('gw_p@10'))} | {_f(ref[-1])} | {m.get('n_seed_mutual_nn', '-')} |")
        L.append("")
        L.append("Calibration from tests/test_gw.py (synthetic, isotropic noise): this solver recovers ~100% of a "
                 "hidden relabeling at kernel CKA >= 0.95 and falls to chance by CKA ~0.88. Compare with the CKA "
                 "rows in section 1.\n")
        if "few_anchor" in W:
            L.append("### Few-anchor Rosetta\n")
            L.append(f"k known pairs -> rotation -> label-free refinement over all words (distractors included); "
                     f"p@1 on held-out pairs. Chance {_f(W['few_anchor_chance_p@1'], 4)}.\n")
            ks = list(next(iter(W["few_anchor"].values())).keys())
            L.append("| kernel | " + " | ".join(f"k={k}" for k in ks) + " |")
            L.append("|---|" + "---|" * len(ks))
            for kind, r in W["few_anchor"].items():
                L.append(f"| {kind} | " + " | ".join(
                    f"{_f(r[k]['anchors_only_p@1'], 2)} -> {_f(r[k]['refined_p@1'], 2)}" for k in ks) + " |")
            L.append("")

    (rd / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(f"[report] wrote {rd / 'REPORT.md'}")

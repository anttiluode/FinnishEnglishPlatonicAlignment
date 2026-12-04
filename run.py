"""English-only LM vs Finnish-only LM: do their J-spaces agree up to a rotation?

Stages (run in order, each saves to runs/<name>/ and can be rerun alone):
  vocab      EN-FI dictionary -> pairs that are single tokens in EACH model's own tokenizer
  passages   128-token passages: WikiText-103 (EN), Finnish Wikipedia (FI)
  lens       J-lens M_l = J_l^T at 53% and 87% depth + hidden stats      (GPU, the long one)
  random     random-block control lens (blocks re-initialized)            (GPU, optional)
  geometry   map-free kernel alignment EN vs FI + all controls            (CPU)
  selfsteer  paper Sec. B fuel gauge: each model steered by its own v_s    (GPU)
  transfer   anchored rotation EN->FI and FI->EN, steering + side effects  (GPU)
  gw         zero-anchor matching (Gromov-Wasserstein), J vs J=I control   (GPU if available)
  report     REPORT.md from everything above
  all        everything in order

Example:  python run.py all
          python run.py lens --side fi
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from fepa import arch, data, geometry as geo, gw as gwm, jlens, maps, steer

DEFAULTS = dict(
    name="default",
    en_model="EleutherAI/pythia-410m",
    fi_model="Finnish-NLP/gpt2-large-finnish",
    depths=[0.53, 0.87],
    T=128,
    n_lens=48,        # passages for the J-lens (paper: 256; split-half check tells if enough)
    n_stats=3000,     # passages for covariance / activations / co-occurrence
    n_steer=16,       # held-out prompts for steering (paper: 16)
    n_random=8,       # passages for the random-block lens
    chunk=16,         # cotangents per backward (lower if out of memory)
    n_test=200,       # held-out pairs (stem-disjoint)
    n_steer_words=150,
    min_occ=3,        # min occurrences for a word's activation mean
    gw_sizes=[100, 300, 1000],
    en_text=None, fi_text=None,
    dict_path=None,
    dtype="bfloat16",
    device="cuda" if torch.cuda.is_available() else "cpu",
    seed=0,
)


# ----------------------------------------------------------------- helpers
def rdir(cfg) -> Path:
    p = Path("runs") / cfg["name"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def sdir(cfg, side) -> Path:
    p = rdir(cfg) / side
    p.mkdir(parents=True, exist_ok=True)
    return p


def model_name(cfg, side):
    return cfg["en_model"] if side == "en" else cfg["fi_model"]


def dtype_of(cfg):
    return getattr(torch, cfg["dtype"])


def load_vocab(cfg):
    return json.loads((rdir(cfg) / "vocab.json").read_text(encoding="utf-8"))


def side_ids(V, side):
    pid = [p[f"{side}_id"] for p in V["pairs"]]
    did = [d["id"] for d in V[f"{side}_distractors"]]
    return pid, did


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----------------------------------------------------------------- stages
def stage_vocab(cfg):
    from transformers import AutoTokenizer
    print("[vocab]")
    tok_en = AutoTokenizer.from_pretrained(cfg["en_model"])
    tok_fi = AutoTokenizer.from_pretrained(cfg["fi_model"])
    dpath = Path(cfg["dict_path"]) if cfg["dict_path"] else Path("data") / "en-fi.txt"
    if not cfg["dict_path"]:
        data.download_dictionary(dpath)
    pairs = data.read_dictionary(dpath)
    V = data.build_vocab(pairs, tok_en, tok_fi, n_test=cfg["n_test"], seed=cfg["seed"])
    save_json(V, rdir(cfg) / "vocab.json")
    print(f"  {len(V['pairs'])} one-to-one single-token pairs  "
          f"(fit {len(V['fit'])}, test {len(V['test'])}, distractors "
          f"{len(V['en_distractors'])} en / {len(V['fi_distractors'])} fi)")
    print("  examples:", ", ".join(f"{p['en']}={p['fi']}" for p in V["pairs"][:12]))


def stage_passages(cfg, side):
    from transformers import AutoTokenizer
    print(f"[passages:{side}]")
    tok = AutoTokenizer.from_pretrained(model_name(cfg, side))
    n = cfg["n_lens"] + cfg["n_stats"] + cfg["n_steer"]
    texts = data.iter_texts(side, cfg[f"{side}_text"])
    P = data.make_passages(tok, texts, n, cfg["T"], seed=cfg["seed"])
    a, b = cfg["n_lens"], cfg["n_lens"] + cfg["n_stats"]
    torch.save({"lens": P[:a], "stats": P[a:b], "steer": P[b:]}, sdir(cfg, side) / "passages.pt")
    print(f"  {P.shape[0]} passages of {cfg['T']} tokens")


def stage_lens(cfg, side, random_blocks=False):
    tag = "random" if random_blocks else "lens"
    print(f"[{tag}:{side}] {model_name(cfg, side)}")
    V = load_vocab(cfg)
    P = torch.load(sdir(cfg, side) / "passages.pt")
    model, _ = arch.load_model(model_name(cfg, side), cfg["device"], dtype_of(cfg))
    blocks, norm = arch.find_parts(model)
    n_blocks = len(blocks)
    layers = {str(f): arch.layer_index(n_blocks, f) for f in cfg["depths"]}
    print(f"  {n_blocks} blocks, d={arch.hidden_size(model)}, lens layers {layers}")
    if random_blocks:
        jlens.randomize_blocks(model, seed=cfg["seed"])
        passages = P["lens"][: cfg["n_random"]]
    else:
        passages = P["lens"]
    t0 = time.time()
    L = jlens.compute_lens(model, passages, list(layers.values()), chunk=cfg["chunk"], device=cfg["device"])
    pid, did = side_ids(V, side)
    ids = pid + did
    U = arch.folded_readout(model, norm, ids)
    out = {"layers": layers, "n_blocks": n_blocks, "ids": ids, "U": U,
           "M": {k: v["M"] for k, v in L.items()},
           "M_even": {k: v["M_even"] for k, v in L.items()},
           "M_odd": {k: v["M_odd"] for k, v in L.items()},
           "minutes": (time.time() - t0) / 60}
    torch.save(out, sdir(cfg, side) / f"{tag}.pt")
    print(f"  lens done in {out['minutes']:.1f} min")
    if not random_blocks:
        print("  hidden-state statistics ...")
        S = jlens.hidden_stats(model, P["stats"], list(layers.values()), pid, device=cfg["device"])
        torch.save(S, sdir(cfg, side) / "stats.pt")
    del model
    free()


def load_side(cfg, side, which="lens"):
    L = torch.load(sdir(cfg, side) / f"{which}.pt")
    S = torch.load(sdir(cfg, side) / "stats.pt") if (sdir(cfg, side) / "stats.pt").exists() else None
    return L, S


def jvecs(L, frac, n=None, key="M"):
    """J-lens vectors v_t = M u_t for the first n readout ids (pairs) or all."""
    k = L["layers"][str(frac)]
    U = L["U"] if n is None else L["U"][:n]
    return U @ L[key][k].T


def stage_geometry(cfg):
    print("[geometry]")
    V = load_vocab(cfg)
    n = len(V["pairs"])
    Le, Se = load_side(cfg, "en")
    Lf, Sf = load_side(cfg, "fi")
    Re = torch.load(sdir(cfg, "en") / "random.pt") if (sdir(cfg, "en") / "random.pt").exists() else None
    Rf = torch.load(sdir(cfg, "fi") / "random.pt") if (sdir(cfg, "fi") / "random.pt").exists() else None
    res = {"n_pairs": n, "depths": {}}
    KUe = geo.cos_kernel(Le["U"][:n]); KUf = geo.cos_kernel(Lf["U"][:n])
    res["unembedding_J=I"] = geo.compare(KUe, KUf)
    # PMI control (same corpus statistics the old repo used, now as a baseline)
    Pe = geo.ppmi_rows(Se["cooc"]); Pf = geo.ppmi_rows(Sf["cooc"])
    pm = ((Se["cooc"].sum(1) > 0) & (Sf["cooc"].sum(1) > 0)).nonzero().flatten()
    KPe = geo.cos_kernel(Pe[pm]); KPf = geo.cos_kernel(Pf[pm])
    res["cooccurrence_PPMI"] = geo.compare(KPe, KPf)
    for f in cfg["depths"]:
        ke, kf = Le["layers"][str(f)], Lf["layers"][str(f)]
        r = {}
        Ve, Vf = jvecs(Le, f, n), jvecs(Lf, f, n)
        KJe, KJf = geo.cos_kernel(Ve), geo.cos_kernel(Vf)
        r["J_space"] = geo.compare(KJe, KJf)
        # split-half reliability inside each model (is n_lens enough?)
        r["split_half_cka_en"] = geo.debiased_cka(geo.cos_kernel(jvecs(Le, f, n, "M_even")),
                                                  geo.cos_kernel(jvecs(Le, f, n, "M_odd")))
        r["split_half_cka_fi"] = geo.debiased_cka(geo.cos_kernel(jvecs(Lf, f, n, "M_even")),
                                                  geo.cos_kernel(jvecs(Lf, f, n, "M_odd")))
        # J-space with each model's own unembedding kernel regressed out (Sec. F)
        r["J_minus_unembedding"] = geo.compare(geo.regress_out(KJe, [KUe]), geo.regress_out(KJf, [KUf]))
        # J-space with co-occurrence regressed out (Sec. G)
        r["J_minus_PPMI"] = geo.compare(geo.regress_out(KJe[np.ix_(pm, pm)], [KPe]),
                                        geo.regress_out(KJf[np.ix_(pm, pm)], [KPf]))
        # basis-invariant K_S (Sec. T)
        KSe = geo.cos_kernel(geo.ks_vectors(Ve, Se[ke]["cov"]))
        KSf = geo.cos_kernel(geo.ks_vectors(Vf, Sf[kf]["cov"]))
        r["K_S"] = geo.compare(KSe, KSf)
        # activations (mean state at word occurrences), raw and clipped
        occ = ((Se["act_count"] >= cfg["min_occ"]) & (Sf["act_count"] >= cfg["min_occ"])).nonzero().flatten()
        if len(occ) > 20:
            Ae, Af = Se[ke]["act_mean"][occ], Sf[kf]["act_mean"][occ]
            r["activations_raw"] = geo.compare(geo.cos_kernel(Ae), geo.cos_kernel(Af))
            r["activations_clipped"] = geo.compare(geo.cos_kernel(geo.clip95(Ae)), geo.cos_kernel(geo.clip95(Af)))
            r["J_space_same_words_as_activations"] = geo.compare(KJe[np.ix_(occ, occ)], KJf[np.ix_(occ, occ)])
        if Re is not None and Rf is not None:
            r["random_blocks_J"] = geo.compare(geo.cos_kernel(jvecs(Re, f, n)), geo.cos_kernel(jvecs(Rf, f, n)))
            r["random_blocks_K_S_on_trained_states"] = geo.compare(
                geo.cos_kernel(geo.ks_vectors(jvecs(Re, f, n), Se[ke]["cov"])),
                geo.cos_kernel(geo.ks_vectors(jvecs(Rf, f, n), Sf[kf]["cov"])))
        fit = torch.tensor(V["fit"])
        r["procrustes_similarity_fit"] = maps.procrustes_similarity(geo.center(Ve[fit]), geo.center(Vf[fit]))
        g = torch.Generator().manual_seed(1)
        perm = fit[torch.randperm(len(fit), generator=g)]
        r["procrustes_similarity_shuffled"] = maps.procrustes_similarity(geo.center(Ve[fit]), geo.center(Vf[perm]))
        res["depths"][str(f)] = r
        print(f"  depth {f}: J-space CKA {r['J_space']['cka']:.3f} (null95 {r['J_space']['cka_null95']:.3f}),"
              f" J=I {res['unembedding_J=I']['cka']:.3f}, K_S {r['K_S']['cka']:.3f}")
    save_json(res, rdir(cfg) / "geometry.json")


def stage_selfsteer(cfg, side):
    print(f"[selfsteer:{side}]")
    V = load_vocab(cfg)
    n = len(V["pairs"])
    L, S = load_side(cfg, side)
    P = torch.load(sdir(cfg, side) / "passages.pt")
    model, _ = arch.load_model(model_name(cfg, side), cfg["device"], dtype_of(cfg))
    cand = [p[f"{side}_id"] for p in V["pairs"]]
    test = V["test"][: cfg["n_steer_words"]]
    out = {}
    base_cache = {}
    for f in cfg["depths"]:
        k = L["layers"][str(f)]
        Vv = jvecs(L, f, n)
        deltas = Vv[test]
        if k not in base_cache:
            base_cache[k] = steer.steer_logprobs(model, k, P["steer"], None, 0, cand, device=cfg["device"])
        st = steer.steer_logprobs(model, k, P["steer"], deltas, S[k]["median_norm"], cand, device=cfg["device"])
        vhat = deltas / deltas.norm(dim=1, keepdim=True)
        pred = (vhat @ Vv.T).numpy()  # first-order prediction v_t . v_hat_s  (Eq. 6)
        res, _ = steer.score(st, base_cache[k], test, reference=pred)
        rng = np.random.default_rng(0)
        perm = rng.permutation(pred.shape[1])
        res_null, _ = steer.score(st, base_cache[k], test, reference=pred[:, perm])
        res["side_effect_spearman_shuffled_words"] = res_null["side_effect_spearman"]
        out[str(f)] = res
        print(f"  depth {f}: top-1 {res['top1_by_shift']:.2f} (by shift) / {res['top1_by_logprob']:.2f} (abs),"
              f" lift {res['target_lift_nats']:.2f} nats, side-effect rho {res['side_effect_spearman']:.2f}")
    save_json(out, rdir(cfg) / f"selfsteer_{side}.json")
    del model
    free()


def stage_transfer(cfg):
    print("[transfer]")
    V = load_vocab(cfg)
    n = len(V["pairs"])
    fit = torch.tensor(V["fit"]); test = V["test"][: cfg["n_steer_words"]]
    sides = {"en": load_side(cfg, "en"), "fi": load_side(cfg, "fi")}
    out = {}
    for A, B in [("en", "fi"), ("fi", "en")]:
        LA, SA = sides[A]; LB, SB = sides[B]
        P = torch.load(sdir(cfg, B) / "passages.pt")
        model, _ = arch.load_model(model_name(cfg, B), cfg["device"], dtype_of(cfg))
        cand = [p[f"{B}_id"] for p in V["pairs"]]
        out[f"{A}->{B}"] = {}
        for f in cfg["depths"]:
            kB = LB["layers"][str(f)]
            XA, XB = jvecs(LA, f, n), jvecs(LB, f, n)
            mA, mB = XA[fit].mean(0), XB[fit].mean(0)
            Ms = maps.fit_all(XA[fit] - mA, XB[fit] - mB, seed=cfg["seed"])
            UA, UB = LA["U"][:n], LB["U"][:n]
            muA, muB = UA[fit].mean(0), UB[fit].mean(0)
            R_U = maps.procrustes(UA[fit] - muA, UB[fit] - muB)
            src = XA[test] - mA
            deltas = {
                "receiver_own_vector": XB[test] - mB,
                "rotation": src @ Ms["rotation"].T,
                "whitened_rotation": src @ Ms["whitened_rotation"].T,
                "ridge_best_linear": src @ Ms["ridge"].T,
                "shuffled_rotation": src @ Ms["shuffled_rotation"].T,
                "unembedding_rotation_J=I": (UA[test] - muA) @ R_U.T,
                "random_direction": torch.randn(len(test), XB.shape[1], generator=torch.Generator().manual_seed(7)),
            }
            scale = SB[kB]["median_centered_norm"]
            base = steer.steer_logprobs(model, kB, P["steer"], None, 0, cand, device=cfg["device"])
            own = steer.steer_logprobs(model, kB, P["steer"], deltas["receiver_own_vector"], scale, cand,
                                       device=cfg["device"])
            _, D_own = steer.score(own, base, test)
            r = {"_eta": Ms["_eta"], "_lam0": Ms["_lam0"], "n_fit": len(fit), "n_test": len(test)}
            for name, dl in deltas.items():
                st = own if name == "receiver_own_vector" else steer.steer_logprobs(
                    model, kB, P["steer"], dl, scale, cand, device=cfg["device"])
                res, _ = steer.score(st, base, test, reference=D_own)
                r[name] = res
            out[f"{A}->{B}"][str(f)] = r
            print(f"  {A}->{B} depth {f}: rotation top-1 {r['rotation']['top1_by_shift']:.2f}, "
                  f"side-effect rho {r['rotation']['side_effect_spearman']:.2f} | ridge "
                  f"{r['ridge_best_linear']['side_effect_spearman']:.2f} | J=I "
                  f"{r['unembedding_rotation_J=I']['side_effect_spearman']:.2f} | shuffled "
                  f"{r['shuffled_rotation']['side_effect_spearman']:.2f}")
        del model
        free()
    save_json(out, rdir(cfg) / "transfer.json")


def stage_gw(cfg):
    print("[gw] zero-anchor matching")
    V = load_vocab(cfg)
    n = len(V["pairs"])
    Le, Se = load_side(cfg, "en")
    Lf, Sf = load_side(cfg, "fi")
    nde, ndf = len(V["en_distractors"]), len(V["fi_distractors"])
    rng = np.random.default_rng(cfg["seed"])
    out = {}
    deep = str(cfg["depths"][-1]); mid = str(cfg["depths"][0])

    def vectors(L, S, kind, sel):
        if kind == "U (J=I)":
            return L["U"][sel]
        f = deep if kind.endswith("late") else mid
        Vv = jvecs(L, float(f))[sel]
        if kind.startswith("K_S"):
            return geo.ks_vectors(Vv, S[L["layers"][f]]["cov"])
        return Vv

    kinds = [f"J late", f"J mid", "K_S late", "U (J=I)"]
    for N in cfg["gw_sizes"]:
        N = min(N, n)
        nd_e = min(nde, max(1, N // 4)); nd_f = min(ndf, max(1, N // 4))
        sel_e = list(range(N)) + [n + i for i in range(nd_e)]
        order_f = rng.permutation(N + nd_f)  # shuffled Finnish side
        base_f = list(range(N)) + [n + i for i in range(nd_f)]
        sel_f = [base_f[i] for i in order_f]
        pos_f = {orig: j for j, orig in enumerate(sel_f)}
        gold = {i: pos_f[i] for i in range(N)}  # EN pair i -> its FI word's position
        out[str(N)] = {"n_en": len(sel_e), "n_fi": len(sel_f), "chance_p@1": 1.0 / len(sel_f)}
        for kind in kinds:
            Xe = vectors(Le, Se, kind, sel_e); Xf = vectors(Lf, Sf, kind, sel_f)
            Ke, Kf = geo.cos_kernel(Xe), geo.cos_kernel(Xf)
            T, info = gwm.gw_match(Ke, Kf, seed=cfg["seed"])
            r = dict(info)
            if T is None:
                r["error"] = "GW produced no finite coupling"
                out[str(N)][kind] = r
                continue
            r["gw_p@1"] = gwm.precision_at(T, gold, 1)
            r["gw_p@10"] = gwm.precision_at(T, gold, 10)
            i0, j0 = gwm.mutual_nn(torch.tensor(T))
            hist = gwm.refine(Xe, Xf, i0, j0)
            r["n_seed_mutual_nn"] = int(len(i0))
            r["refined_p@1"] = [gwm.precision_at(S_, gold, 1) for S_ in hist]
            out[str(N)][kind] = r
            print(f"  N={N} {kind:9s}: GW p@1 {r['gw_p@1']:.3f}  refined "
                  f"{(r['refined_p@1'][-1] if r['refined_p@1'] else float('nan')):.3f}  "
                  f"(chance {out[str(N)]['chance_p@1']:.4f})")
    # Few-anchor Rosetta: k known pairs (the stone's parallel text), rotation on them,
    # then label-free refinement over ALL words incl. distractors; scored on held-out pairs.
    fit = V["fit"]; test = V["test"]
    sel_e = list(range(n)) + [n + i for i in range(nde)]
    sel_f = list(range(n)) + [n + i for i in range(ndf)]
    gold = {t: t for t in test}
    few = {}
    g = np.random.default_rng(cfg["seed"])
    for kind in kinds:
        Xe = vectors(Le, Se, kind, sel_e); Xf = vectors(Lf, Sf, kind, sel_f)
        few[kind] = {}
        for k in [10, 25, 50, 100, len(fit)]:
            k = min(k, len(fit))
            seeds = torch.tensor(sorted(g.choice(fit, size=k, replace=False).tolist()))
            hist = gwm.refine(Xe, Xf, seeds, seeds, iters=6)
            few[kind][str(k)] = {"anchors_only_p@1": gwm.precision_at(hist[0], gold, 1) if hist else float("nan"),
                                 "refined_p@1": gwm.precision_at(hist[-1], gold, 1) if hist else float("nan")}
        print(f"  few-anchor {kind:9s}: " + "  ".join(
            f"k={k}: {v['anchors_only_p@1']:.2f}->{v['refined_p@1']:.2f}" for k, v in few[kind].items()))
    out["few_anchor"] = few
    out["few_anchor_chance_p@1"] = 1.0 / len(sel_f)
    save_json(out, rdir(cfg) / "gw.json")


def stage_report(cfg):
    from fepa.report import write_report
    write_report(rdir(cfg), cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--side", choices=["en", "fi", "both"], default="both")
    for k, v in DEFAULTS.items():
        if isinstance(v, list):
            ap.add_argument(f"--{k}", type=type(v[0]), nargs="+", default=v)
        elif v is None:
            ap.add_argument(f"--{k}", default=None)
        else:
            ap.add_argument(f"--{k}", type=type(v), default=v)
    a = ap.parse_args()
    cfg = {k: getattr(a, k) for k in DEFAULTS}
    rd = rdir(cfg)
    save_json(cfg, rd / "config.json")
    sides = ["en", "fi"] if a.side == "both" else [a.side]
    torch.manual_seed(cfg["seed"])
    st = a.stage
    if st in ("vocab", "all"):
        stage_vocab(cfg)
    if st in ("passages", "all"):
        for s in sides:
            stage_passages(cfg, s)
    if st in ("lens", "all"):
        for s in sides:
            stage_lens(cfg, s)
    if st in ("random", "all"):
        for s in sides:
            stage_lens(cfg, s, random_blocks=True)
    if st in ("geometry", "all"):
        stage_geometry(cfg)
    if st in ("selfsteer", "all"):
        for s in sides:
            stage_selfsteer(cfg, s)
    if st in ("transfer", "all"):
        stage_transfer(cfg)
    if st in ("gw", "all"):
        stage_gw(cfg)
    if st in ("report", "all"):
        stage_report(cfg)


if __name__ == "__main__":
    main()

"""Causal steering (paper Eq. 5-7) and its scoring.

h_{l,p} <- h_{l,p} + scale * delta_hat   for all positions p >= 16
of 16 held-out 128-token prompts; we read the log-probability of every
candidate word at every position p >= 16 and average.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import spearmanr

from .arch import _get_hs, _set_hs, find_parts


@torch.no_grad()
def steer_logprobs(model, layer: int, prompts: torch.Tensor, deltas: torch.Tensor | None,
                   scale: float, cand_ids: list[int], start: int = 16, device: str = "cuda"):
    """Return [S, C] mean log-probs of candidates (S = number of deltas), or [C] if deltas is None."""
    blocks, _ = find_parts(model)
    cand = torch.tensor(cand_ids, device=device)
    cur = {"d": None}

    def pre(mod, args, kwargs):
        if cur["d"] is None:
            return None
        hs, pos = _get_hs(args, kwargs)
        hs = hs.clone()
        hs[:, start:, :] += cur["d"].to(hs.dtype)
        return _set_hs(args, kwargs, hs, pos)

    h = blocks[layer].register_forward_pre_hook(pre, with_kwargs=True)
    x = prompts.to(device)

    def run():
        logits = model(input_ids=x, use_cache=False).logits[:, start:, :].float()
        lp = torch.log_softmax(logits, dim=-1)[..., cand]  # [N, T-start, C]
        return lp.mean(dim=(0, 1)).cpu()

    try:
        if deltas is None:
            cur["d"] = None
            return run()
        out = []
        for dvec in deltas:
            u = dvec / dvec.norm().clamp(min=1e-12)
            cur["d"] = (scale * u).to(device)
            out.append(run())
        return torch.stack(out)
    finally:
        h.remove()


def double_center(D: np.ndarray) -> np.ndarray:
    return D - D.mean(1, keepdims=True) - D.mean(0, keepdims=True) + D.mean()


def score(steered: torch.Tensor, base: torch.Tensor, target_cols: list[int],
          reference: np.ndarray | None = None) -> dict:
    """steered [S, C], base [C]; target_cols[s] = candidate column of row s's target.

    reference: either a [S, C] prediction (self-steer: v_t . v_hat_s) or the
    receiver-own-vector shifts; side effects are compared on non-target columns.
    """
    D = (steered - base.unsqueeze(0)).numpy()
    St = steered.numpy()
    rows = np.arange(len(target_cols))
    tc = np.array(target_cols)
    top1_shift = float(np.mean(D.argmax(1) == tc))
    top1_abs = float(np.mean(St.argmax(1) == tc))
    target_lift = float(np.mean(D[rows, tc]))
    # rank of target among candidates by shift (1 = best)
    rank = (D > D[rows, tc][:, None]).sum(1) + 1
    res = {"top1_by_shift": top1_shift, "top1_by_logprob": top1_abs,
           "target_lift_nats": target_lift, "median_target_rank": float(np.median(rank)),
           "n_candidates": int(D.shape[1])}
    if reference is not None:
        Dc = double_center(D)
        Rc = double_center(reference) if reference.shape == D.shape else reference
        rhos = []
        for s in rows:
            mask = np.ones(D.shape[1], bool); mask[tc[s]] = False
            r = spearmanr(Dc[s, mask], Rc[s, mask]).statistic
            if np.isfinite(r):
                rhos.append(r)
        res["side_effect_spearman"] = float(np.mean(rhos)) if rhos else float("nan")
    return res, D

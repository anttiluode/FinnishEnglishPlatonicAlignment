"""The Jacobian lens (paper Eq. 1-2) and hidden-state statistics.

J_l = E_{x,p} [ sum_{p' >= p} d h_{L,p'} / d h_{l,p} ]        (d x d)

We store M_l = J_l^T, so a word's J-lens vector is v_t = M_l u_t.

How: for a basis vector e_i put cotangent e_i on h_L at EVERY position p'
and backprop to h_l. Causality makes the gradient at position p equal to
sum_{p'>=p} (d h_{L,p'} / d h_{l,p})^T e_i. Averaging over p and passages gives
column i of M_l. One passage is copied B times in a batch, each copy carrying a
different e_i, so B columns come out of one backward pass (plain autograd, no
vmap -> works with any attention kernel). Blocks before the shallowest lens layer
run without a graph, so only the top part of the model is differentiated.
"""
from __future__ import annotations

import time

import torch

from .arch import StopForward, _get_hs, _set_hs, find_parts


def compute_lens(model, passages: torch.Tensor, layer_ids: list[int], chunk: int = 16,
                 device: str = "cuda", log_every: int = 1):
    blocks, norm = find_parts(model)
    d = model.get_output_embeddings().weight.shape[1]
    layer_ids = sorted(set(layer_ids))
    first = layer_ids[0]
    # sums for the two split halves (even / odd passages) -> reliability check
    S = {k: [torch.zeros(d, d, dtype=torch.float64), torch.zeros(d, d, dtype=torch.float64)]
         for k in layer_ids}
    npos = [0, 0]
    state: dict = {}

    def make_pre(k):
        def pre(mod, args, kwargs):
            hs, pos = _get_hs(args, kwargs)
            if k == first:
                torch.set_grad_enabled(True)  # graph starts here
                hs = hs.detach().requires_grad_(True)
                state[k] = hs
                return _set_hs(args, kwargs, hs, pos)
            state[k] = hs
            return None
        return pre

    def norm_pre(mod, args, kwargs):
        state["L"] = args[0] if args else next(iter(kwargs.values()))
        raise StopForward

    handles = [blocks[k].register_forward_pre_hook(make_pre(k), with_kwargs=True) for k in layer_ids]
    handles.append(norm.register_forward_pre_hook(norm_pre, with_kwargs=True))
    t0 = time.time()
    n_chunks = (d + chunk - 1) // chunk
    try:
        for pi, x in enumerate(passages):
            half = pi % 2
            T = x.shape[0]
            for c in range(n_chunks):
                idx = list(range(c * chunk, min(d, (c + 1) * chunk)))
                B = len(idx)
                ids = x.unsqueeze(0).repeat(B, 1).to(device)
                state.clear()
                with torch.no_grad():
                    try:
                        model(input_ids=ids, use_cache=False)
                    except StopForward:
                        pass
                hL = state["L"]
                cot = torch.zeros_like(hL)
                cot[torch.arange(B, device=cot.device), :, torch.tensor(idx, device=cot.device)] = 1.0
                grads = torch.autograd.grad(hL, [state[k] for k in layer_ids], grad_outputs=cot)
                for k, g in zip(layer_ids, grads):
                    # g: [B, T, d]; sum over positions p -> [B, d]; column idx of M
                    S[k][half][:, idx] += g.float().sum(dim=1).double().T.cpu()
                del grads, hL, cot
                state.clear()
            npos[half] += T
            if log_every and (pi + 1) % log_every == 0:
                el = time.time() - t0
                eta = el / (pi + 1) * (len(passages) - pi - 1)
                print(f"    lens passage {pi + 1}/{len(passages)}  {el / 60:.1f} min  ETA {eta / 60:.1f} min",
                      flush=True)
    finally:
        for h in handles:
            h.remove()
        torch.set_grad_enabled(True)
    out = {}
    for k in layer_ids:
        a, b = S[k]
        Ma = (a / max(npos[0], 1)).float()
        Mb = (b / max(npos[1], 1)).float()
        Mall = ((a + b) / max(sum(npos), 1)).float()
        out[k] = {"M": Mall, "M_even": Ma, "M_odd": Mb}
    return out


@torch.no_grad()
def hidden_stats(model, passages: torch.Tensor, layer_ids: list[int], vocab_ids: list[int],
                 batch: int = 16, device: str = "cuda", start: int = 16, ctx_vocab: int = 10000,
                 window: int = 4, max_norm_samples: int = 50000, seed: int = 0):
    """One no-grad pass over held-out passages collecting, per lens layer:
      * covariance Sigma_h (for the basis-invariant kernel K_S, paper Sec. T)
      * median ||h|| and median centered ||h - mean|| (steering step sizes)
      * mean state at occurrences of each vocab word (activation kernel K_h)
    plus token co-occurrence counts for the PMI control (paper Sec. G).
    """
    blocks, norm = find_parts(model)
    d = model.get_output_embeddings().weight.shape[1]
    layer_ids = sorted(set(layer_ids))
    vid = torch.tensor(vocab_ids)
    lookup = {int(t): i for i, t in enumerate(vocab_ids)}
    W = len(vocab_ids)
    acc = {k: {"s1": torch.zeros(d, dtype=torch.float64), "s2": torch.zeros(d, d, dtype=torch.float64),
               "n": 0, "samples": [], "act": torch.zeros(W, d, dtype=torch.float64)} for k in layer_ids}
    act_n = torch.zeros(W, dtype=torch.long)
    state = {}

    def make_pre(k):
        def pre(mod, args, kwargs):
            hs, _ = _get_hs(args, kwargs)
            state[k] = hs
        return pre

    def norm_pre(mod, args, kwargs):
        raise StopForward

    handles = [blocks[k].register_forward_pre_hook(make_pre(k), with_kwargs=True) for k in layer_ids]
    handles.append(norm.register_forward_pre_hook(norm_pre, with_kwargs=True))
    g = torch.Generator().manual_seed(seed)
    per_batch_samples = max(1, max_norm_samples // max(1, (len(passages) + batch - 1) // batch))
    try:
        for b0 in range(0, len(passages), batch):
            x = passages[b0:b0 + batch]
            state.clear()
            try:
                model(input_ids=x.to(device), use_cache=False)
            except StopForward:
                pass
            ids_flat = x[:, start:].reshape(-1)
            is_v = torch.isin(ids_flat, vid)
            widx = torch.tensor([lookup[int(t)] for t in ids_flat[is_v]], dtype=torch.long)
            act_n.index_add_(0, widx, torch.ones_like(widx))
            for k in layer_ids:
                h = state[k][:, start:, :].float().reshape(-1, d).cpu().double()
                a = acc[k]
                a["s1"] += h.sum(0)
                a["s2"] += h.T @ h
                a["n"] += h.shape[0]
                sel = torch.randint(0, h.shape[0], (per_batch_samples,), generator=g)
                a["samples"].append(h[sel].float())
                if widx.numel():
                    a["act"].index_add_(0, widx, h[is_v])
    finally:
        for hd in handles:
            hd.remove()
    out = {"act_count": act_n}
    for k in layer_ids:
        a = acc[k]
        n = a["n"]
        mu = a["s1"] / n
        cov = a["s2"] / n - torch.outer(mu, mu)
        smp = torch.cat(a["samples"])
        out[k] = {
            "mean": mu.float(), "cov": cov.float(),
            "median_norm": float(smp.norm(dim=1).median()),
            "median_centered_norm": float((smp - mu.float()).norm(dim=1).median()),
            "act_mean": (a["act"] / act_n.clamp(min=1).unsqueeze(1)).float(),
        }
    # --- co-occurrence counts (PMI control), token level, window +-`window`
    flat = passages.reshape(-1)
    counts = torch.bincount(flat, minlength=int(flat.max()) + 1)
    ctx_ids = torch.argsort(counts, descending=True)[:ctx_vocab]
    ctx_lookup = torch.full((counts.numel(),), -1, dtype=torch.long)
    ctx_lookup[ctx_ids] = torch.arange(ctx_ids.numel())
    C = torch.zeros(W, ctx_ids.numel(), dtype=torch.float32)
    for row in passages:
        r = row.tolist()
        for i, t in enumerate(r):
            wi = lookup.get(t)
            if wi is None:
                continue
            for j in range(max(0, i - window), min(len(r), i + window + 1)):
                if j == i:
                    continue
                c = int(ctx_lookup[r[j]])
                if c >= 0:
                    C[wi, c] += 1
    out["cooc"] = C
    return out


def randomize_blocks(model, seed: int = 0, std: float = 0.02):
    """Random-block control (paper Sec. G): re-init every transformer block,
    keep trained embeddings, unembedding and final norm."""
    blocks, _ = find_parts(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in blocks.named_parameters():
            if p.dim() >= 2:
                p.copy_((torch.randn(p.shape, generator=g) * std).to(p.dtype))
            elif ("norm" in name or "ln" in name) and name.endswith("weight"):
                p.fill_(1.0)
            else:
                p.zero_()
    return model

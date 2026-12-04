"""Zero-anchor matching: can the two geometries find the dictionary on their own?

NOT in the paper (every rotation there is fitted on known pairs). This is the
Rosetta-stone step bolted on: Gromov-Wasserstein (Memoli; Alvarez-Melis &
Jaakkola 2018 used it for word translation) on the two cosine kernels, then
label-free Procrustes/CSLS refinement (Conneau et al. 2018).

Rules that keep it honest:
  * Both sides contain UNMATCHED distractor words, order shuffled.
  * Every choice (epsilon, restart, refinement seeds) uses only label-free
    quantities (GW objective, mutual nearest neighbours). Labels are used only
    to SCORE the final result.
  * The identical pipeline runs on J=I (static unembeddings) as the kill-control.
"""
from __future__ import annotations

import numpy as np
import torch


def _gw_objective(C1, C2, T):
    p, q = T.sum(1), T.sum(0)
    a = (C1 ** 2 @ p) @ p
    b = (C2 ** 2 @ q) @ q
    c = np.trace(C1 @ T @ C2 @ T.T)
    return float(a + b - 2 * c)


def gw_match(K1: np.ndarray, K2: np.ndarray,
             anneal=(5e-2, 2e-2, 1e-2, 5e-3, 2e-3, 1e-3, 5e-4), restarts: int = 6,
             seed: int = 0, use_gpu: bool = True, max_iter: int = 200):
    """Entropic GW with epsilon annealing (blurry -> sharp, each step warm-started
    from the last) and several random starts. The restart with the lowest GW
    objective wins -- a label-free choice."""
    import ot
    C1 = 1.0 - K1
    C2 = 1.0 - K2
    C1 = C1 / C1.max(); C2 = C2 / C2.max()
    n1, n2 = C1.shape[0], C2.shape[0]
    p = np.full(n1, 1.0 / n1); q = np.full(n2, 1.0 / n2)
    dev = "cuda" if (use_gpu and torch.cuda.is_available()) else None
    rng = np.random.default_rng(seed)
    best = (np.inf, None, None)

    def solve(G0, eps):
        if dev:
            tt = lambda a: torch.tensor(a, dtype=torch.float64, device=dev)  # noqa: E731
            T = ot.gromov.entropic_gromov_wasserstein(
                tt(C1), tt(C2), tt(p), tt(q), loss_fun="square_loss", epsilon=eps,
                G0=tt(G0), max_iter=max_iter)
            return T.cpu().numpy()
        return ot.gromov.entropic_gromov_wasserstein(
            C1, C2, p, q, loss_fun="square_loss", epsilon=eps, G0=G0, max_iter=max_iter)

    import warnings
    for r in range(restarts):
        G = np.outer(p, q) if r == 0 else _random_coupling(p, q, rng)
        last_good = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for eps in anneal:
                T = solve(G, eps)
                if not np.all(np.isfinite(T)) or T.sum() <= 0:
                    break
                G, last_good = T, (T, eps)
        if last_good is None:
            continue
        obj = _gw_objective(C1, C2, last_good[0])
        if obj < best[0]:
            best = (obj, last_good[0], last_good[1])
    return best[1], {"gw_objective": best[0], "final_epsilon": best[2]}


def _random_coupling(p, q, rng, iters=50):
    K = rng.random((len(p), len(q))) + 1e-3
    for _ in range(iters):
        K *= (p / K.sum(1))[:, None]
        K *= (q / K.sum(0))[None, :]
    return K


def csls_scores(A: torch.Tensor, B: torch.Tensor, k: int = 10) -> torch.Tensor:
    """CSLS(a, b) = 2cos - r_B(a) - r_A(b) (Conneau et al.): fights hubness."""
    An = torch.nn.functional.normalize(A.double(), dim=1)
    Bn = torch.nn.functional.normalize(B.double(), dim=1)
    S = An @ Bn.T
    rA = S.topk(min(k, S.shape[1]), dim=1).values.mean(1)
    rB = S.topk(min(k, S.shape[0]), dim=0).values.mean(0)
    return 2 * S - rA[:, None] - rB[None, :]


def mutual_nn(S: torch.Tensor):
    a2b = S.argmax(1)
    b2a = S.argmax(0)
    i = torch.arange(S.shape[0])
    keep = b2a[a2b] == i
    return i[keep], a2b[keep]


def refine(XA: torch.Tensor, XB: torch.Tensor, seed_i, seed_j, iters: int = 5):
    """Label-free iterative Procrustes: fit on current mutual-NN pairs, re-match by CSLS."""
    from .maps import procrustes
    XA = XA - XA.mean(0); XB = XB - XB.mean(0)
    hist = []
    i, j = seed_i, seed_j
    for _ in range(iters):
        if len(i) < 3:
            break
        R = procrustes(XA[i], XB[j])
        S = csls_scores(XA @ R.T, XB)
        i, j = mutual_nn(S)
        hist.append(S)
    return hist


def precision_at(S: torch.Tensor | np.ndarray, gold: dict[int, int], k: int = 1) -> float:
    S = torch.as_tensor(S)
    top = S.topk(k, dim=1).indices
    hits = [int(g in top[i].tolist()) for i, g in gold.items()]
    return float(np.mean(hits)) if hits else float("nan")

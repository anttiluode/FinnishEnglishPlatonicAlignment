"""Map-free comparison of two models' word geometries (paper Sec. 3.2, A, F, G, T).

All functions take kernels over the SAME ordered list of concepts: row i of the
English kernel is the English word of pair i, row i of the Finnish kernel is its
Finnish translation.
"""
from __future__ import annotations

import numpy as np
import torch


def center(X: torch.Tensor) -> torch.Tensor:
    return X - X.mean(0, keepdim=True)


def cos_kernel(X: torch.Tensor, center_first: bool = True) -> np.ndarray:
    X = X.double()
    if center_first:
        X = center(X)
    Xn = X / X.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return (Xn @ Xn.T).numpy()


def ks_vectors(V: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """Rows of V Sigma^{1/2}: basis-invariant weighting (paper Eq. S15)."""
    evals, evecs = torch.linalg.eigh(cov.double())
    root = evecs @ torch.diag(evals.clamp(min=0).sqrt()) @ evecs.T
    return (V.double() @ root).float()


def clip95(X: torch.Tensor) -> torch.Tensor:
    """Elementwise clip at the 95th percentile of |X| (Huh et al.; paper Sec. 3.2)."""
    q = torch.quantile(X.abs().float().flatten()[:2_000_000], 0.95)
    return X.clamp(-q, q)


def _hsic1(K: np.ndarray, L: np.ndarray) -> float:
    n = K.shape[0]
    K = K.copy(); L = L.copy()
    np.fill_diagonal(K, 0.0); np.fill_diagonal(L, 0.0)
    KL = K @ L
    one = np.ones(n)
    t1 = np.trace(KL)
    t2 = (one @ K @ one) * (one @ L @ one) / ((n - 1) * (n - 2))
    t3 = 2.0 / (n - 2) * (one @ KL @ one)
    return (t1 + t2 - t3) / (n * (n - 3))


def debiased_cka(K: np.ndarray, L: np.ndarray) -> float:
    """Unbiased-HSIC CKA (Song et al. 2012): independent kernels -> 0 in expectation."""
    kl = _hsic1(K, L)
    kk = _hsic1(K, K)
    ll = _hsic1(L, L)
    return float(kl / np.sqrt(max(kk * ll, 1e-30)))


def mutual_knn(K: np.ndarray, L: np.ndarray, k: int = 10) -> float:
    """Normalized mutual k-NN (paper Eq. S4-S5): 1 = identical neighborhoods, 0 = chance."""
    n = K.shape[0]
    K = K.copy(); L = L.copy()
    np.fill_diagonal(K, -np.inf); np.fill_diagonal(L, -np.inf)
    nk = np.argpartition(-K, k, axis=1)[:, :k]
    nl = np.argpartition(-L, k, axis=1)[:, :k]
    m = np.mean([len(set(a) & set(b)) / k for a, b in zip(nk, nl)])
    kappa = k / (n - 1)
    return float((m - kappa) / (1 - kappa))


def gram_corr(K: np.ndarray, L: np.ndarray) -> float:
    iu = np.triu_indices(K.shape[0], 1)
    return float(np.corrcoef(K[iu], L[iu])[0, 1])


def shuffle_null(K, L, metric, n_perm=100, seed=0, q=95):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_perm):
        p = rng.permutation(L.shape[0])
        vals.append(metric(K, L[np.ix_(p, p)]))
    return float(np.percentile(vals, q))


def regress_out(K: np.ndarray, others: list[np.ndarray]) -> np.ndarray:
    """Residual of K's off-diagonal entries after least-squares on other kernels
    (paper Sec. F/G). Diagonal set to 0 (debiased CKA ignores it anyway)."""
    n = K.shape[0]
    iu = np.triu_indices(n, 1)
    y = K[iu]
    Xr = np.stack([np.ones_like(y)] + [O[iu] for O in others], axis=1)
    beta, *_ = np.linalg.lstsq(Xr, y, rcond=None)
    r = y - Xr @ beta
    R = np.zeros_like(K)
    R[iu] = r
    return R + R.T


def ppmi_rows(C: torch.Tensor) -> torch.Tensor:
    """Positive PMI rows from a word x context count matrix."""
    C = C.double()
    tot = C.sum()
    pw = C.sum(1, keepdim=True) / tot
    pc = C.sum(0, keepdim=True) / tot
    pmi = torch.log((C / tot).clamp(min=1e-30) / (pw * pc).clamp(min=1e-30))
    pmi[C == 0] = 0
    return pmi.clamp(min=0).float()


def compare(K: np.ndarray, L: np.ndarray, n_perm: int = 100, k: int = 10) -> dict:
    return {
        "n": int(K.shape[0]),
        "cka": debiased_cka(K, L),
        "cka_null95": shuffle_null(K, L, debiased_cka, n_perm),
        "mknn": mutual_knn(K, L, k),
        "mknn_null95": shuffle_null(K, L, lambda a, b: mutual_knn(a, b, k), max(20, n_perm // 5)),
        "gram": gram_corr(K, L),
    }

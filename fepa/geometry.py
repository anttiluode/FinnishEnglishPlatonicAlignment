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
    a = K.sum(axis=0); b = L.sum(axis=1)
    t1 = np.einsum("ij,ji->", K, L)
    t2 = a.sum() * b.sum() / ((n - 1) * (n - 2))
    t3 = 2.0 / (n - 2) * np.dot(a, b)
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
    # Same metrics, seeds and permutations. Kernel self-HSIC and the
    # neighbor lists are invariant under a simultaneous row/column shuffle.
    n = K.shape[0]
    print(f"    comparing {n} pairs ({n_perm} permutations)", flush=True)
    A = K.copy(); B = L.copy()
    np.fill_diagonal(A, 0.0); np.fill_diagonal(B, 0.0)
    a = A.sum(axis=0); b = B.sum(axis=1)
    c = a.sum() * b.sum() / ((n - 1) * (n - 2))
    scale = n * (n - 3)
    def self_hsic(M, r):
        return (np.einsum("ij,ji->", M, M) + r.sum()**2 / ((n - 1)*(n - 2))
                - 2.0 / (n - 2) * np.dot(r, r)) / scale
    den = np.sqrt(max(self_hsic(A, a) * self_hsic(B, b), 1e-30))
    def cka(p=None):
        if p is None:
            cross = np.einsum("ij,ji->", A, B)
            rows = b
        else:
            # Blocked gathering avoids allocating a full shuffled kernel.
            cross = 0.0
            for i in range(0, n, 128):
                j = min(i+128, n)
                cross += np.einsum("ij,ij->", A[i:j], B[np.ix_(p[i:j], p)])
            rows = b[p]
        return float((cross + c - 2.0 / (n - 2) * np.dot(a, rows)) / scale / den)
    observed = cka()
    rng = np.random.default_rng(0)
    null = [cka(rng.permutation(n)) for _ in range(n_perm)]
    # All kernels here are symmetric. Use the original neighbor selection.
    np.fill_diagonal(A, -np.inf); np.fill_diagonal(B, -np.inf)
    nk = np.argpartition(-A, k, axis=1)[:, :k]
    nl = np.argpartition(-B, k, axis=1)[:, :k]
    del A, B
    kappa = k / (n - 1)
    def mknn(neighbors):
        m = (nk[:, :, None] == neighbors[:, None, :]).any(axis=2).mean()
        return float((m - kappa) / (1 - kappa))
    m = mknn(nl)
    rng = np.random.default_rng(0)
    mn = []
    # If there are ties at the k-NN boundary, argpartition may select
    # different tied neighbors after permutation. Preserve original tie
    # behavior by using the original metric for such kernels.
    kth = np.take_along_axis(L, nl, axis=1).min(axis=1)
    ties = False
    for i in range(n):
        row = L[i]
        if np.count_nonzero(row == kth[i]) - int(row[i] == kth[i]) > np.count_nonzero(row[nl[i]] == kth[i]):
            ties = True
            break
    for _ in range(max(20, n_perm // 5)):
        p = rng.permutation(n)
        if ties:
            mn.append(mutual_knn(K, L[np.ix_(p, p)], k))
        else:
            inv = np.argsort(p)
            mn.append(mknn(inv[nl[p]]))
    result = {"n": int(n), "cka": observed, "cka_null95": float(np.percentile(null, 95)),
              "mknn": m, "mknn_null95": float(np.percentile(mn, 95)), "gram": gram_corr(K, L)}
    print(f"    CKA {observed:.4f}, null95 {result['cka_null95']:.4f}", flush=True)
    return result

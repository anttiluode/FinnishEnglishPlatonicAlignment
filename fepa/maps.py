"""Maps from one model's J-space into the other's (paper Eq. 8, 9, S7-S9).

X: source vectors [n, dA], Y: receiver vectors [n, dB], rows paired, already
centered with the FIT-set mean of each side. Every map returns a matrix
W [dB, dA] used as delta = W @ x_centered.
"""
from __future__ import annotations

import torch


def procrustes(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Orthogonal Procrustes R = U V^T from the thin SVD of Y^T X (rank <= min(dA,dB,n-1))."""
    M = Y.double().T @ X.double()
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    return (U @ Vh).float()


def _cov(X, eta):
    S = X.double().T @ X.double() / X.shape[0]
    sbar = torch.trace(S) / S.shape[0]
    return (1 - eta) * S + eta * sbar * torch.eye(S.shape[0], dtype=torch.float64)


def _pow(C, p):
    e, V = torch.linalg.eigh(C)
    return V @ torch.diag(e.clamp(min=1e-12) ** p) @ V.T


def whitened_procrustes(X, Y, eta):
    """W = C_B^{1/2} R C_A^{-1/2}: per-model whitening, no cross-model shear (Eq. S9)."""
    CA, CB = _cov(X, eta), _cov(Y, eta)
    Xw = X.double() @ _pow(CA, -0.5)
    Yw = Y.double() @ _pow(CB, -0.5)
    R = procrustes(Xw.float(), Yw.float()).double()
    return (_pow(CB, 0.5) @ R @ _pow(CA, -0.5)).float()


def ridge(X, Y, lam0):
    """W = Y^T (X X^T + lam I)^{-1} X with lam = lam0 tr(XX^T)/n (Eq. S7-S8)."""
    Xd, Yd = X.double(), Y.double()
    G = Xd @ Xd.T
    lam = lam0 * torch.trace(G) / G.shape[0]
    A = torch.linalg.solve(G + lam * torch.eye(G.shape[0], dtype=torch.float64), Xd)
    return (Yd.T @ A).float()


def _heldout_cos(W, X, Y):
    P = X @ W.T
    return torch.nn.functional.cosine_similarity(P, Y, dim=1).mean().item()


def _inner_split(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    k = int(0.8 * n)
    return perm[:k], perm[k:]


def fit_all(X, Y, seed=0):
    """Fit rotation, whitened rotation (eta by CV), ridge (lam0 by CV), shuffled rotation."""
    a, b = _inner_split(X.shape[0], seed)
    best_eta = max([0.05, 0.1, 0.2, 0.4, 0.7, 1.0],
                   key=lambda e: _heldout_cos(whitened_procrustes(X[a], Y[a], e), X[b], Y[b]))
    best_lam = max([1e-3, 1e-2, 1e-1, 1.0, 10.0],
                   key=lambda l: _heldout_cos(ridge(X[a], Y[a], l), X[b], Y[b]))
    g = torch.Generator().manual_seed(seed + 1)
    perm = torch.randperm(Y.shape[0], generator=g)
    return {
        "rotation": procrustes(X, Y),
        "whitened_rotation": whitened_procrustes(X, Y, best_eta),
        "ridge": ridge(X, Y, best_lam),
        "shuffled_rotation": procrustes(X, Y[perm]),
        "_eta": best_eta, "_lam0": best_lam,
    }


def procrustes_similarity(X, Y):
    """s = ||X^T Y||_* for centered unit-Frobenius X, Y (1 = exact rotation)."""
    Xn = X.double() / X.double().norm()
    Yn = Y.double() / Y.double().norm()
    return float(torch.linalg.svdvals(Xn.T @ Yn).sum())

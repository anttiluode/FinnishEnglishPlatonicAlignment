"""GW sanity check: the matcher must recover a hidden relabeling when the two
geometries really are the same (plus noise), and fail on unrelated geometries.

    python tests/test_gw.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fepa import geometry as geo, gw  # noqa: E402


def run(n=200, d=48, noise=0.3, distract=50, related=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    # clustered points -> realistic, non-trivial geometry
    centers = torch.randn(12, d, generator=g) * 2
    X = centers[torch.randint(0, 12, (n,), generator=g)] + torch.randn(n, d, generator=g)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    Y = (X @ Q.T + noise * torch.randn(n, d, generator=g)) if related else torch.randn(n, d, generator=g)
    XA = torch.cat([X, torch.randn(distract, d, generator=g) * 2])   # unmatched on each side
    YB = torch.cat([Y, torch.randn(distract, d, generator=g) * 2])
    perm = np.random.default_rng(seed).permutation(len(YB))
    YB = YB[perm]
    pos = {int(o): j for j, o in enumerate(perm)}
    gold = {i: pos[i] for i in range(n)}
    T, info = gw.gw_match(geo.cos_kernel(XA), geo.cos_kernel(YB), seed=seed)
    p1 = gw.precision_at(T, gold, 1)
    i0, j0 = gw.mutual_nn(torch.tensor(T))
    hist = gw.refine(XA, YB, i0, j0)
    rp = gw.precision_at(hist[-1], gold, 1) if hist else float("nan")
    return p1, rp, info


if __name__ == "__main__":
    p1, rp, info = run(related=True)
    print(f"related geometry : GW p@1 {p1:.3f}, refined {rp:.3f}  (chance {1/250:.3f}) {info}")
    q1, rq, _ = run(related=False)
    print(f"unrelated        : GW p@1 {q1:.3f}, refined {rq:.3f}")
    assert rp > 0.5 and rq < 0.05, "GW matcher failed its sanity check"
    print("OK")

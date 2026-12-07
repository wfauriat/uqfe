r"""Hilbert-Schmidt independence criterion (HSIC) screening (Gretton et al. 2005).

For input ``X_i`` and output ``Y`` with Gaussian kernels ``k(a, b) = exp(-(a-b)^2 / (2 s^2))``
whose bandwidth ``s`` is the median heuristic (median of the non-zero pairwise distances),
and Gram matrices ``K, L`` with centring ``H = I - 11^T/n``::

    biased:    HSIC_b = tr(K H L H) / n^2                               (Gretton 2005)
    unbiased:  HSIC_u = [tr(K~ L~) + (1^T K~ 1)(1^T L~ 1) / ((n-1)(n-2))
                         - 2 (1^T K~ L~ 1) / (n-2)] / (n (n-3))         (Song et al. 2012)

with ``K~, L~`` the Gram matrices with zero diagonal.  The normalised measure is the kernel
alignment ``HSIC(X,Y) / sqrt(HSIC(X,X) HSIC(Y,Y))`` (biased form; in ``[0, 1]``).  The p-value
of the independence test comes from ``n_perm`` permutations of ``Y``:
``p = (1 + #{HSIC_perm >= HSIC_obs}) / (1 + n_perm)``.  Cost ``O(n^2)`` memory and
``O(n_perm n^2)`` time per input and output; subsample for large ``n``.
Non-finite rows are dropped (counted in ``n_failed``).  Outputs ``(n, m)`` are treated
column by column; a constant output gives HSIC 0 and p = 1.  Inputs are the unit-cube
coordinates (the median heuristic makes HSIC depend on this choice of coordinate).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from uqkit.sensitivity._results import to_jsonable

__all__ = ["HSICResult", "hsic"]


def _gram(x: np.ndarray) -> np.ndarray:
    x = x.reshape(len(x), -1)
    sq = np.sum(x**2, 1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * x @ x.T, 0.0)
    pos = D2[np.triu_indices(len(x), 1)]
    pos = pos[pos > 0]
    s2 = np.median(pos) if pos.size else 1.0  # median heuristic: s = median distance
    return np.exp(-D2 / (2.0 * s2))


class _Stat:
    """HSIC statistic of a fixed Gram ``K`` against permutations of ``L``."""

    def __init__(self, K: np.ndarray, L: np.ndarray, estimator: str) -> None:
        self.n, self.est = len(K), estimator
        if estimator == "biased":
            self.Kc = K - K.mean(0) - K.mean(1)[:, None] + K.mean()
            self.L = L
        else:
            self.Kt = K - np.diag(np.diag(K))
            self.L = L - np.diag(np.diag(L))
            self.k1 = self.Kt.sum(1)
            self.kk = self.k1.sum()

    def __call__(self, p: np.ndarray | None = None) -> float:
        n = self.n
        L = self.L if p is None else self.L[np.ix_(p, p)]
        if self.est == "biased":  # tr(K H L H) = sum(Kc * L) because Kc is centred
            return float(np.sum(self.Kc * L) / n**2)
        l1 = L.sum(1)
        t = np.sum(self.Kt * L) + self.kk * l1.sum() / ((n - 1) * (n - 2)) \
            - 2.0 * (self.k1 @ l1) / (n - 2)
        return float(t / (n * (n - 3)))


@dataclass(frozen=True, eq=False)
class HSICResult:
    """HSIC per input (``(d,)`` or ``(d, m)``): raw ``hsic``, ``normalised`` (kernel
    alignment) and permutation ``p_value``."""

    names: tuple[str, ...]
    hsic: np.ndarray
    normalised: np.ndarray
    p_value: np.ndarray
    estimator: str
    n: int
    n_perm: int
    n_failed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)

    def ranking(self) -> list[str]:
        v = np.asarray(self.normalised)
        v = v.reshape(v.shape[0], -1).mean(1)
        return [self.names[i] for i in np.argsort(-v, kind="stable")]

    def significant(self, alpha: float = 0.05) -> np.ndarray:
        """Boolean mask ``p_value < alpha`` (no multiplicity correction)."""
        return self.p_value < alpha


def hsic(U: np.ndarray, y: np.ndarray, n_perm: int = 200, rng: np.random.Generator | None = None,
         estimator: str = "biased", names: list[str] | None = None) -> HSICResult:
    """HSIC between every column of ``U (n, d)`` and ``y`` (``(n,)`` or ``(n, m)``) with a
    permutation test; see the module docstring for definitions."""
    if estimator not in ("biased", "unbiased"):
        raise ValueError("estimator must be 'biased' or 'unbiased'")
    U = np.asarray(U, dtype=float)
    y = np.asarray(y, dtype=float)
    if U.ndim != 2 or len(y) != len(U):
        raise ValueError("U must be (n, d) and y (n,) or (n, m)")
    rng = rng if rng is not None else np.random.default_rng(0)
    y2 = y.reshape(len(y), -1)
    ok = np.all(np.isfinite(y2), 1) & np.all(np.isfinite(U), 1)
    n_failed = int((~ok).sum())
    U, y2 = U[ok], y2[ok]
    n, d = U.shape
    if n < 6:
        raise ValueError("need at least 6 finite samples")
    perms = [rng.permutation(n) for _ in range(n_perm)]
    Ks = [_gram(U[:, i]) for i in range(d)]
    m = y2.shape[1]
    H = np.zeros((d, m))
    Hn = np.zeros((d, m))
    P = np.ones((d, m))
    for j in range(m):
        if np.ptp(y2[:, j]) == 0:  # constant output: independent of everything
            continue
        L = _gram(y2[:, j])
        lself = float(np.sum((L - L.mean(0) - L.mean(1)[:, None] + L.mean()) * L) / n**2)
        for i in range(d):
            st = _Stat(Ks[i], L, estimator)
            h = st()
            H[i, j] = h
            kc = Ks[i] - Ks[i].mean(0) - Ks[i].mean(1)[:, None] + Ks[i].mean()
            kself = float(np.sum(kc * Ks[i]) / n**2)
            den = np.sqrt(kself * lself)
            hb = h if estimator == "biased" else _Stat(Ks[i], L, "biased")()
            Hn[i, j] = hb / den if den > 0 else 0.0
            if n_perm > 0:
                cnt = sum(st(p) >= h for p in perms)
                P[i, j] = (1 + cnt) / (1 + n_perm)
    if y.ndim == 1:
        H, Hn, P = H[:, 0], Hn[:, 0], P[:, 0]
    return HSICResult(tuple(names or [f"x{i}" for i in range(d)]), H, Hn, P, estimator, n,
                      n_perm, n_failed)

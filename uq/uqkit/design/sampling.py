"""Random designs: plain Monte Carlo and Latin hypercube (random / centered / maximin)."""

from __future__ import annotations

from typing import Any

import numpy as np

from uqkit.core.params import ParamSpace

__all__ = ["MonteCarlo", "LatinHypercube"]


class MonteCarlo:
    """i.i.d. uniform points in ``[0,1]^d``.  ``existing`` is ignored (new points are
    independent of it)."""

    def config(self) -> dict[str, Any]:
        return {}

    def generate(self, space: ParamSpace, n: int, rng: np.random.Generator,
                 existing: np.ndarray | None = None) -> np.ndarray:
        return rng.random((n, space.d))


class LatinHypercube:
    """Latin hypercube sample (McKay, Beckman, Conover 1979).

    Each dimension has exactly one point in each of the ``n`` strata ``[k/n, (k+1)/n)``.
    ``centered`` puts points at stratum centers.  With ``optimize=True`` the sample is improved
    by a swap search (exchange of two coordinates of one column, which preserves the Latin
    property) minimising the Morris-Mitchell criterion ``phi_p = sum_{i<j} d_ij^{-p}``
    (Morris & Mitchell 1995), a smooth surrogate of maximin distance.  Only improving swaps
    are kept; ``n_iter`` defaults to ``max(200, 30 n)``.

    ``existing`` points are kept fixed and counted in the distance criterion when optimising;
    the new points are a Latin hypercube of their own ``n`` strata (the union is not Latin).
    """

    def __init__(self, centered: bool = False, optimize: bool = False,
                 n_iter: int | None = None, p: float = 30.0) -> None:
        self.centered, self.optimize, self.n_iter, self.p = centered, optimize, n_iter, float(p)

    def config(self) -> dict[str, Any]:
        return {"centered": self.centered, "optimize": self.optimize, "n_iter": self.n_iter,
                "p": self.p}

    def generate(self, space: ParamSpace, n: int, rng: np.random.Generator,
                 existing: np.ndarray | None = None) -> np.ndarray:
        d = space.d
        perm = np.argsort(rng.random((n, d)), axis=0)  # column-wise random permutations
        jitter = 0.5 if self.centered else rng.random((n, d))
        X = (perm + jitter) / n
        if self.optimize and n > 1 and d > 1:
            fixed = np.zeros((0, d)) if existing is None else np.asarray(existing, float)
            X = self._swap_search(X, fixed, rng)
        return X

    def _swap_search(self, X: np.ndarray, fixed: np.ndarray, rng: np.random.Generator
                     ) -> np.ndarray:
        m, n = len(fixed), len(X)
        Z = np.concatenate([fixed, X])
        N, d = Z.shape
        D2 = np.maximum(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1), 1e-12)
        h = -self.p / 2.0
        n_iter = self.n_iter if self.n_iter is not None else max(200, 30 * n)
        idx = np.arange(N)
        for _ in range(n_iter):
            a, b = m + rng.choice(n, 2, replace=False)
            j = rng.integers(d)
            za, zb = Z[a, j], Z[b, j]
            mask = (idx != a) & (idx != b)
            zk = Z[mask, j]
            old_a, old_b = D2[a, mask], D2[b, mask]
            new_a = np.maximum(old_a - (za - zk) ** 2 + (zb - zk) ** 2, 1e-12)
            new_b = np.maximum(old_b - (zb - zk) ** 2 + (za - zk) ** 2, 1e-12)
            delta = ((new_a**h).sum() + (new_b**h).sum()) - ((old_a**h).sum() + (old_b**h).sum())
            if delta < 0.0:
                Z[a, j], Z[b, j] = zb, za
                D2[a, mask] = D2[mask, a] = new_a
                D2[b, mask] = D2[mask, b] = new_b
        return Z[m:]

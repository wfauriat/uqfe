"""Sequential augmentation: greedy maximin and acquisition-driven point addition."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist

from uqkit.core.params import ParamSpace

__all__ = ["MaximinAugment", "AcquisitionDesign"]


def _min_dist_to(C: np.ndarray, P: np.ndarray) -> np.ndarray:
    return cdist(C, P).min(axis=1) if len(P) else np.full(len(C), np.inf)


class MaximinAugment:
    """Greedy maximin addition: ``n`` times, pick the candidate farthest from all current
    points (existing + already chosen).  Candidates are ``n_candidates`` uniform random points
    (default ``max(1000, 50 n)``), redrawn per call from ``rng``.  Without ``existing`` the
    first point is a random candidate.  Existing points are never modified or returned.
    """

    def __init__(self, n_candidates: int | None = None) -> None:
        self.n_candidates = n_candidates

    def config(self) -> dict[str, Any]:
        return {"n_candidates": self.n_candidates}

    def generate(self, space: ParamSpace, n: int, rng: np.random.Generator,
                 existing: np.ndarray | None = None) -> np.ndarray:
        d = space.d
        ex = np.zeros((0, d)) if existing is None else np.asarray(existing, float)
        nc = self.n_candidates or max(1000, 50 * n)
        C = rng.random((nc, d))
        dist = _min_dist_to(C, ex)
        chosen: list[int] = []
        for _ in range(n):
            k = int(rng.integers(nc)) if not np.isfinite(dist).any() else int(np.argmax(dist))
            chosen.append(k)
            dist = np.minimum(dist, np.linalg.norm(C - C[k], axis=1))
            dist[k] = -1.0  # never pick twice
        return C[chosen]


class AcquisitionDesign:
    """Pick ``n`` points maximising ``acquire(U_candidates)`` with a distance penalty.

    ``acquire`` maps ``(m, d)`` unit-cube points to ``(m,)`` scores (e.g. surrogate predictive
    standard deviation).  Scores are shifted to be non-negative (``a - min a``); points are
    chosen greedily maximising ``a(x) * min(1, dist(x) / radius)``, where ``dist`` is the
    distance to the nearest existing or already-chosen point (a simple local penalisation, batch
    selection with a single acquisition evaluation).  ``radius`` defaults to
    ``0.5 (1/(n_total))^(1/d)``, half the typical spacing.  Candidates: ``n_candidates``
    uniform random points (default ``max(2000, 50 n)``).  Existing points are not modified.
    """

    def __init__(self, acquire: Callable[[np.ndarray], np.ndarray],
                 n_candidates: int | None = None, radius: float | None = None) -> None:
        self.acquire, self.n_candidates, self.radius = acquire, n_candidates, radius

    def config(self) -> dict[str, Any]:
        return {"n_candidates": self.n_candidates, "radius": self.radius,
                "acquire": getattr(self.acquire, "__qualname__", type(self.acquire).__name__)}

    def generate(self, space: ParamSpace, n: int, rng: np.random.Generator,
                 existing: np.ndarray | None = None) -> np.ndarray:
        d = space.d
        ex = np.zeros((0, d)) if existing is None else np.asarray(existing, float)
        nc = self.n_candidates or max(2000, 50 * n)
        C = rng.random((nc, d))
        a = np.asarray(self.acquire(C), float).reshape(-1)
        if a.shape != (nc,) or not np.all(np.isfinite(a)):
            raise ValueError("acquire must return finite scores of shape (n_candidates,)")
        a = a - a.min()
        radius = self.radius or 0.5 * (1.0 / (len(ex) + n)) ** (1.0 / d)
        dist = _min_dist_to(C, ex)
        chosen: list[int] = []
        for _ in range(n):
            score = a * np.minimum(1.0, dist / radius)
            score[chosen] = -1.0
            if score.max() <= 0:  # flat acquisition: fall back to space filling
                score = np.where(np.isin(np.arange(nc), chosen), -1.0, np.minimum(dist, 1e9))
            k = int(np.argmax(score))
            chosen.append(k)
            dist = np.minimum(dist, np.linalg.norm(C - C[k], axis=1))
        return C[chosen]

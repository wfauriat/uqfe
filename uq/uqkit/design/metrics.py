"""Space-filling quality metrics for point sets ``U`` in the unit cube (lower discrepancy and
higher maximin distance are better).

Discrepancies follow Hickernell (1998), as implemented in ``scipy.stats.qmc.discrepancy``:
centered L2 (CD2), wrap-around L2 (WD2) and the L2-star discrepancy (Warnock formula).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import qmc

__all__ = ["cd2_discrepancy", "wd2_discrepancy", "l2star_discrepancy", "maximin_distance",
           "projection_discrepancy", "stratification_coverage", "describe"]


def _check(U: np.ndarray) -> np.ndarray:
    U = np.asarray(U, dtype=float)
    if U.ndim != 2 or len(U) < 2:
        raise ValueError("U must have shape (n, d) with n >= 2")
    return U


def cd2_discrepancy(U: np.ndarray) -> float:
    """Centered L2 discrepancy CD2 (Hickernell 1998), squared-form as in scipy ('CD')."""
    return float(qmc.discrepancy(_check(U), method="CD", workers=1))


def wd2_discrepancy(U: np.ndarray) -> float:
    """Wrap-around L2 discrepancy WD2 (Hickernell 1998; scipy method 'WD')."""
    return float(qmc.discrepancy(_check(U), method="WD", workers=1))


def l2star_discrepancy(U: np.ndarray) -> float:
    """L2-star discrepancy (Warnock's formula; scipy method 'L2-star')."""
    return float(qmc.discrepancy(_check(U), method="L2-star", workers=1))


def maximin_distance(U: np.ndarray) -> float:
    """Minimum pairwise Euclidean distance (the maximin criterion; larger is better)."""
    return float(pdist(_check(U)).min())


def projection_discrepancy(U: np.ndarray, order: int = 2) -> dict[str, float]:
    """CD2 of the 1D (``order=1``) or 2D (``order=2``) projections: ``{"mean", "max"}``.

    Detects designs that are good in ``d`` dimensions but poor in low-dimensional margins.
    """
    U = _check(U)
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    d = U.shape[1]
    if order == 2 and d < 2:
        raise ValueError("order=2 needs d >= 2")
    vals = [cd2_discrepancy(U[:, list(c)]) for c in itertools.combinations(range(d), order)]
    return {"mean": float(np.mean(vals)), "max": float(np.max(vals))}


def stratification_coverage(U: np.ndarray) -> float:
    """Minimum over dimensions of the fraction of the ``n`` equal 1D bins holding a point.

    Equals 1 exactly for a Latin hypercube; about ``1 - 1/e = 0.63`` for i.i.d. uniform points.
    """
    U = _check(U)
    n, d = U.shape
    bins = np.minimum((U * n).astype(int), n - 1)
    return float(min(len(np.unique(bins[:, j])) for j in range(d)) / n)


def describe(U: np.ndarray) -> dict[str, Any]:
    """Dictionary of the metrics above (2D projections only when ``d >= 2``)."""
    U = _check(U)
    out: dict[str, Any] = {
        "n": int(U.shape[0]), "d": int(U.shape[1]),
        "cd2": cd2_discrepancy(U), "wd2": wd2_discrepancy(U),
        "l2star": l2star_discrepancy(U), "maximin": maximin_distance(U),
        "stratification": stratification_coverage(U),
        "proj1": projection_discrepancy(U, 1),
    }
    if U.shape[1] >= 2:
        out["proj2"] = projection_discrepancy(U, 2)
    return out

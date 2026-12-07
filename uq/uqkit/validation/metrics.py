"""Scalar and field validation metrics (all vectorised, NaN-free inputs expected)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm

__all__ = ["calibration_curve", "coverage", "crps_gaussian", "field_errors", "nrmse", "q2",
           "rmse"]


def rmse(y, pred) -> float:
    """``sqrt(mean (y - pred)^2)`` over all entries."""
    d = np.asarray(y, dtype=float) - np.asarray(pred, dtype=float)
    return float(np.sqrt(np.mean(d**2)))


def nrmse(y, pred, norm_by: str = "std") -> float:
    """RMSE divided by ``std(y)`` (``"std"``), ``max - min`` (``"range"``) or ``|mean|``."""
    y = np.asarray(y, dtype=float)
    scale = {"std": np.std(y), "range": np.ptp(y), "mean": abs(np.mean(y))}[norm_by]
    return float(rmse(y, pred) / scale) if scale > 0 else float("nan")


def q2(y, pred) -> float:
    """Predictivity ``Q^2 = 1 - sum (y - pred)^2 / sum (y - mean(y))^2`` (1 is perfect).

    For leave-one-out/CV predictions this is the usual Q2; per output column when 2D, averaged.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(pred, dtype=float)
    if y.ndim == 1:
        y, p = y[:, None], p[:, None]
    sse = np.sum((y - p) ** 2, axis=0)
    sst = np.sum((y - y.mean(0)) ** 2, axis=0)
    return float(np.mean(1.0 - sse / sst))


def coverage(y, mu, std, level: float = 0.9) -> float:
    """Fraction of ``y`` inside the central Gaussian interval ``mu +- z_{(1+level)/2} std``."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    z = norm.ppf(0.5 + 0.5 * level)
    y, mu, std = (np.asarray(a, dtype=float) for a in (y, mu, std))
    return float(np.mean(np.abs(y - mu) <= z * std))


def calibration_curve(y, mu, std, levels=None) -> tuple[np.ndarray, np.ndarray]:
    """``(nominal, empirical)`` coverage of central intervals; the diagonal is perfect."""
    lv = np.linspace(0.05, 0.95, 19) if levels is None else np.asarray(levels, dtype=float)
    return lv, np.array([coverage(y, mu, std, float(a)) for a in lv])


def crps_gaussian(y, mu, std) -> np.ndarray:
    """Closed-form CRPS of ``N(mu, std^2)`` against ``y`` (elementwise, lower is better)::

        CRPS = std * ( z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) ),   z = (y - mu)/std.

    ``std == 0`` reduces to ``|y - mu|``.
    """
    y, mu, std = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (y, mu, std)))
    s = np.where(std > 0, std, 1.0)
    z = (y - mu) / s
    c = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return np.where(std > 0, c, np.abs(y - mu))


def field_errors(X_true, X_pred, spec: Any) -> dict[str, np.ndarray | float]:
    """W-weighted error summaries of predicted fields ``(n, *sample_shape)``.

    * ``node_rmse``: ``sqrt(mean_i e_i^2)`` per node/component(/time), shape ``sample_shape``;
    * ``node_relative``: ``node_rmse / max(node RMS of the truth)`` (a global scale, so nodes where
      the truth vanishes do not blow up);
    * ``sample_relative``: ``||e_i||_W / ||x_i||_W`` per sample, shape ``(n,)``;
    * ``relative_l2``: ``sqrt(sum_i ||e_i||_W^2 / sum_i ||x_i||_W^2)``.
    """
    Xt = np.asarray(X_true, dtype=float)
    Xp = np.asarray(X_pred, dtype=float)
    if Xp.shape != Xt.shape or Xt.shape[1:] != tuple(spec.sample_shape):
        raise ValueError("X_true/X_pred must share shape (n, *spec.sample_shape)")
    E = Xp - Xt
    ne = np.sqrt(spec.inner(E, E))
    nx = np.sqrt(spec.inner(Xt, Xt))
    node_rmse = np.sqrt(np.mean(E**2, axis=0))
    ref = np.sqrt(np.mean(Xt**2, axis=0)).max()
    return {"node_rmse": node_rmse,
            "node_relative": node_rmse / ref if ref > 0 else np.full_like(node_rmse, np.nan),
            "sample_relative": ne / np.where(nx > 0, nx, np.nan),
            "relative_l2": float(np.sqrt(np.sum(ne**2) / np.sum(nx**2)))}

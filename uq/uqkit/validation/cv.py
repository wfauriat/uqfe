"""Cross-validation drivers working with any surrogate factory."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from uqkit.validation import metrics

__all__ = ["CVResult", "holdout", "kfold", "loo"]


@dataclass
class CVResult:
    """Out-of-sample predictions: ``y_true``, ``y_pred`` (and ``y_std`` if available), shaped
    ``(n_pred, m)``, with ``index`` the original row of each prediction and ``fold`` its fold."""

    y_true: np.ndarray
    y_pred: np.ndarray
    y_std: np.ndarray | None
    index: np.ndarray
    fold: np.ndarray

    def metrics(self, level: float = 0.9) -> dict[str, float]:
        """RMSE, NRMSE, Q2 (and coverage/CRPS if a predictive std exists)."""
        out = {"rmse": metrics.rmse(self.y_true, self.y_pred),
               "nrmse": metrics.nrmse(self.y_true, self.y_pred),
               "q2": metrics.q2(self.y_true, self.y_pred)}
        if self.y_std is not None:
            out["coverage"] = metrics.coverage(self.y_true, self.y_pred, self.y_std, level)
            out["crps"] = float(np.mean(metrics.crps_gaussian(self.y_true, self.y_pred,
                                                              self.y_std)))
        return out


def _prep(U, Y):
    U = np.asarray(U, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if U.shape[0] != Y.shape[0]:
        raise ValueError("U and Y must have the same number of rows")
    if not (np.all(np.isfinite(U)) and np.all(np.isfinite(Y))):
        raise ValueError("U or Y contains NaN/infinite values")
    return U, Y


def _run(factory, U, Y, splits, noise) -> CVResult:
    preds, stds, trues, idx, folds = [], [], [], [], []
    for f, (tr, te) in enumerate(splits):
        s = factory()
        s.fit(U[tr], Y[tr], None if noise is None else noise[tr])
        try:
            mu, sd = s.predict(U[te], return_std=True)
        except (TypeError, ValueError, NotImplementedError):
            mu, sd = s.predict(U[te]), None
        preds.append(np.asarray(mu).reshape(len(te), -1))
        stds.append(None if sd is None else np.asarray(sd).reshape(len(te), -1))
        trues.append(Y[te].reshape(len(te), -1))
        idx.append(te)
        folds.append(np.full(len(te), f))
    std = None if any(s is None for s in stds) else np.vstack(stds)
    return CVResult(np.vstack(trues), np.vstack(preds), std, np.concatenate(idx),
                    np.concatenate(folds))


def kfold(factory: Callable[[], Any], U, Y, k: int = 5, seed: int = 0, noise=None) -> CVResult:
    """``k``-fold CV (random shuffled folds); ``factory()`` returns a fresh unfitted surrogate."""
    U, Y = _prep(U, Y)
    n = U.shape[0]
    if not 2 <= k <= n:
        raise ValueError("need 2 <= k <= n")
    perm = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(perm, k)
    splits = [(np.setdiff1d(perm, p), np.sort(p)) for p in parts]
    return _run(factory, U, Y, splits, noise)


def holdout(factory: Callable[[], Any], U, Y, frac: float = 0.8, seed: int = 0,
            noise=None) -> CVResult:
    """Single random split; ``frac`` is the TRAIN fraction (as in ``Dataset.split``)."""
    U, Y = _prep(U, Y)
    n = U.shape[0]
    n_tr = int(round(frac * n))
    if not 1 <= n_tr < n:
        raise ValueError("frac leaves an empty train or test set")
    perm = np.random.default_rng(seed).permutation(n)
    return _run(factory, U, Y, [(np.sort(perm[:n_tr]), np.sort(perm[n_tr:]))], noise)


def loo(factory: Callable[[], Any], U, Y, fast: bool = False, noise=None) -> CVResult:
    """Leave-one-out.  Brute-force refits by default (``n`` fits, any surrogate).

    ``fast=True`` fits once and uses the surrogate's closed-form ``loo_predict()`` (GP) or
    ``loo_residuals()``; ``y_std`` is then ``sqrt(loo_var)`` for the GP and None otherwise.
    """
    U, Y = _prep(U, Y)
    n = U.shape[0]
    if not fast:
        splits = [(np.delete(np.arange(n), i), np.array([i])) for i in range(n)]
        return _run(factory, U, Y, splits, noise)
    s = factory()
    s.fit(U, Y, noise)
    y = Y.reshape(n, -1)
    if hasattr(s, "loo_predict"):
        mu, var = s.loo_predict()
        mu, sd = np.asarray(mu).reshape(n, -1), np.sqrt(np.asarray(var)).reshape(n, -1)
    else:
        mu, sd = y - np.asarray(s.loo_residuals()).reshape(n, -1), None
    return CVResult(y, mu, sd, np.arange(n), np.arange(n))

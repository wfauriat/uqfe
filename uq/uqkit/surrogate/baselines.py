"""Baseline surrogates: kernel ridge / RBF interpolation and a thin scikit-learn wrapper."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from uqkit.surrogate._common import check_fit_inputs, check_points, kernel_and_g

__all__ = ["KernelRidge", "SklearnSurrogate"]


class KernelRidge:
    """Kernel ridge regression with an isotropic kernel on the unit cube.

    ``f(u) = mu + sum_i a_i k(u, u_i)``, ``a = (K + lam I)^{-1} (y - mu)``, ``mu`` = training mean.
    ``lam -> 0`` is RBF interpolation.  The length scale ``l`` and ``lam`` are chosen on a grid
    by the closed-form leave-one-out error ``e_i = a_i / [(K + lam I)^{-1}]_ii`` (exact for fixed
    ``mu``), summed over outputs.  ``predict(return_std=True)`` returns the constant LOO RMSE
    (a crude error scale; the baseline has no predictive variance).
    """

    def __init__(self, kernel: str = "matern52", length_scales: Sequence[float] | None = None,
                 lambdas: Sequence[float] | None = None):
        kernel_and_g(kernel, np.zeros((1, 1)))
        self.kernel = kernel
        self.length_grid = np.geomspace(0.1, 3.0, 12) if length_scales is None \
            else np.asarray(length_scales, dtype=float)
        self.lambda_grid = np.geomspace(1e-11, 1e-1, 11) if lambdas is None \
            else np.asarray(lambdas, dtype=float)

    def _gram(self, A, B, ls):
        r2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1) / ls**2
        return kernel_and_g(self.kernel, r2)

    def fit(self, U, Y, noise=None) -> KernelRidge:
        """Select ``(l, lam)`` by LOO and fit.  ``noise`` is ignored."""
        U, Y, self._was_1d, _ = check_fit_inputs(U, Y, noise)
        self._U, self.mu_ = U, Y.mean(0)
        Yc = Y - self.mu_
        best = None
        for ls in self.length_grid:
            K, _ = self._gram(U, U, ls)
            w, V = np.linalg.eigh(K)
            Z = V.T @ Yc
            for lam in self.lambda_grid:
                inv = 1.0 / (np.maximum(w, 0.0) + lam)
                a = V @ (inv[:, None] * Z)
                dinv = np.sum(V * V * inv, axis=1)
                e = a / dinv[:, None]
                score = float(np.mean(e**2))
                if best is None or score < best[0]:
                    best = (score, ls, lam, a, e)
        self.loo_mse_, self.length_scale_, self.lam_, self._alpha, self._loo = best
        return self

    def predict(self, U, return_std: bool = False):
        U = check_points(U, self._U.shape[1])
        K, _ = self._gram(U, self._U, self.length_scale_)
        out = K @ self._alpha + self.mu_
        out = out[:, 0] if self._was_1d else out
        if not return_std:
            return out
        s = np.sqrt(np.mean(self._loo**2, axis=0)) * np.ones((U.shape[0], 1))
        return out, (s[:, 0] if self._was_1d else s)

    def gradient(self, U) -> np.ndarray:
        """Analytic gradient: ``(n, d)`` for 1D ``Y``, else ``(n, m, d)``."""
        U = check_points(U, self._U.shape[1])
        K, g = self._gram(U, self._U, self.length_scale_)
        diff = (U[:, None, :] - self._U[None, :, :]) / self.length_scale_**2
        out = -np.einsum("sn,snd,nm->smd", g, diff, self._alpha)
        return out[:, 0, :] if self._was_1d else out

    def loo_residuals(self) -> np.ndarray:
        """Closed-form LOO residuals at the selected ``(l, lam)``."""
        return self._loo[:, 0] if self._was_1d else self._loo


class SklearnSurrogate:
    """Thin wrapper around any scikit-learn regressor (``estimator`` is cloned on ``fit``).

    ``predict(return_std=True)`` works if the estimator's ``predict`` accepts ``return_std``.
    ``loo_residuals`` uses brute-force refits (fine for small ``n``).
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, U, Y, noise=None) -> SklearnSurrogate:
        from sklearn.base import clone

        if noise is not None:
            raise NotImplementedError("SklearnSurrogate does not support per-point noise")
        U, Y, self._was_1d, _ = check_fit_inputs(U, Y)
        self._U, self._Y = U, (Y[:, 0] if self._was_1d else Y)
        self._clone = clone
        self.estimator_ = clone(self.estimator).fit(U, self._Y)
        return self

    def predict(self, U, return_std: bool = False):
        U = check_points(U, self._U.shape[1])
        if not return_std:
            return np.asarray(self.estimator_.predict(U))
        try:
            mu, sd = self.estimator_.predict(U, return_std=True)
        except TypeError as exc:
            raise ValueError("estimator does not provide a predictive std") from exc
        return np.asarray(mu), np.asarray(sd)

    def loo_residuals(self) -> np.ndarray:
        """Brute-force leave-one-out residuals (refit ``n`` times)."""
        n = self._U.shape[0]
        res = np.empty_like(self._Y, dtype=float)
        for i in range(n):
            keep = np.arange(n) != i
            est = self._clone(self.estimator).fit(self._U[keep], self._Y[keep])
            res[i] = self._Y[i] - est.predict(self._U[i:i + 1])[0]
        return res

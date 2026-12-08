"""Field surrogate: reducer (field -> coefficients) composed with a scalar-output surrogate.

``x(u) ~ decode( s(u) )`` where ``s`` regresses the reduced coefficients ``c = encode(x)``.  For a
reducer whose modes are W-orthonormal and whose ``encode`` is the W-orthogonal projection, the
error of a test field splits orthogonally,

    x - x_hat = (x - P x) + (P x - x_hat),   P x = decode(encode(x))  in span(modes),
    ||x - x_hat||_W^2 = ||x - P x||_W^2 (truncation) + ||P x - x_hat||_W^2 (regression),

and the regression part equals the Euclidean coefficient error ``||encode(x) - s(u)||_2``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import numpy as np

from uqkit.surrogate._common import check_points

__all__ = ["FieldSurrogate", "Reducer"]


@runtime_checkable
class Reducer(Protocol):
    """Minimal reducer interface (optional: ``reconstruction_error``)."""

    def fit(self, X: np.ndarray, spec: Any, rank: int | None = None,
            energy: float | None = None): ...

    def encode(self, X: np.ndarray) -> np.ndarray: ...

    def decode(self, C: np.ndarray) -> np.ndarray: ...


class FieldSurrogate:
    """Reducer + coefficient surrogate.

    Parameters
    ----------
    reducer : object following :class:`Reducer`; ``fit(X, spec, rank=, energy=)`` is called on
        the training snapshots, ``encode``/``decode`` map to/from ``(n, r)`` coefficients.
    surrogate_factory : zero-argument callable returning a fresh surrogate for the coefficients.
    rank, energy : forwarded to the reducer.
    """

    def __init__(self, reducer, surrogate_factory: Callable[[], Any], rank: int | None = None,
                 energy: float | None = None):
        self.reducer, self.factory = reducer, surrogate_factory
        self.rank, self.energy = rank, energy

    def fit(self, U, X, spec, noise=None) -> FieldSurrogate:
        """Fit the reducer on ``X (n, *sample_shape)`` and the surrogate on the coefficients."""
        U = check_points(U)
        X = np.asarray(X, dtype=float)
        if X.shape[0] != U.shape[0] or X.shape[1:] != tuple(spec.sample_shape):
            raise ValueError(f"X must be (n, *{spec.sample_shape}) with n={U.shape[0]}")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinite values")
        self.spec = spec
        self.reducer.fit(X, spec, rank=self.rank, energy=self.energy)
        C = np.asarray(self.reducer.encode(X))
        self.surrogate = self.factory()
        self.surrogate.fit(U, C, noise)
        self.r_ = C.shape[1]
        self.truncation_var_ = np.mean((X - self._decode(C)) ** 2, axis=0)
        return self

    def predict_coefficients(self, U, return_std: bool = False):
        """Surrogate prediction of the reduced coefficients ``(n, r)``."""
        return self.surrogate.predict(check_points(U), return_std=return_std)

    def _decode(self, C) -> np.ndarray:
        return np.asarray(self.reducer.decode(np.asarray(C).reshape(-1, self.r_)))

    def predict_field(self, U, return_std: bool = False, include_truncation: bool = True):
        """Predicted fields ``(n, *sample_shape)``.

        With ``return_std`` also the pointwise field std from the coefficient std, assuming an
        affine decoder and independent coefficients: ``var(x) = sum_k s_k^2 phi_k^2 + trunc_var``
        where ``phi_k = decode(e_k) - decode(0)`` and ``trunc_var`` is the mean squared POD
        truncation residual on the training snapshots (when ``include_truncation=True``).
        """
        if not return_std:
            return self._decode(self.predict_coefficients(U))
        C, S = self.predict_coefficients(U, return_std=True)
        phi = self._decode(np.eye(self.r_)) - self._decode(np.zeros((1, self.r_)))
        var = np.tensordot(np.asarray(S).reshape(len(C), -1) ** 2, phi**2, axes=(1, 0))
        if include_truncation and hasattr(self, "truncation_var_"):
            var = var + self.truncation_var_
        return self._decode(C), np.sqrt(var)

    def error_budget(self, U_test, X_test) -> dict[str, Any]:
        """Truncation / regression / total error in the W norm on test data.

        Returns RMS-over-samples values ``truncation``, ``regression``, ``total`` (absolute),
        ``relative_*`` (divided by the RMS W-norm of ``X_test``), the per-sample arrays
        ``*_per_sample`` and ``pythagoras_gap = |total^2 - trunc^2 - regr^2| / total^2``.
        """
        X = np.asarray(X_test, dtype=float)
        proj = self._decode(self.reducer.encode(X))
        pred = self.predict_field(U_test)
        inner = self.spec.inner
        norm = lambda a: np.sqrt(np.maximum(inner(a, a), 0.0))  # noqa: E731
        t, r, tot = norm(X - proj), norm(proj - pred), norm(X - pred)
        rms = lambda a: float(np.sqrt(np.mean(a**2)))  # noqa: E731
        scale = rms(norm(X))
        out = {"truncation": rms(t), "regression": rms(r), "total": rms(tot),
               "truncation_per_sample": t, "regression_per_sample": r, "total_per_sample": tot}
        for k in ("truncation", "regression", "total"):
            out[f"relative_{k}"] = out[k] / scale if scale > 0 else float("nan")
        den = max(out["total"] ** 2, 1e-300)
        out["pythagoras_gap"] = abs(out["total"] ** 2 - out["truncation"] ** 2
                                    - out["regression"] ** 2) / den
        return out

"""Shared input checks and stationary kernels (unit-cube coordinates)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

__all__ = ["Surrogate", "check_fit_inputs", "check_points", "kernel_and_g"]


@runtime_checkable
class Surrogate(Protocol):
    """Interface shared by all surrogates (inputs are unit-cube coordinates ``U in [0,1]^d``).

    ``Y`` is ``(n,)`` or ``(n, m)``; predictions have the same trailing shape as ``Y``.
    """

    def fit(self, U: np.ndarray, Y: np.ndarray, noise: np.ndarray | None = None): ...

    def predict(self, U: np.ndarray, return_std: bool = False): ...


def check_points(U, d: int | None = None, name: str = "U") -> np.ndarray:
    """Validate a 2D finite float array of points."""
    U = np.asarray(U, dtype=float)
    if U.ndim == 1:
        U = U[:, None] if d in (None, 1) else U[None, :]
    if U.ndim != 2:
        raise ValueError(f"{name} must be 2D (n, d), got shape {U.shape}")
    if not np.all(np.isfinite(U)):
        raise ValueError(f"{name} contains NaN or infinite values")
    if d is not None and U.shape[1] != d:
        raise ValueError(f"{name} has {U.shape[1]} columns, expected {d}")
    return U


def check_fit_inputs(U, Y, noise=None) -> tuple[np.ndarray, np.ndarray, bool, np.ndarray | None]:
    """Return ``(U, Y2, was_1d, noise)`` with ``Y2`` of shape ``(n, m)``; raise on NaN/shape."""
    U = check_points(U)
    Y = np.asarray(Y, dtype=float)
    was_1d = Y.ndim == 1
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.ndim != 2 or Y.shape[0] != U.shape[0]:
        raise ValueError(f"Y must be (n,) or (n, m) with n={U.shape[0]}, got {Y.shape}")
    if not np.all(np.isfinite(Y)):
        raise ValueError("Y contains NaN or infinite values")
    if U.shape[0] < 2:
        raise ValueError("need at least 2 training points")
    if noise is not None:
        noise = np.asarray(noise, dtype=float).reshape(-1)
        if noise.shape[0] != U.shape[0] or np.any(noise < 0) or not np.all(np.isfinite(noise)):
            raise ValueError("noise must be a finite non-negative vector of length n (variances)")
    return U, Y, was_1d, noise


def kernel_and_g(kind: str, r2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit-variance stationary kernel ``k(r)`` and ``g(r) = -k'(r)/r`` for ``r^2 = r2``.

    ``r^2 = sum_k (x_k - x'_k)^2 / l_k^2``.  Then ``dk/dlog l_k = g q_k`` with
    ``q_k = (x_k - x'_k)^2 / l_k^2`` and ``dk/dx_k = -g (x_k - x'_k) / l_k^2``.

    * ``rbf``:      ``k = exp(-r^2/2)``,                       ``g = k``
    * ``matern32``: ``k = (1 + sqrt3 r) e^{-sqrt3 r}``,        ``g = 3 e^{-sqrt3 r}``
    * ``matern52``: ``k = (1 + sqrt5 r + 5r^2/3) e^{-sqrt5 r}``,
      ``g = 5/3 (1 + sqrt5 r) e^{-sqrt5 r}``
    """
    if kind == "rbf":
        k = np.exp(-0.5 * r2)
        return k, k
    r = np.sqrt(np.maximum(r2, 0.0))
    if kind == "matern32":
        e = np.exp(-np.sqrt(3.0) * r)
        return (1.0 + np.sqrt(3.0) * r) * e, 3.0 * e
    if kind == "matern52":
        e = np.exp(-np.sqrt(5.0) * r)
        k = (1.0 + np.sqrt(5.0) * r + 5.0 * r2 / 3.0) * e
        return k, (5.0 / 3.0) * (1.0 + np.sqrt(5.0) * r) * e
    raise ValueError("kernel must be 'rbf', 'matern32' or 'matern52'")

r"""Active subspaces (Constantine, Dow & Wang 2014).

For a scalar ``f`` on the unit cube with uniform ``U`` (the canonical coordinates of this
library) the gradient covariance is::

    C = E[grad f grad f^T] = W Lambda W^T,    Lambda = diag(lambda_1 >= ... >= lambda_d),

estimated by ``C_hat = G^T G / n`` from gradient samples ``G (n, d)``.  The leading ``k``
eigenvectors ``W_1`` span the active subspace; ``E[(grad f . w_j)^2] = lambda_j``.  A gap
``lambda_k >> lambda_{k+1}`` indicates a ridge-like structure ``f(u) ~ g(W_1^T u)``.
Activity scores (Constantine & Diaconis 2017) are ``alpha_i(k) = sum_{j<=k} lambda_j w_ij^2``.
Eigenvalue intervals and the subspace error ``|| (I - W_1 W_1^T) W_1^b ||_2`` (sine of the
largest principal angle to bootstrap subspaces ``W_1^b``) come from a bootstrap over the
gradient samples.

Gradients are taken from ``Surrogate.gradient`` (GP, PCE) or, for a plain callable, by central
finite differences with the step reduced at the cube boundary:
``g_i = (f(u + h_+ e_i) - f(u - h_- e_i)) / (h_+ + h_-)``, ``h_+ = min(h, 1 - u_i)``,
``h_- = min(h, u_i)`` (second order in the interior, first order next to the boundary).
Gradients are with respect to the unit-cube coordinates.  Rows with non-finite gradients are
dropped (counted in ``n_failed``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from uqkit.design.sequences import Sobol as _SobolDesign
from uqkit.sensitivity._adapters import as_function
from uqkit.sensitivity._results import to_jsonable

__all__ = ["ActiveSubspaceResult", "active_subspace", "finite_difference_gradient"]


def finite_difference_gradient(f, U: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Central finite-difference gradient ``(n, d)`` of a scalar callable ``f(U) -> (n,)``
    (``2 d n`` evaluations in one batch); boundary-aware, see the module docstring."""
    U = np.asarray(U, dtype=float)
    n, d = U.shape
    hp = np.minimum(h, 1.0 - U)
    hm = np.minimum(h, U)
    P = np.repeat(U[None], 2 * d, axis=0)  # (2d, n, d)
    for i in range(d):
        P[i, :, i] += hp[:, i]
        P[d + i, :, i] -= hm[:, i]
    Y = np.asarray(f(P.reshape(-1, d)), dtype=float).reshape(2 * d, n)
    return ((Y[:d] - Y[d:]) / (hp.T + hm.T)).T


@dataclass(frozen=True, eq=False)
class ActiveSubspaceResult:
    """Eigen-decomposition of ``C_hat``: ``eigenvalues (d,)`` (descending), ``eigenvectors
    (d, d)`` (columns, sign fixed so the largest-modulus entry is positive), bootstrap
    interval ``eigenvalues_ci (2, d)`` and the bootstrap subspace error for ``k``
    (``subspace_error`` mean, ``subspace_error_ci``)."""

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    eigenvalues_ci: np.ndarray | None
    n: int
    n_failed: int
    k: int
    subspace_error: float | None = None
    subspace_error_ci: np.ndarray | None = None
    level: float = 0.95

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)

    def spectral_gaps(self) -> np.ndarray:
        """``log10(lambda_j / lambda_{j+1})`` for ``j = 1..d-1``; eigenvalues are floored at
        ``1e-12 lambda_1`` (rounding level) so that numerically-zero tails show no gaps;
        ``lambda_1 = 0`` gives zeros."""
        if self.eigenvalues[0] <= 0:
            return np.zeros(len(self.eigenvalues) - 1)
        lam = np.maximum(self.eigenvalues, 1e-12 * self.eigenvalues[0])
        return np.log10(lam[:-1] / lam[1:])

    def suggested_dimension(self) -> int:
        """``k`` (1-based) at the largest spectral gap."""
        return int(np.argmax(self.spectral_gaps())) + 1

    def basis(self, k: int | None = None) -> np.ndarray:
        """Leading ``k`` eigenvectors ``(d, k)`` (default: the result's ``k``)."""
        return self.eigenvectors[:, : (k or self.k)]

    def activity_scores(self, k: int | None = None) -> np.ndarray:
        """``alpha_i = sum_{j<=k} lambda_j w_ij^2`` (``(d,)``)."""
        k = k or self.k
        return (self.eigenvectors[:, :k] ** 2) @ self.eigenvalues[:k]

    def project(self, U: np.ndarray, k: int | None = None) -> np.ndarray:
        """Active variables ``W_1^T (2u - 1)`` (centred cube coordinates)."""
        return (2.0 * np.asarray(U, float) - 1.0) @ self.basis(k)


def _decompose(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    C = G.T @ G / len(G)
    lam, W = np.linalg.eigh(0.5 * (C + C.T))
    lam, W = lam[::-1].clip(min=0.0), W[:, ::-1]
    sgn = np.sign(W[np.argmax(np.abs(W), axis=0), np.arange(W.shape[1])])
    return lam, W * np.where(sgn == 0, 1.0, sgn)


def active_subspace(source, n: int | None = None, d: int | None = None,
                    rng: np.random.Generator | None = None, h: float = 1e-5,
                    n_boot: int = 100, level: float = 0.95, k: int | None = None,
                    output: int | str | None = None, U: np.ndarray | None = None
                    ) -> ActiveSubspaceResult:
    """Active subspace from gradient samples or from a function.

    ``source`` is either an array ``G (n, d)`` of gradients, or ``f`` (a callable on the unit
    cube, a Surrogate with ``gradient``, or a scalar-output Model) which is differentiated at
    ``U`` (given, or ``n`` scrambled-Sobol points drawn with ``rng``).  ``k`` is the subspace
    dimension for the bootstrap subspace error (default: largest spectral gap).
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    if isinstance(source, np.ndarray):
        G = np.asarray(source, dtype=float)
    else:
        is_surr = hasattr(source, "gradient") and not hasattr(source, "evaluate")
        if is_surr:
            dd = getattr(source, "d_", d)
        else:
            _, dd = as_function(source, output)
            dd = dd if dd is not None else d
        if U is None:
            if dd is None or n is None:
                raise ValueError("give U, or n and d, to sample the gradients")
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                U = _SobolDesign(seed=int(rng.integers(2**31))).generate(
                    _unit(dd), n, rng)
        U = np.asarray(U, dtype=float)
        if is_surr:
            G = np.asarray(source.gradient(U), dtype=float)
            if G.ndim == 3:
                G = G[:, output if isinstance(output, int) else 0, :]
        else:
            fn, _ = as_function(source, output)
            G = finite_difference_gradient(fn, U, h)
    if G.ndim != 2:
        raise ValueError("gradients must be (n, d)")
    ok = np.all(np.isfinite(G), axis=1)
    n_failed = int((~ok).sum())
    G = G[ok]
    if len(G) < 2:
        raise ValueError("fewer than 2 finite gradient samples")
    lam, W = _decompose(G)
    k_eff = k
    res = ActiveSubspaceResult(lam, W, None, len(G), n_failed, 1)
    if k_eff is None:
        k_eff = res.suggested_dimension()
    ci = err = err_ci = None
    if n_boot > 0:
        lb = np.empty((n_boot, G.shape[1]))
        se = np.empty(n_boot)
        W1 = W[:, :k_eff]
        for b in range(n_boot):
            lam_b, W_b = _decompose(G[rng.integers(len(G), size=len(G))])
            lb[b] = lam_b
            R = W_b[:, :k_eff] - W1 @ (W1.T @ W_b[:, :k_eff])
            se[b] = np.linalg.norm(R, 2)
        a = 0.5 * (1.0 - level)
        ci = np.quantile(lb, [a, 1.0 - a], axis=0)
        err, err_ci = float(se.mean()), np.quantile(se, [a, 1.0 - a])
    return ActiveSubspaceResult(lam, W, ci, len(G), n_failed, int(k_eff), err, err_ci, level)


def _unit(d: int):
    from uqkit.core.distributions import Uniform
    from uqkit.core.params import Param, ParamSpace

    return ParamSpace(tuple(Param(f"x{i}", Uniform(0.0, 1.0)) for i in range(d)))

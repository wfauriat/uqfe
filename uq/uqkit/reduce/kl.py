"""Karhunen-Loeve expansion of an input random field from a covariance kernel.

For a field with mean ``m`` and covariance ``C(x, y)`` discretised on nodes ``x_i`` with
quadrature weights ``W`` (diagonal vector or sparse SPD matrix), the KL eigenproblem
``int C(x, y) phi(y) dy = lambda phi(x)`` becomes ``C W phi = lambda phi``.  With
``W = L L^T`` (``L = diag(sqrt w)`` for diagonal weights) it is the symmetric problem::

    (L^T C L) psi = lambda psi,      phi = L^{-T} psi,     phi_j^T W phi_k = delta_jk.

The truncated expansion is ``field = m + sum_k sqrt(lambda_k) phi_k xi_k`` with
``xi_k ~ N(0, 1)`` (convention D4 of ``DECISIONS.md``), and the captured variance fraction is
``sum_{k<=K} lambda_k / trace(C W)`` (``trace(C W) = sum_i C_ii w_i`` is the total variance).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from uqkit.core import FieldInputSpec, Normal, Param, Role

__all__ = ["SquaredExponential", "Exponential", "Matern32", "KLExpansion", "kl_input_field",
           "kl_params"]


@dataclass(frozen=True)
class _Kernel:
    """Stationary kernel ``variance * g(r)`` with ``r = ||(x - y) / length_scale||`` (a scalar
    length scale, or one per coordinate for anisotropy).  Instances are callables
    ``kernel(X1, X2) -> (n1, n2)`` on coordinate arrays ``(n, dim)`` (1D arrays = 1D coords)."""

    variance: float = 1.0
    length_scale: float | tuple[float, ...] = 1.0

    def _r(self, X1, X2) -> np.ndarray:
        X1, X2 = np.asarray(X1, float), np.asarray(X2, float)
        X1 = X1.reshape(X1.shape[0], -1)
        X2 = X2.reshape(X2.shape[0], -1)
        ell = np.broadcast_to(np.asarray(self.length_scale, float), (X1.shape[1],))
        d = (X1[:, None, :] - X2[None, :, :]) / ell
        return np.sqrt(np.sum(d * d, axis=-1))

    def _g(self, r: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, X1, X2) -> np.ndarray:
        return self.variance * self._g(self._r(X1, X2))


class SquaredExponential(_Kernel):
    """``variance * exp(-r^2 / 2)``."""

    def _g(self, r):
        return np.exp(-0.5 * r * r)


class Exponential(_Kernel):
    """Matern-1/2: ``variance * exp(-r)``."""

    def _g(self, r):
        return np.exp(-r)


class Matern32(_Kernel):
    """``variance * (1 + sqrt(3) r) exp(-sqrt(3) r)``."""

    def _g(self, r):
        a = np.sqrt(3.0) * r
        return (1.0 + a) * np.exp(-a)


class KLExpansion:
    """Truncated KL expansion on ``coords`` (``(n, dim)``) with quadrature weights ``weights``.

    Parameters
    ----------
    kernel : callable ``(X1, X2) -> covariance matrix`` (e.g. :class:`SquaredExponential`).
    k : number of retained modes.
    weights : diagonal vector ``(n,)`` or sparse SPD matrix; default uniform ``1/n``
        (unit-measure domain).
    mean : scalar or ``(n,)`` mean field (default 0).
    solver : ``'dense'`` (``eigh``), ``'lanczos'`` (``eigsh``, diagonal weights) or ``'auto'``
        (Lanczos if ``n > 2000`` and ``k < n / 4``).

    Attributes: ``eigenvalues (k,)``, ``basis (n, k)`` (W-orthonormal), ``total_variance``,
    ``captured_fraction``, ``spec`` (:class:`~uqkit.core.FieldInputSpec`).  Signs are fixed so
    that the largest-magnitude entry of each basis vector is positive.
    """

    def __init__(self, coords, kernel, k: int, weights=None, mean=0.0, name: str = "field",
                 solver: str = "auto") -> None:
        X = np.asarray(coords, float)
        X = X.reshape(X.shape[0], -1)
        n = X.shape[0]
        if not 1 <= k <= n:
            raise ValueError("need 1 <= k <= n_nodes")
        self.name, self.k, self.coords = name, int(k), X
        w = np.full(n, 1.0 / n) if weights is None else weights
        if sp.issparse(w):
            L = np.linalg.cholesky(sp.csr_matrix(w).toarray())
            apply_L = L
        else:
            w = np.asarray(w, float)
            if w.shape != (n,) or np.any(w <= 0):
                raise ValueError("diagonal weights must be positive with shape (n,)")
            apply_L = np.sqrt(w)
        C = np.asarray(kernel(X, X), float)
        C = (C + C.T) / 2
        # S = L^T C L
        S = (C * apply_L[:, None]) * apply_L[None, :] if apply_L.ndim == 1 else L.T @ C @ L
        S = (S + S.T) / 2
        self.total_variance = float(np.trace(S))        # trace(C W)
        use_lanczos = solver == "lanczos" or (solver == "auto" and n > 2000 and 4 * k < n)
        if use_lanczos and k < n - 1:
            lam, psi = spla.eigsh(S, k=k, which="LA")
            order = np.argsort(lam)[::-1]
            lam, psi = lam[order], psi[:, order]
        else:
            lam, psi = sla.eigh(S, subset_by_index=[n - k, n - 1])
            lam, psi = lam[::-1], psi[:, ::-1]
        lam = np.maximum(lam, 0.0)
        phi = psi / apply_L[:, None] if apply_L.ndim == 1 else sla.solve_triangular(
            L.T, psi, lower=False)
        sgn = np.sign(phi[np.argmax(np.abs(phi), axis=0), np.arange(k)])
        phi = phi * np.where(sgn == 0, 1.0, sgn)
        self.eigenvalues, self.basis = lam, phi
        self.captured_fraction = float(lam.sum() / self.total_variance)
        m = np.broadcast_to(np.asarray(mean, float), (n,)).copy()
        self.spec = FieldInputSpec(name, m, phi, lam, coords=X)

    def params(self) -> tuple[Param, ...]:
        """The matching ``Normal(0, 1)`` parameters ``{name}_xi{k}`` (group ``name``)."""
        return kl_params(self.name, self.k)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """``n`` realisations ``(n, n_nodes)`` of the truncated field."""
        return self.spec.realize(rng.standard_normal((n, self.k)))


def kl_params(name: str, k: int, role: Role = Role.UNCERTAIN) -> tuple[Param, ...]:
    """``k`` standard-normal parameters ``f"{name}_xi{j}"`` (``j = 0..k-1``) with ``group=name``,
    in the order expected by :class:`~uqkit.core.FieldInputSpec`."""
    return tuple(Param(f"{name}_xi{j}", Normal(0.0, 1.0), role, group=name) for j in range(k))


def kl_input_field(coords, kernel, k: int, weights=None, mean=0.0, name: str = "field",
                   solver: str = "auto") -> tuple[FieldInputSpec, float]:
    """Truncated KL of ``kernel`` on ``coords``: returns ``(FieldInputSpec, captured_fraction)``.

    ``field = mean + basis @ (sqrt(eigenvalues) * xi)``, ``xi ~ N(0, I)``; see
    :class:`KLExpansion` for the arguments.  Use :func:`kl_params` for the parameter group.
    """
    kl = KLExpansion(coords, kernel, k, weights=weights, mean=mean, name=name, solver=solver)
    return kl.spec, kl.captured_fraction

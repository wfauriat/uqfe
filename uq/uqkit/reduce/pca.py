"""Weighted PCA / POD / KLT with a snapshot and a randomized (Halko) path, plus space-time POD.

Notation.  A sample ``x`` is flattened to a vector of length ``M`` (``n_nodes * n_comp``, times
``nt`` if time resolved); ``W`` is the block-diagonal (per component and per time) SPD weight
operator of the :class:`~uqkit.core.FieldSpec`, ``<a, b>_W = a^T W b`` and ``||a||_W^2 = <a, a>_W``.
With ``Xc`` the ``(n, M)`` matrix of (optionally mean-removed) snapshots, the weighted POD is the
SVD of ``Xc W^{1/2}``::

    Xc W^{1/2} = U diag(sigma) V^T,   modes phi_k = W^{-1/2} v_k,   <phi_j, phi_k>_W = delta_jk.

Eckart-Young: the best rank-r approximation in the W (Frobenius) norm has error
``sqrt(sum_{k>r} sigma_k^2)``; the coefficients are the W-orthogonal projections
``c_k = <phi_k, x - mean>_W``.

Algorithms
* ``snapshot``: eigen-decomposition of the ``n x n`` Gram matrix ``K = Xc W Xc^T``
  (``K = U diag(sigma^2) U^T``, ``phi_k = Xc^T u_k / sigma_k``), valid for diagonal and sparse SPD
  ``W`` (only ``W @ vector`` products are needed); modes are re-orthonormalised in the W inner
  product afterwards (``r x r`` Gram), which removes the loss of orthogonality of small modes.
* ``randomized``: Halko-Martinsson-Tropp range finder with ``q`` power iterations.  For diagonal
  ``W`` it works in the transformed coordinates ``Z = Xc W^{1/2}`` with plain QR.  For a sparse
  non-diagonal ``W`` no factorisation is needed: the basis is kept W-orthonormal with a Gram
  (eigh) orthonormalisation applied twice, and the small SVD is done on the coefficient matrix
  ``Xc W Q``; the result is mathematically identical to the sqrt-coordinates version.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Literal

import numpy as np

from uqkit.core import FieldSpec

__all__ = ["Reducer", "FieldPCA", "SpaceTimePOD", "ReconstructionReport", "field_error"]

_RANK_TOL = 1e-14  # relative eigenvalue cut-off defining the numerical rank


def field_error(X: np.ndarray, Xhat: np.ndarray, spec: FieldSpec) -> tuple[np.ndarray, float]:
    """Relative W-norm error ``||x_i - xhat_i||_W / ||x_i||_W`` per sample and the aggregate
    ``sqrt(sum_i ||x_i - xhat_i||_W^2 / sum_i ||x_i||_W^2)``.

    ``X`` and ``Xhat`` have shape ``(n, *spec.sample_shape)``.  A sample with zero norm gets the
    absolute error as its relative error.
    """
    X, Xhat = np.asarray(X, float), np.asarray(Xhat, float)
    if X.shape != Xhat.shape or X.shape[1:] != spec.sample_shape:
        raise ValueError("X and Xhat must both have shape (n, *spec.sample_shape)")
    e2 = np.maximum(spec.inner(X - Xhat, X - Xhat), 0.0)
    x2 = np.maximum(spec.inner(X, X), 0.0)
    per = np.sqrt(e2) / np.where(x2 > 0, np.sqrt(x2), 1.0)
    tot = x2.sum()
    return per, float(np.sqrt(e2.sum() / tot)) if tot > 0 else float(np.sqrt(e2.sum()))


@dataclass(frozen=True)
class ReconstructionReport:
    """Result of :meth:`Reducer.reconstruction_error`.

    ``per_sample`` / ``aggregate``: relative W-norm errors (see :func:`field_error`).
    ``tail_bound``: Eckart-Young value ``sqrt(sum_{k>r} sigma_k^2)`` (absolute W-norm, aggregated
    over the *training* samples; equals the training reconstruction error exactly), and
    ``tail_bound_relative`` its ratio to the raw (not centered) training
    ``sqrt(sum_i ||x_i||_W^2)``.
    """

    per_sample: np.ndarray
    aggregate: float
    tail_bound: float
    tail_bound_relative: float
    rank: int


class Reducer:
    """Common interface: ``fit / encode / decode / energy / modes / reconstruction_error``."""

    spec_: FieldSpec
    rank: int
    tail_bound: float
    tail_bound_relative: float

    def fit(self, X, spec: FieldSpec, rank=None, tol=None, energy=None) -> Reducer:
        raise NotImplementedError

    def encode(self, X) -> np.ndarray:
        raise NotImplementedError

    def decode(self, coeffs) -> np.ndarray:
        raise NotImplementedError

    def reconstruct(self, X) -> np.ndarray:
        """``decode(encode(X))``."""
        return self.decode(self.encode(X))

    def reconstruction_error(self, X) -> ReconstructionReport:
        """Relative W-norm reconstruction error of ``X`` plus the Eckart-Young tail bound."""
        per, agg = field_error(X, self.reconstruct(X), self.spec_)
        return ReconstructionReport(per, agg, self.tail_bound, self.tail_bound_relative,
                                    self.rank)


def _select_rank(s2: np.ndarray, total: float, rank, energy, tol,
                 ref2: float | None = None) -> int | None:
    """Rank from the squared singular values ``s2`` (descending); ``None`` if not reachable
    with the computed values (only possible for criteria on a truncated spectrum).

    ``energy``: smallest r with ``sum_{k<=r} s_k^2 >= energy * total`` (``total`` = centered
    energy).  ``tol``: smallest r with ``(total - sum_{k<=r} s_k^2) <= tol^2 * ref2`` (``ref2`` =
    ``sum_i ||x_i||_W^2`` of the raw data, matching ``reconstruction_error().aggregate``)."""
    if sum(v is not None for v in (rank, energy, tol)) > 1:
        raise ValueError("give at most one of rank, energy, tol")
    if rank is not None:
        if rank < 1:
            raise ValueError("rank must be >= 1")
        return min(int(rank), s2.size)
    if energy is None and tol is None:
        return s2.size
    if energy is not None:
        if not 0 < energy <= 1:
            raise ValueError("energy must be in (0, 1]")
        cum = np.cumsum(s2) / total if total > 0 else np.ones_like(s2)
        hit = np.nonzero(cum >= energy - 1e-15)[0]
    else:
        if not tol > 0:
            raise ValueError("tol must be > 0")
        left = total - np.cumsum(s2)
        hit = np.nonzero(left <= tol**2 * (total if ref2 is None else ref2) + 1e-15 * total)[0]
    return int(hit[0]) + 1 if hit.size else None


class FieldPCA(Reducer):
    """Weighted PCA (``center=True``, KLT) or plain POD (``center=False``) of field snapshots.

    Parameters
    ----------
    center : remove the sample mean before the decomposition (KLT); ``False`` gives plain POD.
    method : ``'snapshot'`` (Gram eigenproblem), ``'randomized'`` (Halko) or ``'auto'``
        (randomized only if a ``rank`` is requested with ``4 * (rank + oversample) <= min(n, M)``).
    oversample, n_iter, seed : randomized-path parameters (default 10, 2, 0).

    After :meth:`fit`: ``modes (r, *sample_shape)`` (W-orthonormal), ``mean``, ``singular_values``
    (``r``), ``energy`` / ``cumulative_energy`` (captured fraction of
    ``sum_i ||x_i - mean||_W^2``), ``rank``.  Exactly one of ``rank`` (count), ``energy``
    (cumulative fraction) or ``tol`` (aggregate relative training error w.r.t. the raw
    ``sqrt(sum_i ||x_i||_W^2)``) may be given to :meth:`fit`; none keeps the numerical rank.
    """

    def __init__(self, center: bool = True,
                 method: Literal["snapshot", "randomized", "auto"] = "auto",
                 oversample: int = 10, n_iter: int = 2, seed: int = 0) -> None:
        if method not in ("snapshot", "randomized", "auto"):
            raise ValueError("method must be 'snapshot', 'randomized' or 'auto'")
        self.center, self.method = bool(center), method
        self.oversample, self.n_iter, self.seed = int(oversample), int(n_iter), int(seed)
        self.method_used: str | None = None

    # -- weights ------------------------------------------------------------------------------
    def _W(self, A: np.ndarray) -> np.ndarray:
        """Apply ``W`` to the rows of the ``(m, M)`` array ``A``."""
        if self._wdiag is not None:
            return A * self._wdiag
        shape = self.spec_.sample_shape
        return self.spec_.apply_weights(A.reshape(A.shape[0], *shape)).reshape(A.shape[0], -1)

    def _worth(self, Phi: np.ndarray) -> np.ndarray:
        """Re-orthonormalise the rows of ``Phi`` in the W inner product (symmetric Loewdin)."""
        G = Phi @ self._W(Phi).T
        d, V = np.linalg.eigh((G + G.T) / 2)
        return (V / np.sqrt(np.maximum(d, 1e-300))) @ V.T @ Phi

    # -- decompositions -----------------------------------------------------------------------
    def _snapshot(self, Xc, total, ref2, rank, energy, tol):
        K = Xc @ self._W(Xc).T
        lam, U = np.linalg.eigh((K + K.T) / 2)
        lam, U = lam[::-1], U[:, ::-1]
        lam = np.maximum(lam, 0.0)
        nz = int(np.sum(lam > _RANK_TOL * max(lam[0], 1e-300)))
        lam, U = lam[:nz], U[:, :nz]
        r = _select_rank(lam, total, rank, energy, tol, ref2)
        s = np.sqrt(lam[:r])
        Phi = (U[:, :r] / s).T @ Xc
        return np.sqrt(lam), self._worth(Phi), r

    def _rsvd(self, Xc, total, ref2, rank, energy, tol):
        n, M = Xc.shape
        cap = min(n, M)
        rng = np.random.default_rng(self.seed)
        diag = self._wdiag is not None
        if diag:
            sw = np.sqrt(self._wdiag)
            Z = Xc * sw                      # Xc W^{1/2}
        ell = min(cap, (rank if rank is not None else 32) + self.oversample)
        while True:
            Om = rng.standard_normal((n, ell))
            if diag:
                Q = np.linalg.qr(Z.T @ Om)[0]                      # (M, l)
                for _ in range(self.n_iter):
                    Q = np.linalg.qr(Z.T @ np.linalg.qr(Z @ Q)[0])[0]
                _, S, Vbt = np.linalg.svd(Z @ Q, full_matrices=False)   # Z Q = Ub S Vb^T
                modes = (Vbt @ Q.T) / sw                        # W^{-1/2} (right sing. vectors)
            else:
                Qt = self._worth_rows(Om.T @ Xc)
                for _ in range(self.n_iter):
                    Yn = np.linalg.qr(Xc @ self._W(Qt).T)[0]          # (n, l)
                    Qt = self._worth_rows(Yn.T @ Xc)
                Cm = Xc @ self._W(Qt).T                                 # (n, l) coefficients
                _, S, Vt = np.linalg.svd(Cm, full_matrices=False)
                modes = Vt @ Qt
            r = _select_rank(S**2, total, rank, energy, tol, ref2)
            if r is not None or ell >= cap:
                break
            ell = min(cap, 2 * ell)
        r = S.size if r is None else r
        nz = int(np.sum(S > np.sqrt(_RANK_TOL) * max(S[0], 1e-300)))
        r = min(r, nz)
        return S, self._worth(modes[:r]), r

    def _worth_rows(self, Y: np.ndarray) -> np.ndarray:
        """W-orthonormalise rows of ``Y`` (Gram eigh, twice for stability, drops null rows)."""
        for _ in range(2):
            G = Y @ self._W(Y).T
            d, V = np.linalg.eigh((G + G.T) / 2)
            keep = d > 1e-13 * max(d.max(), 1e-300)
            Y = (V[:, keep] / np.sqrt(d[keep])).T @ Y
        return Y

    # -- API ----------------------------------------------------------------------------------
    def fit(self, X, spec: FieldSpec, rank: int | None = None, tol: float | None = None,
            energy: float | None = None) -> FieldPCA:
        """Fit on ``X`` of shape ``(n, *spec.sample_shape)``."""
        X = np.asarray(X, dtype=float)
        if X.ndim != len(spec.sample_shape) + 1 or X.shape[1:] != spec.sample_shape:
            raise ValueError(f"X must have shape (n, {spec.sample_shape}), got {X.shape}")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains non-finite values")
        n = X.shape[0]
        self.spec_ = spec
        self._wdiag = None
        if spec.is_diagonal:
            self._wdiag = np.broadcast_to(
                spec.weights[:, None], spec.sample_shape[-2:]).copy()
            self._wdiag = np.broadcast_to(self._wdiag, spec.sample_shape).ravel().copy()
        Xf = X.reshape(n, -1)
        self._mean = Xf.mean(axis=0) if self.center else np.zeros(Xf.shape[1])
        Xc = Xf - self._mean
        total = float(np.sum(Xc * self._W(Xc)))
        ref2 = float(np.sum(Xf * self._W(Xf)))
        method = self.method
        if method == "auto":
            small = rank is not None and 4 * (rank + self.oversample) <= min(n, Xc.shape[1])
            method = "randomized" if small else "snapshot"
        if rank is None and energy is None and tol is None:
            method = "snapshot"
        self.method_used = method
        run = self._rsvd if method == "randomized" else self._snapshot
        S, Phi, r = run(Xc, total, ref2, rank, energy, tol)
        self._Phi, self._WPhi = Phi, self._W(Phi)
        self.rank, self.total_energy = r, total
        self.all_singular_values = S
        self.singular_values = S[:r]
        # discarded energy; exact total makes this valid also for the randomized path
        tail2 = max(total - float(np.sum(S[:r] ** 2)), 0.0)
        self.tail_bound = float(np.sqrt(tail2))
        self.tail_bound_relative = float(np.sqrt(tail2 / ref2)) if ref2 > 0 else 0.0
        return self

    @property
    def mean(self) -> np.ndarray:
        """Mean field, shape ``sample_shape`` (zeros if ``center=False``)."""
        return self._mean.reshape(self.spec_.sample_shape)

    @property
    def modes(self) -> np.ndarray:
        """W-orthonormal modes, shape ``(rank, *sample_shape)``."""
        return self._Phi.reshape(self.rank, *self.spec_.sample_shape)

    @property
    def energy(self) -> np.ndarray:
        """Captured energy fraction per retained mode, ``sigma_k^2 / sum_i ||x_i - mean||_W^2``."""
        t = self.total_energy
        return self.singular_values**2 / t if t > 0 else np.zeros(self.rank)

    @property
    def cumulative_energy(self) -> np.ndarray:
        """Cumulative captured energy fraction of the retained modes."""
        return np.cumsum(self.energy)

    def encode(self, X) -> np.ndarray:
        """Coefficients ``c_k = <phi_k, x - mean>_W``, shape ``(n, rank)`` (or ``(rank,)``)."""
        X = np.asarray(X, dtype=float)
        single = X.ndim == len(self.spec_.sample_shape)
        Xf = X.reshape(1 if single else X.shape[0], -1) - self._mean
        C = Xf @ self._WPhi.T
        return C[0] if single else C

    def decode(self, coeffs) -> np.ndarray:
        """``mean + sum_k c_k phi_k`` for ``coeffs`` of shape ``(n, rank)`` or ``(rank,)``."""
        C = np.asarray(coeffs, dtype=float)
        single = C.ndim == 1
        out = (np.atleast_2d(C) @ self._Phi + self._mean).reshape(
            -1, *self.spec_.sample_shape)
        return out[0] if single else out


class SpaceTimePOD(Reducer):
    """POD for time-resolved fields ``(n, nt, n_nodes, n_comp)``.

    ``arrangement='joint'``: each space-time sample is one snapshot with inner product
    ``sum_t <a_t, b_t>_W`` (``W`` on space only, no time weights, same as ``FieldSpec.inner``);
    modes are space-time fields, coefficients ``(n, r)``.
    ``arrangement='stacked'``: the ``n * nt`` time slices are the snapshots of a spatial POD;
    modes are spatial ``(r, n_nodes, n_comp)``, coefficients are trajectories ``(n, nt, r)``
    (``decode`` takes that shape); the mean is the spatial mean over all slices.
    The same ``center``, ``method`` ... options as :class:`FieldPCA`; ``rank/energy/tol`` act on
    the respective snapshot set (``tol`` is then the relative error over all slices).
    """

    def __init__(self, arrangement: Literal["joint", "stacked"] = "joint", **pca_kwargs) -> None:
        if arrangement not in ("joint", "stacked"):
            raise ValueError("arrangement must be 'joint' or 'stacked'")
        self.arrangement = arrangement
        self.pca = FieldPCA(**pca_kwargs)

    def fit(self, X, spec: FieldSpec, rank=None, tol=None, energy=None) -> SpaceTimePOD:
        if spec.t is None:
            raise ValueError("SpaceTimePOD needs a time-resolved FieldSpec (spec.t set)")
        X = np.asarray(X, dtype=float)
        if X.shape[1:] != spec.sample_shape:
            raise ValueError(f"X must have shape (n, {spec.sample_shape}), got {X.shape}")
        self.spec_ = spec
        if self.arrangement == "joint":
            self.pca.fit(X, spec, rank=rank, tol=tol, energy=energy)
        else:
            self._sspec = dataclasses.replace(spec, t=None)
            self.pca.fit(X.reshape(-1, *self._sspec.sample_shape), self._sspec,
                         rank=rank, tol=tol, energy=energy)
        for a in ("rank", "tail_bound", "tail_bound_relative"):
            setattr(self, a, getattr(self.pca, a))
        return self

    def encode(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.arrangement == "joint":
            return self.pca.encode(X)
        n, nt = X.shape[:2]
        return self.pca.encode(X.reshape(n * nt, *X.shape[2:])).reshape(n, nt, -1)

    def decode(self, coeffs) -> np.ndarray:
        C = np.asarray(coeffs, dtype=float)
        if self.arrangement == "joint":
            return self.pca.decode(C)
        n, nt, r = C.shape
        return self.pca.decode(C.reshape(n * nt, r)).reshape(n, nt, *self._sspec.sample_shape)

    mean = property(lambda self: self.pca.mean)
    modes = property(lambda self: self.pca.modes)
    energy = property(lambda self: self.pca.energy)
    cumulative_energy = property(lambda self: self.pca.cumulative_energy)
    singular_values = property(lambda self: self.pca.singular_values)

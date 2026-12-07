"""Gaussian observation-noise models.

Observation ``y = F(theta) + e`` with ``e ~ N(0, C)``.  The covariance is

    C = s^2 * Sigma0 + diag(v)            (s = exp(phi), v >= 0 optional extra variance)

with ``Sigma0`` fixed by the model kind:

* ``iid``:      ``Sigma0 = sigma^2 I``
* ``diagonal``: ``Sigma0 = diag(sigma_i^2)``
* ``full``:     ``Sigma0`` = a given SPD covariance (Cholesky factorised once)

``phi = log s`` is zero unless ``estimate=True``, in which case it is an extra calibrated
parameter with prior ``phi ~ N(mu_phi, sd_phi^2)`` (so the noise std is ``sigma * exp(phi)``).
``v`` is the surrogate-predictive-variance inflation (see ``LogPosterior``).  The log-likelihood is

    log N(r; 0, C) = -1/2 [ r^T C^-1 r + log det C + n log 2 pi ],     r = y - F(theta).
"""

from __future__ import annotations

import numpy as np
from scipy import linalg

__all__ = ["NoiseModel"]

_LOG2PI = np.log(2.0 * np.pi)


class NoiseModel:
    """Gaussian noise (iid / diagonal / full covariance), optionally with a calibrated scale.

    Build with :meth:`iid`, :meth:`diagonal` or :meth:`full`.
    """

    def __init__(self, kind: str, var: np.ndarray | float | None, cov: np.ndarray | None,
                 estimate: bool, log_scale_prior: tuple[float, float]) -> None:
        if log_scale_prior[1] <= 0:
            raise ValueError("log_scale_prior sd must be positive")
        self.kind, self.estimate = kind, bool(estimate)
        self.log_scale_prior = (float(log_scale_prior[0]), float(log_scale_prior[1]))
        self._var = var
        self._cov = cov
        self._chol = None
        if cov is not None:
            self._chol = linalg.cholesky(cov, lower=True)
            self._logdet0 = 2.0 * float(np.sum(np.log(np.diag(self._chol))))

    # -- constructors ---------------------------------------------------------------------
    @classmethod
    def iid(cls, sigma: float, estimate: bool = False,
            log_scale_prior: tuple[float, float] = (0.0, 1.0)) -> NoiseModel:
        """Independent identically distributed noise with std ``sigma`` (any ``n_obs``)."""
        if not sigma > 0:
            raise ValueError("sigma must be positive")
        return cls("iid", float(sigma) ** 2, None, estimate, log_scale_prior)

    @classmethod
    def diagonal(cls, sigma, estimate: bool = False,
                 log_scale_prior: tuple[float, float] = (0.0, 1.0)) -> NoiseModel:
        """Independent noise with per-observation std vector ``sigma``."""
        s = np.asarray(sigma, dtype=float).reshape(-1)
        if np.any(s <= 0):
            raise ValueError("sigma must be positive")
        return cls("diagonal", s**2, None, estimate, log_scale_prior)

    @classmethod
    def full(cls, cov, estimate: bool = False,
             log_scale_prior: tuple[float, float] = (0.0, 1.0)) -> NoiseModel:
        """Correlated noise with SPD covariance matrix ``cov`` (n_obs x n_obs)."""
        C = np.asarray(cov, dtype=float)
        if C.ndim != 2 or C.shape[0] != C.shape[1] or not np.allclose(C, C.T):
            raise ValueError("cov must be a symmetric square matrix")
        return cls("full", None, 0.5 * (C + C.T), estimate, log_scale_prior)

    # -- properties -----------------------------------------------------------------------
    @property
    def n_params(self) -> int:
        """Number of calibrated noise parameters (0 or 1)."""
        return int(self.estimate)

    def n_obs(self) -> int | None:
        """Number of observations the model is tied to (``None`` for iid)."""
        if self.kind == "full":
            return self._cov.shape[0]
        return None if self.kind == "iid" else int(np.size(self._var))

    def _diag0(self, n: int) -> np.ndarray:
        return np.broadcast_to(np.asarray(self._var, dtype=float), (n,))

    def covariance(self, n_obs: int, log_scale: float = 0.0) -> np.ndarray:
        """Dense ``s^2 Sigma0`` (``n_obs x n_obs``)."""
        s2 = np.exp(2.0 * log_scale)
        if self.kind == "full":
            return s2 * self._cov
        return s2 * np.diag(self._diag0(n_obs))

    def _check(self, n: int) -> None:
        k = self.n_obs()
        if k is not None and k != n:
            raise ValueError(f"noise model has {k} observations, residual has {n}")

    # -- likelihood -----------------------------------------------------------------------
    def loglik_grad(self, residual, log_scale=0.0, extra_var=None):
        """Log-likelihood and gradients.

        Returns ``(ll, d ll/d r, d ll/d log s)`` with shapes ``(N,)``, ``(N, n)``, ``(N,)``;
        ``residual`` is ``(n,)`` or ``(N, n)``; ``log_scale`` scalar or ``(N,)``;
        ``extra_var`` ``None`` or ``(n,)``/``(N, n)`` non-negative variances added to ``C``.
        """
        R = np.atleast_2d(np.asarray(residual, dtype=float))
        N, n = R.shape
        self._check(n)
        ls = np.broadcast_to(np.asarray(log_scale, dtype=float), (N,))
        s2 = np.exp(2.0 * ls)
        V = None if extra_var is None else np.broadcast_to(np.asarray(extra_var, float), (N, n))
        if self.kind != "full":
            d0 = self._diag0(n)
            var = s2[:, None] * d0[None, :] + (0.0 if V is None else V)
            a = R / var
            ll = -0.5 * (np.sum(R * a, 1) + np.sum(np.log(var), 1) + n * _LOG2PI)
            g_ls = np.sum(s2[:, None] * d0[None, :] * (a * a - 1.0 / var), 1)
            return ll, -a, g_ls
        if V is None:
            A = linalg.cho_solve((self._chol, True), R.T).T / s2[:, None]
            quad = np.sum(R * A, 1)
            ll = -0.5 * (quad + n * 2.0 * ls + self._logdet0 + n * _LOG2PI)
            return ll, -A, quad - n
        ll = np.empty(N)
        G = np.empty((N, n))
        g_ls = np.empty(N)
        for i in range(N):
            C = s2[i] * self._cov + np.diag(V[i])
            L = linalg.cholesky(C, lower=True)
            a = linalg.cho_solve((L, True), R[i])
            ll[i] = -0.5 * (R[i] @ a + 2 * np.sum(np.log(np.diag(L))) + n * _LOG2PI)
            G[i] = -a
            Ci_S = linalg.cho_solve((L, True), self._cov)
            g_ls[i] = s2[i] * (a @ self._cov @ a - np.trace(Ci_S))
        return ll, G, g_ls

    def loglik(self, residual, log_scale=0.0, extra_var=None) -> np.ndarray:
        """Log-likelihood ``log N(r; 0, s^2 Sigma0 + diag(v))`` for each residual row."""
        return self.loglik_grad(residual, log_scale, extra_var)[0]

    def sample(self, n: int, rng: np.random.Generator, n_obs: int | None = None,
               log_scale: float = 0.0) -> np.ndarray:
        """Draw ``n`` noise vectors ``(n, n_obs)`` from ``N(0, s^2 Sigma0)``."""
        k = self.n_obs() or n_obs
        if k is None:
            raise ValueError("n_obs is required for an iid noise model")
        self._check(k)
        E = rng.standard_normal((n, k))
        if self.kind == "full":
            return np.exp(log_scale) * E @ self._chol.T
        return np.exp(log_scale) * E * np.sqrt(self._diag0(k))

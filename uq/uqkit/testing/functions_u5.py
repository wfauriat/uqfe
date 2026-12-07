"""Synthetic inverse problems and sampler targets with known answers (calibration tests).

* :class:`LinearGaussian` - conjugate problem ``y = A theta + e`` with exact posterior/evidence.
* :func:`banana` - Rosenbrock-type density with analytic moments (and gradient).
* :func:`bimodal` - two-component Gaussian mixture (exact weights, normalised: evidence 1).
* :func:`ar1` - AR(1) chains with known integrated autocorrelation time.
* :func:`sensor_operator` - sparse local-average observation operator on a node set.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp

from uqkit.core import Normal, Param, ParamSpace, Role

__all__ = ["LinearGaussian", "banana", "banana_moments", "bimodal", "ar1", "ar1_tau",
           "sensor_operator", "as_calibrate"]


@dataclass
class LinearGaussian:
    """``y = A theta + e``, ``theta ~ N(m0, diag(s0^2))``, ``e ~ N(0, C)`` (``C = sigma^2 I``)."""

    A: np.ndarray
    m0: np.ndarray
    s0: np.ndarray
    sigma: float = 0.1
    cov: np.ndarray | None = None
    space: ParamSpace = field(init=False)

    def __post_init__(self) -> None:
        self.A = np.atleast_2d(np.asarray(self.A, dtype=float))
        self.m0, self.s0 = np.asarray(self.m0, float), np.asarray(self.s0, float)
        self.space = ParamSpace(tuple(
            Param(f"t{i}", Normal(float(m), float(s)), Role.CALIBRATE)
            for i, (m, s) in enumerate(zip(self.m0, self.s0, strict=True))))

    @property
    def n_obs(self) -> int:
        return self.A.shape[0]

    @property
    def C(self) -> np.ndarray:
        return self.cov if self.cov is not None else self.sigma**2 * np.eye(self.n_obs)

    def forward_fn(self):
        return lambda th: self.A @ np.asarray(th)

    def jacobian_fn(self):
        return lambda th: self.A

    def simulate(self, rng: np.random.Generator, theta=None) -> tuple[np.ndarray, np.ndarray]:
        th = self.m0 + self.s0 * rng.standard_normal(self.m0.size) if theta is None else theta
        e = rng.multivariate_normal(np.zeros(self.n_obs), self.C)
        return self.A @ th + e, np.asarray(th)

    def posterior(self, y) -> tuple[np.ndarray, np.ndarray]:
        """Exact posterior ``(mean, covariance)``."""
        Ci = np.linalg.inv(self.C)
        P = np.diag(1.0 / self.s0**2) + self.A.T @ Ci @ self.A
        cov = np.linalg.inv(P)
        mean = cov @ (self.m0 / self.s0**2 + self.A.T @ Ci @ np.asarray(y))
        return mean, cov

    def log_evidence(self, y) -> float:
        """Exact ``log p(y) = log N(y; A m0, A S0 A^T + C)``."""
        S = self.A @ np.diag(self.s0**2) @ self.A.T + self.C
        r = np.asarray(y) - self.A @ self.m0
        _, ld = np.linalg.slogdet(S)
        return float(-0.5 * (r @ np.linalg.solve(S, r) + ld + r.size * np.log(2 * np.pi)))


def banana(s: float = 2.0, b: float = 0.5):
    """Rosenbrock-type banana ``pi(x) = N(x1; 0, s^2) N(x2; b x1^2, 1)`` (normalised).

    Returns ``(logp, grad)`` vectorised over rows of ``X (N, 2)``.  Moments: :func:`banana_moments`.
    """
    def logp(X):
        X = np.atleast_2d(X)
        r = X[:, 1] - b * X[:, 0] ** 2
        return -0.5 * X[:, 0] ** 2 / s**2 - 0.5 * r**2 - np.log(2 * np.pi * s)

    def grad(X):
        X = np.atleast_2d(X)
        r = X[:, 1] - b * X[:, 0] ** 2
        return np.column_stack([-X[:, 0] / s**2 + 2 * b * X[:, 0] * r, -r])
    return logp, grad


def banana_moments(s: float = 2.0, b: float = 0.5) -> dict[str, float]:
    """``E x1 = 0``, ``E x2 = b s^2``, ``Var x1 = s^2``, ``Var x2 = 1 + 2 b^2 s^4``."""
    return {"mean": np.array([0.0, b * s**2]),
            "var": np.array([s**2, 1.0 + 2.0 * b**2 * s**4])}


def bimodal(means=((-3.0, 0.0), (3.0, 0.0)), sds=(0.7, 0.7), weights=(0.3, 0.7)):
    """Normalised Gaussian mixture (isotropic components); returns ``(logp, grad, info)``."""
    mu = np.asarray(means, dtype=float)
    sd = np.asarray(sds, dtype=float)
    w = np.asarray(weights, dtype=float)
    d = mu.shape[1]

    def comps(X):
        X = np.atleast_2d(X)
        sq = np.sum((X[:, None, :] - mu[None]) ** 2, 2)
        return np.log(w)[None] - 0.5 * sq / sd**2 - d * np.log(sd) - 0.5 * d * np.log(2 * np.pi)

    def logp(X):
        return np.logaddexp.reduce(comps(X), axis=1)

    def grad(X):
        X = np.atleast_2d(X)
        c = comps(X)
        r = np.exp(c - np.logaddexp.reduce(c, axis=1, keepdims=True))
        return -np.einsum("nk,nkd->nd", r / sd**2, X[:, None, :] - mu[None])
    return logp, grad, {"means": mu, "weights": w, "sds": sd, "log_evidence": 0.0}


def ar1(phi: float, n: int, m: int, rng: np.random.Generator) -> np.ndarray:
    """``m`` stationary AR(1) chains ``x_t = phi x_{t-1} + sqrt(1-phi^2) e_t`` (unit variance)."""
    x = np.empty((m, n))
    x[:, 0] = rng.standard_normal(m)
    e = rng.standard_normal((m, n)) * np.sqrt(1.0 - phi**2)
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x


def ar1_tau(phi: float) -> float:
    """Integrated autocorrelation time ``(1 + phi) / (1 - phi)`` of an AR(1) process."""
    return (1.0 + phi) / (1.0 - phi)


def sensor_operator(coords: np.ndarray, weights: np.ndarray, sensors: np.ndarray,
                    radius: float = 0.1) -> sp.csr_matrix:
    """Sparse quadrature-weighted local average ``H_ij ~ w_j k(|x_j - s_i|) / sum_j(...)``.

    ``k`` is a Gaussian of std ``radius`` truncated at ``3 radius``; rows sum to one.
    """
    d2 = np.sum((np.asarray(sensors)[:, None, :] - np.asarray(coords)[None]) ** 2, 2)
    K = np.exp(-0.5 * d2 / radius**2) * (d2 <= (3 * radius) ** 2) * np.asarray(weights)[None]
    K = K / K.sum(1, keepdims=True)
    return sp.csr_matrix(K)


def as_calibrate(space: ParamSpace, names, nominal: dict[str, float] | None = None) -> ParamSpace:
    """Copy of ``space`` with ``Role.CALIBRATE`` for ``names`` and given nominals for the others."""
    nominal = nominal or {}
    return ParamSpace(tuple(
        replace(p, role=Role.CALIBRATE if p.name in names else Role.UNCERTAIN,
                nominal=nominal.get(p.name, p.nominal)) for p in space.params),
        space.field_inputs)

"""Sampling targets in unconstrained (standard-normal copula) coordinates.

Engines never see physical parameters.  With ``u = space.to_unit(theta)`` and ``z = Phi^{-1}(u)``
the prior of ``theta`` becomes exactly ``N(0, I)`` in ``z`` (probability-integral transform), so
the correct posterior in z-space is

    pi(z | y)  proportional to  N(z; 0, I) * L(y | theta(z)),        theta(z) = F_prior^{-1}(Phi(z))

and no extra Jacobian term is needed: the Jacobian ``|d theta / d z| = phi(z) / p(theta)`` is
exactly what turns the prior density into the standard normal.  For Normal priors ``z`` is the
standardised parameter ``(theta - mu)/sigma``.  Gradients use the chain rule
``d theta_j / d z_j = phi(z_j) / p_j(theta_j)``.

If the noise model is estimated, its log-scale ``phi`` (``noise std = sigma * exp(phi)``,
``phi ~ N(mu_phi, sd_phi^2)``) is one more coordinate ``z_noise`` with ``phi = mu_phi + sd_phi z``.
"""

from __future__ import annotations

import numpy as np
from scipy import special

from uqkit.calibrate.forward import ForwardMap
from uqkit.calibrate.noise import NoiseModel
from uqkit.core.distributions import LogNormal, Normal

__all__ = ["Target", "FunctionTarget", "LogPosterior"]

_LOG2PI = np.log(2.0 * np.pi)


class Target:
    """Base class of z-space targets: ``logprior_z + loglik_z = logpdf_z`` (all vectorised).

    Subclasses define ``dim``, ``names``, ``logprior_z``, ``loglik_z``, ``sample_prior_z`` and
    ``to_physical``.  ``grad_z`` defaults to central finite differences.
    """

    dim: int
    names: list[str]
    has_analytic_grad: bool = False

    def logprior_z(self, Z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def loglik_z(self, Z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def logpdf_z(self, Z) -> np.ndarray:
        """Unnormalised log target ``log prior + log likelihood`` in z-space, shape ``(N,)``."""
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        lp = self.logprior_z(Z)
        ll = self.loglik_z(Z)
        out = lp + ll
        return np.where(np.isnan(out), -np.inf, out)

    def sample_prior_z(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.standard_normal((n, self.dim))

    def to_physical(self, Z: np.ndarray) -> np.ndarray:
        return np.asarray(Z, dtype=float)

    def grad_z(self, Z, h: float = 1e-5) -> np.ndarray:
        """Gradient of ``logpdf_z`` ``(N, dim)`` (central differences unless overridden)."""
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        N, d = Z.shape
        P = np.repeat(Z[:, None, :], 2 * d, axis=1)
        for j in range(d):
            P[:, j, j] += h
            P[:, d + j, j] -= h
        f = self.logpdf_z(P.reshape(-1, d)).reshape(N, 2 * d)
        return (f[:, :d] - f[:, d:]) / (2.0 * h)


class FunctionTarget(Target):
    """Target given by an unnormalised log density ``logp(Z) -> (N,)`` on ``R^dim``.

    For tempering the density is split as ``N(0, prior_scale^2 I) * exp(logp - log prior)``, so
    ``prior_scale`` must be large enough to cover the support; the evidence of SMC is then
    ``integral exp(logp) dz``.  Physical coordinates equal z.
    """

    def __init__(self, logp, dim: int, grad=None, prior_scale: float = 5.0,
                 names: list[str] | None = None) -> None:
        self._logp, self._grad = logp, grad
        self.dim, self.prior_scale = int(dim), float(prior_scale)
        self.names = names or [f"x{i}" for i in range(dim)]
        self.has_analytic_grad = grad is not None

    def logprior_z(self, Z):
        s = self.prior_scale
        return -0.5 * np.sum(Z * Z, 1) / s**2 - self.dim * (np.log(s) + 0.5 * _LOG2PI)

    def logpdf_z(self, Z):
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        out = np.asarray(self._logp(Z), dtype=float)
        return np.where(np.isnan(out), -np.inf, out)

    def loglik_z(self, Z):
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        return self.logpdf_z(Z) - self.logprior_z(Z)

    def sample_prior_z(self, n, rng):
        return self.prior_scale * rng.standard_normal((n, self.dim))

    def grad_z(self, Z, h: float = 1e-5):
        if self._grad is None:
            return super().grad_z(Z, h)
        return np.atleast_2d(np.asarray(self._grad(np.atleast_2d(Z)), dtype=float))


class LogPosterior(Target):
    """Bayesian posterior of the CALIBRATE parameters of a :class:`ForwardMap`.

    ``log pi(z) = log N(z; 0, I) + log N(y - G(theta(z)); 0, C)`` with
    ``C = s^2 Sigma0 + diag(v)``; ``v`` is the surrogate predictive variance of the observations
    when ``surrogate_variance=True`` (variance inflation, diagonal approximation: correlations
    between outputs are ignored and the term ``-1/2 log det C`` is kept so the likelihood stays
    normalised).  Analytic gradients (through ``forward.jacobian``) are available unless the
    variance inflation is on, in which case central differences are used.

    Parameters
    ----------
    forward : ForwardMap; the prior is ``forward.calibrate_space``.
    y : observation vector ``(n_obs,)``.
    noise : :class:`NoiseModel`.
    """

    def __init__(self, forward: ForwardMap, y, noise: NoiseModel, *,
                 surrogate_variance: bool = False) -> None:
        self.forward, self.noise = forward, noise
        self.y = np.asarray(y, dtype=float).reshape(-1)
        if not np.all(np.isfinite(self.y)):
            raise ValueError("y contains NaN or infinite values")
        if forward.n_obs is not None and forward.n_obs != self.y.size:
            raise ValueError(f"forward map gives {forward.n_obs} observations, y has {self.y.size}")
        noise._check(self.y.size)
        if surrogate_variance and not forward.has_variance:
            raise ValueError("surrogate_variance=True needs a surrogate with predict(return_std)")
        self.surrogate_variance = bool(surrogate_variance)
        self.space = forward.calibrate_space
        self.k = self.space.d
        self.dim = self.k + noise.n_params
        self.names = list(self.space.names) + (["noise_scale"] if noise.estimate else [])
        self.has_analytic_grad = not self.surrogate_variance
        self._prior_funcs = [self._marginal_maps(p.dist) for p in self.space.params]

    # -- coordinate maps -----------------------------------------------------------------------
    @staticmethod
    def _marginal_maps(dist):
        """``(z -> theta, theta -> z, (z, theta) -> d theta/d z)`` for one marginal."""
        if isinstance(dist, Normal):
            return (lambda z: dist.mu + dist.sigma * z, lambda x: (x - dist.mu) / dist.sigma,
                    lambda z, th: np.full_like(th, dist.sigma))
        if isinstance(dist, LogNormal):
            return (lambda z: np.exp(dist.mu + dist.sigma * z),
                    lambda x: (np.log(x) - dist.mu) / dist.sigma,
                    lambda z, th: dist.sigma * th)

        def to_theta(z):
            return dist.ppf(special.ndtr(z))

        def to_z(x):
            return special.ndtri(np.clip(dist.cdf(x), 1e-16, 1.0 - 1e-16))

        def dth(z, th):  # phi(z) / p(theta)
            with np.errstate(over="ignore", invalid="ignore"):
                e = np.clip(-0.5 * z * z - 0.5 * _LOG2PI - dist.logpdf(th), -700.0, 700.0)
            return np.exp(e)
        return to_theta, to_z, dth

    def theta_of_z(self, Z) -> np.ndarray:
        """Physical CALIBRATE parameters ``(N, k)`` for z-coordinates ``(N, >=k)``."""
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        return np.column_stack([f[0](Z[:, j]) for j, f in enumerate(self._prior_funcs)])

    def z_of_theta(self, Theta) -> np.ndarray:
        """Inverse of :meth:`theta_of_z` (``(N, k)``)."""
        T = np.atleast_2d(np.asarray(Theta, dtype=float))
        return np.column_stack([f[1](T[:, j]) for j, f in enumerate(self._prior_funcs)])

    def log_scale_of_z(self, Z) -> np.ndarray:
        """Noise log-scale ``phi`` per row (zeros if not estimated)."""
        Z = np.atleast_2d(Z)
        if not self.noise.estimate:
            return np.zeros(Z.shape[0])
        mu, sd = self.noise.log_scale_prior
        return mu + sd * Z[:, self.k]

    def to_physical(self, Z) -> np.ndarray:
        """``[theta, noise_scale]`` columns (``noise_scale = exp(phi)``)."""
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        T = self.theta_of_z(Z)
        if self.noise.estimate:
            T = np.column_stack([T, np.exp(self.log_scale_of_z(Z))])
        return T

    def to_z(self, Phys) -> np.ndarray:
        """Inverse of :meth:`to_physical`."""
        P = np.atleast_2d(np.asarray(Phys, dtype=float))
        Z = self.z_of_theta(P[:, :self.k])
        if self.noise.estimate:
            mu, sd = self.noise.log_scale_prior
            Z = np.column_stack([Z, (np.log(P[:, self.k]) - mu) / sd])
        return Z

    # -- densities --------------------------------------------------------------------------
    def logprior_z(self, Z):
        Z = np.atleast_2d(Z)
        return -0.5 * np.sum(Z * Z, 1) - 0.5 * Z.shape[1] * _LOG2PI

    def loglik_z(self, Z):
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        theta = self.theta_of_z(Z)
        F, V = self.forward.predict(theta)
        ll = self.noise.loglik(self.y - F, self.log_scale_of_z(Z),
                               V if self.surrogate_variance else None)
        ll = np.where(np.all(np.isfinite(F), axis=1), ll, -np.inf)
        return np.where(np.isnan(ll), -np.inf, ll)

    def logpdf(self, Phys) -> np.ndarray:
        """Posterior density in *physical* coordinates ``[theta, noise_scale]`` (unnormalised).

        ``log p(theta) + log L`` (+ the lognormal prior of ``noise_scale`` if estimated).
        """
        P = np.atleast_2d(np.asarray(Phys, dtype=float))
        Z = self.to_z(P)
        out = self.space.logpdf(P[:, :self.k]) + self.loglik_z(Z)
        if self.noise.estimate:
            mu, sd = self.noise.log_scale_prior
            lz = np.log(P[:, self.k])
            out = out - 0.5 * ((lz - mu) / sd) ** 2 - np.log(sd * P[:, self.k]) - 0.5 * _LOG2PI
        return out

    def dtheta_dz(self, z: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """``d theta_j / d z_j = phi(z_j) / p_j(theta_j)``; ``(k,)`` for one point, ``(N, k)``."""
        z2, t2 = np.atleast_2d(z), np.atleast_2d(theta)
        out = np.column_stack([f[2](z2[:, j], t2[:, j]) for j, f in enumerate(self._prior_funcs)])
        return out[0] if np.ndim(z) == 1 else out

    def grad_z(self, Z, h: float = 1e-5):
        """Gradient of the z-space log target ``(N, dim)``; analytic unless variance inflation."""
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        if not self.has_analytic_grad:
            return super().grad_z(Z, h)
        N, k = Z.shape[0], self.k
        G = -Z.copy()
        theta = self.theta_of_z(Z)
        ls = self.log_scale_of_z(Z)
        F = self.forward(theta)
        R = self.y - F
        ll, g_res, g_ls = self.noise.loglik_grad(R, ls)
        dth_all = self.dtheta_dz(Z[:, :k], theta)
        for i in range(N):
            if not np.all(np.isfinite(F[i])):
                G[i] = 0.0
                continue
            J = self.forward.jacobian(theta[i])
            dth = dth_all[i]
            G[i, :k] += -(J.T @ g_res[i]) * dth
            if self.noise.estimate:
                G[i, k] += g_ls[i] * self.noise.log_scale_prior[1]
        return G

    def sample_prior_z(self, n, rng):
        return rng.standard_normal((n, self.dim))

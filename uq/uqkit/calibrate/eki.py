"""Ensemble Kalman inversion / ensemble smoother with multiple data assimilation (ES-MDA)."""

from __future__ import annotations

import numpy as np

from uqkit.calibrate._util import rng_of
from uqkit.calibrate.result import Posterior
from uqkit.calibrate.smc import _ess
from uqkit.calibrate.target import LogPosterior

__all__ = ["es_mda", "eki"]


def _check(lp: LogPosterior) -> np.ndarray:
    if not isinstance(lp, LogPosterior):
        raise TypeError("EKI/ES-MDA need a LogPosterior (Gaussian noise, forward map)")
    if lp.noise.estimate or lp.surrogate_variance:
        raise ValueError("EKI/ES-MDA need a fixed noise covariance (no estimation/inflation)")
    return lp.noise.covariance(lp.y.size)


def _update(lp: LogPosterior, Z: np.ndarray, C: np.ndarray, alpha: float,
            rng: np.random.Generator) -> np.ndarray:
    """One Kalman analysis step ``Z <- Z + C_zg (C_gg + alpha C)^-1 (y + sqrt(alpha) e - G)``."""
    G = lp.forward(lp.theta_of_z(Z))
    bad = ~np.all(np.isfinite(G), axis=1)
    if bad.all():
        raise RuntimeError("all ensemble members failed")
    if bad.any():  # failed members: use the ensemble-mean prediction (no information)
        G = G.copy()
        G[bad] = G[~bad].mean(0)
    N = Z.shape[0]
    dZ, dG = Z - Z.mean(0), G - G.mean(0)
    Czg, Cgg = dZ.T @ dG / (N - 1), dG.T @ dG / (N - 1)
    E = lp.noise.sample(N, rng, n_obs=lp.y.size)
    Yp = lp.y[None, :] + np.sqrt(alpha) * E
    X = np.linalg.solve(Cgg + alpha * C, (Yp - G).T)
    return Z + (Czg @ X).T


def _finish(lp: LogPosterior, Z: np.ndarray, name: str, diag: dict) -> Posterior:
    return Posterior(samples=lp.to_physical(Z), samples_z=Z, names=list(lp.names), engine=name,
                     logp=lp.logpdf_z(Z), diagnostics=diag)


def es_mda(lp: LogPosterior, n_ens: int = 500, n_iter: int = 4, alphas=None, seed=0) -> Posterior:
    """Ensemble smoother with multiple data assimilation (Emerick & Reynolds 2013).

    Ensemble ``Z_j ~ N(0, I)`` (the z-space prior), then for ``i = 1..n_iter`` with inflation
    ``alpha_i`` (``sum 1/alpha_i = 1``, default ``alpha_i = n_iter``):
    ``Z_j += C_zg (C_gg + alpha_i C)^-1 (y + sqrt(alpha_i) e_j - G(Z_j))``, ``e_j ~ N(0, C)``.
    Exact (as ``n_ens -> infinity``) for linear forward maps with Gaussian prior/noise; for
    nonlinear maps it is only an approximation (Gaussian-linear updates), and the finite
    ensemble underestimates the covariance by ``O(1/n_ens)``.  No evidence estimate.
    """
    rng = rng_of(seed)
    C = _check(lp)
    al = np.full(n_iter, float(n_iter)) if alphas is None else np.asarray(alphas, dtype=float)
    if not np.isclose(np.sum(1.0 / al), 1.0):
        raise ValueError("alphas must satisfy sum(1/alpha) = 1")
    Z = lp.sample_prior_z(n_ens, rng)
    for a in al:
        Z = _update(lp, Z, C, a, rng)
    return _finish(lp, Z, "es_mda", {"alphas": al, "n_ens": n_ens})


def eki(lp: LogPosterior, n_ens: int = 500, ess_frac: float = 0.5, max_iter: int = 100,
        seed=0) -> Posterior:
    """Iterative ensemble Kalman inversion with adaptive step ``h_n = 1/alpha_n``.

    As :func:`es_mda`, but the inflation is chosen online: ``h_n`` is the largest step with
    ``ESS(exp(-h Phi_j)) >= ess_frac * n_ens`` (``Phi_j`` the data misfit of member ``j``,
    Iglesias & Yang 2021), capped by the remaining budget ``1 - sum h``; stops when ``sum h = 1``
    (so ``h`` plays the role of the tempering increment).  Same approximation caveats as ES-MDA:
    exact in the linear-Gaussian limit, only approximate otherwise (it is a *Gaussian-ansatz*
    approximation, not a consistent sampler of nonlinear posteriors).
    """
    rng = rng_of(seed)
    C = _check(lp)
    Z = lp.sample_prior_z(n_ens, rng)
    Cinv = np.linalg.inv(C)
    t, hs = 0.0, []
    for _ in range(max_iter):
        G = lp.forward(lp.theta_of_z(Z))
        R = lp.y[None, :] - G
        phi = 0.5 * np.einsum("ij,jk,ik->i", R, Cinv, R)
        phi = np.where(np.isfinite(phi), phi, np.inf)
        lo, hi = 0.0, 1.0 - t
        if _ess(-hi * (phi - phi[np.isfinite(phi)].min())) >= ess_frac * n_ens:
            h = hi
        else:
            for _b in range(60):
                mid = 0.5 * (lo + hi)
                if _ess(-mid * (phi - phi[np.isfinite(phi)].min())) >= ess_frac * n_ens:
                    lo = mid
                else:
                    hi = mid
            h = max(lo, 1e-6)
        h = min(h, 1.0 - t)
        if max_iter - len(hs) == 1:
            h = 1.0 - t
        Z = _update(lp, Z, C, 1.0 / h, rng)
        hs.append(h)
        t += h
        if t >= 1.0 - 1e-12:
            break
    return _finish(lp, Z, "eki", {"steps": np.array(hs), "n_iter": len(hs), "n_ens": n_ens})

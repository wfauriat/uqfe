"""MAP estimation and the Laplace approximation (in z-coordinates)."""

from __future__ import annotations

import numpy as np
from scipy import linalg, optimize

from uqkit.calibrate._util import rng_of
from uqkit.calibrate.result import Posterior
from uqkit.calibrate.target import LogPosterior, Target

__all__ = ["map_estimate", "laplace"]

_LOG2PI = np.log(2.0 * np.pi)


def _find_map(target: Target, n_starts: int, rng, z0, method: str, maxiter: int):
    starts = [np.zeros(target.dim)] if z0 is None else [np.asarray(z0, dtype=float)]
    if n_starts > 1:
        starts += list(target.sample_prior_z(n_starts - 1, rng))

    def fun(z):
        v = target.logpdf_z(z)[0]
        return -v if np.isfinite(v) else 1e30

    def jac(z):
        g = -target.grad_z(z)[0]
        return np.where(np.isfinite(g), g, 0.0)

    runs = []
    for s in starts:
        if not np.isfinite(target.logpdf_z(s)[0]):
            continue
        r = optimize.minimize(fun, s, jac=jac, method=method, options={"maxiter": maxiter})
        runs.append(r)
    if not runs:
        raise RuntimeError("no start with finite posterior density")
    best = min(runs, key=lambda r: r.fun)
    return best, runs


def map_estimate(target: Target, n_starts: int = 4, seed=0, z0=None,
                 method: str = "L-BFGS-B", maxiter: int = 500) -> Posterior:
    """Maximum a posteriori point (multi-start ``scipy.optimize.minimize`` in z-space).

    Starts: ``z0`` (default 0, the prior median) and ``n_starts - 1`` prior draws.  The returned
    ``Posterior`` has one sample; ``diagnostics`` has ``z_map``, all optima (``local_optima``,
    ``local_logp``) and the number of starts that reached the best value.
    """
    rng = rng_of(seed)
    best, runs = _find_map(target, n_starts, rng, z0, method, maxiter)
    z = best.x[None, :]
    lps = np.array([-r.fun for r in runs])
    diag = {"z_map": best.x.copy(), "success": bool(best.success), "n_starts": len(runs),
            "local_logp": lps, "local_optima": np.array([r.x for r in runs]),
            "n_at_best": int(np.sum(lps > lps.max() - 1e-6)), "n_eval": int(best.nfev)}
    return Posterior(samples=target.to_physical(z), samples_z=z, names=list(target.names),
                     engine="map", logp=np.array([-best.fun]), diagnostics=diag)


def _gn_hessian(target: LogPosterior, z: np.ndarray) -> np.ndarray:
    """Gauss-Newton Hessian of ``-log pi``: ``I + J_z^T C^-1 J_z`` (fixed noise, no inflation)."""
    th = target.theta_of_z(z[None, :])[0]
    J = target.forward.jacobian(th) * target.dtheta_dz(z, th)[None, :]
    C = target.noise.covariance(J.shape[0])
    return np.eye(target.dim) + J.T @ np.linalg.solve(C, J)


def _fd_hessian(target: Target, z: np.ndarray, h: float = 1e-4) -> np.ndarray:
    d = z.size
    P = np.repeat(z[None, :], 2 * d, axis=0)
    for j in range(d):
        P[j, j] += h
        P[d + j, j] -= h
    G = target.grad_z(P)
    H = -(G[:d] - G[d:]) / (2.0 * h)
    return 0.5 * (H + H.T)


def laplace(target: Target, n_samples: int = 2000, seed=0, hessian: str = "auto",
            n_starts: int = 4, z0=None, eval_logp: bool = False) -> Posterior:
    """Laplace approximation ``N(z_map, H^-1)`` of the z-space posterior and evidence estimate.

    ``H = -grad^2 log pi(z_map)``; ``hessian`` is ``"gn"`` (Gauss-Newton ``I + J^T C^-1 J``,
    needs a :class:`LogPosterior` with fixed noise and no surrogate-variance inflation; exact for
    linear-Gaussian problems), ``"fd"`` (finite differences of the gradient) or ``"auto"``.
    The evidence is ``log Z = log pi(z_map) + dim/2 log 2 pi - 1/2 log det H`` (exact for a
    Gaussian posterior).  ``diagnostics`` has ``z_map``, ``cov_z``, ``theta_map`` and
    ``cov_theta`` (z covariance mapped by the local Jacobian of the z -> physical map).
    Set ``eval_logp=True`` to evaluate ``target.logpdf_z`` at all ``n_samples`` draws (otherwise
    ``logp`` is filled with ``NaN`` to avoid expensive target evaluations).
    """
    rng = rng_of(seed)
    best, _ = _find_map(target, n_starts, rng, z0, "L-BFGS-B", 500)
    zm = best.x
    can_gn = isinstance(target, LogPosterior) and not target.noise.estimate \
        and not target.surrogate_variance
    mode = ("gn" if can_gn else "fd") if hessian == "auto" else hessian
    if mode == "gn" and not can_gn:
        raise ValueError("Gauss-Newton Hessian needs a LogPosterior with fixed noise, no inflation")
    H = _gn_hessian(target, zm) if mode == "gn" else _fd_hessian(target, zm)
    w, V = np.linalg.eigh(H)
    if np.min(w) <= 1e-12:
        raise RuntimeError("Laplace: Hessian at the MAP is not positive definite")
    cov_z = (V / w) @ V.T
    logdet = float(np.sum(np.log(w)))
    log_ev = float(target.logpdf_z(zm)[0]) + 0.5 * target.dim * _LOG2PI - 0.5 * logdet
    L = linalg.cholesky(cov_z, lower=True)
    Z = zm + rng.standard_normal((n_samples, target.dim)) @ L.T
    h = 1e-6
    Dm = np.column_stack([(target.to_physical(zm + h * e)[0] - target.to_physical(zm - h * e)[0])
                          / (2 * h) for e in np.eye(target.dim)])
    diag = {"z_map": zm, "cov_z": cov_z, "theta_map": target.to_physical(zm[None, :])[0],
            "cov_theta": Dm @ cov_z @ Dm.T, "hessian": mode, "hessian_matrix": H}
    logp = target.logpdf_z(Z) if eval_logp else np.full(n_samples, np.nan)
    return Posterior(samples=target.to_physical(Z), samples_z=Z, names=list(target.names),
                     engine="laplace", logp=logp, log_evidence=log_ev,
                     diagnostics=diag)

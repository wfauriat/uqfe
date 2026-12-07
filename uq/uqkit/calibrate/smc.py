"""Tempered sequential Monte Carlo (adaptive tempering, resample-move) with evidence."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from uqkit.calibrate._util import rng_of
from uqkit.calibrate.result import Posterior
from uqkit.calibrate.target import Target

__all__ = ["tempered_smc"]


def _ess(logw: np.ndarray) -> float:
    w = np.exp(logw - logw.max())
    return float(w.sum() ** 2 / np.sum(w * w))


def next_beta(ll: np.ndarray, beta: float, ess_frac: float) -> float:
    """Largest ``b`` in ``(beta, 1]`` with ``ESS(exp((b - beta) ll)) >= ess_frac N`` (bisection)."""
    fin = np.isfinite(ll)
    if not fin.any():
        raise RuntimeError("all particles have zero likelihood")
    x = np.where(fin, ll, -np.inf)
    n = ll.size

    def ess(b: float) -> float:
        lw = (b - beta) * x
        return _ess(lw) if np.isfinite(lw).any() else 0.0
    if ess(1.0) >= ess_frac * n:
        return 1.0
    lo, hi = beta, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ess(mid) >= ess_frac * n:
            lo = mid
        else:
            hi = mid
    return max(lo, min(beta + 1e-8, 1.0))


def systematic_resample(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Systematic resampling indices for normalised weights ``w``."""
    n = w.size
    pos = (rng.random() + np.arange(n)) / n
    idx = np.searchsorted(np.cumsum(w), pos)
    return np.minimum(idx, n - 1)


def tempered_smc(target: Target, n_particles: int = 1000, ess_frac: float = 0.5,
                 n_moves: int = 8, seed=0, max_stages: int = 500,
                 target_accept: float = 0.25) -> Posterior:
    """Adaptive tempered SMC (Del Moral, Doucet, Jasra 2006; Jasra et al. 2011).

    Bridge ``pi_b(z) ~ N(z; 0, I) L(z)^b`` (or the prior ``N(0, s^2 I)`` of a ``FunctionTarget``),
    ``b: 0 -> 1``.  Each stage: pick the next ``b'`` by bisection so that the effective sample size
    of the incremental weights ``L^{b'-b}`` equals ``ess_frac * N``; update the evidence
    ``log Z += log mean(L^{b'-b})``; systematic resampling; then ``n_moves`` random-walk
    Metropolis moves invariant for ``pi_{b'}`` with proposal covariance ``s^2 Cov(particles)``
    (``s`` initialised at ``2.38/sqrt(d)`` and adapted towards ``target_accept``).  Because
    particles are resampled at every stage the final sample is equally weighted.  Mode weights of a
    multimodal posterior are set by the weighting stages (the moves are local), hence correct up
    to Monte-Carlo error; the evidence estimate is consistent (``log Z`` is that of
    ``integral prior * L``).  ``diagnostics``: ``betas``, ``acceptance`` per stage, ``scale``.
    """
    rng = rng_of(seed)
    N, d = n_particles, target.dim
    Z = target.sample_prior_z(N, rng)
    ll = target.loglik_z(Z)
    lpr = target.logprior_z(Z)
    beta, logev, scale = 0.0, 0.0, 2.38 / np.sqrt(d)
    betas, accs = [0.0], []
    for _ in range(max_stages):
        if beta >= 1.0:
            break
        b = next_beta(ll, beta, ess_frac)
        lw = np.where(np.isfinite(ll), (b - beta) * ll, -np.inf)
        logev += float(logsumexp(lw) - np.log(N))
        w = np.exp(lw - lw.max())
        idx = systematic_resample(w / w.sum(), rng)
        Z, ll, lpr = Z[idx], ll[idx], lpr[idx]
        beta = b
        betas.append(beta)
        cov = np.atleast_2d(np.cov(Z.T)) + 1e-10 * np.eye(d)
        Lc = np.linalg.cholesky(cov)
        a_stage = []
        for _m in range(n_moves):
            prop = Z + scale * rng.standard_normal((N, d)) @ Lc.T
            llp, lprp = target.loglik_z(prop), target.logprior_z(prop)
            with np.errstate(invalid="ignore"):
                logr = (lprp + beta * llp) - (lpr + beta * ll)
            logr = np.where(np.isfinite(llp), logr, -np.inf)
            ok = np.log(rng.random(N)) < logr
            Z[ok], ll[ok], lpr[ok] = prop[ok], llp[ok], lprp[ok]
            rate = float(ok.mean())
            a_stage.append(rate)
            scale = float(np.clip(scale * np.exp(rate - target_accept), 1e-3, 5.0))
        accs.append(float(np.mean(a_stage)))
    else:
        raise RuntimeError("tempered_smc: max_stages reached before beta = 1")
    return Posterior(samples=target.to_physical(Z), samples_z=Z, names=list(target.names),
                     engine="tempered_smc", logp=lpr + ll, log_evidence=float(logev),
                     diagnostics={"betas": np.array(betas), "n_stages": len(betas) - 1,
                                  "acceptance": np.array(accs), "scale": scale})

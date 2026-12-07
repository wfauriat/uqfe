"""MCMC diagnostics, posterior predictive checks and simulation-based calibration.

Conventions: ``chains`` has shape ``(m, n)`` or ``(m, n, d)`` (``m`` chains of ``n`` draws); a 1D
array is one chain.

* split-R-hat (Gelman-Rubin; Vehtari et al. 2021): chains are split in halves, then
  ``Rhat = sqrt(var_plus / W)``, ``var_plus = (n-1)/n W + B/n``; optional rank normalisation
  (bulk) with the folded (tail) version, reporting the maximum.
* ESS (Geyer 1992 / Vehtari et al. 2021): autocovariances by FFT, combined over chains,
  ``rho_t = 1 - (W - mean_chain gamma_t) / var_plus``; initial positive *monotone* sequence over
  pairs ``P_k = rho_{2k} + rho_{2k+1}``; ``tau = -1 + 2 sum_k P_k`` and ``ESS = m n / tau``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import stats

from uqkit.calibrate.forward import ForwardMap
from uqkit.calibrate.noise import NoiseModel
from uqkit.calibrate.result import Posterior
from uqkit.calibrate.target import LogPosterior

__all__ = ["autocorrelation", "split_rhat", "effective_sample_size", "integrated_autocorr_time",
           "posterior_predictive", "sbc", "sbc_problem"]


def _as3(chains) -> tuple[np.ndarray, bool]:
    x = np.asarray(chains, dtype=float)
    if x.ndim == 1:
        return x[None, :, None], True
    if x.ndim == 2:
        return x[:, :, None], True
    if x.ndim == 3:
        return x, False
    raise ValueError("chains must have shape (n,), (m, n) or (m, n, d)")


def _autocov(x: np.ndarray) -> np.ndarray:
    """Biased autocovariance (1/n) of each row of ``x`` (m, n) for all lags, via FFT."""
    m, n = x.shape
    xc = x - x.mean(1, keepdims=True)
    nf = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(xc, nf, axis=1)
    return np.fft.irfft(f * np.conj(f), nf, axis=1)[:, :n] / n


def autocorrelation(x, max_lag: int | None = None) -> np.ndarray:
    """Normalised autocorrelation function of one series (``rho_0 = 1``), FFT based."""
    x = np.asarray(x, dtype=float).reshape(1, -1)
    g = _autocov(x)[0]
    rho = g / g[0]
    return rho if max_lag is None else rho[:max_lag + 1]


def _ess_1d(x: np.ndarray) -> float:
    m, n = x.shape
    if n < 4 or np.ptp(x) == 0:
        return float(m * n) if np.ptp(x) > 0 else 1.0
    gam = _autocov(x) * n / (n - 1.0)               # unbiased within-chain variance scale
    W = float(np.mean(gam[:, 0]))
    B = float(n * np.var(x.mean(1), ddof=1)) if m > 1 else 0.0
    vp = (n - 1.0) / n * W + B / n
    rho = 1.0 - (W - gam.mean(0)) / vp
    rho[0] = 1.0
    npair = (n - 1) // 2
    P = rho[0:2 * npair:2] + rho[1:2 * npair:2]
    # initial positive sequence, then monotone decreasing
    neg = np.nonzero(P < 0)[0]
    if neg.size:
        P = P[:neg[0]]
    if P.size == 0:
        return float(m * n)
    P = np.minimum.accumulate(P)
    tau = max(-1.0 + 2.0 * float(P.sum()), 1.0 / np.log10(m * n + 10.0))
    return float(m * n / tau)


def effective_sample_size(chains) -> np.ndarray | float:
    """Multi-chain ESS per coordinate (scalar for 1D/2D input, ``(d,)`` for 3D input)."""
    x, scalar = _as3(chains)
    out = np.array([_ess_1d(x[:, :, j]) for j in range(x.shape[2])])
    return float(out[0]) if scalar else out


def integrated_autocorr_time(chains) -> np.ndarray | float:
    """Integrated autocorrelation time ``tau = m n / ESS`` (per coordinate)."""
    x, scalar = _as3(chains)
    out = x.shape[0] * x.shape[1] / np.atleast_1d(effective_sample_size(chains))
    return float(out[0]) if scalar else out


def _rank_normalise(x: np.ndarray) -> np.ndarray:
    r = stats.rankdata(x.reshape(-1), method="average").reshape(x.shape)
    return stats.norm.ppf((r - 0.375) / (x.size + 0.25))


def _rhat_1d(x: np.ndarray) -> float:
    m, n = x.shape
    h = n // 2
    s = np.concatenate([x[:, :h], x[:, h:2 * h]], axis=0)
    W = float(np.mean(np.var(s, axis=1, ddof=1)))
    B = h * float(np.var(s.mean(1), ddof=1))
    if W == 0:
        return 1.0 if B == 0 else np.inf
    return float(np.sqrt(((h - 1.0) / h * W + B / h) / W))


def split_rhat(chains, rank_normalised: bool = False) -> np.ndarray | float:
    """Split-R-hat per coordinate; ``rank_normalised`` = max(bulk, folded-tail) of Vehtari 2021."""
    x, scalar = _as3(chains)
    if x.shape[1] < 4:
        raise ValueError("need at least 4 draws per chain")
    out = []
    for j in range(x.shape[2]):
        c = x[:, :, j]
        if rank_normalised:
            out.append(max(_rhat_1d(_rank_normalise(c)),
                           _rhat_1d(_rank_normalise(np.abs(c - np.median(c))))))
        else:
            out.append(_rhat_1d(c))
    out = np.array(out)
    return float(out[0]) if scalar else out


# -- posterior predictive checks ----------------------------------------------------------------
def posterior_predictive(lp: LogPosterior, post: Posterior, n: int = 200,
                         rng: np.random.Generator | None = None,
                         stats_fns: dict[str, Callable[[np.ndarray], float]] | None = None
                         ) -> dict[str, Any]:
    """Replicate data ``y_rep = G(theta) + e`` for ``n`` posterior draws and compare to ``y``.

    Returns ``y_rep (n, n_obs)``, ``y_mean`` (mean prediction without noise) and, per statistic
    ``T`` (default mean, std, min, max of ``y`` and the noise-model discrepancy
    ``-2 log L``), the tail probability ``p = P(T(y_rep) >= T(y))`` and the two-sided
    ``2 min(p, 1-p)``.  Values near 0 or 1 flag misfit.  For the discrepancy the comparison is
    paired with the same ``theta`` draw.
    """
    rng = rng or np.random.default_rng(0)
    idx = rng.choice(post.samples_z.shape[0], size=n, p=post._w())
    Z = post.samples_z[idx]
    theta = lp.theta_of_z(Z)
    ls = lp.log_scale_of_z(Z)
    F, V = lp.forward.predict(theta)
    nobs = F.shape[1]
    rep = np.empty_like(F)
    ll_rep = np.empty(n)
    ll_obs = lp.noise.loglik(lp.y - F, ls, V if lp.surrogate_variance else None)
    for i in range(n):
        e = lp.noise.sample(1, rng, n_obs=nobs, log_scale=ls[i])[0]
        if lp.surrogate_variance and V is not None:
            e = e + np.sqrt(V[i]) * rng.standard_normal(nobs)
        rep[i] = F[i] + e
        ll_rep[i] = lp.noise.loglik(e, ls[i], V[i] if lp.surrogate_variance else None)[0]
    fns = {"mean": np.mean, "std": np.std, "min": np.min, "max": np.max}
    fns.update(stats_fns or {})
    tails: dict[str, dict[str, float]] = {}
    for name, f in fns.items():
        t_rep = np.array([f(r) for r in rep])
        p = float(np.mean(t_rep >= f(lp.y)))
        tails[name] = {"p": p, "p_two_sided": 2 * min(p, 1 - p)}
    p = float(np.mean(-2 * ll_rep >= -2 * ll_obs))
    tails["discrepancy"] = {"p": p, "p_two_sided": 2 * min(p, 1 - p)}
    return {"y_rep": rep, "y_mean": F.mean(0), "tail_probabilities": tails}


# -- simulation based calibration ---------------------------------------------------------------
def sbc_problem(forward: ForwardMap, noise: NoiseModel, *, surrogate_variance: bool = False
                ) -> Callable[[np.random.Generator], tuple[LogPosterior, np.ndarray]]:
    """Problem generator for :func:`sbc`: draw ``theta*`` from the prior, simulate ``y``.

    The data are drawn from the same forward map and noise model used for inference (SBC checks
    the inference engine, not the model), including ``noise_scale ~ LogNormal`` if estimated.
    """
    def make(rng: np.random.Generator) -> tuple[LogPosterior, np.ndarray]:
        theta = forward.calibrate_space.sample(1, rng)[0]
        ls = 0.0
        if noise.estimate:
            mu, sd = noise.log_scale_prior
            ls = mu + sd * rng.standard_normal()
        clean = np.asarray(forward(theta), dtype=float).reshape(-1)
        y = clean + noise.sample(1, rng, n_obs=clean.size, log_scale=ls)[0]
        lp = LogPosterior(forward, y, noise, surrogate_variance=surrogate_variance)
        truth = np.append(theta, np.exp(ls)) if noise.estimate else theta
        return lp, truth
    return make


def sbc(engine: Callable[[LogPosterior, np.random.Generator], Posterior],
        problem: Callable[[np.random.Generator], tuple[LogPosterior, np.ndarray]],
        n_rep: int = 200, n_draws: int = 99, seed: int = 0, n_bins: int = 10,
        alpha: float = 0.01) -> dict[str, Any]:
    """Simulation-based calibration (Talts et al. 2018).

    For each replicate: ``(lp, truth) = problem(rng)`` (truth drawn from the prior, data simulated
    from it), ``post = engine(lp, rng)``, and the rank ``r = #{draws < truth}`` of the truth among
    ``n_draws`` posterior draws is recorded (``r in 0..n_draws``).  If the engine is exact the
    ranks are uniform; uniformity is tested per parameter with a chi-square test on ``n_bins``
    bins (``n_draws + 1`` should be divisible by ``n_bins``).  ``passed`` uses a Bonferroni
    level ``alpha / dim``.  Correlated MCMC draws should be thinned inside ``engine``.

    Returns ``ranks (n_rep, dim)``, ``pvalues (dim,)``, ``hist (dim, n_bins)``, ``passed``.
    """
    ranks = []
    for i in range(n_rep):
        rng = np.random.default_rng([seed, i])
        lp, truth = problem(rng)
        post = engine(lp, rng)
        draws = post.resample(n_draws, rng)
        ranks.append(np.sum(draws < np.asarray(truth)[None, :], axis=0))
    R = np.array(ranks)
    L = n_draws + 1
    if L % n_bins:
        raise ValueError("n_draws + 1 must be divisible by n_bins")
    hist = np.stack([np.bincount(R[:, j] * n_bins // L, minlength=n_bins)
                     for j in range(R.shape[1])])
    pv = np.array([stats.chisquare(h).pvalue for h in hist])
    return {"ranks": R, "pvalues": pv, "hist": hist, "n_draws": n_draws,
            "passed": bool(np.all(pv > alpha / R.shape[1]))}

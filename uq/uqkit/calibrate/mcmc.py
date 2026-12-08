"""MCMC engines in z-coordinates: adaptive Metropolis, affine-invariant ensemble sampler, HMC."""

from __future__ import annotations

import numpy as np

from uqkit.calibrate._util import initial_points, posterior_from_chains, rng_of
from uqkit.calibrate.diagnostics import effective_sample_size, split_rhat
from uqkit.calibrate.result import Posterior
from uqkit.calibrate.target import Target

__all__ = ["adaptive_metropolis", "ensemble_sampler", "hmc"]


def adaptive_metropolis(target: Target, n_samples: int = 5000, n_chains: int = 4,
                        n_burn: int | None = None, x0="map", seed=0, adapt_start: int = 200,
                        update_every: int = 20, eps: float = 1e-8, init_scale: float = 0.1,
                        thin: int = 1) -> Posterior:
    """Adaptive Metropolis (Haario, Saksman, Tamminen 2001), independent chains run in lockstep.

    Random-walk proposal ``x' = x + N(0, C_t)`` with ``C_t = s_d (Cov(x_0..x_{t-1}) + eps I)``,
    ``s_d = 2.38^2 / d`` after ``adapt_start`` iterations (before: ``C_0 = (init_scale^2 / d) I``);
    the empirical covariance is updated recursively every step and its Cholesky factor every
    ``update_every`` steps.  ``n_samples`` iterations per chain, the first ``n_burn`` (default
    ``n_samples // 2``) are discarded, then every ``thin``-th draw is kept.  Not guaranteed to
    jump between well separated modes (see ``tempered_smc``).
    """
    rng = rng_of(seed)
    d = target.dim
    n_burn = n_samples // 2 if n_burn is None else n_burn
    X = initial_points(target, n_chains, x0, rng)
    lp = target.logpdf_z(X)
    sd = 2.38**2 / d
    mean = X.copy()
    M2 = np.zeros((n_chains, d, d))
    L = np.repeat((init_scale / np.sqrt(d) * np.eye(d))[None], n_chains, axis=0)
    out = np.empty((n_chains, n_samples, d))
    lps = np.empty((n_chains, n_samples))
    acc = np.zeros(n_chains)
    noise = rng.standard_normal((n_samples, n_chains, d))
    logu = np.log(rng.random((n_samples, n_chains)))
    for t in range(n_samples):
        prop = X + np.einsum("cij,cj->ci", L, noise[t])
        lpp = target.logpdf_z(prop)
        ok = logu[t] < lpp - lp
        X = np.where(ok[:, None], prop, X)
        lp = np.where(ok, lpp, lp)
        acc += ok
        out[:, t], lps[:, t] = X, lp
        n = t + 2  # number of points seen incl. the initial one
        delta = X - mean
        mean += delta / n
        M2 += np.einsum("ci,cj->cij", delta, X - mean)
        if t + 1 >= adapt_start and (t + 1 - adapt_start) % update_every == 0:
            C = sd * (M2 / (n - 1) + eps * np.eye(d))
            try:
                L = np.linalg.cholesky(C)
            except np.linalg.LinAlgError:
                L = np.linalg.cholesky(C + 1e-6 * np.eye(d) * np.trace(C) / d)
    sl = slice(n_burn, None, thin)
    return posterior_from_chains(
        target, out[:, sl], lps[:, sl], "adaptive_metropolis",
        {"acceptance": acc / n_samples, "n_burn": n_burn, "proposal_cov": L[0] @ L[0].T})


def ensemble_sampler(target: Target, n_walkers: int | None = None, n_steps: int = 2000,
                     n_burn: int | None = None, a: float = 2.0, x0="map", seed=0,
                     thin: int = 1) -> Posterior:
    """Goodman-Weare affine-invariant ensemble sampler (stretch move), vectorised.

    Walkers are split into two halves; each walker ``X_k`` of one half moves along the line to a
    random partner ``X_j`` of the other: ``Y = X_j + Z (X_k - X_j)`` with ``Z`` drawn from
    ``g(z) ~ 1/sqrt(z)`` on ``[1/a, a]`` and accepted with probability
    ``min(1, Z^{d-1} pi(Y) / pi(X_k))`` (Goodman & Weare 2010).  Because the walkers are
    correlated the Posterior has ``chains=None``; ``diagnostics`` hold the walker draws
    (``walkers``, ``(W, n, dim)`` in z), ``ess`` and ``tau`` computed treating walkers as chains.
    """
    rng = rng_of(seed)
    d = target.dim
    W = n_walkers or max(4 * d, 16)
    W += W % 2
    n_burn = n_steps // 2 if n_burn is None else n_burn
    if x0 is not None and not isinstance(x0, str) and np.ndim(x0) == 1:  # single point: ball
        X = np.asarray(x0, dtype=float) + 1e-3 * rng.standard_normal((W, d))
    else:
        X = initial_points(target, W, x0, rng)
    lp = target.logpdf_z(X)
    h = W // 2
    halves = (np.arange(h), np.arange(h, W))
    out = np.empty((W, n_steps, d))
    lps = np.empty((W, n_steps))
    acc = 0.0
    for t in range(n_steps):
        for s, o in ((halves[0], halves[1]), (halves[1], halves[0])):
            j = rng.integers(0, o.size, size=s.size)
            z = ((a - 1.0) * rng.random(s.size) + 1.0) ** 2 / a
            Xo = X[o][j]
            Y = Xo + z[:, None] * (X[s] - Xo)
            lpy = target.logpdf_z(Y)
            ok = np.log(rng.random(s.size)) < (d - 1) * np.log(z) + lpy - lp[s]
            X[s[ok]] = Y[ok]
            lp[s[ok]] = lpy[ok]
            acc += ok.sum()
        out[:, t], lps[:, t] = X, lp
    sl = slice(n_burn, None, thin)
    Zw = out[:, sl]
    phys = target.to_physical(Zw.reshape(-1, d)).reshape(W, Zw.shape[1], -1)
    ess = np.atleast_1d(effective_sample_size(phys))
    diag = {"acceptance": acc / (W * n_steps), "n_walkers": W, "n_burn": n_burn,
            "walkers": Zw, "ess": ess, "tau": phys.shape[0] * phys.shape[1] / ess,
            "rhat": np.atleast_1d(split_rhat(phys))}
    return Posterior(samples=phys.reshape(-1, phys.shape[2]), samples_z=Zw.reshape(-1, d),
                     names=list(target.names), engine="ensemble_sampler",
                     logp=lps[:, sl].reshape(-1), chains=None, diagnostics=diag)


def _leapfrog(target: Target, Q, P, eps: float, n_steps: int, minv: np.ndarray):
    def g(q):
        gr = target.grad_z(q)
        return np.where(np.isfinite(gr), gr, 0.0)
    P = P + 0.5 * eps * g(Q)
    for i in range(n_steps):
        Q = Q + eps * minv * P
        if i < n_steps - 1:
            P = P + eps * g(Q)
    P = P + 0.5 * eps * g(Q)
    return Q, P


def hmc(target: Target, n_samples: int = 1000, n_warmup: int = 500, n_chains: int = 4,
        n_leapfrog: int = 20, step_size: float | None = None, target_accept: float = 0.8,
        adapt_mass: bool = True, x0="map", seed=0, jitter: float = 0.2,
        max_energy_error: float = 1000.0) -> Posterior:
    """Hamiltonian Monte Carlo with leapfrog integration, chains run in lockstep.

    ``H(q, p) = -log pi(q) + 1/2 p^T M^-1 p``; ``L = n_leapfrog`` leapfrog steps of size
    ``eps (1 + jitter (2u-1))``; Metropolis accept with ``min(1, exp(H_0 - H_L))``.  If
    ``step_size`` is None, ``eps`` is tuned during warmup by dual averaging (Hoffman & Gelman 2014,
    ``gamma=0.05, t0=10, kappa=0.75``) to ``target_accept``, and with ``adapt_mass`` a diagonal
    ``M^-1`` is estimated from the warmup draws (40% of the warmup) and the step size re-tuned.
    A fixed ``step_size`` disables the tuning.  Gradients come from ``target.grad_z`` (analytic
    when ``target.has_analytic_grad`` else finite differences, recorded in ``diagnostics``).
    Transitions with energy error above ``max_energy_error`` count as divergent.
    """
    rng = rng_of(seed)
    d = target.dim
    Q = initial_points(target, n_chains, x0, rng)
    lp = target.logpdf_z(Q)
    minv = np.ones(d)

    @np.errstate(all="ignore")
    def transition(Q, lp, eps):
        e = eps * (1.0 + jitter * (2.0 * rng.random() - 1.0))
        P = rng.standard_normal(Q.shape) / np.sqrt(minv)
        Qn, Pn = _leapfrog(target, Q, P, e, n_leapfrog, minv)
        lpn = target.logpdf_z(Qn)
        dH = (-lp + 0.5 * np.sum(minv * P * P, 1)) - (-lpn + 0.5 * np.sum(minv * Pn * Pn, 1))
        dH = np.where(np.isfinite(dH), dH, -np.inf)
        a = np.exp(np.minimum(dH, 0.0))
        ok = np.log(rng.random(Q.shape[0])) < dH
        return (np.where(ok[:, None], Qn, Q), np.where(ok, lpn, lp), ok, a,
                dH < -max_energy_error)

    @np.errstate(all="ignore")
    def find_eps() -> float:
        eps = 0.1
        P = rng.standard_normal(Q.shape)
        for _ in range(30):
            Qn, Pn = _leapfrog(target, Q, P, eps, 1, minv)
            dH = (-lp + 0.5 * np.sum(P * P, 1)) - (-target.logpdf_z(Qn) + 0.5 * np.sum(Pn * Pn, 1))
            a = np.mean(np.exp(np.minimum(np.where(np.isfinite(dH), dH, -np.inf), 0.0)))
            if a > 0.8:
                eps *= 2.0
            elif a < 0.4:
                eps *= 0.5
            else:
                break
        return eps

    adapt = step_size is None
    eps = find_eps() if adapt else float(step_size)
    mu, lbar, hbar, m = np.log(10.0 * eps), 0.0, 0.0, 0
    tuned = False
    warm = []
    for it in range(n_warmup if adapt else 0):
        Q, lp, _, a, _ = transition(Q, lp, eps)
        m += 1
        hbar = (1 - 1 / (m + 10)) * hbar + (target_accept - a.mean()) / (m + 10)
        le = mu - np.sqrt(m) / 0.05 * hbar
        eta = m ** -0.75
        lbar = eta * le + (1 - eta) * lbar
        eps = float(np.exp(le))
        warm.append(Q.copy())
        if adapt_mass and not tuned and it + 1 == int(0.4 * n_warmup) and it > 20:
            W = np.concatenate(warm[len(warm) // 4:])
            nw = W.shape[0]
            v = W.var(0)
            minv = (nw / (nw + 5.0)) * v + 1e-3 * (5.0 / (nw + 5.0))
            tuned = True
            eps = find_eps()
            mu, lbar, hbar, m = np.log(10.0 * eps), 0.0, 0.0, 0
    if adapt:
        eps = float(np.exp(lbar)) if m > 0 else eps
    out = np.empty((n_chains, n_samples, d))
    lps = np.empty((n_chains, n_samples))
    acc = np.zeros(n_chains)
    div = 0
    for t in range(n_samples):
        Q, lp, ok, _, dv = transition(Q, lp, eps)
        acc += ok
        div += int(dv.sum())
        out[:, t], lps[:, t] = Q, lp
    return posterior_from_chains(
        target, out, lps, "hmc",
        {"acceptance": acc / n_samples, "step_size": eps, "inv_mass": minv.copy(),
         "n_leapfrog": n_leapfrog, "divergences": div,
         "gradient": "analytic" if target.has_analytic_grad else "finite-difference"})

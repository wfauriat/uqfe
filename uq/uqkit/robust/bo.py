"""Bayesian optimisation of a risk (U6b piece 4, spec §4.3).

The black box is the design-level risk ``rho(x)``: one evaluation = ``N`` true-model runs at
``(x, Xi)`` on a fixed common-random-number sample ``Xi`` (``prob.risks``), or a deterministic
function of ``x`` when the problem has no uncertain inputs (``xi=None``).

Loop::

    D0  max(4, 2 d_x + 2) scrambled-Sobol design points (or n_init)
    t   GP of rho over u_x.  sampling="crn" (default): every design uses the same xi, so
        rho_hat(x) is a deterministic function of x (the SAA risk) and the GP interpolates it
        (noise="auto" -> "none").  sampling="fresh": design i uses its own scrambled-Sobol sample
        of size xi.N (seed [seed, 17, i]); rho_hat(x) is then a noisy estimate of the *true* risk
        and the GP takes per-point noise = bootstrap variance of rho_hat(x) (noise="auto" ->
        "bootstrap").  Deterministic problems (no uncertain inputs) have no noise.
        GP of each constraint margin m_k(x) (>= 0 feasible), same noise model
        acquisition  a(u) = EI(u) * prod_k P(m_k(u) >= 0)           (constrained EI)
                     EI over the best posterior mean at evaluated feasible points (plug-in EI)
                     while nothing evaluated is feasible: a(u) = prod_k P(m_k(u) >= 0)
        maximise log a on dense Sobol candidates, polish the best 5 with L-BFGS-B (FD gradient)
        batch q > 1: greedy selection with a local penaliser 1 - exp(-|u - u_s|^2 / (2 r^2)),
        r = half the smallest GP length scale
    stop when max_evals design evaluations are used

Returns a :class:`BayesOptResult` (a ``RobustResult``): the best *evaluated* feasible design --
lowest observed risk under "crn" (exact there), lowest GP posterior mean under "fresh" (observed
values are noisy) -- else the least infeasible one.  Feasibility under "fresh" uses the margin
GPs' posterior means.
Failed design evaluations (non-finite risk) are imputed as worst observed + 10 % of the observed
range, which steers the search away from them (D7 / spec §5).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import optimize, stats
from scipy.stats import qmc

from uqkit.core.hashing import config_hash
from uqkit.robust.problem import RobustProblem, UncertainSample
from uqkit.robust.result import RobustResult
from uqkit.surrogate.gp import GaussianProcess

__all__ = ["BayesOptResult", "bayes_opt", "expected_improvement"]


@dataclass(frozen=True)
class BayesOptResult(RobustResult):
    """``RobustResult`` plus the final GPs (``surrogates``: ``"risk"`` and ``"margin_k"``) and the
    per-evaluation acquisition trace (``history["acq"]``, ``nan`` for initial points)."""

    surrogates: dict[str, Any] | None = field(default=None, repr=False)
    n_design_evals: int = 0


def expected_improvement(mu, sd, best) -> np.ndarray:
    """EI (minimisation) ``E[max(best - Y, 0)]``, ``Y ~ N(mu, sd^2)``; ``sd = 0``: plain gain."""
    mu, sd = np.asarray(mu, dtype=float), np.asarray(sd, dtype=float)
    imp = best - mu
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 0, imp / np.where(sd > 0, sd, 1.0), 0.0)
    return np.where(sd > 0, imp * stats.norm.cdf(z) + sd * stats.norm.pdf(z), np.maximum(imp, 0))


def _log_ei(mu, sd, best) -> np.ndarray:
    """``log EI`` evaluated stably far in the tail (``log(sd) + log h(z)``, ``h = z Phi + phi``)."""
    sd = np.maximum(np.asarray(sd, dtype=float), 1e-300)
    z = (best - np.asarray(mu, dtype=float)) / sd
    out = np.empty_like(z)
    big = z > -25          # direct form: relative cancellation error <= eps z^2 there
    out[big] = np.log(np.maximum(z[big] * stats.norm.cdf(z[big]) + stats.norm.pdf(z[big]),
                                 1e-300))
    zs = z[~big]
    # Mills-ratio asymptotics: h(z) = phi(z) / z^2 (1 - 3/z^2 + 15/z^4 - 105/z^6 + ...)
    w = 1 / zs**2
    out[~big] = stats.norm.logpdf(zs) + np.log(w) + np.log1p(w * (-3 + w * (15 - 105 * w)))
    return np.log(sd) + out


def _boot_var(prob: RobustProblem, L: np.ndarray, w: np.ndarray, n_boot: int,
              rng: np.random.Generator) -> np.ndarray:
    """Bootstrap variance of each term's risk from loss samples ``L`` (N, T)."""
    N, T = L.shape
    if N < 2 or n_boot <= 0 or not np.all(np.isfinite(L)):
        return np.zeros(T)
    idx = rng.choice(N, size=(n_boot, N), p=w)
    uni = np.full(N, 1 / N)
    out = np.empty(T)
    for i, t in enumerate(prob.terms):
        Lb = L[idx, i]
        out[i] = np.var([t.risk.value(r, uni) for r in Lb], ddof=1)
    return out


def bayes_opt(prob: RobustProblem, xi: UncertainSample | None = None, max_evals: int = 30,
              n_init: int | None = None, batch: int = 1, sampling: str = "crn",
              noise: str = "auto",
              n_boot: int = 64, n_candidates: int | None = None, n_polish: int = 5,
              surrogate_factory=None, seed: int = 0, feas_tol: float = 1e-6,
              x_init=None) -> BayesOptResult:
    """Constrained (noisy) expected-improvement BO of the risk of ``prob`` (see module docstring).

    ``max_evals``: design evaluations in total (initial design included); each costs ``xi.N``
    model runs (cached/counted by ``prob``).  ``x_init``: physical initial designs ``(n, d_x)``
    replacing the Sobol initial design.  ``surrogate_factory``: zero-argument callable returning
    an unfitted surrogate with ``fit(U, y, noise=)`` and ``predict(U, return_std=True)``.
    """
    if sampling not in ("crn", "fresh"):
        raise ValueError("sampling must be 'crn' or 'fresh'")
    if noise == "auto":
        noise = "bootstrap" if sampling == "fresh" else "none"
    if noise not in ("bootstrap", "none"):
        raise ValueError("noise must be 'auto', 'bootstrap' or 'none'")
    if xi is None:
        if prob.d_xi:
            raise ValueError("the problem has uncertain inputs: pass xi")
        xi = UncertainSample(np.zeros((1, 0)), np.ones(1), "none")
    if xi.d != prob.d_xi:
        raise ValueError(f"xi has {xi.d} columns, problem has {prob.d_xi} uncertain parameters")
    d, K = prob.d_x, prob.K
    rng = np.random.default_rng([seed, 11])
    factory = surrogate_factory or (lambda: GaussianProcess(kernel="matern52", seed=seed))
    n_cand = n_candidates or min(4096, 512 * d)
    t0 = time.perf_counter()
    c0 = (prob.n_model_evals, prob.n_cache_hits, prob.n_failed)

    if x_init is not None:
        U = np.atleast_2d(prob.to_unit_x(np.atleast_2d(np.asarray(x_init, dtype=float))))
    else:
        n0 = n_init or max(4, 2 * d + 2)
        U = qmc.Sobol(d, scramble=True, seed=np.random.default_rng([seed, 5])).random(n0)
    U = U[:max_evals]
    rho, marg, var = (np.empty(0), np.empty((0, K)), np.empty((0, 1 + K)))
    acq_trace: list[float] = []
    n_runs_trace: list[int] = []

    def sample_for(i):
        if sampling == "crn" or prob.d_xi == 0:
            return xi
        return UncertainSample.sobol(prob.d_xi, xi.N, seed=[seed, 17, i])

    def evaluate(Un, acq):
        nonlocal rho, marg, var
        r0, mk, vv = np.empty(len(Un)), np.empty((len(Un), K)), np.zeros((len(Un), 1 + K))
        for j, u in enumerate(Un):
            xs = sample_for(len(rho) + j)
            a, rk, _ = prob.risks(u[None], xs)
            r0[j], mk[j] = a[0], prob.margins(rk[0])
            if noise == "bootstrap" and xs.N > 1:
                L = prob.samples(u[None], xs)[0]            # cached: no new runs
                vv[j] = _boot_var(prob, L, xs.w, n_boot, rng)
        rho, marg, var = np.r_[rho, r0], np.vstack([marg, mk]), np.vstack([var, vv])
        acq_trace.extend(acq)
        n_runs_trace.extend([prob.n_model_evals - c0[0]] * len(Un))

    evaluate(U, [np.nan] * len(U))

    def impute(y):
        y = np.asarray(y, dtype=float).copy()
        bad = ~np.isfinite(y)
        if bad.any():
            ok = y[~bad]
            hi = ok.max() if ok.size else 1.0
            y[bad] = hi + 0.1 * (np.ptp(ok) if ok.size > 1 else 1.0)
        return y

    def fit_all():
        gps = {}
        g = factory()
        g.fit(U, impute(rho), noise=var[:, 0] if noise == "bootstrap" else None)
        gps["risk"] = g
        for k in range(K):
            gk = factory()
            # a non-finite margin (failed run) counts as infeasible: imputed below the worst
            gk.fit(U, -impute(-marg[:, k]), noise=var[:, 1 + k] if noise == "bootstrap" else None)
            gps[f"margin_{k}"] = gk
        return gps

    def feasible_mask():
        b = np.array([abs(c.bound) for c in prob.constraints])
        ok = np.isfinite(rho)
        if K:
            ok &= np.all(marg >= -feas_tol * (1 + b), axis=1)
        return ok

    gps = None
    while len(U) < max_evals:
        gps = fit_all()
        feas = feasible_mask()
        mu_obs = gps["risk"].predict(U)
        best = float(np.min(mu_obs[feas])) if feas.any() else None

        def log_acq(Uc, gps=gps, best=best):
            Uc = np.atleast_2d(Uc)
            out = np.zeros(len(Uc))
            if best is not None:
                mu, sd = gps["risk"].predict(Uc, return_std=True)
                out += _log_ei(mu, sd, best)
            for k in range(K):
                mk, sk = gps[f"margin_{k}"].predict(Uc, return_std=True)
                out += stats.norm.logcdf(mk / np.maximum(sk, 1e-300))
            return out

        ls = np.atleast_1d(getattr(gps["risk"], "length_scales_", np.full(d, 0.2)))
        r = 0.5 * float(np.min(ls))
        q = int(min(batch, max_evals - len(U)))
        cand = qmc.Sobol(d, scramble=True, seed=rng.integers(2**31)).random(n_cand)
        chosen, chosen_acq = [], []
        for _ in range(q):
            def pen(Uc, chosen=tuple(chosen), r=r):
                Uc = np.atleast_2d(Uc)
                p = np.zeros(len(Uc))
                for s in chosen:
                    d2 = np.sum((Uc - s) ** 2, axis=1)
                    p += np.log(np.maximum(-np.expm1(-d2 / (2 * r * r)), 1e-300))
                return p

            vals = log_acq(cand) + pen(cand)
            top = cand[np.argsort(-vals)[:n_polish]]
            best_u, best_v = None, -np.inf
            for u0 in top:
                res = optimize.minimize(lambda u: -float(log_acq(u)[0] + pen(u)[0]), u0,
                                        method="L-BFGS-B", bounds=[(0.0, 1.0)] * d,
                                        options={"maxiter": 100})
                v = -float(res.fun)
                if np.isfinite(v) and v > best_v:
                    best_u, best_v = np.clip(res.x, 0, 1), v
            if best_u is None:                      # acquisition degenerate: space-filling point
                best_u, best_v = cand[rng.integers(n_cand)], np.nan
            # never re-evaluate an existing design (the CRN risk there is already exact)
            if np.min(np.sum((np.vstack([U, *chosen]) - best_u) ** 2, axis=1)) < 1e-14:
                dist = np.min(np.sum((cand[:, None] - np.vstack([U, *chosen])[None]) ** 2, -1), 1)
                best_u, best_v = cand[np.argmax(dist)], np.nan
            chosen.append(best_u)
            chosen_acq.append(best_v)
        Un = np.array(chosen)
        U = np.vstack([U, Un])
        evaluate(Un, chosen_acq)

    gps = fit_all()
    feas = feasible_mask()
    if sampling == "fresh":
        mu_r = gps["risk"].predict(U)
        if K:
            mu_m = np.column_stack([gps[f"margin_{k}"].predict(U) for k in range(K)])
            feas = np.isfinite(rho) & np.all(mu_m >= 0, axis=1)
    else:
        mu_r = rho
    if feas.any():
        i = int(np.flatnonzero(feas)[np.argmin(mu_r[feas])])
        status = "ok"
    elif np.isfinite(rho).any():
        viol = np.where(np.isfinite(marg), np.maximum(-marg, 0.0), np.inf).max(axis=1,
                                                                              initial=0.0)
        i = int(np.argmin(viol))
        status = "infeasible"
    else:
        i, status = 0, "failed"
    u = U[i]
    _, rk, _ = prob.risks(u[None], sample_for(i))
    cfg = {"problem": prob.config(), "xi": xi.config(), "method": "bayes_opt",
           "max_evals": max_evals, "n_init": n_init, "batch": batch, "sampling": sampling,
           "noise": noise, "n_boot": n_boot, "n_candidates": n_cand, "n_polish": n_polish,
           "seed": seed}
    cfg["hash"] = config_hash(cfg)
    hist = {"u_x": U.copy(), "risk": rho.copy(), "margins": marg.copy(),
            "n_evals": np.array(n_runs_trace), "acq": np.array(acq_trace, dtype=float),
            "noise_var": var.copy()}
    return BayesOptResult(
        x=np.atleast_1d(prob.from_unit_x(u)), u_x=u, design_names=tuple(prob.design),
        risk=float(mu_r[i]), constraint_risks=rk[0], margins=marg[i], feasible=bool(feas[i]),
        status=status, message=f"{len(U)} design evaluations", method="bayes_opt",
        n_model_evals=prob.n_model_evals - c0[0], n_cache_hits=prob.n_cache_hits - c0[1],
        n_failed=prob.n_failed - c0[2], wall=time.perf_counter() - t0, history=hist, starts=(),
        config=cfg, surrogates=gps, n_design_evals=len(U))

"""Sample-average approximation (SAA) with common random numbers, risk estimation, sweeps.

``saa_solve`` minimises ``rho_hat_N(x) = rho[J(x, xi_j), w_j]`` over the design unit cube with
the uncertain sample held fixed, so the objective is a deterministic function of ``u_x``
(repeat calls are bit-identical and cached).  Methods (``scipy.optimize``):

* ``"slsqp"``, ``"trust-constr"``, ``"lbfgsb"`` (no constraints): gradient-based; gradients are
  analytic for surrogate evaluators with ``gradient`` (chain rule through ``weight_grad``),
  else forward differences of the SAA risks (``d_x * N`` runs per gradient);
* ``"cobyla"``, ``"nelder-mead"`` (no constraints): derivative-free, for non-smooth measures;
* ``"de"``: ``differential_evolution`` with ``NonlinearConstraint`` (global; ``n_starts`` unused).

``"auto"``: smooth measures -> SLSQP (constraints) / L-BFGS-B; otherwise COBYLA / Nelder-Mead.
Multi-start from a scrambled Sobol set (plus ``x0``); the best feasible end point wins.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy import optimize, stats

from uqkit.core.hashing import config_hash
from uqkit.robust.problem import Objective, RobustProblem, UncertainSample, _sobol
from uqkit.robust.result import RiskEstimate, RobustResult
from uqkit.robust.risk import CVaR, MeanStd

__all__ = ["saa_solve", "evaluate_risk", "tradeoff_sweep"]

_GRAD_METHODS = {"slsqp", "trust-constr", "lbfgsb"}
_ALL_METHODS = _GRAD_METHODS | {"cobyla", "nelder-mead", "de"}


class _Memo:
    """Exact SAA values / gradients per design point, with history and failure penalties."""

    def __init__(self, prob: RobustProblem, xi: UncertainSample, grad: str):
        self.prob, self.xi, self.grad = prob, xi, grad
        self.n0 = prob.n_model_evals
        self.vals: dict[bytes, tuple[float, np.ndarray, int]] = {}
        self.grads: dict[bytes, np.ndarray] = {}
        self.hist: list[tuple[np.ndarray, float, np.ndarray, int]] = []
        self.lo = np.full(1 + prob.K, np.inf)   # running min / max of finite values per term
        self.hi = np.full(1 + prob.K, -np.inf)

    def exact(self, u) -> tuple[float, np.ndarray, int]:
        u = np.clip(np.asarray(u, dtype=float).reshape(-1), 0.0, 1.0)
        k = u.tobytes()
        if k not in self.vals:
            r0, rk, nf = self.prob.risks(u[None], self.xi)
            v = (float(r0[0]), self.prob.margins(rk[0]), int(nf[0]))
            self.vals[k] = v
            self.hist.append((u.copy(), v[0], v[1].copy(), self.prob.n_model_evals - self.n0))
            t = np.concatenate([[v[0]], rk[0]])
            fin = np.isfinite(t)
            self.lo[fin] = np.minimum(self.lo[fin], t[fin])
            self.hi[fin] = np.maximum(self.hi[fin], t[fin])
        return self.vals[k]

    def _pen(self, i: int) -> float:
        lo, hi = self.lo[i], self.hi[i]
        if not np.isfinite(hi):
            return 1e6
        return 10.0 * (1.0 + abs(hi - lo) + abs(hi))

    def f(self, u) -> float:
        r = self.exact(u)[0]
        if np.isfinite(r):
            return r
        return (self.hi[0] if np.isfinite(self.hi[0]) else 0.0) + self._pen(0)

    def c(self, u) -> np.ndarray:
        m = self.exact(u)[1].copy()
        for k in np.where(~np.isfinite(m))[0]:
            m[k] = -self._pen(k + 1)
        return m

    def _g(self, u) -> np.ndarray:
        u = np.clip(np.asarray(u, dtype=float).reshape(-1), 0.0, 1.0)
        k = u.tobytes()
        if k not in self.grads:
            _, g = self.prob.risk_gradients(u, self.xi, self.grad)
            self.grads[k] = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
        return self.grads[k]

    def df(self, u) -> np.ndarray:
        return self._g(u)[0]

    def dc(self, u) -> np.ndarray:
        return -self._g(u)[1:]  # margins = b' - rho_k

    def history(self) -> dict[str, np.ndarray]:
        K, d = self.prob.K, self.prob.d_x
        if not self.hist:
            return {"u_x": np.empty((0, d)), "risk": np.empty(0), "margins": np.empty((0, K)),
                    "n_evals": np.empty(0, dtype=int)}
        return {"u_x": np.array([h[0] for h in self.hist]),
                "risk": np.array([h[1] for h in self.hist]),
                "margins": np.array([h[2] for h in self.hist]).reshape(len(self.hist), K),
                "n_evals": np.array([h[3] for h in self.hist])}


def _auto_method(prob: RobustProblem) -> str:
    smooth = all(t.risk.smooth for t in prob.terms)
    if smooth:
        return "slsqp" if prob.K else "lbfgsb"
    return "cobyla" if prob.K else "nelder-mead"


def _run_local(memo: _Memo, method: str, u0: np.ndarray, maxiter: int, tol: float,
               options: dict) -> tuple[np.ndarray, str, int]:
    prob, d = memo.prob, memo.prob.d_x
    bounds = optimize.Bounds(np.zeros(d), np.ones(d))
    cons_dicts = [{"type": "ineq", "fun": memo.c, "jac": memo.dc}] if prob.K else []
    if method == "lbfgsb":
        if prob.K:
            raise ValueError("lbfgsb does not handle constraints; use slsqp")
        r = optimize.minimize(memo.f, u0, jac=memo.df, method="L-BFGS-B", bounds=bounds,
                              options={"maxiter": maxiter, "ftol": tol, **options})
    elif method == "slsqp":
        r = optimize.minimize(memo.f, u0, jac=memo.df, method="SLSQP", bounds=bounds,
                              constraints=cons_dicts,
                              options={"maxiter": maxiter, "ftol": tol, **options})
    elif method == "trust-constr":
        cons = ([optimize.NonlinearConstraint(memo.c, 0.0, np.inf, jac=memo.dc)]
                if prob.K else [])
        r = optimize.minimize(memo.f, u0, jac=memo.df, method="trust-constr", bounds=bounds,
                              constraints=cons,
                              options={"maxiter": maxiter, "gtol": tol, "xtol": tol, **options})
    elif method == "cobyla":
        cons = [{"type": "ineq", "fun": memo.c}] if prob.K else []
        r = optimize.minimize(memo.f, u0, method="COBYLA", bounds=bounds, constraints=cons,
                              options={"maxiter": maxiter, "rhobeg": 0.1,
                                       "tol": max(tol, 1e-10), **options})
    elif method == "nelder-mead":
        if prob.K:
            raise ValueError("nelder-mead does not handle constraints; use cobyla")
        simplex = [u0] + [np.clip(u0 + np.where(u0[i] + 0.1 <= 1, 0.1, -0.1) * np.eye(d)[i],
                                  0, 1) for i in range(d)]
        r = optimize.minimize(memo.f, u0, method="Nelder-Mead", bounds=bounds,
                              options={"maxiter": maxiter * max(d, 1), "xatol": 1e-7,
                                       "fatol": tol, "initial_simplex": np.array(simplex),
                                       **options})
    else:
        raise ValueError(f"unknown method {method!r}")
    return np.clip(r.x, 0, 1), str(r.message), int(getattr(r, "nit", -1) or -1)


def saa_solve(prob: RobustProblem, xi: UncertainSample, method: str = "auto", x0=None,
              n_starts: int = 4, seed: int = 0, grad: str = "auto", maxiter: int = 200,
              tol: float = 1e-10, options: dict[str, Any] | None = None,
              out_of_sample: UncertainSample | None = None, level: float = 0.9,
              feas_tol: float = 1e-6) -> RobustResult:
    """Solve the SAA problem on the fixed sample ``xi`` (see module docstring).

    ``x0``: physical design values (array in ``prob.design`` order or dict), added as the first
    start.  ``out_of_sample``: independent sample for an honest risk estimate at the optimum.
    """
    if xi.d != prob.d_xi:
        raise ValueError(f"xi has {xi.d} columns, problem has {prob.d_xi} uncertain parameters")
    method = _auto_method(prob) if method == "auto" else method
    if method not in _ALL_METHODS:
        raise ValueError(f"method must be one of {sorted(_ALL_METHODS)} or 'auto'")
    options = dict(options or {})
    t0 = time.perf_counter()
    c0 = (prob.n_model_evals, prob.n_cache_hits, prob.n_failed)
    memo = _Memo(prob, xi, grad)
    starts_u = []
    if x0 is not None:
        starts_u.append(np.atleast_1d(prob.to_unit_x(x0)).astype(float))
    n_sob = max(n_starts - len(starts_u), 0)
    if n_sob:
        starts_u.extend(_sobol(prob.d_x, n_sob, [seed, 7]))
    starts = []
    if method == "de":
        cons = (optimize.NonlinearConstraint(memo.c, 0.0, np.inf),) if prob.K else ()
        r = optimize.differential_evolution(
            memo.f, [(0.0, 1.0)] * prob.d_x, constraints=cons, seed=seed, maxiter=maxiter,
            tol=tol, polish=False, init="sobol", **options)
        ends = [(np.clip(r.x, 0, 1), str(r.message), int(r.nit), None)]
    else:
        ends = []
        for u0 in starts_u:
            u, msg, nit = _run_local(memo, method, np.asarray(u0, dtype=float), maxiter, tol,
                                     options)
            ends.append((u, msg, nit, u0))
    best, best_key = None, None
    for u, msg, nit, u0 in ends:
        rho, marg, nf = memo.exact(u)
        b = np.array([abs(c.bound) for c in prob.constraints])
        feas = bool(np.isfinite(rho) and np.all(marg >= -feas_tol * (1 + b)))
        viol = float(np.max(np.maximum(-marg, 0.0), initial=0.0)) if np.all(np.isfinite(marg)) \
            else np.inf
        starts.append({"u0": None if u0 is None else np.asarray(u0).tolist(), "u_x": u.tolist(),
                       "risk": rho, "feasible": feas, "nit": nit, "message": msg})
        key = (0, rho, 0.0) if feas else (1, viol, rho)
        if best_key is None or key < best_key:
            best, best_key = (u, rho, marg, feas, msg), key
    u, rho, marg, feas, msg = best
    _, rk, _ = prob.risks(u[None], xi)
    status = "failed" if not np.isfinite(rho) else ("ok" if feas else "infeasible")
    oos = (evaluate_risk(prob, prob.from_unit_x(u), out_of_sample, level=level, seed=seed)
           if out_of_sample is not None else None)
    cfg = {"problem": prob.config(), "xi": xi.config(), "method": method, "n_starts": n_starts,
           "seed": seed, "grad": grad, "maxiter": maxiter, "tol": tol,
           "x0": None if x0 is None else np.asarray(prob.to_unit_x(x0)).tolist()}
    cfg["hash"] = config_hash(cfg)
    return RobustResult(
        x=np.atleast_1d(prob.from_unit_x(u)), u_x=u, design_names=tuple(prob.design),
        risk=rho, constraint_risks=rk[0], margins=marg, feasible=feas, status=status,
        message=msg, method=method, n_model_evals=prob.n_model_evals - c0[0],
        n_cache_hits=prob.n_cache_hits - c0[1], n_failed=prob.n_failed - c0[2],
        wall=time.perf_counter() - t0, history=memo.history(), starts=tuple(starts),
        config=cfg, out_of_sample=oos)


def evaluate_risk(prob: RobustProblem, x, xi: UncertainSample, level: float = 0.9,
                  n_boot: int = 200, seed: int = 0) -> RiskEstimate:
    """Risks of all terms at the physical design ``x`` with a ``level`` confidence interval.

    Replicated samples (``UncertainSample.rqmc``): mean of the per-replicate risks and a
    Student-t interval over replicates.  Otherwise: percentile bootstrap over xi rows (resampled
    with probabilities ``w``), ``n_boot`` replicates (``0`` = no interval).
    """
    if xi.d != prob.d_xi:
        raise ValueError("xi dimension does not match the problem")
    u = np.atleast_1d(prob.to_unit_x(x)).astype(float)
    L = prob.samples(u[None], xi)[0]                      # (N, n_terms), loss-signed
    nfail = int(np.any(np.isnan(L), axis=1).sum())
    T = len(prob.terms)
    a = 1 - level
    if xi.groups is not None:
        R = int(xi.groups.max()) + 1
        reps = np.empty((R, T))
        for g in range(R):
            sel = xi.groups == g
            sub = UncertainSample(xi.U[sel], xi.w[sel] / xi.w[sel].sum())
            r0, rk, _ = prob.risks(u[None], sub)
            reps[g] = np.concatenate([r0, rk[0]])
        val = reps.mean(0)
        half = stats.t.ppf(1 - a / 2, R - 1) * reps.std(0, ddof=1) / np.sqrt(R)
        ci = np.column_stack([val - half, val + half])
        method = "rqmc"
    else:
        R = 1
        r0, rk, _ = prob.risks(u[None], xi)
        val = np.concatenate([r0, rk[0]])
        if n_boot > 0:
            rng = np.random.default_rng(seed)
            idx = rng.choice(xi.N, size=(n_boot, xi.N), p=xi.w)
            uni = np.full(xi.N, 1 / xi.N)
            boots = np.empty((n_boot, T))
            ok = ~np.any(np.isnan(L), axis=1)
            for i, t in enumerate(prob.terms):
                Lb = L[idx, i]
                if prob.failure == "drop":
                    Lb = np.where(ok[idx], Lb, np.nan)
                    boots[:, i] = [t.risk.value(r[np.isfinite(r)]) if np.isfinite(r).any()
                                   else np.inf for r in Lb]
                else:
                    boots[:, i] = np.where(np.isnan(Lb).any(1), np.inf,
                                           t.risk.value(np.nan_to_num(Lb), uni))
            ci = np.quantile(boots, [a / 2, 1 - a / 2], axis=0).T
            method = "bootstrap"
        else:
            ci = np.column_stack([val, val])
            method = "none"
    return RiskEstimate(value=float(val[0]), ci=(float(ci[0, 0]), float(ci[0, 1])),
                        constraints=val[1:], constraints_ci=ci[1:], margins=prob.margins(val[1:]),
                        level=level, method=method, N=xi.N, R=R, n_failed=nfail,
                        J=L[:, 0].copy())


def tradeoff_sweep(prob: RobustProblem, xi: UncertainSample, kappas=None, alphas=None,
                   **solve_kw) -> dict[str, Any]:
    """Re-solve along ``MeanStd(kappa)`` or ``CVaR(alpha)`` (exactly one), warm-started.

    Returns ``param``, ``x (n, d_x)``, ``risk``, ``mean`` and ``std`` of the objective output
    (original sign, weights of ``xi``) at each solution, and the ``results``.
    """
    if (kappas is None) == (alphas is None):
        raise ValueError("give exactly one of kappas / alphas")
    params = list(kappas if kappas is not None else alphas)
    sm = {k: solve_kw.pop(k) for k in ("smoothing",) if k in solve_kw}
    out: dict[str, Any] = {"param": np.array(params, dtype=float), "results": []}
    xs, risks, means, stds = [], [], [], []
    x0 = solve_kw.pop("x0", None)
    for p in params:
        risk = MeanStd(p) if kappas is not None else CVaR(p, **sm)
        sub = prob.with_objective(Objective(prob.objective.output, risk, prob.objective.sense))
        res = saa_solve(sub, xi, x0=x0, **solve_kw)
        x0 = res.x
        J = sub.samples(res.u_x[None], xi)[0][:, 0] * prob.objective.sign
        m = float(J @ xi.w)
        out["results"].append(res)
        xs.append(res.x)
        risks.append(res.risk)
        means.append(m)
        stds.append(float(np.sqrt(max(((J - m) ** 2) @ xi.w, 0.0))))
    out.update(x=np.array(xs), risk=np.array(risks), mean=np.array(means), std=np.array(stds))
    return out

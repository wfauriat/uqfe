"""Surrogate-based SAA with risk-aware infill (U6b, piece 3; spec ``U6_SPEC.md`` §4.2).

Loop on a problem whose evaluator is the expensive model (``Model`` or vectorised callable)::

    D0  initial joint design (LHS of size n0 | a Dataset | (U_joint, Y) arrays)
    for t = 0..n_iter-1:
        fit one GP per output on the (warped) joint cube, using the finite rows of D_t
        x_t = saa_solve(problem on the GPs, xi)                  # analytic GP gradients
        risk band at x_t from joint posterior paths (surrogate_risk)
        stop if |u_x,t - u_x,t-1|_inf < tol_x, the objective band half-width < tol_risk and
             every constraint band half-width < 0.01 (1 + |bound|)
        infill: `batch - n_explore` of the N points (u_x,t, u_xi_j) ranked by
                sigma_hat_j * (|d rho/d J_j| / max + 0.1), summed over terms (sigma scaled by
                each output's training std), greedily spread in u_xi; + `n_explore` maximin
                points of the joint cube; run the true model; append
    final fit + solve; optional verification of the true risk at x* on an independent sample

**Warping (D23).** Uncertain parameters with an unbounded marginal (Normal, LogNormal, TruncNormal
with an infinite bound) enter the GP through ``w = Phi^-1(u)/8 + 1/2`` instead of ``u``: in unit
coordinates such inputs make the response steep at the cube edges (the CVaR tail) and a
stationary GP is over-confident there.  Bounded marginals and all design parameters are not
warped.  ``warp=False`` disables it.

**Verification.** With ``verify`` (non-replicated sample, independent of ``xi``), the true model is
run at ``(x*, verify)`` and compared with the surrogate's posterior paths on the *same* sample, so
the sampling error cancels and ``z = (true - path mean) / path std`` measures surrogate error only.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy.stats import norm, qmc

from uqkit.core.dataset import Dataset
from uqkit.core.distributions import LogNormal, Normal, TruncNormal
from uqkit.core.hashing import config_hash, to_jsonable
from uqkit.design.augment import MaximinAugment
from uqkit.robust.paths import SurrogateRiskEstimate, surrogate_risk
from uqkit.robust.problem import RobustProblem, UncertainSample
from uqkit.robust.result import RiskEstimate, RobustResult
from uqkit.robust.saa import evaluate_risk, saa_solve
from uqkit.surrogate.gp import GaussianProcess

__all__ = ["WarpedSurrogate", "SurrogateSAAResult", "surrogate_saa", "warp_mask"]

_WSCALE = 8.0  # w = Phi^-1(u)/8 + 1/2 keeps |Phi^-1(u)| <= 4 inside [0, 1]
_UCLIP = 1e-12


def _unbounded(dist) -> bool:
    if isinstance(dist, Normal | LogNormal):
        return True
    return isinstance(dist, TruncNormal) and not (np.isfinite(dist.low) and np.isfinite(dist.high))


def warp_mask(prob: RobustProblem) -> np.ndarray:
    """Boolean mask over the joint cube columns: True where the GP sees Gaussian coordinates."""
    return np.array([False] * prob.d_x + [_unbounded(p.dist) for p in prob.uncertain_space.params])


class WarpedSurrogate:
    """A surrogate fitted on warped joint coordinates, exposed on the joint unit cube.

    ``predict(U, **kw)`` forwards keyword arguments (``return_std`` / ``return_cov``);
    ``gradient(U)`` applies the chain rule ``dw/du = 1 / (8 phi(Phi^-1(u)))`` on warped columns.
    """

    def __init__(self, surrogate: Any, mask: np.ndarray) -> None:
        self.surrogate, self.mask = surrogate, np.asarray(mask, dtype=bool)

    def warp(self, U) -> np.ndarray:
        V = np.array(np.atleast_2d(U), dtype=float)
        if self.mask.any():
            V[:, self.mask] = norm.ppf(np.clip(V[:, self.mask], _UCLIP, 1 - _UCLIP)) / _WSCALE + 0.5
        return V

    def predict(self, U, **kw):
        return self.surrogate.predict(self.warp(U), **kw)

    def gradient(self, U) -> np.ndarray:
        U = np.atleast_2d(np.asarray(U, dtype=float))
        g = np.asarray(self.surrogate.gradient(self.warp(U)), dtype=float)
        if self.mask.any():
            z = norm.ppf(np.clip(U[:, self.mask], _UCLIP, 1 - _UCLIP))
            g = g.copy()
            g[:, self.mask] = g[:, self.mask] / (_WSCALE * norm.pdf(z))
        return g

    def sample_paths(self, U, n_samples: int, seed=0):
        return self.surrogate.sample_paths(self.warp(U), n_samples, seed)


@dataclass(frozen=True)
class SurrogateSAAResult:
    """Outcome of :func:`surrogate_saa`.

    ``n_model_evals`` counts training runs (initial design + infill); ``n_verify_runs`` the
    verification runs.  ``status``: ``"converged"`` (tolerances met), ``"max_iter"``,
    ``"budget"`` (``max_runs`` reached), ``"infeasible"`` (surrogate optimum violates a
    constraint) or ``"failed"``.
    ``risk`` / ``margins`` are surrogate plug-in values at ``x``; ``band`` is the 90 % posterior
    path interval of the objective risk; ``verification`` is the true-model estimate on
    ``verify`` with ``z`` the surrogate z-score.  ``history`` has one row per iteration.
    """

    x: np.ndarray
    u_x: np.ndarray
    design_names: tuple[str, ...]
    risk: float
    band: tuple[float, float]
    margins: np.ndarray
    p_feasible: float
    feasible: bool
    status: str
    n_iter: int
    n_model_evals: int
    n_verify_runs: int
    n_initial: int
    n_train: int
    wall: float
    history: dict[str, np.ndarray] = field(repr=False)
    verification: RiskEstimate | None = None
    z: float | None = None
    surrogates: dict[str, Any] = field(default_factory=dict, repr=False)
    train_U: np.ndarray = field(default=None, repr=False)
    train_Y: np.ndarray = field(default=None, repr=False)
    solve: RobustResult | None = field(default=None, repr=False)
    risk_estimate: SurrogateRiskEstimate | None = field(default=None, repr=False)
    config: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def x_dict(self) -> dict[str, float]:
        return dict(zip(self.design_names, map(float, self.x), strict=True))

    def to_dict(self) -> dict[str, Any]:
        skip = {"surrogates", "train_U", "train_Y", "solve", "risk_estimate"}
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k not in skip}
        d["verification"] = None if self.verification is None else self.verification.to_dict()
        return to_jsonable(d, inline_arrays=True)

    def __str__(self) -> str:
        xs = ", ".join(f"{k}={v:.6g}" for k, v in self.x_dict.items())
        s = (f"SurrogateSAAResult[{self.status}] {xs}\n  surrogate risk {self.risk:.6g} "
             f"[{self.band[0]:.6g}, {self.band[1]:.6g}], p_feasible {self.p_feasible:.2f}\n"
             f"  {self.n_iter} iterations, {self.n_model_evals} model runs "
             f"({self.n_initial} initial), {self.n_train} training rows, {self.wall:.1f} s")
        if self.verification is not None:
            v = self.verification
            s += (f"\n  verification: true risk {v.value:.6g} (N={v.N}, {self.n_verify_runs} runs),"
                  f" z = {self.z:.2f}")
        return s


def _default_factory(seed: int) -> Callable[[], Any]:
    return lambda: GaussianProcess(kernel="matern52", seed=seed)


def _initial_from_dataset(prob: RobustProblem, ds: Dataset) -> tuple[np.ndarray, np.ndarray, int]:
    """Joint unit rows and raw outputs of the valid dataset rows consistent with ``fixed``."""
    if not all(isinstance(t.output, str) for t in prob.terms):
        raise ValueError("a Dataset initial design needs named (scalar) outputs")
    missing = [n for n in prob.output_names if n not in ds.scalar_names]
    if missing:
        raise ValueError(f"dataset lacks outputs {missing}")
    names = list(ds.space.names)
    if names != list(prob.space.names):
        raise ValueError("dataset space differs from the problem space")
    ok = ds.valid()
    ref = prob.theta_full(np.full((1, prob.joint_space.d), 0.5))[0]
    joint = set(prob.joint_space.names)
    for j, n in enumerate(names):  # rows must match the fixed / nominal values
        if n not in joint:
            ok &= np.isclose(ds.theta[:, j], ref[j], rtol=1e-9, atol=1e-12)
    cols = [names.index(n) for n in prob.joint_space.names]
    Uj = prob.joint_space.to_unit(ds.theta[ok][:, cols])
    Y = ds.scalars[ok][:, [ds.scalar_names.index(n) for n in prob.output_names]]
    return Uj, Y, int((~ok).sum())


def _greedy_spread(C: np.ndarray, score: np.ndarray, existing: np.ndarray, n: int,
                   radius: float) -> list[int]:
    """Greedy picks maximising ``score * min(1, dist / radius)`` (local penalisation)."""
    s = np.maximum(score - score.min(), 0.0) + 1e-300
    dist = (np.min(np.linalg.norm(C[:, None, :] - existing[None], axis=2), axis=1)
            if len(existing) else np.full(len(C), np.inf))
    chosen: list[int] = []
    for _ in range(min(n, len(C))):
        val = s * np.minimum(1.0, dist / radius)
        val[chosen] = -1.0
        k = int(np.argmax(val))
        chosen.append(k)
        dist = np.minimum(dist, np.linalg.norm(C - C[k], axis=1))
    return chosen


def surrogate_saa(prob: RobustProblem, xi: UncertainSample, initial: int | Dataset | tuple = 20,
                  n_iter: int = 6, batch: int = 8, n_explore: int = 1, max_runs: int | None = None,
                  surrogate_factory: Callable[[], Any] | None = None, warp: bool | str = "auto",
                  tol_x: float = 0.01, tol_risk: float | None = None, min_iter: int = 2,
                  n_paths: int = 64,
                  verify: UncertainSample | None = None, seed: int = 0,
                  solve_kw: dict[str, Any] | None = None) -> SurrogateSAAResult:
    """Surrogate-based robust optimisation (see module docstring).

    ``prob`` must evaluate the true model (``Model`` or callable), its runs are cached and
    counted by ``prob``.  ``initial``: size of an LHS joint design, a ``Dataset`` (valid rows whose
    non-joint parameters equal ``fixed``/``nominal`` are used, without new runs) or a tuple
    ``(U_joint, Y_raw)`` with ``Y_raw`` columns in ``prob.output_names`` order.  ``tol_risk``
    defaults to ``0.01 (1 + |risk|)`` on the band half-width.  ``max_runs`` caps the new model runs
    (initial design included).  Convergence is tested from iteration ``min_iter`` on (at least
    ``min_iter`` infill rounds, guarding against a lucky first step).  ``solve_kw`` goes to
    :func:`saa_solve` (default 4 starts).
    """
    if prob.kind == "surrogates":
        raise ValueError("surrogate_saa needs the true model as evaluator (Model or callable)")
    if xi.groups is not None or xi.d != prob.d_xi:
        raise ValueError("xi must be a single sample over the problem's uncertain parameters")
    if verify is not None and verify.groups is not None:
        raise ValueError("verify must be a single (non-replicated) sample")
    t0 = time.perf_counter()
    n_start = prob.n_model_evals
    rng = np.random.default_rng([seed, 11])
    factory = surrogate_factory or _default_factory(seed)
    mask = warp_mask(prob) if warp in ("auto", True) else np.zeros(prob.joint_space.d, bool)
    solve_kw = {"n_starts": 4, "seed": seed, **(solve_kw or {})}
    dj = prob.joint_space.d

    # ------------------------------------------------------------------ initial data
    n_dropped = 0
    if isinstance(initial, Dataset):
        U, Y, n_dropped = _initial_from_dataset(prob, initial)
    elif isinstance(initial, tuple):
        U, Y = (np.atleast_2d(np.asarray(a, dtype=float)) for a in initial)
        if U.shape[1] != dj or Y.shape != (len(U), len(prob.terms)):
            raise ValueError("initial arrays have the wrong shape")
    else:
        U = qmc.LatinHypercube(d=dj, seed=np.random.default_rng([seed, 3])).random(int(initial))
        Y = prob._run(U)
    n_initial = prob.n_model_evals - n_start

    def budget_left() -> int:
        return np.inf if max_runs is None else max_runs - (prob.n_model_evals - n_start)

    def fit(U, Y):
        sur = {}
        for i, name in enumerate(prob.output_names):
            ok = np.isfinite(Y[:, i])
            if ok.sum() < 3:
                raise ValueError(f"fewer than 3 finite training values for {name!r}")
            ws = WarpedSurrogate(factory(), mask)
            ws.surrogate.fit(ws.warp(U[ok]), Y[ok, i])
            sur[name] = ws
        return sur, replace(prob, model=sur, record=False, executor=None)

    hist: dict[str, list] = {k: [] for k in ("u_x", "risk", "lo", "hi", "p_feasible", "n_train",
                                             "n_runs", "step", "q2")}
    x0, prev_u, status = solve_kw.pop("x0", None), None, "max_iter"
    for it in range(n_iter + 1):
        sur, sprob = fit(U, Y)
        res = saa_solve(sprob, xi, x0=x0, **solve_kw)
        x0 = res.x
        est = surrogate_risk(sprob, res.x, xi, n_paths=n_paths, seed=seed + it)
        q2 = []
        for i, name in enumerate(prob.output_names):
            g = sur[name].surrogate
            if hasattr(g, "loo_residuals"):
                y = Y[np.isfinite(Y[:, i]), i]
                q2.append(1 - np.sum(np.asarray(g.loo_residuals()) ** 2)
                          / max(np.sum((y - y.mean()) ** 2), 1e-300))
            else:
                q2.append(np.nan)
        step = np.inf if prev_u is None else float(np.max(np.abs(res.u_x - prev_u)))
        for k, v in (("u_x", res.u_x), ("risk", res.risk), ("lo", est.ci[0]), ("hi", est.ci[1]),
                     ("p_feasible", est.p_feasible), ("n_train", len(U)),
                     ("n_runs", prob.n_model_evals - n_start), ("step", step), ("q2", q2)):
            hist[k].append(v)
        prev_u = res.u_x
        half = 0.5 * (est.ci[1] - est.ci[0])
        tol_r = 0.01 * (1 + abs(res.risk)) if tol_risk is None else tol_risk
        c_half = 0.5 * (est.constraints_ci[:, 1] - est.constraints_ci[:, 0])
        c_tol = 0.01 * (1 + np.abs([c.bound for c in prob.constraints]))
        if it >= min_iter and step < tol_x and half < tol_r and np.all(c_half < c_tol):
            status = "converged"
            break
        if it == n_iter:
            break
        n_new = int(min(batch, budget_left()))
        if n_new <= 0:
            status = "budget"
            break
        # ------------------------------------------------------------- infill
        Uc = prob.joint_points(res.u_x[None], xi)
        L = sprob.samples(res.u_x[None], xi)[0]
        score = np.zeros(xi.N)
        for i, (t, name) in enumerate(zip(prob.terms, prob.output_names, strict=True)):
            _, sd = sur[name].predict(Uc, return_std=True)
            g = np.abs(t.risk.weight_grad(L[:, i], xi.w))
            ystd = np.nanstd(Y[:, i]) or 1.0
            score += np.asarray(sd).reshape(-1) / ystd * (g / max(g.max(), 1e-300) + 0.1)
        n_exp = min(n_explore, n_new)
        radius = 0.5 * (1.0 / (len(U) + n_new)) ** (1.0 / dj)
        pick = _greedy_spread(Uc, score, U, n_new - n_exp, radius)
        new = [Uc[pick]]
        if n_exp:
            new.append(MaximinAugment().generate(prob.joint_space, n_exp, rng,
                                                 existing=np.vstack([U, Uc[pick]])))
        Unew = np.vstack(new)
        U = np.vstack([U, Unew])
        Y = np.vstack([Y, prob._run(Unew)])

    if not np.isfinite(res.risk):
        status = "failed"
    elif not res.feasible and status != "budget":
        status = "infeasible"
    n_train_runs = prob.n_model_evals - n_start
    ver, z = None, None
    if verify is not None:
        ver = evaluate_risk(prob, res.x, verify, seed=seed)
        vest = surrogate_risk(sprob, res.x, verify, n_paths=max(n_paths, 128), seed=seed + 999)
        z = float((ver.value - vest.mean) / max(vest.std, 1e-300))
    H = {k: np.array(v, dtype=float) for k, v in hist.items()}
    cfg = {"problem": prob.config(), "xi": xi.config(), "initial":
           (initial if isinstance(initial, int) else type(initial).__name__), "n_iter": n_iter,
           "batch": batch, "n_explore": n_explore, "max_runs": max_runs,
           "warp": mask.tolist(), "tol_x": tol_x, "tol_risk": tol_risk, "n_paths": n_paths,
           "seed": seed, "n_dropped_initial": n_dropped}
    cfg["hash"] = config_hash(cfg)
    return SurrogateSAAResult(
        x=res.x, u_x=res.u_x, design_names=tuple(prob.design), risk=res.risk, band=est.ci,
        margins=res.margins, p_feasible=est.p_feasible, feasible=res.feasible, status=status,
        n_iter=len(H["risk"]), n_model_evals=n_train_runs,
        n_verify_runs=prob.n_model_evals - n_start - n_train_runs, n_initial=n_initial,
        n_train=len(U), wall=time.perf_counter() - t0, history=H, verification=ver, z=z,
        surrogates=sur, train_U=U, train_Y=Y, solve=res, risk_estimate=est, config=cfg)

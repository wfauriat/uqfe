"""Qt-free backend for Tab 6 (Robust optimisation): RobustProblem, SAA/surrogate_saa/BO, design map, verify, I/O."""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm, qmc
from uqkit.core import Dataset, ParamSpace, Role, Uniform, config_hash
from uqkit.exec import LocalPoolExecutor, SerialExecutor
from uqkit.robust import (
    Constraint,
    CVaR,
    ExceedProb,
    Mean,
    MeanStd,
    Objective,
    Quantile,
    RobustProblem,
    UncertainSample,
    bayes_opt,
    evaluate_risk,
    saa_solve,
    surrogate_saa,
    tradeoff_sweep,
)
from uqkit.testing import functions_u6 as u6

from ufe_gui import backend_study as bs
from ufe_gui.backend import ProcessJob

__all__ = [
    "FAILURE_POLICIES",
    "RISK_NAMES",
    "ROBUST_FORMAT",
    "ROBUST_METHODS",
    "TEST_PROBLEMS",
    "U6I_LAW",
    "U6I_NOMINAL",
    "RobustJob",
    "RobustRunResult",
    "RobustVerifyJob",
    "build_risk",
    "build_robust_problem",
    "build_robust_space",
    "build_test_problem",
    "build_uncertain_sample",
    "design_map_grid",
    "load_robust",
    "run_robust_solve",
    "save_robust",
    "u6i_preset_config",
    "verify_robust_designs",
]

RISK_NAMES = ("Mean", "MeanStd", "CVaR", "Quantile", "ExceedProb")
ROBUST_METHODS = ("surrogate_saa", "saa_solve", "bayes_opt")
FAILURE_POLICIES = ("penalize", "drop", "raise")
TEST_PROBLEMS = ("linear", "chance", "tail", "newsvendor")
ROBUST_FORMAT = "ufe_gui.robust/1"

# U6-I operating law inside the campaign box (benchmarks/u6i_cylinder_robust.py)
U6I_LAW: dict[str, tuple[str, float, float]] = {
    "Ubar": ("normal", 0.42, 0.025),
    "nu": ("uniform", 0.95e-3, 1.05e-3),
    "tilt": ("normal", 0.0, 0.05),
    "R": ("normal", 0.050, 0.0015),
    "cy": ("normal", 0.205, 0.005),
}
U6I_NOMINAL: dict[str, float] = {"Ubar": 0.42, "nu": 1.0e-3, "tilt": 0.0, "R": 0.050, "cy": 0.205}


def build_risk(kind: str, param: float = 0.9):
    k = str(kind).strip()
    if k == "Mean":
        return Mean()
    if k == "MeanStd":
        return MeanStd(float(param))
    if k == "CVaR":
        return CVaR(float(param))
    if k == "Quantile":
        return Quantile(float(param))
    if k == "ExceedProb":
        return ExceedProb(float(param))
    raise ValueError(f"unknown risk measure {kind!r} (expected one of {RISK_NAMES})")


def u6i_preset_config() -> dict[str, Any]:
    """Return the U6-I robust cylinder preset (max CVaR_0.9(cd) s.t. Q_0.95(lambda1_re) <= 0)."""
    return {
        "source_kind": "solver",
        "model_cfg": {
            "kind": "cylinder",
            "mode": "steady",
            "level": "level0",
            "stability": 4,
            "scalars": ["cd", "lambda1_re"],
            "fields": [],
        },
        "design_names": ["aspect", "angle"],
        "uncertain_names": ["Ubar", "nu", "tilt", "R", "cy"],
        "objective": {"output": "cd", "risk": "CVaR", "param": 0.9, "sense": "max"},
        "constraints": [{"output": "lambda1_re", "risk": "Quantile", "param": 0.95, "op": "<=", "bound": 0.0}],
        "failure": "penalize",
        "law": dict(U6I_LAW),
        "nominal_xi": dict(U6I_NOMINAL),
        "method": "surrogate_saa",
    }


def build_robust_space(
    space: ParamSpace,
    design_names: list[str],
    uncertain_names: list[str],
    fixed: dict[str, float] | None = None,
) -> tuple[ParamSpace, dict[str, float]]:
    dset, uset = set(design_names), set(uncertain_names)
    if not dset:
        raise ValueError("select at least one design variable x")
    if not uset:
        raise ValueError("select at least one uncertain variable xi")
    if dset & uset:
        raise ValueError(f"parameters cannot be both design and uncertain: {sorted(dset & uset)}")
    params = []
    fixed_out: dict[str, float] = {}
    fixed_in = fixed or {}
    for p in space.params:
        if p.name in dset:
            params.append(dataclasses.replace(p, role=Role.DESIGN))
        elif p.name in uset:
            params.append(dataclasses.replace(p, role=Role.UNCERTAIN))
        else:
            params.append(dataclasses.replace(p, role=Role.NUISANCE))
            fixed_out[p.name] = float(fixed_in.get(p.name, p.nominal if p.nominal is not None else p.dist.ppf(0.5)))
    return ParamSpace(tuple(params), space.field_inputs), fixed_out


def build_test_problem(
    name: str,
    *,
    objective_cfg: dict[str, Any] | None = None,
    constraints_cfg: list[dict[str, Any]] | None = None,
    failure: str = "penalize",
) -> RobustProblem:
    """Build one of ``uqkit.testing.functions_u6`` analytic problems as a :class:`RobustProblem`."""
    nm = str(name).lower()
    if nm == "linear":
        sp, f = u6.linear_problem()
        oc = objective_cfg or {"output": "J", "risk": "CVaR", "param": 0.9, "sense": "min"}
        obj = Objective(oc["output"], build_risk(oc["risk"], oc.get("param", 0.9)), sense=oc.get("sense", "min"))
        cons = [
            Constraint(c["output"], build_risk(c["risk"], c.get("param", 0.95)), c.get("op", "<="), float(c["bound"]))
            for c in (constraints_cfg or [])
        ]
        return RobustProblem(f, obj, cons, space=sp, failure=failure)
    if nm == "chance":
        sp, f = u6.chance_problem()
        oc = objective_cfg or {"output": "x", "risk": "Mean", "param": 0.0, "sense": "min"}
        obj = Objective(oc["output"], build_risk(oc["risk"], oc.get("param", 0.0)), sense=oc.get("sense", "min"))
        cc = constraints_cfg if constraints_cfg is not None else [
            {"output": "g", "risk": "Quantile", "param": 0.95, "op": "<=", "bound": 0.0}
        ]
        cons = [
            Constraint(c["output"], build_risk(c["risk"], c.get("param", 0.95)), c.get("op", "<="), float(c["bound"]))
            for c in cc
        ]
        return RobustProblem(f, obj, cons, space=sp, failure=failure)
    if nm == "tail":
        sp, f = u6.tail_problem()
        oc = objective_cfg or {"output": "J", "risk": "CVaR", "param": 0.9, "sense": "min"}
        obj = Objective(oc["output"], build_risk(oc["risk"], oc.get("param", 0.9)), sense=oc.get("sense", "min"))
        return RobustProblem(f, obj, [], space=sp, failure=failure)
    if nm == "newsvendor":
        sp, f, _ = u6.newsvendor_problem()
        oc = objective_cfg or {"output": "J", "risk": "CVaR", "param": 0.9, "sense": "min"}
        obj = Objective(oc["output"], build_risk(oc["risk"], oc.get("param", 0.9)), sense=oc.get("sense", "min"))
        return RobustProblem(f, obj, [], space=sp, failure=failure)
    raise ValueError(f"unknown test problem {name!r} (expected one of {TEST_PROBLEMS})")


def build_robust_problem(
    cfg: dict[str, Any],
    *,
    surrogate_map: dict[str, Any] | None = None,
    executor: Any = None,
) -> RobustProblem:
    """Build a :class:`RobustProblem` from a JSON-serialisable config dict."""
    src = str(cfg.get("source_kind", "test"))
    failure = str(cfg.get("failure", "penalize"))
    if src == "test":
        return build_test_problem(
            cfg.get("test_problem", "linear"),
            objective_cfg=cfg.get("objective"),
            constraints_cfg=cfg.get("constraints"),
            failure=failure,
        )

    sp = ParamSpace.from_config(cfg["space"])
    fixed = cfg.get("fixed") or {}
    oc = cfg["objective"]
    obj = Objective(oc["output"], build_risk(oc["risk"], oc.get("param", 0.9)), sense=oc.get("sense", "min"))
    cons = [
        Constraint(c["output"], build_risk(c["risk"], c.get("param", 0.95)), c.get("op", "<="), float(c["bound"]))
        for c in (cfg.get("constraints") or [])
    ]

    if src == "surrogate":
        if not surrogate_map:
            raise ValueError("surrogate_map is required for source_kind='surrogate'")
        return RobustProblem(surrogate_map, obj, cons, space=sp, fixed=fixed, failure=failure)

    if src == "solver":
        mcfg = dict(cfg["model_cfg"])
        needed = [obj.output, *[c.output for c in cons]]
        if mcfg.get("kind") == "cylinder":
            mcfg["scalars"] = list(dict.fromkeys(needed))
            mcfg["fields"] = []
            if "lambda1_re" in needed and int(mcfg.get("stability", 0)) == 0:
                mcfg["stability"] = 4
        model, _, _ = bs.build_model(mcfg, sp, fixed)
        if hasattr(model, "space") and model.space.names == sp.names:
            model.space = sp
        return RobustProblem(model, obj, cons, space=sp, fixed=fixed, executor=executor, failure=failure)

    raise ValueError(f"unknown source_kind {src!r}")


def build_uncertain_sample(
    prob: RobustProblem,
    n: int,
    *,
    seed: int = 0,
    method: str = "sobol",
    law: dict[str, tuple[str, float, float]] | None = None,
) -> UncertainSample:
    """Build a common-random-numbers :class:`UncertainSample` for ``prob``."""
    if law:
        unc_params = prob.uncertain_space.params
        S = qmc.Sobol(len(unc_params), scramble=True, seed=int(seed)).random(int(n))
        P = np.empty_like(S)
        for j, p in enumerate(unc_params):
            lo_b = float(p.dist.a) if isinstance(p.dist, Uniform) else float(p.dist.ppf(0.0))
            hi_b = float(p.dist.b) if isinstance(p.dist, Uniform) else float(p.dist.ppf(1.0))
            if p.name in law:
                kind, a, b = law[p.name]
                if kind == "uniform":
                    P[:, j] = a + S[:, j] * (b - a)
                else:
                    P[:, j] = norm.ppf(np.clip(S[:, j], 1e-6, 1.0 - 1e-6), a, b)
                P[:, j] = np.clip(P[:, j], lo_b, hi_b)
            else:
                P[:, j] = p.dist.ppf(S[:, j])
        U_box = np.clip(prob.uncertain_space.to_unit(P), 0.0, 1.0)
        return dataclasses.replace(UncertainSample.given(U_box), method="sobol-law", seed=int(seed))

    if method == "mc":
        return UncertainSample.mc(prob, int(n), seed=int(seed))
    return UncertainSample.sobol(prob, int(n), seed=int(seed))


# ---------------------------------------------------------------------------------------------------------------------
# Solving, design map, and verification
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class RobustRunResult:
    method: str
    config: dict[str, Any]
    config_hash: str
    design_names: list[str]
    uncertain_names: list[str]
    objective_name: str
    constraint_names: list[str]
    x_opt: np.ndarray
    u_x_opt: np.ndarray
    objective_risk: float
    objective_ci: tuple[float, float]
    constraint_margins: dict[str, float]
    feasible: bool
    p_feasible: float | None
    design_bounds: list[tuple[float, float]]
    n_evals: int
    history: list[dict[str, Any]]
    objective_sense: str = "min"
    constraint_bounds: dict[str, float] | None = None
    x_nom: np.ndarray | None = None
    nom_objective_risk: float | None = None
    nominal_xi: dict[str, float] | None = None
    nominal_xi_label: str = ""
    surrogates: dict[str, Any] | None = None
    train_U: np.ndarray | None = None
    train_Y: np.ndarray | None = None
    wall: float = 0.0


def _design_bounds(prob: RobustProblem) -> list[tuple[float, float]]:
    out = []
    for p in prob.design_space.params:
        lo, hi = float(p.dist.ppf(0.0)), float(p.dist.ppf(1.0))
        out.append((lo, hi))
    return out


def _phys_sign(sense: str) -> float:
    return -1.0 if str(sense).lower() == "max" else 1.0


def _phys_band(lo: float, hi: float, sign: float) -> tuple[float, float]:
    a, b = sign * float(lo), sign * float(hi)
    return (a, b) if a <= b else (b, a)


def _resolve_nominal_xi(
    prob: RobustProblem,
    nominal_xi: dict[str, float] | None = None,
    law: dict[str, tuple[str, float, float]] | None = None,
) -> tuple[np.ndarray, dict[str, float], str]:
    """Return ``(u_nom_xi (1, d_xi), phys_dict, label)`` for the deterministic nominal operating point."""
    unc_params = prob.uncertain_space.params
    vals: list[float] = []
    phys: dict[str, float] = {}
    used_explicit = False
    used_law = False
    used_space_nom = False

    for p in unc_params:
        if nominal_xi and p.name in nominal_xi:
            v = float(nominal_xi[p.name])
            used_explicit = True
        elif law and p.name in law:
            kind, a, b = law[p.name]
            v = 0.5 * (float(a) + float(b)) if kind == "uniform" else float(a)
            used_law = True
        elif p.nominal is not None:
            v = float(p.nominal)
            used_space_nom = True
        else:
            v = float(p.dist.ppf(0.5))
        vals.append(v)
        phys[p.name] = v

    u_nom = np.clip(prob.uncertain_space.to_unit(np.asarray(vals, dtype=float)[None, :]), 0.0, 1.0)
    summary = ", ".join(f"{k}={v:.4g}" for k, v in phys.items())
    if used_explicit:
        label = f"operating point ({summary})"
    elif used_law:
        label = f"law centre ({summary})"
    elif used_space_nom:
        label = f"space nominal ({summary})"
    else:
        label = f"box midpoint u=0.5 ({summary})"
    return u_nom, phys, label


def run_robust_solve(
    prob: RobustProblem,
    xi: UncertainSample,
    method: str = "saa_solve",
    method_cfg: dict[str, Any] | None = None,
    *,
    initial: Any = None,
    seed: int = 0,
    config_meta: dict[str, Any] | None = None,
    nominal_xi: dict[str, float] | None = None,
    law: dict[str, tuple[str, float, float]] | None = None,
) -> RobustRunResult:
    """Solve ``prob`` with ``saa_solve``, ``surrogate_saa``, or ``bayes_opt`` and return :class:`RobustRunResult`.

    Objective risk values, confidence bands, and convergence traces are returned in the **physical sign** of the
    objective output (i.e. negated back when ``prob.objective.sense == "max"``).
    """
    t0 = time.perf_counter()
    mc = dict(method_cfg or {})
    meth = str(method).lower()
    if meth not in ROBUST_METHODS:
        raise ValueError(f"unknown robust method {method!r} (expected one of {ROBUST_METHODS})")

    sense = str(prob.objective.sense)
    sign = _phys_sign(sense)
    surrogates = None
    train_U = train_Y = None
    p_feas: float | None = None
    hist: list[dict[str, Any]] = []

    if meth == "saa_solve":
        r = saa_solve(prob, xi, n_starts=int(mc.get("n_starts", 6)), seed=int(seed))
        ev = evaluate_risk(prob, r.x, xi, n_boot=int(mc.get("n_boot", 100)), seed=int(seed) + 1)
        x_opt, u_x_opt = np.asarray(r.x, dtype=float), np.asarray(r.u_x, dtype=float)
        obj_val = sign * float(r.risk)
        obj_ci = _phys_band(ev.ci[0], ev.ci[1], sign)
        margins = {c.output: float(m) for c, m in zip(prob.constraints, r.margins, strict=True)}
        feasible = bool(r.feasible)
        n_evals = int(r.n_model_evals)
        hist = [{"iter": 0, "risk": obj_val, "x": x_opt.tolist(), "n_evals": n_evals}]
    elif meth == "surrogate_saa":
        init_arg = initial if initial is not None else int(mc.get("n_init", max(12, 4 * prob.joint_space.d)))
        r = surrogate_saa(
            prob,
            xi,
            initial=init_arg,
            n_iter=int(mc.get("n_iter", 4)),
            batch=int(mc.get("batch", 4)),
            n_explore=int(mc.get("n_explore", 1)),
            min_iter=int(mc.get("min_iter", 2)),
            max_runs=mc.get("max_runs"),
            seed=int(seed),
            solve_kw={"n_starts": int(mc.get("n_starts", 4))},
        )
        x_opt, u_x_opt = np.asarray(r.x, dtype=float), np.asarray(r.u_x, dtype=float)
        obj_val = sign * float(r.risk)
        obj_ci = _phys_band(r.band[0], r.band[1], sign)
        p_feas = float(r.p_feasible)
        margins = {c.output: float(m) for c, m in zip(prob.constraints, r.margins, strict=True)}
        feasible = bool(r.feasible)
        n_evals = int(r.n_model_evals)
        surrogates = dict(r.surrogates)
        train_U = np.asarray(r.train_U, dtype=float)
        train_Y = np.asarray(r.train_Y, dtype=float)
        hdict = r.history or {}
        n_h = len(hdict.get("risk", []))
        for i_h in range(n_h):
            u_h = hdict["u_x"][i_h] if "u_x" in hdict else u_x_opt
            x_h = prob.design_space.from_unit(u_h)
            b_lo = float(hdict["band_lo"][i_h]) if "band_lo" in hdict else np.nan
            b_hi = float(hdict["band_hi"][i_h]) if "band_hi" in hdict else np.nan
            if np.isfinite(b_lo) and np.isfinite(b_hi):
                b_lo, b_hi = _phys_band(b_lo, b_hi, sign)
            hist.append({
                "iter": i_h,
                "risk": sign * float(hdict["risk"][i_h]),
                "band_lo": b_lo,
                "band_hi": b_hi,
                "p_feasible": float(hdict["p_feasible"][i_h]) if "p_feasible" in hdict else np.nan,
                "x": np.asarray(x_h, dtype=float).tolist(),
                "n_evals": int(hdict["n_evals"][i_h]) if "n_evals" in hdict else n_evals,
            })
    else:  # bayes_opt
        r = bayes_opt(
            prob,
            xi,
            max_evals=int(mc.get("max_evals", 24)),
            n_init=int(mc.get("n_init", max(4, 2 * prob.design_space.d + 2))),
            batch=int(mc.get("batch", 1)),
            sampling=str(mc.get("sampling", "crn")),
            seed=int(seed),
        )
        x_opt, u_x_opt = np.asarray(r.x, dtype=float), np.asarray(r.u_x, dtype=float)
        obj_val = sign * float(r.risk)
        obj_ci = (obj_val, obj_val)
        margins = {c.output: float(m) for c, m in zip(prob.constraints, r.margins, strict=True)}
        feasible = bool(r.feasible)
        n_evals = int(r.n_model_evals)
        hdict = r.history or {}
        for i_h in range(len(hdict.get("risk", []))):
            u_h = hdict["u_x"][i_h] if "u_x" in hdict else u_x_opt
            hist.append({
                "iter": i_h,
                "risk": sign * float(hdict["risk"][i_h]),
                "x": np.asarray(prob.design_space.from_unit(u_h), dtype=float).tolist(),
                "n_evals": int(hdict["n_evals"][i_h]) if "n_evals" in hdict else i_h + 1,
            })

    # Nominal (deterministic) optimum at the operating point (nominal_xi -> law centre -> space nominal -> box mid)
    x_nom = nom_obj = None
    nom_xi_phys: dict[str, float] | None = None
    nom_xi_label = ""
    try:
        nom_prob = (RobustProblem(surrogates, prob.objective, prob.constraints, space=prob.space, fixed=prob.fixed)
                    if surrogates is not None else (prob if prob.kind != "model" else None))
        if nom_prob is not None:
            u_nom_xi, nom_xi_phys, nom_xi_label = _resolve_nominal_xi(nom_prob, nominal_xi=nominal_xi, law=law)
            nom_res = saa_solve(nom_prob, UncertainSample.given(u_nom_xi), n_starts=6, seed=int(seed))
            x_nom = np.asarray(nom_res.x, dtype=float)
            nom_obj = sign * float(nom_res.risk)
    except Exception:  # noqa: BLE001
        pass

    cfg_all = {"method": meth, "method_cfg": mc, "seed": int(seed), **(config_meta or {})}
    chash = config_hash({"cfg": cfg_all, "space": prob.space.to_config(),
                         "obj": prob.objective.output, "cons": [c.output for c in prob.constraints]})[:16]
    return RobustRunResult(
        method=meth,
        config=cfg_all,
        config_hash=chash,
        design_names=list(prob.design_space.names),
        uncertain_names=list(prob.uncertain_space.names),
        objective_name=prob.objective.output,
        constraint_names=[c.output for c in prob.constraints],
        x_opt=x_opt,
        u_x_opt=u_x_opt,
        objective_risk=obj_val,
        objective_ci=obj_ci,
        constraint_margins=margins,
        feasible=feasible,
        p_feasible=p_feas,
        design_bounds=_design_bounds(prob),
        n_evals=n_evals,
        history=hist,
        objective_sense=sense,
        constraint_bounds={c.output: float(c.bound) for c in prob.constraints},
        x_nom=x_nom,
        nom_objective_risk=nom_obj,
        nominal_xi=nom_xi_phys,
        nominal_xi_label=nom_xi_label,
        surrogates=surrogates,
        train_U=train_U,
        train_Y=train_Y,
        wall=float(time.perf_counter() - t0),
    )


def design_map_grid(
    res: RobustRunResult,
    prob: RobustProblem,
    xi: UncertainSample,
    *,
    ix: int = 0,
    iy: int = 1,
    n_grid: int = 17,
) -> dict[str, Any]:
    """Evaluate a 2-D objective risk (in physical sign) and feasibility grid over design pair ``(ix, iy)``."""
    d_x = len(res.design_names)
    sign = _phys_sign(prob.objective.sense)
    eval_prob = (RobustProblem(res.surrogates, prob.objective, prob.constraints, space=prob.space, fixed=prob.fixed)
                 if res.surrogates is not None else prob)
    if d_x < 2:
        g1 = np.linspace(0.0, 1.0, int(n_grid))
        u_pts = g1[:, None]
        x_pts = eval_prob.design_space.from_unit(u_pts)[:, 0]
        obj_vals = sign * np.asarray(eval_prob.risks(u_pts, xi)[0], dtype=float).ravel()
        return {"ndim": 1, "x1": x_pts, "obj": obj_vals, "name1": res.design_names[0]}

    g1 = np.linspace(0.0, 1.0, int(n_grid))
    g2 = np.linspace(0.0, 1.0, int(n_grid))
    U1, U2 = np.meshgrid(g1, g2)
    u_base = np.repeat(res.u_x_opt[None, :], U1.size, axis=0)
    u_base[:, ix] = U1.ravel()
    u_base[:, iy] = U2.ravel()
    X_phys = eval_prob.design_space.from_unit(u_base)
    X1 = X_phys[:, ix].reshape(U1.shape)
    X2 = X_phys[:, iy].reshape(U2.shape)
    obj_raw, _, third = eval_prob.risks(u_base, xi)
    obj_grid = sign * np.asarray(obj_raw, dtype=float).reshape(U1.shape)
    third_arr = np.asarray(third)
    if third_arr.ndim == 2 and third_arr.shape[1] > 0:
        feas_grid = np.all(third_arr >= 0.0, axis=1).astype(float).reshape(U1.shape)
    elif third_arr.size == U1.size:
        feas_grid = (third_arr > 0).astype(float).reshape(U1.shape)
    else:
        feas_grid = np.ones_like(obj_grid)
    return {
        "ndim": 2,
        "X1": X1,
        "X2": X2,
        "obj": obj_grid,
        "feas": feas_grid,
        "name1": res.design_names[ix],
        "name2": res.design_names[iy],
        "ix": ix,
        "iy": iy,
    }


def _eval_risk_from_samples(
    prob: RobustProblem,
    x: np.ndarray,
    xi: UncertainSample,
    s_phys: np.ndarray,
    *,
    n_boot: int = 100,
    seed: int = 101,
):
    """Run ``uqkit.robust.evaluate_risk`` on pre-evaluated physical-signed samples without re-running the solver."""
    out_names = list(prob.output_names)
    data = {nm: s_phys[:, j] for j, nm in enumerate(out_names)}

    def _cached_fn(theta: np.ndarray) -> dict[str, np.ndarray]:
        n = len(theta)
        return {nm: arr[:n] for nm, arr in data.items()}

    cached_prob = RobustProblem(
        _cached_fn,
        prob.objective,
        prob.constraints,
        space=prob.space,
        fixed=prob.fixed,
        failure=prob.failure,
    )
    return evaluate_risk(cached_prob, x, xi, n_boot=n_boot, seed=seed)


def verify_robust_designs(
    prob: RobustProblem,
    x_rob: np.ndarray,
    x_nom: np.ndarray | None,
    xi_verify: UncertainSample,
    *,
    seed: int = 101,
) -> dict[str, Any]:
    """Evaluate ``prob`` once at ``x_rob`` (and ``x_nom``) on an independent ``xi_verify`` sample (physical sign)."""
    t0 = time.perf_counter()
    sign = _phys_sign(prob.objective.sense)
    u_rob = prob.design_space.to_unit(np.asarray(x_rob, dtype=float))
    s_rob = np.asarray(prob.samples(u_rob[None, :], xi_verify)[0], dtype=float).copy()  # (N_xi, n_out)
    s_rob[:, 0] *= sign
    ev_rob = _eval_risk_from_samples(prob, x_rob, xi_verify, s_rob, n_boot=100, seed=int(seed))
    out: dict[str, Any] = {
        "source": str(prob.kind),
        "objective_sense": str(prob.objective.sense),
        "outputs": list(prob.output_names),
        "rob_samples": s_rob,
        "rob_objective": sign * float(ev_rob.value),
        "rob_objective_ci": _phys_band(ev_rob.ci[0], ev_rob.ci[1], sign),
        "rob_constraints": [float(c) for c in ev_rob.margins],
        "nom_samples": None,
        "nom_objective": None,
        "nom_constraints": None,
        "wall": 0.0,
    }
    if x_nom is not None:
        u_nom = prob.design_space.to_unit(np.asarray(x_nom, dtype=float))
        s_nom = np.asarray(prob.samples(u_nom[None, :], xi_verify)[0], dtype=float).copy()
        s_nom[:, 0] *= sign
        ev_nom = _eval_risk_from_samples(prob, x_nom, xi_verify, s_nom, n_boot=100, seed=int(seed) + 1)
        out["nom_samples"] = s_nom
        out["nom_objective"] = sign * float(ev_nom.value)
        out["nom_constraints"] = [float(c) for c in ev_nom.margins]
    out["wall"] = float(time.perf_counter() - t0)
    return out


def _run_robust_job(payload: dict[str, Any], emit) -> dict[str, Any]:  # pragma: no cover - child process
    emit({"stage": "setup", "child_pid": os.getpid(), "method": payload["method"]})
    workers = max(1, int(payload.get("workers", 1)))
    use_pool = payload["prob_cfg"].get("source_kind") == "solver" and workers > 1
    ex = LocalPoolExecutor(workers=workers, blas_threads=1) if use_pool else SerialExecutor()
    try:
        prob = build_robust_problem(payload["prob_cfg"], surrogate_map=payload.get("surrogate_map"), executor=ex)
        xi = build_uncertain_sample(
            prob,
            int(payload.get("n_xi", 64)),
            seed=int(payload.get("xi_seed", 0)),
            method=str(payload.get("xi_method", "sobol")),
            law=payload.get("law"),
        )
        initial = payload.get("initial")
        if isinstance(initial, Dataset):
            pass  # surrogate_saa accepts Dataset directly
        res = run_robust_solve(
            prob,
            xi,
            method=payload["method"],
            method_cfg=payload.get("method_cfg"),
            initial=initial,
            seed=int(payload.get("seed", 0)),
            config_meta={"prob_cfg": payload["prob_cfg"], "n_xi": int(payload.get("n_xi", 64))},
            nominal_xi=payload.get("nominal_xi"),
            law=payload.get("law"),
        )
        gmap = None
        if res.surrogates is not None or prob.kind != "model":
            gmap = design_map_grid(res, prob, xi, n_grid=15)
    except BaseException:
        pool = getattr(ex, "_pool", None)
        if pool is not None:
            pool.terminate()
            pool.join()
            ex._pool = None
        raise
    else:
        ex.close()
    emit({"stage": "done"})
    return {"result": res, "design_map": gmap}


class RobustJob(ProcessJob):
    """Run robust optimisation in a spawned child process with orphan-free cancel."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__("ufe_gui.backend_robust._run_robust_job", payload)


def _run_robust_verify_job(payload: dict[str, Any], emit) -> dict[str, Any]:  # pragma: no cover - child process
    emit({"stage": "setup", "child_pid": os.getpid()})
    workers = max(1, int(payload.get("workers", 1)))
    use_pool = payload["prob_cfg"].get("source_kind") == "solver" and workers > 1
    ex = LocalPoolExecutor(workers=workers, blas_threads=1) if use_pool else SerialExecutor()
    try:
        prob = build_robust_problem(payload["prob_cfg"], surrogate_map=payload.get("surrogate_map"), executor=ex)
        xi_v = build_uncertain_sample(
            prob,
            int(payload.get("n_verify", 32)),
            seed=int(payload.get("seed", 101)),
            law=payload.get("law"),
        )
        ver = verify_robust_designs(
            prob,
            np.asarray(payload["x_rob"], dtype=float),
            None if payload.get("x_nom") is None else np.asarray(payload["x_nom"], dtype=float),
            xi_v,
            seed=int(payload.get("seed", 101)),
        )
    except BaseException:
        pool = getattr(ex, "_pool", None)
        if pool is not None:
            pool.terminate()
            pool.join()
            ex._pool = None
        raise
    else:
        ex.close()
    emit({"stage": "done"})
    return ver


class RobustVerifyJob(ProcessJob):
    """Run independent verification of robust vs nominal designs in a child process."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__("ufe_gui.backend_robust._run_robust_verify_job", payload)


# ---------------------------------------------------------------------------------------------------------------------
# Persistence (.json + optional _training.csv, no pickles)
# ---------------------------------------------------------------------------------------------------------------------
def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def save_robust(path_prefix: str, res: RobustRunResult) -> tuple[str, str | None]:
    """Save robust optimisation config/results as ``.json`` (+ ``_training.csv`` if available, no pickles)."""
    base = path_prefix[:-5] if path_prefix.endswith(".json") else path_prefix
    json_path = base + ".json"
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    csv_path: str | None = None
    if res.train_U is not None and res.train_Y is not None:
        csv_path = base + "_training.csv"
        headers = [*res.design_names, *res.uncertain_names, res.objective_name, *res.constraint_names]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(headers[: res.train_U.shape[1] + res.train_Y.shape[1]])
            for u_row, y_row in zip(res.train_U, res.train_Y, strict=True):
                w.writerow([*[float(x) for x in u_row], *[float(y) for y in y_row]])
    doc = {
        "format": ROBUST_FORMAT,
        "method": res.method,
        "config": res.config,
        "config_hash": res.config_hash,
        "design_names": res.design_names,
        "uncertain_names": res.uncertain_names,
        "objective_name": res.objective_name,
        "objective_sense": res.objective_sense,
        "constraint_names": res.constraint_names,
        "x_opt": res.x_opt,
        "objective_risk": res.objective_risk,
        "objective_ci": list(res.objective_ci),
        "constraint_margins": res.constraint_margins,
        "feasible": res.feasible,
        "p_feasible": res.p_feasible,
        "x_nom": res.x_nom,
        "nom_objective_risk": res.nom_objective_risk,
        "nominal_xi": res.nominal_xi,
        "nominal_xi_label": res.nominal_xi_label,
        "n_evals": res.n_evals,
        "history": res.history,
        "wall": res.wall,
        "training_csv": None if csv_path is None else os.path.basename(csv_path),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(doc), f, indent=2)
    return json_path, csv_path


def load_robust(json_path: str) -> dict[str, Any]:
    with open(json_path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("format") != ROBUST_FORMAT:
        raise ValueError(f"{json_path}: unsupported format {doc.get('format')!r}")
    return doc


def run_tradeoff_sweep(prob: RobustProblem, xi: UncertainSample, *, alphas=None, kappas=None) -> list[dict[str, Any]]:
    """Run ``uqkit.robust.tradeoff_sweep`` over alphas or kappas and return plain dicts."""
    if kappas is not None:
        pts = tradeoff_sweep(prob, xi, kappas=list(kappas))
    else:
        pts = tradeoff_sweep(prob, xi, alphas=list(alphas or [0.5, 0.75, 0.9, 0.95]))
    return [{"param": float(p.get("alpha", p.get("kappa", i))), "objective": float(p["result"].objective),
             "x": np.asarray(p["result"].x, dtype=float).tolist()} for i, p in enumerate(pts)]

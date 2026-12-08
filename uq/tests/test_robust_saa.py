"""U6a SAA robust optimisation: known optima, determinism, honesty, failures, roles."""

import numpy as np
import pytest
from scipy.stats import norm

from uqkit.core import Discrete, Normal, Param, ParamSpace, Role, Uniform
from uqkit.exec import SerialExecutor
from uqkit.robust import (
    Constraint,
    CVaR,
    ExceedProb,
    Mean,
    MeanStd,
    Objective,
    Quantile,
    RobustEvaluationError,
    RobustProblem,
    UncertainSample,
    evaluate_risk,
    saa_solve,
    tradeoff_sweep,
)
from uqkit.surrogate import GaussianProcess
from uqkit.testing.functions_u6 import (
    RobustTestModel,
    chance_problem,
    linear_optimum,
    linear_problem,
    linear_risk_constant,
    newsvendor_problem,
)

LINEAR_CASES = [
    (Mean(), linear_risk_constant("mean")),
    (MeanStd(1.0), 1.0),
    (MeanStd(2.0), 2.0),                       # optimum at the kink x = 0
    (Quantile(0.9), linear_risk_constant("quantile", 0.9)),
    (CVaR(0.9), linear_risk_constant("cvar", 0.9)),
    (CVaR(0.95), linear_risk_constant("cvar", 0.95)),
]


def _strip(d):
    """Everything except wall time and run counters (these depend on the cache state)."""
    d = {k: v for k, v in d.items() if k not in ("wall", "n_model_evals", "n_cache_hits")}
    d["history"] = {k: v for k, v in d["history"].items() if k != "n_evals"}
    return d


# ------------------------------------------------------------------------- T2 / T3 / T4
@pytest.mark.parametrize("risk,c", LINEAR_CASES, ids=lambda v: str(getattr(v, "config", v)))
def test_linear_problem_known_optima(risk, c):
    space, f = linear_problem()
    prob = RobustProblem(f, Objective("J", risk), space=space)
    res = saa_solve(prob, UncertainSample.sobol(prob, 256, seed=0))
    assert res.status == "ok" and res.feasible
    assert abs(res.x[0] - linear_optimum(c)) < 0.02


def test_linear_cvar_converges_with_n():
    space, f = linear_problem()
    prob = RobustProblem(f, Objective("J", CVaR(0.9)), space=space)
    res = saa_solve(prob, UncertainSample.sobol(prob, 4096, seed=0))
    assert abs(res.x[0] - linear_optimum(linear_risk_constant("cvar", 0.9))) < 3e-3


@pytest.mark.parametrize("method", ["auto", "cobyla", "de"])
def test_newsvendor_mean_and_cvar(method):
    space, f, exact = newsvendor_problem()
    xi = UncertainSample.sobol(1, 1024, seed=0)
    for risk, x_star in ((Mean(), exact["mean"]), (CVaR(0.9), exact["cvar"](0.9))):
        res = saa_solve(RobustProblem(f, Objective("J", risk), space=space), xi, method=method)
        assert abs(res.x[0] - x_star) < 0.5, (risk, res.x)


def test_chance_constraint_quantile_and_smoothed():
    space, f = chance_problem()
    xi = UncertainSample.sobol(1, 1024, seed=0)
    x_star = norm.ppf(0.95)
    q = RobustProblem(f, Objective("x", Mean()), [Constraint("g", Quantile(0.95), "<=", 0.0)],
                      space=space)
    r = saa_solve(q, xi)
    assert r.method == "cobyla" and r.feasible and abs(r.x[0] - x_star) < 0.02
    s = RobustProblem(f, Objective("x", Mean()),
                      [Constraint("g", ExceedProb(0.0, smoothing=0.05), "<=", 0.05)], space=space)
    r = saa_solve(s, xi)
    assert r.method == "slsqp" and r.feasible and abs(r.x[0] - x_star) < 0.05
    # the same constraint written with ">=" on the negated output
    neg = {"x": lambda T: T[:, 0], "mg": lambda T: T[:, 0] - T[:, 1]}
    q2 = RobustProblem(lambda T: {k: v(T) for k, v in neg.items()}, Objective("x", Mean()),
                       [Constraint("mg", Quantile(0.95), ">=", 0.0)], space=space)
    # risk of -mg = xi - x at level .95 <= 0  <=>  same optimum
    assert abs(saa_solve(q2, xi).x[0] - r.x[0]) < 0.05


def test_maximisation_sense():
    space, f = linear_problem()
    neg = lambda T: {"P": -f(T)["J"]}  # noqa: E731  maximise P = -J
    prob = RobustProblem(neg, Objective("P", CVaR(0.9), sense="max"), space=space)
    res = saa_solve(prob, UncertainSample.sobol(prob, 256, seed=0))
    assert abs(res.x[0] - linear_optimum(linear_risk_constant("cvar", 0.9))) < 0.02


# ------------------------------------------------------------------------------------- T5
def test_crn_determinism_and_cache():
    space, f = linear_problem()
    model = RobustTestModel(space, f, ["J"])
    prob = RobustProblem(model, Objective("J", CVaR(0.9)), record=True)
    xi = UncertainSample.sobol(prob, 64, seed=0)
    r1 = saa_solve(prob, xi, seed=3)
    calls = model.calls
    assert r1.n_model_evals == calls > 0
    assert len(prob.dataset) == calls
    r0a, _, _ = prob.risks(np.array([[0.3], [0.7]]), xi)
    r0b, _, _ = prob.risks(np.array([[0.3], [0.7]]), xi)
    assert np.array_equal(r0a, r0b)
    assert model.calls == calls + 2 * 64      # the second risks() call was served by the cache
    r2 = saa_solve(prob, xi, seed=3)          # same problem object: everything cached
    assert r2.n_model_evals == 0 and model.calls == calls + 2 * 64
    assert _strip(r1.to_dict()) == _strip(r2.to_dict())
    # a fresh problem gives the bit-identical answer
    prob3 = RobustProblem(RobustTestModel(space, f, ["J"]), Objective("J", CVaR(0.9)))
    r3 = saa_solve(prob3, xi, seed=3)
    assert np.array_equal(r3.x, r1.x) and r3.risk == r1.risk
    assert r3.config["hash"] == r1.config["hash"]


def test_executor_matches_serial():
    space, f = linear_problem()
    xi = UncertainSample.sobol(1, 32, seed=0)
    a = RobustProblem(RobustTestModel(space, f, ["J"]), Objective("J", MeanStd(1.0)))
    b = RobustProblem(RobustTestModel(space, f, ["J"]), Objective("J", MeanStd(1.0)),
                      executor=SerialExecutor())
    U = np.array([[0.1], [0.5], [0.9]])
    assert np.array_equal(a.risks(U, xi)[0], b.risks(U, xi)[0])


# ------------------------------------------------------------------------------------- T6
def test_rqmc_interval_covers_analytic_risk():
    space, f = linear_problem()
    prob = RobustProblem(f, Objective("J", CVaR(0.9)), space=space)
    x = 0.5
    truth = (x - 1) ** 2 + linear_risk_constant("cvar", 0.9) * x
    hits = 0
    for s in range(40):
        est = evaluate_risk(prob, [x], UncertainSample.rqmc(prob, 256, R=8, seed=100 + s))
        assert est.method == "rqmc" and est.R == 8 and est.N == 2048
        hits += est.ci[0] <= truth <= est.ci[1]
    assert hits >= 34  # >= 85 % of 40 at a 90 % interval


def test_bootstrap_interval_and_optimism():
    space, f = linear_problem()
    prob = RobustProblem(f, Objective("J", CVaR(0.9)), space=space)
    est = evaluate_risk(prob, [0.5], UncertainSample.mc(prob, 500, seed=1), n_boot=300)
    assert est.method == "bootstrap" and est.ci[0] < est.value < est.ci[1]
    big = UncertainSample.rqmc(prob, 1024, R=4, seed=9)
    opt = []
    for s in range(30):
        res = saa_solve(prob, UncertainSample.mc(prob, 32, seed=s), out_of_sample=big, n_starts=2)
        opt.append(res.optimism)
    assert np.mean(opt) > 0  # in-sample SAA optimum is optimistically biased


# ------------------------------------------------------------------------------------ T10
def test_penalize_steers_away_from_failure_region():
    space, f = linear_problem()
    model = RobustTestModel(space, f, ["J"], fail=lambda t: 0.8 < t[0] < 1.2)
    prob = RobustProblem(model, Objective("J", Mean()))
    res = saa_solve(prob, UncertainSample.sobol(prob, 32, seed=0), method="nelder-mead")
    assert res.status == "ok" and res.n_failed > 0
    assert not 0.8 < res.x[0] < 1.2 and abs(abs(res.x[0] - 1) - 0.2) < 0.02


def test_failure_policies():
    space, f = linear_problem()
    fail = lambda t: t[0] > 1.5 and t[1] > 1.0  # noqa: E731 - partial failure in xi
    xi = UncertainSample.sobol(1, 64, seed=0)
    U = np.array([[(1.8 + 1) / 3]])                # x = 1.8
    pen = RobustProblem(RobustTestModel(space, f, ["J"], fail), Objective("J", Mean()))
    r0, _, nf = pen.risks(U, xi)
    assert np.isinf(r0[0]) and nf[0] > 0
    drop = RobustProblem(RobustTestModel(space, f, ["J"], fail), Objective("J", Mean()),
                         failure="drop")
    r0, _, nf = drop.risks(U, xi)
    assert np.isfinite(r0[0]) and nf[0] > 0
    raising = RobustProblem(RobustTestModel(space, f, ["J"], fail), Objective("J", Mean()),
                            failure="raise")
    with pytest.raises(RobustEvaluationError):
        raising.risks(U, xi)
    with pytest.raises(ValueError):
        RobustProblem(f, Objective("J", Mean()), space=space, failure="ignore")


def test_all_failing_and_infeasible():
    space, f = linear_problem()
    dead = RobustProblem(RobustTestModel(space, f, ["J"], fail=lambda t: True),
                         Objective("J", Mean()))
    assert saa_solve(dead, UncertainSample.sobol(1, 8, seed=0), n_starts=2).status == "failed"
    space, f = chance_problem(x_bounds=(0.0, 1.0))  # P(xi > x) <= .05 impossible for x <= 1
    prob = RobustProblem(f, Objective("x", Mean()), [Constraint("g", Quantile(0.95), "<=", 0)],
                         space=space)
    res = saa_solve(prob, UncertainSample.sobol(1, 256, seed=0))
    assert res.status == "infeasible" and not res.feasible
    assert res.x[0] > 0.99 and res.margins[0] < 0


def test_design_parameter_validation():
    for dist in (Normal(0, 1), Discrete((0.0, 1.0))):
        space = ParamSpace((Param("x", dist, Role.DESIGN),
                            Param("xi", Normal(0, 1), Role.UNCERTAIN)))
        with pytest.raises(ValueError, match="bounded continuous"):
            RobustProblem(lambda T: {"J": T[:, 0]}, Objective("J", Mean()), space=space)


# ------------------------------------------------------------------------------------ T11
def _five_d(nominal_c=None):
    return ParamSpace((
        Param("x1", Uniform(0, 1), Role.DESIGN),
        Param("nu", Uniform(0, 5), Role.NUISANCE, nominal=3.0),
        Param("xi1", Normal(0, 1), Role.UNCERTAIN),
        Param("x2", Uniform(0, 1), Role.DESIGN),
        Param("c", Uniform(0, 1), Role.NUISANCE, nominal=nominal_c),
        Param("xi2", Uniform(-1, 1), Role.UNCERTAIN),
    ))


def test_roles_and_embedding():
    space = _five_d()

    def f(T):
        x1, nu, xi1, x2, c, xi2 = T.T
        return {"J": (x1 - 0.3) ** 2 + (x2 - 0.7) ** 2 + 0.1 * xi1 * x1 + 0 * (nu + c + xi2)}
    model = RobustTestModel(space, f, ["J"])
    with pytest.raises(ValueError, match="neither selected, fixed nor nominal"):
        RobustProblem(model, Objective("J", Mean()))
    prob = RobustProblem(model, Objective("J", Mean()), fixed={"c": 0.25})
    assert prob.design == ["x1", "x2"] and prob.uncertain == ["xi1", "xi2"]
    res = saa_solve(prob, UncertainSample.sobol(prob, 32, seed=0))
    T = np.array(model.thetas)
    assert T.shape[1] == 6
    assert np.all(T[:, 1] == 3.0) and np.all(T[:, 4] == 0.25)
    assert np.all((T[:, 5] >= -1) & (T[:, 5] <= 1))
    np.testing.assert_allclose(res.x, [0.3, 0.7], atol=0.02)
    assert res.x_dict.keys() == {"x1", "x2"}
    with pytest.raises(ValueError, match="both design and uncertain"):
        RobustProblem(model, Objective("J", Mean()), fixed={"c": 0.2},
                      design=["x1"], uncertain=["x1", "xi1"])


# ------------------------------------------------------------------- surrogates and sweeps
class _Quad:
    """Joint-cube toy surrogate ``(u0 - 0.4)^2 + u0 (u1 - 0.5) + 0.3 u0 u1^2``."""

    def predict(self, U):
        u0, u1 = U[:, 0], U[:, 1]
        return (u0 - 0.4) ** 2 + u0 * (u1 - 0.5) + 0.3 * u0 * u1**2

    def gradient(self, U):
        u0, u1 = U[:, 0], U[:, 1]
        return np.column_stack([2 * (u0 - 0.4) + (u1 - 0.5) + 0.3 * u1**2,
                                u0 + 0.6 * u0 * u1])


def _unit_space():
    return ParamSpace((Param("x", Uniform(0, 1), Role.DESIGN),
                       Param("xi", Uniform(0, 1), Role.UNCERTAIN)))


@pytest.mark.parametrize("risk", [Mean(), MeanStd(1.5), CVaR(0.8, smoothing=0.01)],
                         ids=lambda m: m.config()["type"])
def test_analytic_surrogate_gradient_matches_fd(risk):
    prob = RobustProblem({"J": _Quad()}, Objective("J", risk), space=_unit_space())
    xi = UncertainSample.sobol(prob, 128, seed=0)
    ra, ga = prob.risk_gradients([0.37], xi, "analytic")
    rf, gf = prob.risk_gradients([0.37], xi, "fd")
    assert ra[0] == pytest.approx(rf[0], abs=1e-12)
    assert ga[0, 0] == pytest.approx(gf[0, 0], abs=1e-3)


def test_solve_on_gp_surrogate_with_analytic_gradients():
    rng = np.random.default_rng(0)
    U = rng.random((40, 2))
    gp = GaussianProcess(kernel="rbf").fit(U, _Quad().predict(U))
    prob = RobustProblem({"J": gp}, Objective("J", Mean()), space=_unit_space())
    assert prob.has_analytic_gradient()
    res = saa_solve(prob, UncertainSample.sobol(prob, 64, seed=0), method="lbfgsb")
    # E over xi ~ U(0,1): (x-.4)^2 + 0.1 x  ->  x* = 0.35
    assert abs(res.x[0] - 0.35) < 0.02


def test_tradeoff_sweep_meanstd():
    space, f = linear_problem()
    prob = RobustProblem(f, Objective("J", Mean()), space=space)
    kap = [0.0, 0.5, 1.0, 1.5]
    out = tradeoff_sweep(prob, UncertainSample.sobol(prob, 256, seed=0), kappas=kap)
    np.testing.assert_allclose(out["x"][:, 0], [linear_optimum(k) for k in kap], atol=0.02)
    assert np.all(np.diff(out["mean"]) > 0) and np.all(np.diff(out["std"]) < 0)
    with pytest.raises(ValueError):
        tradeoff_sweep(prob, UncertainSample.sobol(prob, 8, seed=0))

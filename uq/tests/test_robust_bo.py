"""U6b piece 4: Bayesian optimisation of a risk (T7, T8)."""

import numpy as np
import pytest
from scipy import stats

from uqkit.core import Param, ParamSpace, Role, Uniform
from uqkit.robust import (
    Constraint,
    CVaR,
    Mean,
    Objective,
    Quantile,
    RobustProblem,
    UncertainSample,
    bayes_opt,
    expected_improvement,
    saa_solve,
)
from uqkit.robust.bo import _log_ei
from uqkit.testing.functions_u3 import branin, rosenbrock
from uqkit.testing.functions_u6 import (
    RobustTestModel,
    chance_problem,
    linear_optimum,
    linear_problem,
    linear_risk_constant,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

SQ = ParamSpace((Param("a", Uniform(0, 1), Role.DESIGN), Param("b", Uniform(0, 1), Role.DESIGN)))


def _det(f):
    return RobustProblem(lambda T: {"J": f(T)}, Objective("J", Mean()), space=SQ)


def test_expected_improvement_formula_and_log_tail():
    rng = np.random.default_rng(0)
    y = rng.normal(0.3, 0.7, 400_000)
    assert expected_improvement(0.3, 0.7, 0.5) == pytest.approx(np.mean(np.maximum(0.5 - y, 0)),
                                                                rel=5e-3)
    assert expected_improvement(1.0, 0.0, 2.0) == 1.0 and expected_improvement(1.0, 0.0, 0.0) == 0
    mu, sd = np.linspace(-1, 3, 9), np.full(9, 0.5)
    np.testing.assert_allclose(_log_ei(mu, sd, 0.0), np.log(expected_improvement(mu, sd, 0.0)),
                               rtol=1e-6)
    z = np.array([-24.9999, -25.0001, -40.0, -80.0])    # EI underflows; log EI must stay finite
    le = _log_ei(-z, np.ones(4), 0.0)
    assert np.all(np.isfinite(le)) and np.all(np.diff(le) < 0)
    # continuous across the direct/asymptotic switch: slope d log h / dz = -z - 2/z + ...
    assert le[0] - le[1] == pytest.approx(2e-4 * 25.08, rel=1e-2)
    assert le[2] == pytest.approx(stats.norm.logpdf(40.0) - 2 * np.log(40.0), abs=3e-3)


def test_t7_branin_within_40_evals():
    hits = [bayes_opt(_det(branin), max_evals=40, seed=s).risk <= 0.41 for s in range(5)]
    assert sum(hits) >= 4


def test_t7_rosenbrock_within_60_evals():
    r = bayes_opt(_det(rosenbrock), max_evals=60, seed=0)
    assert r.risk <= 0.1 and r.n_design_evals == 60 and r.n_model_evals == 60
    assert r.status == "ok" and np.allclose(r.x, SQ.from_unit(r.u_x[None])[0])


def test_t8_crn_matches_saa_optimum_and_true_regret():
    space, f = linear_problem()
    c = linear_risk_constant("cvar", 0.9)
    xs = linear_optimum(c)
    def rho(x):
        return (x - 1) ** 2 + c * abs(x)
    for s in range(3):
        xi = UncertainSample.sobol(1, 64, seed=s)
        saa = saa_solve(RobustProblem(f, Objective("J", CVaR(0.9)), space=space), xi)
        r = bayes_opt(RobustProblem(f, Objective("J", CVaR(0.9)), space=space), xi,
                      max_evals=25, seed=s)
        assert abs(r.x[0] - saa.x[0]) < 0.02
        assert rho(r.x[0]) - rho(xs) < 0.01
        assert r.n_model_evals == 25 * 64


def test_t8_fresh_sampling_regret():
    space, f = linear_problem()
    c = linear_risk_constant("cvar", 0.9)
    def rho(x):
        return (x - 1) ** 2 + c * abs(x)
    xi = UncertainSample.sobol(1, 64, seed=0)
    r = bayes_opt(RobustProblem(f, Objective("J", CVaR(0.9)), space=space), xi, max_evals=25,
                  seed=0, sampling="fresh")
    assert r.config["noise"] == "bootstrap" and np.all(r.history["noise_var"][:, 0] > 0)
    assert rho(r.x[0]) - rho(linear_optimum(c)) < 0.02
    assert r.n_model_evals == 25 * 64          # a fresh sample per design evaluation


def test_t8_constrained_chance():
    space, f = chance_problem()
    def mk():
        return RobustProblem(f, Objective("x", Mean()),
                             [Constraint("g", Quantile(0.95), "<=", 0.0)], space=space)
    xi = UncertainSample.sobol(1, 64, seed=1)
    saa = saa_solve(mk(), xi)
    r = bayes_opt(mk(), xi, max_evals=20, seed=1)
    assert r.status == "ok" and r.feasible and abs(r.x[0] - saa.x[0]) < 1e-2
    rf = bayes_opt(mk(), xi, max_evals=20, seed=1, sampling="fresh")
    assert rf.status == "ok" and abs(rf.x[0] - stats.norm.ppf(0.95)) < 0.06


def test_batch_and_determinism():
    r1 = bayes_opt(_det(branin), max_evals=20, batch=4, seed=3)
    r2 = bayes_opt(_det(branin), max_evals=20, batch=4, seed=3)
    U = r1.history["u_x"]
    assert len(U) == 20 and len(np.unique(np.round(U, 12), axis=0)) == 20
    np.testing.assert_array_equal(U, r2.history["u_x"])
    assert r1.risk == r2.risk and r1.config["hash"] == r2.config["hash"]
    assert np.isnan(r1.history["acq"][:6]).all() and np.isfinite(r1.history["acq"][6:]).any()


def test_infeasible_and_failures():
    space, f = chance_problem(x_bounds=(0.0, 1.0))      # P(xi > x) <= 5 % needs x >= 1.645
    p = RobustProblem(f, Objective("x", Mean()), [Constraint("g", Quantile(0.95), "<=", 0.0)],
                      space=space)
    r = bayes_opt(p, UncertainSample.sobol(1, 32, seed=0), max_evals=10, seed=0)
    assert r.status == "infeasible" and not r.feasible and r.x[0] > 0.8

    def fail(th):
        return th[0] < 0.4 and th[1] < 0.4                # the Branin optimum region (pi, 2.275)
    model = RobustTestModel(SQ, lambda T: {"J": branin(T)}, ["J"], fail=fail)
    r = bayes_opt(RobustProblem(model, Objective("J", Mean()), space=SQ), max_evals=25, seed=0)
    assert r.status == "ok" and np.isfinite(r.risk) and not fail(r.x)
    nf = np.sum(~np.isfinite(r.history["risk"]))
    assert 0 < nf < 8                                     # steered away after a few failures


def test_argument_checks():
    space, f = linear_problem()
    p = RobustProblem(f, Objective("J", CVaR(0.9)), space=space)
    with pytest.raises(ValueError, match="pass xi"):
        bayes_opt(p)
    with pytest.raises(ValueError, match="sampling"):
        bayes_opt(p, UncertainSample.sobol(1, 8), sampling="x")
    with pytest.raises(ValueError, match="columns"):
        bayes_opt(p, UncertainSample.sobol(2, 8))

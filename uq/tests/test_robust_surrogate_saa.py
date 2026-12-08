"""U6b piece 3: surrogate-based SAA with risk-aware infill and input warping (T9)."""

import warnings

import numpy as np
import pytest

from uqkit.core import Dataset, Normal, Param, ParamSpace, Role, TruncNormal, Uniform
from uqkit.robust import (
    Constraint,
    CVaR,
    Mean,
    Objective,
    Quantile,
    RobustProblem,
    UncertainSample,
    WarpedSurrogate,
    saa_solve,
    surrogate_saa,
    warp_mask,
)
from uqkit.surrogate import GaussianProcess
from uqkit.testing.functions_u6 import (
    RobustTestModel,
    chance_problem,
    linear_problem,
    tail_problem,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _strip(d):
    return {k: v for k, v in d.items() if k != "wall"}


def test_linear_cvar_matches_direct_saa_with_few_runs():
    space, f = linear_problem()
    xi = UncertainSample.sobol(1, 256, seed=0)
    direct = saa_solve(RobustProblem(f, Objective("J", CVaR(0.9)), space=space), xi)
    prob = RobustProblem(f, Objective("J", CVaR(0.9)), space=space)
    r = surrogate_saa(prob, xi, initial=16, verify=UncertainSample.sobol(1, 256, seed=5))
    assert r.status == "converged"
    assert abs(r.x[0] - direct.x[0]) < 0.03
    assert r.n_model_evals <= 150 and direct.n_model_evals >= 5000
    assert r.n_verify_runs == 256 and abs(r.z) < 3
    assert r.band[0] <= r.risk <= r.band[1]


def test_tail_problem_low_regret_and_warping_helps():
    space, f = tail_problem()
    xi = UncertainSample.sobol(2, 256, seed=0)
    truth = RobustProblem(f, Objective("J", CVaR(0.9)), space=space)
    ref = saa_solve(truth, xi)
    err = {"auto": [], False: []}
    for s in range(3):
        for warp in err:
            r = surrogate_saa(RobustProblem(f, Objective("J", CVaR(0.9)), space=space), xi,
                              initial=20, warp=warp, seed=s)
            err[warp].append(np.abs(r.x - ref.x).max())
            if warp == "auto":
                regret = truth.risks(r.u_x[None], xi)[0][0] - ref.risk
                assert regret < 0.01 and r.n_model_evals <= 150
    assert np.mean(err["auto"]) < np.mean(err[False])


def test_chance_constrained_problem_converges_at_active_constraint():
    space, f = chance_problem()
    xi = UncertainSample.sobol(1, 256, seed=0)
    mk = lambda: RobustProblem(f, Objective("x", Mean()),  # noqa: E731
                               [Constraint("g", Quantile(0.95), "<=", 0.0)], space=space)
    ref = saa_solve(mk(), xi)
    r = surrogate_saa(mk(), xi, initial=12)
    assert r.status == "converged" and abs(r.x[0] - ref.x[0]) < 0.03
    assert 0.2 < r.p_feasible < 0.95            # active constraint: feasibility is a coin flip


def test_warp_mask_and_warped_gradient():
    space = ParamSpace((Param("x", Uniform(0, 1), Role.DESIGN),
                        Param("a", Normal(0, 1), Role.UNCERTAIN),
                        Param("b", Uniform(-1, 1), Role.UNCERTAIN),
                        Param("c", TruncNormal(0, 1, 0, np.inf), Role.UNCERTAIN),
                        Param("d", TruncNormal(0, 1, -1, 1), Role.UNCERTAIN)))
    prob = RobustProblem(lambda T: {"J": T[:, 0]}, Objective("J", Mean()), space=space)
    assert warp_mask(prob).tolist() == [False, True, False, True, False]
    rng = np.random.default_rng(0)
    U = rng.random((30, 2))
    mask = np.array([False, True])
    ws = WarpedSurrogate(GaussianProcess(), mask)
    ws.surrogate.fit(ws.warp(U), np.sin(3 * U[:, 0]) + ws.warp(U)[:, 1] ** 2)
    P = rng.uniform(0.05, 0.95, (5, 2))
    h = 1e-6
    fd = np.column_stack([(ws.predict(P + h * e) - ws.predict(P - h * e)) / (2 * h)
                          for e in np.eye(2)])
    np.testing.assert_allclose(ws.gradient(P), fd, rtol=1e-4, atol=1e-6)


def test_initial_dataset_reused_without_new_initial_runs():
    space = ParamSpace((Param("x", Uniform(-1, 2), Role.DESIGN),
                        Param("xi", Normal(0, 1), Role.UNCERTAIN),
                        Param("k", Uniform(0, 2), Role.NUISANCE, nominal=1.0)))
    f = lambda T: {"J": (T[:, 0] - 1) ** 2 + T[:, 0] * T[:, 1] * T[:, 2]}  # noqa: E731
    model = RobustTestModel(space, f, ["J"])
    rng = np.random.default_rng(1)
    theta = space.from_unit(rng.random((30, 3)))
    theta[:24, 2] = 1.0                                     # 24 rows at the nominal k
    ds = Dataset(space, ["J"], {})
    ds.append(theta, [model.evaluate(t) for t in theta])
    model.calls = 0
    prob = RobustProblem(model, Objective("J", CVaR(0.9)))
    r = surrogate_saa(prob, UncertainSample.sobol(1, 128, seed=0), initial=ds, n_iter=2)
    assert r.n_initial == 0 and r.config["n_dropped_initial"] == 6
    assert r.n_model_evals == model.calls == r.n_train - 24


def test_failures_budget_determinism_and_validation():
    space, f = linear_problem()
    xi = UncertainSample.sobol(1, 128, seed=0)
    bad = RobustTestModel(space, f, ["J"], fail=lambda t: t[1] < -1.0)   # lower ξ tail fails
    r = surrogate_saa(RobustProblem(bad, Objective("J", CVaR(0.9)), failure="drop"), xi,
                      initial=16, n_iter=2)
    assert np.isnan(r.train_Y).any() and np.isfinite(r.risk)   # failed rows kept, not fitted
    cap = surrogate_saa(RobustProblem(f, Objective("J", CVaR(0.9)), space=space), xi, initial=16,
                        max_runs=20, tol_x=0.0)
    assert cap.status == "budget" and cap.n_model_evals <= 20
    a = surrogate_saa(RobustProblem(f, Objective("J", Mean()), space=space), xi, initial=10,
                      n_iter=2, seed=4)
    b = surrogate_saa(RobustProblem(f, Objective("J", Mean()), space=space), xi, initial=10,
                      n_iter=2, seed=4)
    assert _strip(a.to_dict()) == _strip(b.to_dict())
    gp = GaussianProcess().fit(np.random.default_rng(0).random((8, 2)), np.ones(8))
    with pytest.raises(ValueError, match="true model"):
        surrogate_saa(RobustProblem({"J": gp}, Objective("J", Mean()), space=space), xi)
    with pytest.raises(ValueError, match="single sample"):
        surrogate_saa(RobustProblem(f, Objective("J", Mean()), space=space),
                      UncertainSample.rqmc(1, 8, R=2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert str(a).startswith("SurrogateSAAResult[")

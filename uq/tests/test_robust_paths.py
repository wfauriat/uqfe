"""U6b part 1: GP predictive covariance / posterior paths, and surrogate risk uncertainty."""

import warnings

import numpy as np
import pytest

from uqkit.core import Param, ParamSpace, Role, Uniform
from uqkit.robust import (
    Constraint,
    CVaR,
    Mean,
    Objective,
    Quantile,
    RobustProblem,
    UncertainSample,
    surrogate_risk,
)
from uqkit.surrogate import GaussianProcess
from uqkit.testing.functions_u6 import chance_problem, linear_problem


# ----------------------------------------------------------------------- GP covariance
def test_predict_cov_matches_sklearn_oracle():
    sk = pytest.importorskip("sklearn.gaussian_process")
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern

    rng = np.random.default_rng(0)
    U = rng.random((12, 2))
    y = np.sin(3 * U[:, 0]) + U[:, 1]
    ls, sv, nug = np.array([0.4, 0.7]), 1.3, 1e-6
    gp = GaussianProcess(kernel="matern52", mean="zero", optimize=False, length_scales=ls,
                         signal_variance=sv, nugget=nug).fit(U, y)
    ref = sk.GaussianProcessRegressor(ConstantKernel(sv, "fixed") * Matern(ls, "fixed", nu=2.5),
                                      alpha=nug * sv, optimizer=None).fit(U, y)
    Us = rng.random((7, 2))
    m, c = gp.predict(Us, return_cov=True)
    m2, c2 = ref.predict(Us, return_cov=True)
    np.testing.assert_allclose(m, m2, atol=1e-12)
    np.testing.assert_allclose(c, c2, atol=1e-12)


def test_cov_diagonal_equals_std_and_shapes():
    rng = np.random.default_rng(1)
    U = rng.random((20, 3))
    Y = np.column_stack([np.sin(4 * U[:, 0]), U[:, 1] ** 2 + U[:, 2], 5 * U[:, 0] * U[:, 2]])
    Us = rng.random((9, 3))
    for shared in (True, False):
        gp = GaussianProcess(shared_kernel=shared).fit(U, Y)
        m, c = gp.predict(Us, return_cov=True)
        m2, s = gp.predict(Us, return_std=True)
        assert c.shape == (3, 9, 9)
        np.testing.assert_array_equal(m, m2)
        for j in range(3):
            np.testing.assert_allclose(np.diag(c[j]), s[:, j] ** 2, rtol=1e-10, atol=1e-14)
            np.testing.assert_allclose(c[j], c[j].T)
    gp1 = GaussianProcess(noise_variance="learn").fit(U, Y[:, 0])
    _, c1 = gp1.predict(Us, return_cov=True, include_noise=True)
    _, s1 = gp1.predict(Us, return_std=True, include_noise=True)
    assert c1.shape == (9, 9)
    np.testing.assert_allclose(np.diag(c1), s1**2, rtol=1e-10)
    with pytest.raises(ValueError, match="exclusive"):
        gp1.predict(Us, return_std=True, return_cov=True)


def test_sample_paths_moments_and_determinism():
    rng = np.random.default_rng(2)
    U = rng.random((10, 2))
    gp = GaussianProcess().fit(U, np.cos(5 * U[:, 0]) * U[:, 1])
    Us = rng.random((5, 2))
    m, c = gp.predict(Us, return_cov=True)
    P = gp.sample_paths(Us, 40000, seed=3)
    assert P.shape == (40000, 5)
    np.testing.assert_allclose(P.mean(0), m, atol=4 * np.sqrt(np.diag(c).max() / 40000) + 1e-12)
    np.testing.assert_allclose(np.cov(P.T), c, atol=0.03 * np.diag(c).max())
    np.testing.assert_array_equal(P[:10], gp.sample_paths(Us, 40000, seed=3)[:10])
    gpm = GaussianProcess().fit(U, np.column_stack([U[:, 0], U[:, 1] ** 2]))
    assert gpm.sample_paths(Us, 7).shape == (7, 5, 2)


def test_sample_paths_on_nearly_singular_covariance():
    """N close points on a line (the SAA situation) must still sample without error."""
    rng = np.random.default_rng(4)
    U = rng.random((15, 2))
    gp = GaussianProcess(kernel="rbf").fit(U, U[:, 0] + U[:, 1] ** 2)
    line = np.column_stack([np.full(300, 0.4), np.linspace(0, 1, 300)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P = gp.sample_paths(line, 50, seed=0)
    assert np.all(np.isfinite(P))


# -------------------------------------------------------------------- surrogate risk
def _uniform_linear():
    space = ParamSpace((Param("x", Uniform(-1, 2), Role.DESIGN),
                        Param("xi", Uniform(-3**0.5, 3**0.5), Role.UNCERTAIN)))
    return space, lambda T: {"J": (T[:, 0] - 1) ** 2 + T[:, 0] * T[:, 1]}


def _fit(space, f, n, seed, out="J"):
    U = np.random.default_rng(seed).random((n, 2))
    return GaussianProcess(kernel="matern52", seed=seed).fit(U, f(space.from_unit(U))[out])


def _truth(space, f, risk, x, xi):
    tp = RobustProblem(f, Objective("J", risk), space=space)
    return tp.risks(tp.to_unit_x(x)[None], xi)[0][0]


def test_well_resolved_surrogate_gives_tight_interval_around_truth():
    space, f = _uniform_linear()
    xi = UncertainSample.sobol(1, 128, seed=0)
    gp = _fit(space, f, 60, 0)
    prob = RobustProblem({"J": gp}, Objective("J", CVaR(0.9)), space=space)
    e = surrogate_risk(prob, [0.5], xi, n_paths=200)
    truth = _truth(space, f, CVaR(0.9), [0.5], xi)
    assert abs(e.plugin - truth) < 1e-3 and e.ci[0] <= truth <= e.ci[1]
    assert e.ci[1] - e.ci[0] < 0.01 and e.paths.shape == (200, 1)


@pytest.mark.parametrize("risk", [Mean(), CVaR(0.9)], ids=["mean", "cvar"])
def test_joint_paths_cover_truth_and_beat_independent_draws(risk):
    space, f = _uniform_linear()
    xi = UncertainSample.sobol(1, 128, seed=0)
    truth = _truth(space, f, risk, [0.5], xi)
    hits = {False: 0, True: 0}
    width = {False: [], True: []}
    for s in range(20):
        prob = RobustProblem({"J": _fit(space, f, 12, s)}, Objective("J", risk), space=space)
        for indep in (False, True):
            e = surrogate_risk(prob, [0.5], xi, n_paths=200, seed=s, independent=indep)
            hits[indep] += e.ci[0] <= truth <= e.ci[1]
            width[indep].append(e.ci[1] - e.ci[0])
    assert hits[False] >= 16                                    # >= 80 % at a 90 % level
    assert np.median(width[True]) < 0.6 * np.median(width[False])
    assert hits[True] < hits[False]


def test_constraints_and_feasibility_probability():
    space, f = chance_problem()
    gpx, gpg = _fit(space, f, 25, 0, "x"), _fit(space, f, 25, 0, "g")
    prob = RobustProblem({"x": gpx, "g": gpg}, Objective("x", Mean()),
                         [Constraint("g", Quantile(0.95), "<=", 0.0)], space=space)
    xi = UncertainSample.sobol(1, 128, seed=1)
    hi = surrogate_risk(prob, [3.0], xi, n_paths=100)
    lo = surrogate_risk(prob, [1.0], xi, n_paths=100)
    assert hi.p_feasible > 0.9 and lo.p_feasible < 0.1
    assert hi.constraints_ci.shape == (1, 2) and hi.paths.shape == (100, 2)
    a, b = surrogate_risk(prob, [2.0], xi, seed=5), surrogate_risk(prob, [2.0], xi, seed=5)
    assert a.to_dict() == b.to_dict()


def test_surrogate_risk_validation():
    space, f = linear_problem()
    xi = UncertainSample.sobol(1, 16, seed=0)
    with pytest.raises(ValueError, match="surrogate"):
        surrogate_risk(RobustProblem(f, Objective("J", Mean()), space=space), [0.5], xi)
    prob = RobustProblem({"J": _fit(space, f, 10, 0)}, Objective("J", Mean()), space=space)
    with pytest.raises(ValueError, match="replicated"):
        surrogate_risk(prob, [0.5], UncertainSample.rqmc(1, 8, R=2))

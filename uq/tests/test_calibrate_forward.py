"""U5: noise models, observation operators, forward maps, LogPosterior gradients."""

import numpy as np
import pytest
from scipy import sparse, stats

from uqkit.calibrate import (
    ForwardMap,
    InverseCrimeError,
    LogPosterior,
    NoiseModel,
    ObservationOperator,
    synthetic_data,
)
from uqkit.core import LogNormal, Normal, Param, ParamSpace, Role, Uniform
from uqkit.design import LatinHypercube
from uqkit.surrogate import GaussianProcess, PolynomialChaos
from uqkit.testing import IshigamiModel
from uqkit.testing.functions_u5 import LinearGaussian


def _spd(n, rng):
    M = rng.standard_normal((n, n))
    return M @ M.T + n * np.eye(n)


@pytest.mark.parametrize("kind", ["iid", "diagonal", "full"])
def test_noise_loglik_matches_scipy_and_gradients(kind):
    rng = np.random.default_rng(0)
    n = 5
    if kind == "iid":
        nm, C0 = NoiseModel.iid(0.4, estimate=True), 0.16 * np.eye(n)
    elif kind == "diagonal":
        s = rng.uniform(0.2, 0.9, n)
        nm, C0 = NoiseModel.diagonal(s, estimate=True), np.diag(s**2)
    else:
        C0 = _spd(n, rng) / 10
        nm = NoiseModel.full(C0, estimate=True)
    R = rng.standard_normal((4, n))
    ls = np.array([0.0, 0.3, -0.2, 0.1])
    V = rng.uniform(0.0, 0.5, (4, n))
    for extra in (None, V):
        ll, g_r, g_ls = nm.loglik_grad(R, ls, extra)
        for i in range(4):
            C = np.exp(2 * ls[i]) * C0 + (0 if extra is None else np.diag(extra[i]))
            assert ll[i] == pytest.approx(stats.multivariate_normal(np.zeros(n), C).logpdf(R[i]))
        h = 1e-6
        for i in range(4):
            e = np.zeros(n)
            e[1] = h
            fd = (nm.loglik(R[i] + e, ls[i], None if extra is None else extra[i])
                  - nm.loglik(R[i] - e, ls[i], None if extra is None else extra[i])) / (2 * h)
            assert g_r[i, 1] == pytest.approx(fd[0], rel=1e-5, abs=1e-7)
            fd = (nm.loglik(R[i], ls[i] + h, None if extra is None else extra[i])
                  - nm.loglik(R[i], ls[i] - h, None if extra is None else extra[i])) / (2 * h)
            assert g_ls[i] == pytest.approx(fd[0], rel=1e-5, abs=1e-7)


def test_noise_sample_covariance_and_errors():
    rng = np.random.default_rng(1)
    C0 = _spd(3, rng) / 5
    E = NoiseModel.full(C0).sample(40000, rng)
    assert np.allclose(np.cov(E.T), C0, atol=0.03 * np.abs(C0).max() * 3)
    E = NoiseModel.iid(0.5).sample(20000, rng, n_obs=2, log_scale=np.log(2.0))
    assert np.std(E) == pytest.approx(1.0, rel=0.03)
    with pytest.raises(ValueError):
        NoiseModel.iid(0.5).sample(3, rng)
    with pytest.raises(ValueError):
        NoiseModel.diagonal([0.1, 0.2]).loglik(np.zeros(3))
    with pytest.raises(ValueError):
        NoiseModel.iid(-1.0)


def test_observation_operator_dense_sparse_select():
    rng = np.random.default_rng(2)
    H = rng.standard_normal((3, 7))
    X = rng.standard_normal((4, 7))
    V = rng.uniform(size=(4, 7))
    d, s = ObservationOperator(H), ObservationOperator(sparse.csr_matrix(H))
    assert np.allclose(d.apply(X), X @ H.T) and np.allclose(s.apply(X), X @ H.T)
    assert np.allclose(s.apply_var(V), V @ (H**2).T) and np.allclose(d.apply_var(V), s.apply_var(V))
    sel = ObservationOperator.select([5, 1], 7)
    assert np.allclose(sel.apply(X), X[:, [5, 1]])


def test_forward_model_embeds_nominal_and_selects_outputs():
    m = IshigamiModel()
    space = ParamSpace(tuple(
        Param(p.name, p.dist, Role.CALIBRATE if p.name == "x1" else Role.UNCERTAIN,
              nominal=0.7) for p in m.space.params))
    m.space = space
    fm = ForwardMap(m)
    assert fm.calibrate_space.names == ["x1"]
    th = np.array([[0.3], [-1.0]])
    expect = [m.evaluate(np.array([t, 0.7, 0.7])).scalars["y"] for t in th[:, 0]]
    assert np.allclose(fm(th)[:, 0], expect)
    assert fm(np.array([0.3])).shape == (1,)
    J = fm.jacobian(np.array([0.3]))
    exact = np.cos(0.3) * (1 + 0.1 * 0.7**4)
    assert J.shape == (1, 1) and J[0, 0] == pytest.approx(exact, rel=1e-6)
    # fixed overrides nominal; no nominal and not fixed -> error
    fm2 = ForwardMap(m, fixed={"x2": 0.0, "x3": 0.0})
    assert fm2(np.array([0.3]))[0] == pytest.approx(np.sin(0.3))
    m.space = ParamSpace(tuple(Param(p.name, p.dist, Role.CALIBRATE if p.name == "x1"
                                     else Role.UNCERTAIN) for p in m.space.params))
    with pytest.raises(ValueError):
        ForwardMap(m)(np.array([0.1]))
    with pytest.raises(ValueError):
        ForwardMap(lambda t: t, ParamSpace((Param("a", Normal(0, 1)),)))  # no CALIBRATE param


def _gp_forward(n=40, noise_variance=0.0):
    space = ParamSpace((Param("a", Uniform(-1, 1), Role.CALIBRATE),
                        Param("b", LogNormal(0.0, 0.3), Role.CALIBRATE)))

    def f(t):
        return np.array([np.sin(2 * t[0]) + t[1], t[0] * t[1], t[0] ** 2 - t[1]])
    U = LatinHypercube().generate(space, n, np.random.default_rng(0))
    Y = np.array([f(t) for t in space.from_unit(U)])
    gp = GaussianProcess("rbf", noise_variance=noise_variance).fit(U, Y)
    return space, f, gp


def test_forward_surrogate_jacobian_chain_rule_and_variance():
    space, f, gp = _gp_forward()
    fm = ForwardMap(gp, space)
    th = np.array([0.2, 1.1])
    assert fm.has_variance and fm.has_analytic_jacobian
    assert np.allclose(fm(th), f(th), atol=2e-2)
    mean, var = fm.predict(th[None, :])
    assert var.shape == mean.shape and np.all(var >= 0)
    J = fm.jacobian(th)
    h = 1e-6
    fd = np.column_stack([(fm(th + h * e) - fm(th - h * e)) / (2 * h) for e in np.eye(2)])
    assert np.allclose(J, fd, rtol=1e-4, atol=1e-6)
    # PCE: no predictive variance -> inflation refused
    pce = PolynomialChaos(degree=4).fit(*_pce_data(space, f))
    fmp = ForwardMap(pce, space)
    assert not fmp.has_variance
    with pytest.raises(ValueError):
        LogPosterior(fmp, np.zeros(3), NoiseModel.iid(0.1), surrogate_variance=True)
    # sparse operator on a surrogate: variances propagate with H^2
    H = sparse.csr_matrix(np.array([[1.0, 2.0, 0.0], [0.0, 0.0, -1.0]]))
    fmo = ForwardMap(gp, space, operator=H)
    m2, v2 = fmo.predict(th[None, :])
    assert np.allclose(v2, var @ (H.toarray() ** 2).T) and np.allclose(m2, mean @ H.T.toarray())


def _pce_data(space, f):
    U = LatinHypercube().generate(space, 60, np.random.default_rng(1))
    return U, np.array([f(t) for t in space.from_unit(U)])


@pytest.mark.parametrize("estimate", [False, True])
def test_logposterior_gradient_matches_finite_differences(estimate):
    space = ParamSpace((Param("a", Uniform(-1, 1), Role.CALIBRATE),
                        Param("b", LogNormal(0.0, 0.3), Role.CALIBRATE),
                        Param("c", Normal(0.5, 0.4), Role.CALIBRATE)))

    def f(t):
        return np.array([np.sin(2 * t[0]) + t[1] * t[2], t[0] * t[1], t[0] ** 2 - t[2]])

    def jac(t):
        return np.array([[2 * np.cos(2 * t[0]), t[2], t[1]], [t[1], t[0], 0.0],
                         [2 * t[0], 0.0, -1.0]])
    rng = np.random.default_rng(3)
    y = f(np.array([0.2, 1.0, 0.6])) + 0.05 * rng.standard_normal(3)
    for noise in (NoiseModel.iid(0.05, estimate=estimate),
                  NoiseModel.full(0.0025 * (np.eye(3) + 0.3), estimate=estimate)):
        lp = LogPosterior(ForwardMap(f, space, jacobian=jac), y, noise)
        assert lp.has_analytic_grad
        Z = rng.standard_normal((5, lp.dim)) * 0.7
        G = lp.grad_z(Z)
        h = 1e-6
        for j in range(lp.dim):
            e = np.zeros(lp.dim)
            e[j] = h
            fd = (lp.logpdf_z(Z + e) - lp.logpdf_z(Z - e)) / (2 * h)
            assert np.allclose(G[:, j], fd, rtol=1e-5, atol=1e-5 * (1 + np.abs(fd).max()))


def test_logposterior_gradient_gp_surrogate_and_variance_fallback():
    space, f, gp = _gp_forward()
    fm = ForwardMap(gp, space)
    y = f(np.array([0.1, 1.0])) + 0.02
    rng = np.random.default_rng(4)
    Z = rng.standard_normal((3, 2)) * 0.5
    for infl in (False, True):
        lp = LogPosterior(fm, y, NoiseModel.iid(0.05), surrogate_variance=infl)
        assert lp.has_analytic_grad is (not infl)
        G, h = lp.grad_z(Z), 1e-6
        for j in range(2):
            e = np.zeros(2)
            e[j] = h
            fd = (lp.logpdf_z(Z + e) - lp.logpdf_z(Z - e)) / (2 * h)
            assert np.allclose(G[:, j], fd, rtol=1e-4, atol=1e-4 * (1 + np.abs(fd).max()))


def test_z_transform_prior_is_standard_normal_and_roundtrip():
    space = ParamSpace((Param("a", Uniform(2, 5), Role.CALIBRATE),
                        Param("b", LogNormal(0.2, 0.3), Role.CALIBRATE),
                        Param("c", Normal(1.0, 2.0), Role.CALIBRATE)))
    lg = ForwardMap(lambda t: t, space)
    lp = LogPosterior(lg, np.zeros(3), NoiseModel.iid(1.0), surrogate_variance=False)
    Z = np.random.default_rng(0).standard_normal((20000, 3))
    T = lp.theta_of_z(Z)
    assert np.allclose(lp.z_of_theta(T), Z, atol=1e-8)
    # z-space prior transforms to the stated marginals (KS test)
    assert stats.kstest(T[:, 0], stats.uniform(2, 3).cdf).pvalue > 1e-3
    assert stats.kstest(np.log(T[:, 1]), stats.norm(0.2, 0.3).cdf).pvalue > 1e-3
    # physical density of the prior-only log density is consistent with the z-density
    P = T[:5]
    assert np.allclose(lp.logpdf(P) - lp.loglik_z(lp.z_of_theta(P)), space.logpdf(P))


def test_synthetic_data_inverse_crime_guard():
    lg = LinearGaussian(np.eye(2), [0, 0], [1, 1])
    fm = ForwardMap(lg.forward_fn(), lg.space)
    rng = np.random.default_rng(0)
    other = ForwardMap(lambda t: t + 0.01, lg.space)
    y, clean = synthetic_data(other, np.array([0.3, 0.2]), NoiseModel.iid(0.1), rng,
                              inversion=fm)
    assert np.allclose(clean, [0.31, 0.21]) and y.shape == (2,)
    with pytest.raises(InverseCrimeError):
        synthetic_data(fm, np.array([0.3, 0.2]), NoiseModel.iid(0.1), rng, inversion=fm)

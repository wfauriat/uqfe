import warnings

import numpy as np
import pytest

from uqkit.core import Status
from uqkit.design import SaltelliMatrices
from uqkit.exec import SerialExecutor, Study
from uqkit.sensitivity import (
    SobolResult,
    active_subspace,
    hsic,
    morris,
    pce_sobol,
    sobol,
    sobol_convergence,
    sobol_from_dataset,
    sobol_from_samples,
)
from uqkit.sensitivity.sobol import _space
from uqkit.surrogate import GaussianProcess, PolynomialChaos
from uqkit.testing import FlakyModel, IshigamiModel, ishigami_exact
from uqkit.testing.functions_u3 import ishigami_unit, ishigami_unit_exact, sobol_g, sobol_g_exact
from uqkit.testing.functions_u4 import (
    LinearGaussianModel,
    morris_test_function,
    ridge,
    ridge_direction,
    ridge_gradient,
)

N = 2**13  # Sobol/Saltelli base size used for the accuracy tests (5 * 8192 = 40960 runs)
TOL = 0.03  # absolute tolerance on indices at this N (bootstrap std is ~0.01)


# ------------------------------------------------------------------------------------ Sobol
def test_sobol_ishigami_within_ci_and_tolerance():
    ex = ishigami_unit_exact()
    r = sobol(ishigami_unit, 3, N, np.random.default_rng(0), n_boot=200)
    assert isinstance(r, SobolResult) and r.N == N and r.n_eval == 5 * N
    np.testing.assert_allclose(r.S1, ex["S1"], atol=TOL)
    np.testing.assert_allclose(r.ST, ex["ST"], atol=TOL)
    # exact values inside the (slightly widened: 6 comparisons) bootstrap interval
    for est, ci, tru in ((r.S1, r.S1_ci, ex["S1"]), (r.ST, r.ST_ci, ex["ST"])):
        half = 0.5 * (ci[1] - ci[0])
        assert np.all(np.abs(est - tru) <= 1.6 * half + 1e-3)
    assert r.ranking("ST")[0] == "x0"


def test_sobol_jansen_and_second_order():
    ex = ishigami_unit_exact()
    r = sobol(ishigami_unit, 3, 2**12, np.random.default_rng(1), second_order=True,
              estimator="jansen", n_boot=50)
    np.testing.assert_allclose(r.S1, ex["S1"], atol=0.04)
    np.testing.assert_allclose(r.ST, ex["ST"], atol=0.04)
    s13 = ex["ST"][0] - ex["S1"][0]  # only interaction is x1-x3
    assert abs(r.S2[0, 2] - s13) < 0.05 and r.S2[0, 2] == r.S2[2, 0]
    assert abs(r.S2[0, 1]) < 0.05 and abs(r.S2[1, 2]) < 0.05
    assert r.S2_ci.shape == (2, 3, 3)


def test_sobol_g_function():
    a = (0.0, 1.0, 4.5, 9.0, 99.0)
    ex = sobol_g_exact(a)
    r = sobol(sobol_g, 5, N, np.random.default_rng(2), n_boot=0)
    np.testing.assert_allclose(r.S1, ex["S1"], atol=TOL)
    np.testing.assert_allclose(r.ST, ex["ST"], atol=TOL)
    assert r.S1_ci is None


def test_pce_analytic_route():
    ex = ishigami_unit_exact()
    U = np.random.default_rng(3).random((600, 3))
    r = pce_sobol(U, ishigami_unit(U), degree=12)
    np.testing.assert_allclose(r.S1, ex["S1"], atol=0.02)
    np.testing.assert_allclose(r.ST, ex["ST"], atol=0.03)
    g = sobol_g_exact()
    Ug = np.random.default_rng(4).random((400, 5))
    rg = pce_sobol(Ug, sobol_g(Ug), degree=6, method="lars")
    np.testing.assert_allclose(rg.S1, g["S1"], atol=0.05)
    assert r.estimator == "pce" and r.S1_ci is None


def test_pce_from_dataset_and_model_route(tmp_path):
    # Model route (physical inputs) + dataset route share the same unit-cube indices
    model = IshigamiModel()
    ds = Study(model, SaltelliMatrices(), tmp_path / "s", seed=0).run(SerialExecutor(), 5 * 256)
    r = sobol_from_dataset(ds, "y", n_boot=20)
    np.testing.assert_allclose(r.S2 if r.S2 is not None else 0, 0)
    assert r.names == ("x1", "x2", "x3") and r.N == 256
    np.testing.assert_allclose(r.ST, ishigami_exact()["ST"], atol=0.15)
    rp = pce_sobol(ds, output="y", degree=10)
    assert rp.names == ("x1", "x2", "x3")
    np.testing.assert_allclose(rp.S1, ishigami_exact()["S1"], atol=0.05)


def test_sobol_vector_output_and_nonuniform_inputs():
    # two outputs: second one is S = (1,0,0,..) => one index per output
    def f(U):
        return np.column_stack([ishigami_unit(U), U[:, 0]])

    r = sobol(f, 3, 2**11, np.random.default_rng(5), n_boot=20)
    assert r.S1.shape == (3, 2) and r.S1_ci.shape == (2, 3, 2)
    np.testing.assert_allclose(r.S1[:, 1], [1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(r.ST[:, 1], [1, 0, 0], atol=1e-9)
    # non-uniform (Normal) inputs through the unit-cube coordinate: y = x1 + 2 x2
    m = sobol(LinearGaussianModel(), None, 2**11, np.random.default_rng(6), n_boot=0)
    np.testing.assert_allclose(m.S1, [0.2, 0.8, 0.0], atol=0.03)
    np.testing.assert_allclose(m.ST, [0.2, 0.8, 0.0], atol=0.03)
    assert m.names == ("x1", "x2", "x3")


def test_sobol_convergence_nested_subsets():
    c = sobol_convergence(ishigami_unit, 3, 2**12, np.random.default_rng(7), n_steps=5,
                          N_min=64, n_boot=30)
    assert list(c.N) == sorted(c.N) and c.N[-1] == 2**12 and len(c.N) == 5
    assert c.S1.shape == (5, 3) and c.ST_ci.shape == (5, 2, 3)
    ex = ishigami_unit_exact()["ST"]
    err = np.abs(c.ST - ex).max(1)
    assert err[-1] < 0.05 and err[-1] < err[0]
    assert c.to_dict()["results"][0]["N"] == 64


def test_from_samples_reuses_evaluations():
    d, n = 3, 1024
    U = SaltelliMatrices().generate(_space(d, None), n * 5, np.random.default_rng(0))
    Y = ishigami_unit(U)
    a = sobol_from_samples(Y, d, n_boot=10, rng=np.random.default_rng(1))
    b = sobol_from_samples(Y, d, n_boot=10, rng=np.random.default_rng(1))
    np.testing.assert_array_equal(a.S1, b.S1)  # reproducible, incl. bootstrap CIs
    np.testing.assert_array_equal(a.S1_ci, b.S1_ci)
    c = sobol_from_samples(Y, d, n_boot=10, rng=np.random.default_rng(2))
    assert not np.array_equal(a.S1_ci, c.S1_ci) and np.array_equal(a.S1, c.S1)
    with pytest.raises(ValueError):
        sobol_from_samples(Y[:-1], d)


def test_bootstrap_reproducible_with_seed():
    r1 = sobol(ishigami_unit, 3, 256, np.random.default_rng(11), n_boot=40)
    r2 = sobol(ishigami_unit, 3, 256, np.random.default_rng(11), n_boot=40)
    np.testing.assert_array_equal(r1.S1_ci, r2.S1_ci)
    np.testing.assert_array_equal(r1.ST_std, r2.ST_std)
    d = r1.to_dict()
    assert d["S1"] == r1.S1.tolist() and d["estimator"] == "saltelli"


def test_sobol_failures_nan_excluded_and_reported():
    model = FlakyModel(IshigamiModel(), p=0.05, mode="nan", seed=1)
    r = sobol(model, None, 2**11, np.random.default_rng(0), n_boot=20, output="y")
    assert r.n_failed > 0 and r.N_dropped > 0 and r.N == 2**11 - r.N_dropped
    assert np.all(np.isfinite(r.S1))
    np.testing.assert_allclose(r.ST, ishigami_exact()["ST"], atol=0.1)
    # status failures and raising models are handled the same way
    for mode in ("status", "raise"):
        fm = FlakyModel(IshigamiModel(), p=0.05, mode=mode, seed=2)
        rr = sobol(fm, None, 512, np.random.default_rng(0), n_boot=0, output="y")
        assert rr.n_failed > 0


def test_sobol_dataset_with_failed_rows(tmp_path):
    model = FlakyModel(IshigamiModel(), p=0.05, mode="status", seed=3)
    ds = Study(model, SaltelliMatrices(), tmp_path / "s", seed=0).run(SerialExecutor(), 5 * 256)
    assert (ds.status != Status.OK).any()
    r = sobol_from_dataset(ds, "y", n_boot=10)
    assert r.n_failed == int((~ds.valid()).sum()) and np.all(np.isfinite(r.ST))


def test_constant_output_gives_zero_indices_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = sobol(lambda U: np.full(len(U), 0.1), 4, 64, np.random.default_rng(0), n_boot=10,
                  second_order=True)
        assert np.all(r.S1 == 0) and np.all(r.ST == 0) and np.all(r.S2 == 0)
        assert np.all(np.isfinite(r.S1_ci))
        # one constant and one varying output
        r2 = sobol(lambda U: np.column_stack([np.ones(len(U)), U[:, 0]]), 2, 64,
                   np.random.default_rng(0), n_boot=5)
        np.testing.assert_allclose(r2.S1[:, 0], 0)
        np.testing.assert_allclose(r2.S1[:, 1], [1, 0], atol=0.05)
        h = hsic(np.random.default_rng(0).random((30, 2)), np.ones(30), n_perm=10)
        assert np.all(h.hsic == 0) and np.all(h.p_value == 1)


def test_surrogate_adapter():
    U = np.random.default_rng(0).random((500, 3))
    gp = GaussianProcess().fit(U[:200], ishigami_unit(U[:200]))
    r = sobol(gp, 3, 2**11, np.random.default_rng(0), n_boot=0)
    np.testing.assert_allclose(r.S1, ishigami_unit_exact()["S1"], atol=0.15)
    pce = PolynomialChaos(10).fit(U, ishigami_unit(U))
    r2 = sobol(pce, 3, 2**11, np.random.default_rng(0), n_boot=0)
    np.testing.assert_allclose(r2.ST, ishigami_unit_exact()["ST"], atol=0.06)


# ------------------------------------------------------------------------------------ Morris
def test_morris_ranking_sigma_and_linear_mu_star():
    r = morris(morris_test_function, 5, 40, np.random.default_rng(0), levels=4)
    order = r.ranking()
    assert order[0] == "x0" and order[-1] == "x4" and order[-2] == "x1"
    assert set(order[1:3]) == {"x2", "x3"}
    assert r.n_eval == 40 * 6 and r.ee.shape == (40, 5, )
    # interacting variables have large sigma, linear ones (and the inert one) ~ 0
    assert np.all(r.sigma[[2, 3]] > 1.0) and np.all(r.sigma[[0, 1, 4]] < 1e-9)
    assert set(np.argsort(-r.sigma)[:2]) == {2, 3}
    assert r.nonlinearity[2] > 0.3 and r.nonlinearity[0] < 1e-9
    assert r.mu_star_ci.shape == (2, 5)
    # linear function: mu* = |coefficient| * range (physical coordinates theta = lo + range u)
    coef, rng_ = np.array([2.0, -3.0, 0.5]), np.array([1.0, 4.0, 10.0])
    lin = morris(lambda U: U @ (coef * rng_), 3, 10, np.random.default_rng(1))
    np.testing.assert_allclose(lin.mu_star, np.abs(coef) * rng_, rtol=1e-10)
    np.testing.assert_allclose(lin.mu, coef * rng_, rtol=1e-10)


def test_morris_model_with_failures():
    model = FlakyModel(IshigamiModel(), p=0.1, mode="nan", seed=4)
    r = morris(model, None, 30, np.random.default_rng(0), output="y")
    assert r.n_failed > 0 and np.all(np.isfinite(r.mu_star))
    assert r.names == ("x1", "x2", "x3")


# ------------------------------------------------------------------------------------- HSIC
@pytest.mark.parametrize("estimator", ["biased", "unbiased"])
def test_hsic_detects_nonlinear_zero_correlation(estimator):
    rng = np.random.default_rng(0)
    U = rng.random((300, 3))
    y = (2 * U[:, 0] - 1) ** 2 + 0.05 * rng.standard_normal(300)  # u2, u3 inert
    assert abs(np.corrcoef(U[:, 0], y)[0, 1]) < 0.15  # no linear correlation
    r = hsic(U, y, n_perm=199, rng=np.random.default_rng(1), estimator=estimator)
    assert r.p_value[0] <= 0.01
    assert r.p_value[1] > 0.05 and r.p_value[2] > 0.05
    assert r.ranking()[0] == "x0" and r.normalised[0] > 5 * r.normalised[1:].max()
    assert np.array_equal(r.significant(), [True, False, False])
    r2 = hsic(U, y, n_perm=199, rng=np.random.default_rng(1), estimator=estimator)
    np.testing.assert_array_equal(r.p_value, r2.p_value)


def test_hsic_unbiased_vs_bruteforce_and_vector_output():
    rng = np.random.default_rng(2)
    x, y = rng.random(40), rng.random(40)
    from uqkit.sensitivity.hsic import _gram

    K, L = _gram(x), _gram(y)
    n = 40
    Kt, Lt = K - np.diag(np.diag(K)), L - np.diag(np.diag(L))
    one = np.ones(n)
    ref = (np.trace(Kt @ Lt) + one @ Kt @ one * (one @ Lt @ one) / ((n - 1) * (n - 2))
           - 2 * one @ Kt @ Lt @ one / (n - 2)) / (n * (n - 3))
    r = hsic(x[:, None], y, n_perm=0, estimator="unbiased")
    np.testing.assert_allclose(r.hsic[0], ref, rtol=1e-10)
    Hc = np.eye(n) - 1.0 / n
    rb = hsic(x[:, None], y, n_perm=0)
    np.testing.assert_allclose(rb.hsic[0], np.trace(K @ Hc @ L @ Hc) / n**2, rtol=1e-10)
    rv = hsic(rng.random((40, 2)), np.column_stack([y, x]), n_perm=5)
    assert rv.hsic.shape == (2, 2)


def test_hsic_drops_nan_rows():
    rng = np.random.default_rng(3)
    U = rng.random((100, 2))
    y = U[:, 0].copy()
    y[:7] = np.nan
    r = hsic(U, y, n_perm=19)
    assert r.n_failed == 7 and r.n == 93


# ----------------------------------------------------------------------- active subspaces
def test_active_subspace_recovers_ridge_direction_analytic_and_fd():
    d = 6
    a = ridge_direction(d)
    U = np.random.default_rng(0).random((400, d))
    for res in (active_subspace(ridge_gradient(U), n_boot=50, rng=np.random.default_rng(1)),
                active_subspace(ridge, n=400, d=d, rng=np.random.default_rng(0), n_boot=50)):
        w1 = res.eigenvectors[:, 0]
        assert abs(w1 @ a) > 0.9999  # angle < ~0.8 degree
        assert res.eigenvalues[0] > 1e8 * res.eigenvalues[1] or res.eigenvalues[1] < 1e-8
        assert res.suggested_dimension() == 1 and res.k == 1
        assert res.spectral_gaps()[0] > 6
        assert res.eigenvalues_ci.shape == (2, d)
        assert np.all(res.eigenvalues_ci[0] <= res.eigenvalues + 1e-12)
        assert res.subspace_error < 1e-3
        np.testing.assert_allclose(res.activity_scores(1), res.eigenvalues[0] * w1**2)
        assert res.project(U[:3]).shape == (3, 1)


def test_active_subspace_surrogate_gradient_and_two_dim_gap():
    d = 5
    rng = np.random.default_rng(1)
    U = rng.random((150, d))
    gp = GaussianProcess().fit(U, ridge(U) if d == 6 else np.sin(2 * (2 * U[:, 0] - 1)
                                                                 + (2 * U[:, 1] - 1)))
    res = active_subspace(gp, n=200, d=d, rng=np.random.default_rng(2), n_boot=20)
    w = np.array([2.0, 1.0, 0, 0, 0]) / np.sqrt(5)
    assert abs(res.eigenvectors[:, 0] @ w) > 0.98 and res.suggested_dimension() == 1
    # 2D active subspace: gap after the second eigenvalue
    f2 = lambda V: np.sin(3 * V[:, 0] + V[:, 1]) + np.cos(2 * V[:, 2] - V[:, 3])  # noqa: E731
    r2 = active_subspace(f2, n=300, d=5, rng=np.random.default_rng(3), n_boot=0)
    assert r2.suggested_dimension() == 2 and r2.eigenvalues_ci is None


def test_active_subspace_nonfinite_gradients_dropped():
    G = np.random.default_rng(0).standard_normal((50, 3))
    G[:4, 1] = np.nan
    r = active_subspace(G, n_boot=0)
    assert r.n == 46 and r.n_failed == 4 and np.all(np.isfinite(r.eigenvalues))
    assert r.to_dict()["n"] == 46

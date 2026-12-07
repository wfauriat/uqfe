import numpy as np
import pytest
from scipy.stats import qmc

from uqkit.surrogate import GaussianProcess, KernelRidge, SklearnSurrogate
from uqkit.testing.functions_u3 import branin


def _data(n=30, d=3, seed=0):
    U = qmc.LatinHypercube(d, seed=seed).random(n)
    return U, np.sin(5 * U[:, 0]) + U[:, 1] ** 2


@pytest.mark.parametrize("kernel", ["rbf", "matern32", "matern52"])
def test_gp_reproduces_training_data_noise_free(kernel):
    U, y = _data(25, 2)
    gp = GaussianProcess(kernel, n_restarts=2).fit(U, y)
    np.testing.assert_allclose(gp.predict(U), y, atol=1e-3)  # nugget 1e-8 * sf2 acts as tiny noise
    # at the training points the latent std is ~ 0
    _, sd = gp.predict(U, return_std=True)
    assert sd.max() < 1e-2


@pytest.mark.parametrize("kernel", ["rbf", "matern32", "matern52"])
@pytest.mark.parametrize("noise", [0.0, 0.05])
@pytest.mark.parametrize("mean", ["constant", "zero", 0.7])
def test_closed_form_loo_equals_brute_force_fixed_hyperparameters(kernel, noise, mean):
    U, y = _data(18, 3, seed=1)
    hyp = dict(optimize=False, length_scales=[0.6, 0.9, 2.0], signal_variance=1.3,
               noise_variance=noise)
    # constant mean = training mean would change in refits; use a fixed float for that case
    mean_fit = float(np.mean(y)) if mean == "constant" else mean
    gp = GaussianProcess(kernel, mean=mean_fit, **hyp).fit(U, y, noise=np.full(18, 0.01))
    mu_cf, var_cf = gp.loo_predict()
    res = gp.loo_residuals()
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        g = GaussianProcess(kernel, mean=mean_fit, **hyp).fit(U[keep], y[keep],
                                                              noise=np.full(17, 0.01))
        m, s = g.predict(U[i:i + 1], return_std=True, include_noise=True)
        assert mu_cf[i] == pytest.approx(m[0], abs=1e-8)
        assert res[i] == pytest.approx(y[i] - m[0], abs=1e-8)
        # variance of y_i: latent + noise of the left-out point (sn2 + heteroscedastic 0.01)
        assert var_cf[i] == pytest.approx(s[0] ** 2 + 0.01, rel=1e-6, abs=1e-8)


def test_ard_detects_irrelevant_input():
    rng = np.random.default_rng(3)
    U = rng.random((60, 3))
    y = np.sin(6 * U[:, 0]) + np.sin(4 * U[:, 1])
    gp = GaussianProcess("rbf", noise_variance="learn", n_restarts=4).fit(U, y)
    ls = gp.length_scales_
    assert ls[2] > 10 * ls[0] and ls[2] > 10 * ls[1]


@pytest.mark.parametrize("kernel", ["rbf", "matern32", "matern52"])
def test_gradient_matches_finite_differences(kernel):
    U, y = _data(20, 3, seed=2)
    Y = np.column_stack([y, np.cos(3 * U[:, 2])])
    gp = GaussianProcess(kernel, optimize=False, length_scales=[0.7, 1.0, 0.8],
                         signal_variance=1.0, noise_variance=1e-4).fit(U, Y)
    T = np.random.default_rng(5).random((6, 3)) * 0.8 + 0.1
    g = gp.gradient(T)
    assert g.shape == (6, 2, 3)
    h = 1e-6
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        fd = (gp.predict(T + e) - gp.predict(T - e)) / (2 * h)
        np.testing.assert_allclose(g[:, :, k], fd, rtol=1e-5, atol=1e-7)
    gp1 = GaussianProcess(kernel, optimize=False, length_scales=0.7, signal_variance=1.0).fit(U, y)
    assert gp1.gradient(T).shape == (6, 3)


@pytest.mark.parametrize("kernel", ["rbf", "matern32", "matern52"])
@pytest.mark.parametrize("learn", [False, True])
def test_lml_gradient_matches_finite_differences(kernel, learn):
    U, y = _data(20, 3, seed=4)
    Y = np.column_stack([y, y**2])
    gp = GaussianProcess(kernel, noise_variance="learn" if learn else 0.01, optimize=False,
                         length_scales=[0.5, 0.8, 1.2], signal_variance=1.1)
    gp.fit(U, Y, noise=np.full(20, 1e-3))
    th = np.log(np.r_[[0.5, 0.8, 1.2], 1.1, 0.02] if learn else np.r_[[0.5, 0.8, 1.2], 1.1])
    v, g = gp.log_marginal_likelihood(th, return_grad=True)
    fd = np.empty_like(th)
    for i in range(len(th)):
        e = np.zeros_like(th)
        e[i] = 1e-6
        fd[i] = (gp.log_marginal_likelihood(th + e) - gp.log_marginal_likelihood(th - e)) / 2e-6
    np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-6)
    assert v == gp.log_marginal_likelihood(th)


def test_predictive_intervals_calibrated_on_gp_draws():
    """Hyperparameters are estimated from 40 points, so single draws scatter by ~0.1 in
    coverage; the average over 6 independent GP draws must be within 0.06 of nominal and each
    draw within 0.2."""
    levels = ((0.68, 1.0), (0.9, 1.645), (0.95, 1.96))
    cov = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        n_tr, n_te = 40, 300
        X = rng.random((n_tr + n_te, 2))
        ls, s2, sn2 = np.array([0.4, 0.6]), 1.5, 0.05
        r2 = (((X[:, None] - X[None]) / ls) ** 2).sum(-1)
        K = s2 * np.exp(-0.5 * r2) + 1e-8 * np.eye(len(X))
        f = np.linalg.cholesky(K) @ rng.standard_normal(len(X))
        y = f + np.sqrt(sn2) * rng.standard_normal(len(X))
        gp = GaussianProcess("rbf", noise_variance="learn", n_restarts=3).fit(X[:n_tr], y[:n_tr])
        mu, sd = gp.predict(X[n_tr:], return_std=True, include_noise=True)
        z = np.abs((y[n_tr:] - mu) / sd)
        cov.append([np.mean(z < zc) for _, zc in levels])
    cov = np.array(cov)
    nominal = np.array([lv for lv, _ in levels])
    assert np.all(np.abs(cov.mean(0) - nominal) < 0.06)
    assert np.all(np.abs(cov - nominal) < 0.2)


def test_multi_output_shared_vs_independent():
    U, y = _data(30, 2, seed=6)
    Y = np.column_stack([y, 2 * y + 0.1])
    sh = GaussianProcess("matern52", shared_kernel=True).fit(U, Y)
    ind = GaussianProcess("matern52", shared_kernel=False).fit(U, Y)
    T = np.random.default_rng(0).random((50, 2))
    truth = np.sin(5 * T[:, 0]) + T[:, 1] ** 2
    for g in (sh, ind):
        p, s = g.predict(T, return_std=True)
        assert p.shape == s.shape == (50, 2)
        np.testing.assert_allclose(p[:, 0], truth, atol=0.15)
    assert ind.length_scales_.shape == (2, 2) and sh.length_scales_.shape == (2,)
    assert ind.loo_residuals().shape == (30, 2)


def test_heteroscedastic_noise_downweights_noisy_points():
    U = np.linspace(0, 1, 21)[:, None]
    y = np.sin(4 * U[:, 0])
    y[10] += 3.0
    noise = np.zeros(21)
    noise[10] = 9.0
    kw = dict(optimize=False, length_scales=0.3, signal_variance=1.0)
    bad = GaussianProcess("rbf", **kw).fit(U, y)
    good = GaussianProcess("rbf", **kw).fit(U, y, noise=noise)
    assert abs(good.predict(U[10:11])[0] - np.sin(4 * U[10, 0])) < 0.4
    assert abs(bad.predict(U[10:11])[0] - np.sin(4 * U[10, 0])) > 1.0


def test_duplicated_points_noise_free_do_not_crash():
    U, y = _data(12, 2)
    U2, y2 = np.vstack([U, U[:4]]), np.r_[y, y[:4]]
    gp = GaussianProcess("rbf", n_restarts=1).fit(U2, y2)
    assert np.all(np.isfinite(gp.predict(U))) and np.all(np.isfinite(gp.loo_residuals()))
    np.testing.assert_allclose(gp.predict(U), y, atol=1e-3)
    gp = GaussianProcess("matern52", optimize=False, length_scales=0.5,
                         signal_variance=1.0).fit(U2, y2)
    assert np.all(np.isfinite(gp.predict(U, return_std=True)[1]))


def test_nan_and_shape_errors():
    U, y = _data(10, 2)
    bad = U.copy()
    bad[3, 1] = np.nan
    for model in (GaussianProcess(), KernelRidge()):
        with pytest.raises(ValueError, match="NaN"):
            model.fit(bad, y)
        with pytest.raises(ValueError, match="NaN"):
            model.fit(U, np.where(np.arange(10) == 2, np.nan, y))
    gp = GaussianProcess(n_restarts=0).fit(U, y)
    with pytest.raises(ValueError, match="NaN"):
        gp.predict(bad)
    with pytest.raises(ValueError, match="columns"):
        gp.predict(np.zeros((3, 5)))
    with pytest.raises(ValueError, match="noise"):
        GaussianProcess().fit(U, y, noise=-np.ones(10))
    with pytest.raises(ValueError):
        GaussianProcess(kernel="foo")


def test_baselines_competitive_on_smooth_function():
    rng = np.random.default_rng(0)
    U, T = qmc.Sobol(2, seed=0).random(64), rng.random((400, 2))
    y, yt = branin(U), branin(T)
    sd = yt.std()
    gp = GaussianProcess("matern52", n_restarts=3).fit(U, y)
    kr = KernelRidge("matern52").fit(U, y)
    e_gp = np.sqrt(np.mean((gp.predict(T) - yt) ** 2)) / sd
    e_kr = np.sqrt(np.mean((kr.predict(T) - yt) ** 2)) / sd
    assert e_gp < 0.05 and e_kr < 0.1
    # closed-form LOO of kernel ridge: refit at the selected hyperparameters
    k2 = KernelRidge("matern52", length_scales=[kr.length_scale_], lambdas=[kr.lam_]).fit(U, y)
    np.testing.assert_allclose(k2.loo_residuals(), kr.loo_residuals())
    mu, s = kr.predict(T[:3], return_std=True)
    assert s.shape == (3,) and np.all(s > 0)
    g = kr.gradient(T[:4])
    h = 1e-6
    fd = np.column_stack([
        (kr.predict(T[:4] + h * np.eye(2)[k]) - kr.predict(T[:4] - h * np.eye(2)[k])) / (2 * h)
        for k in range(2)])
    np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-5)


def test_sklearn_wrapper_matches_estimator():
    sk = pytest.importorskip("sklearn.linear_model")
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF

    U, y = _data(15, 2)
    s = SklearnSurrogate(sk.Ridge(alpha=1e-3)).fit(U, y)
    ref = sk.Ridge(alpha=1e-3).fit(U, y)
    np.testing.assert_allclose(s.predict(U), ref.predict(U))
    res = s.loo_residuals()
    i = 4
    keep = np.arange(15) != i
    np.testing.assert_allclose(res[i], y[i] - sk.Ridge(alpha=1e-3).fit(U[keep], y[keep]).predict(
        U[i:i + 1])[0])
    g = SklearnSurrogate(GaussianProcessRegressor(RBF(0.5), alpha=1e-6)).fit(U, y)
    assert g.predict(U, return_std=True)[1].shape == (15,)
    with pytest.raises(ValueError):
        s.predict(U, return_std=True)


def test_gp_matches_sklearn_with_same_hyperparameters():
    pytest.importorskip("sklearn")
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern

    U, y = _data(20, 2, seed=7)
    ls = [0.6, 1.1]
    k = ConstantKernel(1.4, "fixed") * Matern(ls, nu=2.5, length_scale_bounds="fixed")
    sk = GaussianProcessRegressor(k, alpha=1e-6, optimizer=None, normalize_y=False).fit(
        U, y - y.mean())
    gp = GaussianProcess("matern52", optimize=False, length_scales=ls, signal_variance=1.4,
                         noise_variance=1e-6).fit(U, y)
    T = np.random.default_rng(0).random((30, 2))
    m_sk, s_sk = sk.predict(T, return_std=True)
    m, s = gp.predict(T, return_std=True)
    np.testing.assert_allclose(m, m_sk + y.mean(), atol=1e-6)
    np.testing.assert_allclose(s, s_sk, atol=1e-5)
    assert gp.log_marginal_likelihood_ == pytest.approx(
        sk.log_marginal_likelihood_value_ if hasattr(sk, "log_marginal_likelihood_value_")
        else sk.log_marginal_likelihood(), abs=1e-3)

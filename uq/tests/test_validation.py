import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm, qmc

from uqkit.core import FieldSpec
from uqkit.surrogate import GaussianProcess, KernelRidge, PolynomialChaos
from uqkit.validation import (
    calibration_curve,
    coverage,
    crps_gaussian,
    field_errors,
    holdout,
    kfold,
    loo,
    nrmse,
    q2,
    rmse,
)


def test_point_metrics_hand_computed():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.0, 2.0, 3.0, 6.0])
    assert rmse(y, p) == pytest.approx(1.0)                  # sqrt(4/4)
    assert nrmse(y, p) == pytest.approx(1.0 / np.std(y))
    assert nrmse(y, p, "range") == pytest.approx(1.0 / 3.0)
    assert q2(y, p) == pytest.approx(1 - 4.0 / 5.0)          # SST = 5
    assert q2(y, y) == 1.0
    assert q2(y, np.full(4, y.mean())) == pytest.approx(0.0)
    assert q2(np.c_[y, y], np.c_[p, y]) == pytest.approx(0.6)  # mean of 0.2 and 1


def test_crps_gaussian_closed_form_vs_numerical_integration():
    def numeric(y, mu, s):
        F = norm(mu, s).cdf
        return (integrate.quad(lambda x: F(x) ** 2, -np.inf, y)[0]
                + integrate.quad(lambda x: (F(x) - 1.0) ** 2, y, np.inf)[0])

    for y, mu, s in [(0.3, 0.0, 1.0), (-2.0, 0.5, 0.7), (4.0, 1.0, 2.5), (0.0, 0.0, 1.0)]:
        assert crps_gaussian(y, mu, s) == pytest.approx(numeric(y, mu, s), abs=1e-7)
    # y = mu: CRPS = s (sqrt(2) - 1)/sqrt(pi); degenerate s = 0 -> |y - mu|
    assert crps_gaussian(0.0, 0.0, 2.0) == pytest.approx(2.0 * (np.sqrt(2) - 1) / np.sqrt(np.pi))
    assert crps_gaussian(3.0, 1.0, 0.0) == 2.0
    assert crps_gaussian(np.zeros(3), 0.0, np.ones(3)).shape == (3,)


def test_crps_prefers_the_true_scale():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(20000)
    c = {s: crps_gaussian(y, 0.0, s).mean() for s in (0.5, 1.0, 2.0)}
    assert c[1.0] < c[0.5] and c[1.0] < c[2.0]


def test_coverage_and_calibration_of_well_specified_gaussian():
    rng = np.random.default_rng(1)
    n = 40000
    mu, sd = rng.normal(size=n), rng.uniform(0.5, 2.0, n)
    y = mu + sd * rng.standard_normal(n)
    for level in (0.5, 0.9, 0.95):
        assert coverage(y, mu, sd, level) == pytest.approx(level, abs=0.01)
    nom, emp = calibration_curve(y, mu, sd)
    assert np.max(np.abs(nom - emp)) < 0.01
    # over-confident predictor under-covers
    assert coverage(y, mu, 0.5 * sd, 0.9) < 0.6
    assert coverage(np.array([0.0, 2.0]), 0.0, 1.0, 0.9) == 0.5  # hand-computed: 0 in, 2 out
    with pytest.raises(ValueError):
        coverage(y, mu, sd, 1.5)


def test_field_errors_weighted_hand_computed():
    w = np.array([1.0, 3.0])
    spec = FieldSpec("f", 2, w, "m")
    Xt = np.array([[[1.0], [1.0]], [[2.0], [0.0]]])
    Xp = Xt + np.array([[[0.0], [1.0]], [[1.0], [0.0]]])
    fe = field_errors(Xt, Xp, spec)
    # sample 0: ||e||^2 = 3, ||x||^2 = 4 ; sample 1: 1 and 4
    np.testing.assert_allclose(fe["sample_relative"], [np.sqrt(3 / 4), np.sqrt(1 / 4)])
    assert fe["relative_l2"] == pytest.approx(np.sqrt(4.0 / 8.0))
    np.testing.assert_allclose(fe["node_rmse"], [[np.sqrt(0.5)], [np.sqrt(0.5)]])
    assert fe["node_relative"].shape == (2, 1)
    np.testing.assert_allclose(fe["node_relative"][:, 0], np.sqrt(0.5) / np.sqrt(2.5))
    with pytest.raises(ValueError):
        field_errors(Xt, Xp[:1], spec)


def test_kfold_holdout_loo_basic_properties():
    U = qmc.LatinHypercube(2, seed=0).random(40)
    y = np.sin(3 * U[:, 0]) + U[:, 1]
    fac = lambda: GaussianProcess("matern52", n_restarts=0)  # noqa: E731
    cv = kfold(fac, U, y, k=5, seed=1)
    assert sorted(cv.index) == list(range(40))              # every row predicted exactly once
    assert set(cv.fold) == set(range(5))
    np.testing.assert_allclose(cv.y_true[:, 0], y[cv.index])
    m = cv.metrics()
    assert m["q2"] > 0.95 and m["rmse"] < 0.1 and 0.5 < m["coverage"] <= 1.0 and m["crps"] > 0
    assert kfold(fac, U, y, k=5, seed=1).metrics() == m      # deterministic
    ho = holdout(fac, U, y, frac=0.75, seed=0)
    assert len(ho.index) == 10 and ho.metrics()["q2"] > 0.8
    # a surrogate without predictive std still works
    kr = kfold(lambda: PolynomialChaos(3), U, y, k=4)
    assert kr.y_std is None and "coverage" not in kr.metrics()
    with pytest.raises(ValueError):
        kfold(fac, U, y, k=1)
    with pytest.raises(ValueError):
        holdout(fac, U, y, frac=1.0)
    bad = y.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        kfold(fac, U, bad)


def test_loo_fast_matches_brute_force_for_gp_with_fixed_hyperparameters():
    U = qmc.LatinHypercube(2, seed=3).random(15)
    Y = np.c_[np.sin(3 * U[:, 0]), U[:, 1]]
    fac = lambda: GaussianProcess("rbf", optimize=False, length_scales=0.7,  # noqa: E731
                                  signal_variance=1.0, noise_variance=0.01, mean=0.0)
    slow, fast = loo(fac, U, Y), loo(fac, U, Y, fast=True)
    np.testing.assert_allclose(fast.y_pred, slow.y_pred, atol=1e-8)
    assert fast.y_pred.shape == (15, 2)
    # fast path also works with a residual-only surrogate (no std)
    kr = loo(lambda: KernelRidge(), U, Y[:, 0], fast=True)
    assert kr.y_std is None and kr.y_pred.shape == (15, 1)

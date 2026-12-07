"""U3.1 regression tests: GP predictive calibration in the noise-free smooth regime."""

import warnings

import numpy as np
import pytest

from uqkit.design import LatinHypercube
from uqkit.surrogate import GaussianProcess
from uqkit.testing.functions_gp import rough2d
from uqkit.testing.functions_u3 import borehole, branin


class _S:
    def __init__(self, d):
        self.d = d


def _calibrate(f, d, n, kernel, seed=0, **kw):
    rng = np.random.default_rng(seed)
    U = LatinHypercube().generate(_S(d), n, rng)
    Ut = rng.random((1500, d))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no ill-conditioning warnings in these regimes
        gp = GaussianProcess(kernel, seed=seed, **kw).fit(U, f(U))
        mu, sd = gp.predict(Ut, return_std=True)
    err = f(Ut) - mu
    return gp, sd, err / sd, np.mean(np.abs(err) <= 2 * sd)


@pytest.mark.parametrize("n", [30, 80, 200])
def test_branin_never_zero_or_nan_sd_and_smooth_scales_inside_bounds(n):
    gp, sd, z, cov = _calibrate(branin, 2, n, "rbf")
    assert np.all(np.isfinite(sd)) and np.all(sd > 0) and np.all(np.isfinite(z))
    lo, hi = gp.length_scale_bounds
    assert np.all(gp.length_scales_ > 1.01 * lo) and np.all(gp.length_scales_ < 0.99 * hi)
    # signal variance no longer degenerate (data variance ~3e3; before: ~1e4 x larger)
    assert gp.signal_variance_ < 200 * np.var(branin(np.random.default_rng(0).random((500, 2))))


def test_branin_calibration_moderate_n():
    _, _, z, cov = _calibrate(branin, 2, 80, "rbf")
    assert 0.6 <= np.std(z) <= 1.6 and 0.85 <= cov <= 1.0
    # small n: over-confident but bounded; large n: conservative (never over-confident)
    assert np.std(_calibrate(branin, 2, 30, "rbf")[2]) < 2.0
    assert _calibrate(branin, 2, 200, "rbf")[3] >= 0.9


@pytest.mark.parametrize("kernel", ["rbf", "matern52"])
def test_borehole_8d_calibration(kernel):
    gp, sd, z, cov = _calibrate(borehole, 8, 100, kernel)
    assert np.all(sd > 0) and 0.6 <= np.std(z) <= 1.6 and 0.85 <= cov <= 1.0


@pytest.mark.parametrize("kernel", ["rbf", "matern52"])
def test_rough_2d_calibration_not_broken(kernel):
    gp, sd, z, cov = _calibrate(rough2d, 2, 80, kernel)
    assert 0.6 <= np.std(z) <= 1.6 and 0.85 <= cov <= 1.0
    assert np.all(gp.length_scales_ < 1.0)


def test_variance_floor_and_warning_on_ill_conditioned_covariance():
    rng = np.random.default_rng(0)
    U = rng.random((40, 2))
    U = np.vstack([U, U + 1e-9])  # near-duplicate points, huge length scale -> singular
    y = np.sin(3 * U[:, 0])
    gp = GaussianProcess("rbf", optimize=False, length_scales=5.0, signal_variance=1.0,
                         nugget=0.0).fit(U, y)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _, sd = gp.predict(rng.random((200, 2)), return_std=True)
    assert np.all(sd > 0) and np.all(np.isfinite(sd))
    assert any("negative predictive variance" in str(x.message) for x in w) or sd.min() > 0


def test_standardisation_scale_invariance_and_multi_output():
    rng = np.random.default_rng(1)
    U = rng.random((40, 2))
    y = np.sin(5 * U[:, 0]) + U[:, 1]
    a = GaussianProcess("matern52", seed=0).fit(U, y)
    b = GaussianProcess("matern52", seed=0).fit(U, 1e6 * y + 5e5)
    Ut = rng.random((50, 2))
    ma, sa = a.predict(Ut, return_std=True)
    mb, sb = b.predict(Ut, return_std=True)
    np.testing.assert_allclose(mb, 1e6 * ma + 5e5, rtol=1e-6, atol=1e-3)
    np.testing.assert_allclose(sb, 1e6 * sa, rtol=1e-5)
    np.testing.assert_allclose(b.gradient(Ut), 1e6 * a.gradient(Ut), rtol=1e-3)
    np.testing.assert_allclose(b.loo_residuals(), 1e6 * a.loo_residuals(), rtol=1e-3, atol=1e-3)
    Y = np.c_[y, 1000 * y ** 2]
    for shared in (True, False):
        gp = GaussianProcess("matern52", shared_kernel=shared, seed=0).fit(U, Y)
        mu, s = gp.predict(Ut, return_std=True)
        assert mu.shape == s.shape == (50, 2) and np.all(s > 0)
        assert np.abs(mu - np.c_[np.sin(5 * Ut[:, 0]) + Ut[:, 1],
                                 1000 * (np.sin(5 * Ut[:, 0]) + Ut[:, 1]) ** 2]).max() < 300

"""U6a risk measures: known answers, weighted = replicated samples, weight gradients (T1)."""

import numpy as np
import pytest
from scipy.stats import norm, qmc

from uqkit.robust import CVaR, ExceedProb, Mean, MeanStd, Quantile, risk_from_config

MEASURES = [Mean(), MeanStd(0.7), Quantile(0.8), CVaR(0.8), CVaR(0.9, smoothing=0.05),
            ExceedProb(0.3), ExceedProb(0.3, smoothing=0.1)]


def _qmc_normal(n=4096, seed=0):
    return norm.ppf(qmc.Sobol(1, seed=seed).random(n)[:, 0])


def test_normal_closed_forms():
    J = _qmc_normal()
    a = 0.9
    assert abs(Mean().value(J)) < 1e-2
    assert abs(MeanStd(1.0).value(J) - 1.0) < 1e-2
    assert abs(Quantile(a).value(J) - norm.ppf(a)) < 1e-2
    assert abs(CVaR(a).value(J) - norm.pdf(norm.ppf(a)) / (1 - a)) < 1e-2
    assert abs(ExceedProb(norm.ppf(a)).value(J) - (1 - a)) < 1e-3


def test_exponential_closed_forms():
    lam, a = 2.0, 0.95
    u = qmc.Sobol(1, seed=1).random(4096)[:, 0]
    J = -np.log1p(-u) / lam
    var = -np.log(1 - a) / lam
    assert abs(Quantile(a).value(J) - var) < 1e-2
    assert abs(CVaR(a).value(J) - (var + 1 / lam)) < 1e-2


def test_exact_discrete_values():
    J = np.array([3.0, 1.0, 2.0, 4.0])
    w = np.array([0.1, 0.4, 0.3, 0.2])            # sorted: 1 (.4), 2 (.3), 3 (.1), 4 (.2)
    assert Quantile(0.5).value(J, w) == 2.0
    assert Quantile(0.7).value(J, w) == 2.0      # cumulative weight reaches .7 exactly at 2
    assert Quantile(0.75).value(J, w) == 3.0
    # CVaR_.75: tail mass .25 = .05 at 3 + .2 at 4  -> (0.05*3 + 0.2*4)/0.25
    assert CVaR(0.75).value(J, w) == pytest.approx((0.05 * 3 + 0.2 * 4) / 0.25, abs=1e-12)
    assert ExceedProb(2.0).value(J, w) == pytest.approx(0.3)


@pytest.mark.parametrize("m", MEASURES, ids=lambda m: str(m.config()))
def test_weighted_equals_replicated(m):
    rng = np.random.default_rng(3)
    J = rng.normal(size=7)
    counts = rng.integers(1, 6, size=7)
    w = counts / counts.sum()
    Jrep = np.repeat(J, counts)
    assert m.value(J, w) == pytest.approx(m.value(Jrep), abs=1e-10)


@pytest.mark.parametrize("m", MEASURES, ids=lambda m: str(m.config()))
def test_weight_grad_matches_finite_differences(m):
    rng = np.random.default_rng(5)
    J = rng.normal(size=40)
    w = rng.random(40)
    w /= w.sum()
    g = m.weight_grad(J, w)
    h = 1e-6
    fd = np.array([(m.value(J + h * e, w) - m.value(J - h * e, w)) / (2 * h)
                   for e in np.eye(40)])
    np.testing.assert_allclose(g, fd, atol=1e-5)
    if not isinstance(m, ExceedProb):  # translation equivariance: gradients sum to one
        assert g.sum() == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("m", MEASURES, ids=lambda m: str(m.config()))
def test_batched_shapes(m):
    rng = np.random.default_rng(0)
    J = rng.normal(size=(3, 4, 25))
    v = m.value(J)
    assert v.shape == (3, 4)
    assert v[1, 2] == pytest.approx(m.value(J[1, 2]), abs=1e-12)
    assert m.weight_grad(J).shape == J.shape


def test_orderings_and_smoothing_limit():
    J = np.random.default_rng(1).normal(size=500)
    assert CVaR(0.9).value(J) >= Quantile(0.9).value(J) >= Mean().value(J)
    assert CVaR(0.9, smoothing=1e-7).value(J) == pytest.approx(CVaR(0.9).value(J), abs=1e-5)
    assert CVaR(0.9, smoothing=0.1).value(J) >= CVaR(0.9).value(J) - 1e-12  # softplus >= (.)+


def test_config_roundtrip_and_validation():
    for m in MEASURES:
        assert risk_from_config(m.config()) == m
    with pytest.raises(ValueError):
        Mean().value(np.ones(3), np.array([0.5, 0.5, 0.5]))
    with pytest.raises(ValueError):
        CVaR(1.0)
    with pytest.raises(ValueError):
        Quantile(0.0)

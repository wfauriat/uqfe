"""U5: R-hat / ESS / autocorrelation, posterior predictive checks and SBC."""

import numpy as np
import pytest

from uqkit.calibrate import (
    ForwardMap,
    LogPosterior,
    NoiseModel,
    autocorrelation,
    effective_sample_size,
    es_mda,
    integrated_autocorr_time,
    laplace,
    posterior_predictive,
    sbc,
    sbc_problem,
    split_rhat,
    tempered_smc,
)
from uqkit.testing.functions_u5 import LinearGaussian, ar1, ar1_tau


def test_rhat_ess_iid():
    x = np.random.default_rng(0).standard_normal((4, 5000, 2))
    assert np.all(split_rhat(x) < 1.01) and np.all(split_rhat(x, rank_normalised=True) < 1.01)
    ess = effective_sample_size(x)
    assert ess.shape == (2,) and np.all(np.abs(ess / 20000 - 1) < 0.15)
    assert np.isscalar(effective_sample_size(x[0, :, 0])) and np.isscalar(split_rhat(x[:, :, 0]))


@pytest.mark.parametrize("phi", [0.5, 0.9])
def test_ess_ar1_known_tau(phi):
    x = ar1(phi, 30000, 6, np.random.default_rng(1))
    tau = ar1_tau(phi)
    ess = effective_sample_size(x)
    assert abs(ess * tau / x.size - 1) < 0.15
    assert integrated_autocorr_time(x) == pytest.approx(tau, rel=0.15)
    rho = autocorrelation(x[0], max_lag=10)
    assert np.allclose(rho, phi ** np.arange(11), atol=0.06)
    assert split_rhat(x) < 1.01


def test_rhat_detects_nonconvergence():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 2000)) + np.array([0, 0, 3, 3])[:, None]
    assert split_rhat(x) > 1.5 and split_rhat(x, rank_normalised=True) > 1.5
    trend = rng.standard_normal((2, 2000)) + np.linspace(0, 4, 2000)  # drifting chains
    assert split_rhat(trend) > 1.1
    assert effective_sample_size(np.ones((2, 100))) == 1.0  # constant chain
    with pytest.raises(ValueError):
        split_rhat(np.zeros((2, 3)))


def _lg_problem(sigma=0.5, k=2, n_obs=4, seed=0):
    rng = np.random.default_rng(seed)
    lg = LinearGaussian(rng.standard_normal((n_obs, k)), np.zeros(k), np.ones(k), sigma=sigma)
    fwd = ForwardMap(lg.forward_fn(), lg.space, jacobian=lg.jacobian_fn())
    return lg, fwd


def test_posterior_predictive_checks_detect_misfit():
    lg, fwd = _lg_problem(sigma=0.3, n_obs=10)
    rng = np.random.default_rng(0)
    y, _ = lg.simulate(rng)
    noise = NoiseModel.iid(0.3)
    lp = LogPosterior(fwd, y, noise)
    post = laplace(lp, n_samples=500)
    ppc = posterior_predictive(lp, post, n=300, rng=np.random.default_rng(1))
    assert ppc["y_rep"].shape == (300, 10)
    for stat in ppc["tail_probabilities"].values():
        assert 0.01 < stat["p"] < 0.99
    # data with 4x the assumed noise: the discrepancy check must flag it
    y_bad = lg.A @ np.array([0.5, -0.5]) + 1.2 * rng.standard_normal(10)
    lp2 = LogPosterior(fwd, y_bad, noise)
    ppc2 = posterior_predictive(lp2, laplace(lp2, n_samples=500), n=300,
                                rng=np.random.default_rng(1))
    assert ppc2["tail_probabilities"]["discrepancy"]["p"] < 0.01
    assert ppc2["tail_probabilities"]["std"]["p"] < 0.05 or \
        ppc2["tail_probabilities"]["std"]["p_two_sided"] < 0.1


class _Biased:
    """Deliberately wrong engine: shrinks the posterior around its mean (over-confident)."""

    def __init__(self, engine, factor):
        self.engine, self.factor = engine, factor

    def __call__(self, lp, rng):
        p = self.engine(lp, rng)
        m = p.samples.mean(0)
        p.samples = m + self.factor * (p.samples - m)
        return p


def test_sbc_passes_for_exact_engines_and_fails_for_biased_one():
    _, fwd = _lg_problem()
    prob = sbc_problem(fwd, NoiseModel.iid(0.5))
    engines = {
        "laplace": lambda lp, r: laplace(lp, n_samples=500, seed=r),
        "es_mda": lambda lp, r: es_mda(lp, n_ens=300, seed=r),
        "smc": lambda lp, r: tempered_smc(lp, n_particles=300, seed=r),
    }
    for name, eng in engines.items():
        res = sbc(eng, prob, n_rep=150, n_draws=99, seed=3)
        assert res["passed"], (name, res["pvalues"])
        assert res["ranks"].shape == (150, 2) and res["hist"].sum() == 300
    bad = sbc(_Biased(engines["laplace"], 0.5), prob, n_rep=150, n_draws=99, seed=3)
    assert not bad["passed"] and np.all(bad["pvalues"] < 1e-4)
    shifted = sbc(lambda lp, r: _shift(laplace(lp, n_samples=500, seed=r)), prob, n_rep=150,
                  n_draws=99, seed=3)
    assert not shifted["passed"]


def _shift(post):
    post.samples = post.samples + 0.5 * post.std()
    return post


@pytest.mark.slow
def test_sbc_with_estimated_noise_scale():
    lg, _ = _lg_problem(k=1, n_obs=8)
    fwd = ForwardMap(lg.forward_fn(), lg.space, jacobian=lg.jacobian_fn())
    noise = NoiseModel.iid(0.5, estimate=True, log_scale_prior=(0.0, 0.3))
    res = sbc(lambda lp, r: tempered_smc(lp, n_particles=400, seed=r),
              sbc_problem(fwd, noise), n_rep=120, n_draws=99, seed=1)
    assert res["ranks"].shape == (120, 2) and res["passed"], res["pvalues"]

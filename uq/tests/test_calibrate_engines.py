"""U5: every engine recovers the conjugate linear-Gaussian posterior; sampler targets."""

import numpy as np
import pytest

from uqkit.calibrate import (
    ForwardMap,
    FunctionTarget,
    LogPosterior,
    NoiseModel,
    adaptive_metropolis,
    eki,
    ensemble_sampler,
    es_mda,
    hmc,
    laplace,
    map_estimate,
    tempered_smc,
)
from uqkit.testing.functions_u5 import (
    LinearGaussian,
    banana,
    banana_moments,
    bimodal,
)


@pytest.fixture(scope="module")
def problem():
    rng = np.random.default_rng(0)
    lg = LinearGaussian(rng.standard_normal((6, 3)), [0.5, -1.0, 2.0], [1.0, 2.0, 0.5], sigma=0.3)
    y, _ = lg.simulate(rng)
    fwd = ForwardMap(lg.forward_fn(), lg.space, jacobian=lg.jacobian_fn())
    lp = LogPosterior(fwd, y, NoiseModel.iid(0.3))
    mean, cov = lg.posterior(y)
    return lg, y, lp, mean, cov


def _close(post, mean, cov, mtol, ctol):
    sd = np.sqrt(np.diag(cov))
    assert np.all(np.abs(post.mean() - mean) < mtol * sd), (post.mean() - mean) / sd
    assert np.allclose(post.cov(), cov, atol=ctol * np.outer(sd, sd).max(), rtol=ctol)


def test_map_and_laplace_exact(problem):
    lg, y, lp, mean, cov = problem
    mp = map_estimate(lp, n_starts=3)
    assert np.allclose(mp.samples[0], mean, atol=1e-6)
    assert mp.diagnostics["n_at_best"] == mp.diagnostics["n_starts"]  # unimodal
    for mode in ("gn", "fd"):
        la = laplace(lp, hessian=mode, n_samples=100)
        assert np.allclose(la.diagnostics["theta_map"], mean, atol=1e-6)
        assert np.allclose(la.diagnostics["cov_theta"], cov, rtol=1e-5, atol=1e-8)
        assert la.log_evidence == pytest.approx(lg.log_evidence(y), abs=1e-5)
    la = laplace(lp, n_samples=20000, seed=1)
    _close(la, mean, cov, 0.05, 0.05)
    assert la.logp.shape == (20000,)


def test_adaptive_metropolis(problem):
    _, _, lp, mean, cov = problem
    post = adaptive_metropolis(lp, n_samples=8000, n_chains=4, seed=1)
    _close(post, mean, cov, 0.12, 0.12)
    assert np.all(post.diagnostics["rhat"] < 1.02) and np.all(post.diagnostics["ess"] > 400)
    assert post.chains.shape == (4, 4000, 3)
    assert 0.1 < post.diagnostics["acceptance"].mean() < 0.6
    s = post.summary()
    assert set(s["params"]) == {"t0", "t1", "t2"} and "rhat" in s["params"]["t0"]
    assert "Posterior[adaptive_metropolis]" in str(post)


def test_ensemble_sampler(problem):
    _, _, lp, mean, cov = problem
    post = ensemble_sampler(lp, n_walkers=24, n_steps=2500, seed=2)
    _close(post, mean, cov, 0.12, 0.12)
    assert 0.2 < post.diagnostics["acceptance"] < 0.8
    s = post.summary()
    for name in ("t0", "t1", "t2"):
        assert "rhat" in s["params"][name] and "ess" in s["params"][name]
        assert s["params"][name]["rhat"] < 1.05 and s["params"][name]["ess"] > 200
    assert "rhat=" in str(post) and "ess=" in str(post)


def test_hmc_linear_gaussian(problem):
    _, _, lp, mean, cov = problem
    post = hmc(lp, n_samples=500, n_warmup=300, n_chains=3, n_leapfrog=8, seed=3)
    _close(post, mean, cov, 0.15, 0.15)
    assert post.diagnostics["divergences"] == 0 and post.diagnostics["gradient"] == "analytic"
    assert 0.6 < post.diagnostics["acceptance"].mean() <= 1.0


def test_tempered_smc_with_evidence(problem):
    lg, y, lp, mean, cov = problem
    post = tempered_smc(lp, n_particles=3000, seed=4)
    _close(post, mean, cov, 0.1, 0.12)
    assert post.log_evidence == pytest.approx(lg.log_evidence(y), abs=0.2)
    assert post.diagnostics["betas"][-1] == 1.0 and post.weights is None


@pytest.mark.parametrize("engine", [es_mda, eki])
def test_ensemble_kalman_exact_in_linear_gaussian_limit(problem, engine):
    _, _, lp, mean, cov = problem
    post = engine(lp, n_ens=4000, seed=5)
    _close(post, mean, cov, 0.1, 0.12)
    with pytest.raises(ValueError):
        es_mda(lp, alphas=[2.0, 3.0])


def test_ensemble_kalman_refuses_estimated_noise(problem):
    lg, y, _, _, _ = problem
    fwd = ForwardMap(lg.forward_fn(), lg.space)
    lp = LogPosterior(fwd, y, NoiseModel.iid(1.0, estimate=True))
    with pytest.raises(ValueError):
        eki(lp)


def test_correlated_noise_posterior_all_engines():
    rng = np.random.default_rng(7)
    n = 5
    M = rng.standard_normal((n, n))
    C = 0.04 * (M @ M.T / n + np.eye(n))
    lg = LinearGaussian(rng.standard_normal((n, 2)), [0.0, 0.0], [1.0, 1.0], cov=C)
    y, _ = lg.simulate(rng)
    fwd = ForwardMap(lg.forward_fn(), lg.space)  # FD Jacobian
    lp = LogPosterior(fwd, y, NoiseModel.full(C))
    mean, cov = lg.posterior(y)
    la = laplace(lp)
    assert np.allclose(la.diagnostics["theta_map"], mean, atol=1e-5)
    assert np.allclose(la.diagnostics["cov_theta"], cov, rtol=1e-4, atol=1e-8)
    assert la.log_evidence == pytest.approx(lg.log_evidence(y), abs=1e-4)
    _close(es_mda(lp, n_ens=4000, seed=1), mean, cov, 0.1, 0.12)


# ---- sampler targets ------------------------------------------------------------------------
@pytest.fixture(scope="module")
def banana_target():
    logp, grad = banana()
    return FunctionTarget(logp, 2, grad=grad, prior_scale=10.0), banana_moments()


def _check_banana(post, mom, vtol=0.3):
    x = post.samples
    m, v = x.mean(0), x.var(0)
    r = x[:, 1] - 0.5 * x[:, 0] ** 2  # exactly N(0, 1) under the banana
    assert abs(m[0]) < 0.25 and abs(m[1] - mom["mean"][1]) < 0.35
    assert abs(v[0] / mom["var"][0] - 1) < vtol and abs(v[1] / mom["var"][1] - 1) < vtol
    assert abs(r.mean()) < 0.1 and abs(r.var() - 1.0) < 0.15


def test_banana_adaptive_metropolis(banana_target):
    T, mom = banana_target
    _check_banana(adaptive_metropolis(T, 20000, n_chains=4, seed=1), mom)


def test_banana_ensemble_sampler(banana_target):
    T, mom = banana_target
    _check_banana(ensemble_sampler(T, n_walkers=32, n_steps=4000, seed=1), mom)


def test_banana_hmc(banana_target):
    T, mom = banana_target
    post = hmc(T, 1500, 500, 4, 10, target_accept=0.9, seed=1)
    _check_banana(post, mom)
    assert post.diagnostics["gradient"] == "analytic"
    assert post.diagnostics["divergences"] < 0.03 * 4 * 1500  # stiff tails: a few are expected


def test_banana_smc(banana_target):
    T, mom = banana_target
    post = tempered_smc(T, 4000, seed=1)
    _check_banana(post, mom, vtol=0.35)
    assert post.log_evidence == pytest.approx(0.0, abs=0.3)  # normalised density


def test_hmc_gradient_against_finite_differences():
    rng = np.random.default_rng(0)
    for logp, grad, _ in [(*banana(), None), bimodal()]:
        T = FunctionTarget(logp, 2, grad=grad)
        X = rng.standard_normal((6, 2)) * 2
        fd = FunctionTarget(logp, 2).grad_z(X)  # central differences
        assert np.allclose(T.grad_z(X), fd, rtol=1e-5, atol=1e-6)
    # fixed step size (no tuning) also runs and reports it
    T = FunctionTarget(*banana()[:1], 2, grad=banana()[1])
    post = hmc(T, 50, 0, 2, 5, step_size=0.2, seed=0)
    assert post.diagnostics["step_size"] == 0.2


def _mode_fraction(post):
    return float(np.mean(post.samples[:, 0] > 0))


def test_bimodal_smc_recovers_both_modes_and_plain_am_does_not():
    logp, grad, info = bimodal(means=((-5.0, 0.0), (5.0, 0.0)), sds=(0.6, 0.6),
                               weights=(0.3, 0.7))
    T = FunctionTarget(logp, 2, grad=grad, prior_scale=8.0)
    post = tempered_smc(T, 3000, seed=11)
    assert abs(_mode_fraction(post) - 0.7) < 0.05
    assert post.log_evidence == pytest.approx(0.0, abs=0.3)
    right = post.samples[:, 0] > 0
    for sel, mu in ((right, 5.0), (~right, -5.0)):
        assert abs(post.samples[sel, 0].mean() - mu) < 0.1
        assert abs(post.samples[sel, 0].std() - 0.6) < 0.1
    # plain AM started in the left mode never visits the right one
    am = adaptive_metropolis(T, 8000, n_chains=2, x0=np.array([-5.0, 0.0]), seed=0)
    assert _mode_fraction(am) < 0.01
    # SMC mode weights hold across seeds
    fr = [_mode_fraction(tempered_smc(T, 1500, seed=s)) for s in (21, 22)]
    assert all(abs(f - 0.7) < 0.07 for f in fr)


def test_narrow_posterior_map_start_and_laplace_eval_logp():
    rng = np.random.default_rng(12)
    # Posterior ~70x narrower than prior in z
    lg = LinearGaussian(rng.standard_normal((4, 2)) * 70.0, [0.0, 0.0], [1.0, 1.0], sigma=1.0)
    y, _ = lg.simulate(rng)
    fwd = ForwardMap(lg.forward_fn(), lg.space, jacobian=lg.jacobian_fn())
    lp = LogPosterior(fwd, y, NoiseModel.iid(1.0))
    mean, cov = lg.posterior(y)
    for post in (
        adaptive_metropolis(lp, n_samples=2000, n_chains=4, seed=0),
        ensemble_sampler(lp, n_walkers=16, n_steps=2000, seed=0),
        hmc(lp, n_samples=400, n_warmup=300, n_chains=3, n_leapfrog=5, seed=0),
    ):
        _close(post, mean, cov, 0.2, 0.25)
        s = post.summary()
        assert all(v["rhat"] < 1.05 for v in s["params"].values())

    # O4: laplace skips bulk logpdf_z evaluations by default, and supports eval_logp=True
    calls = {"n": 0}
    orig = lp.logpdf_z

    def counted_logpdf_z(Z):
        calls["n"] += np.atleast_2d(Z).shape[0]
        return orig(Z)

    lp.logpdf_z = counted_logpdf_z
    la_fast = laplace(lp, n_samples=500, seed=0)
    n_fast = calls["n"]
    assert la_fast.logp.shape == (500,) and np.all(np.isnan(la_fast.logp))
    calls["n"] = 0
    la_full = laplace(lp, n_samples=500, seed=0, eval_logp=True)
    assert calls["n"] == n_fast + 500 and np.all(np.isfinite(la_full.logp))

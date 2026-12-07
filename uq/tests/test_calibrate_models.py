"""U5: surrogate-variance inflation, noise estimation, field observations, inverse crime."""

import numpy as np
import pytest

from uqkit.calibrate import (
    ForwardMap,
    InverseCrimeError,
    LogPosterior,
    NoiseModel,
    adaptive_metropolis,
    ensemble_sampler,
    hmc,
    laplace,
    map_estimate,
    posterior_predictive,
    synthetic_data,
    tempered_smc,
)
from uqkit.core import Param, ParamSpace, Role, Uniform
from uqkit.design import LatinHypercube
from uqkit.surrogate import GaussianProcess
from uqkit.testing import SyntheticFieldModel
from uqkit.testing.functions_u5 import LinearGaussian, as_calibrate, sensor_operator


def test_noise_scale_estimation_recovers_sigma():
    rng = np.random.default_rng(0)
    lg = LinearGaussian(rng.standard_normal((300, 2)), [0.0, 0.0], [1.0, 1.0], sigma=0.3)
    y, th = lg.simulate(rng)
    fwd = ForwardMap(lg.forward_fn(), lg.space, jacobian=lg.jacobian_fn())
    lp = LogPosterior(fwd, y, NoiseModel.iid(1.0, estimate=True, log_scale_prior=(0.0, 2.0)))
    assert lp.names == ["t0", "t1", "noise_scale"] and lp.dim == 3
    la = laplace(lp)
    sig = la.diagnostics["theta_map"][2]
    sd = np.sqrt(la.diagnostics["cov_theta"][2, 2])
    assert abs(sig - 0.3) < 4 * sd and sd / sig < 0.08  # sd ~ sigma / sqrt(2 n)
    assert np.allclose(la.diagnostics["theta_map"][:2], th, atol=0.05)
    post = hmc(lp, n_samples=400, n_warmup=300, n_chains=3, n_leapfrog=8, seed=1)
    assert abs(post.mean()[2] - 0.3) < 4 * post.std()[2]
    assert post.std()[2] == pytest.approx(sd, rel=0.2)
    # diagonal noise model with estimated overall scale
    lp2 = LogPosterior(fwd, y, NoiseModel.diagonal(np.full(300, 1.0), estimate=True))
    assert laplace(lp2).diagnostics["theta_map"][2] == pytest.approx(0.3, abs=0.04)


def _gp_problem(n_train: int, seed: int = 0):
    space = ParamSpace((Param("a", Uniform(-1, 1), Role.CALIBRATE),
                        Param("b", Uniform(-1, 1), Role.CALIBRATE)))

    def f(t):
        return np.array([np.sin(2 * t[0]) + t[1], t[0] * t[1] + np.cos(t[1]),
                         t[0] ** 2 - t[1]])
    U = LatinHypercube().generate(space, n_train, np.random.default_rng(seed))
    Y = np.array([f(t) for t in space.from_unit(U)])
    gp = GaussianProcess("rbf", seed=seed).fit(U, Y)
    return space, f, ForwardMap(gp, space)


def test_surrogate_variance_inflation_widens_posterior():
    space, f, _ = _gp_problem(5)
    rng = np.random.default_rng(1)
    noise = NoiseModel.iid(0.05)
    y = f(np.array([0.3, -0.4])) + noise.sample(1, rng, 3)[0]

    def sd(fwd, infl):
        return tempered_smc(LogPosterior(fwd, y, noise, surrogate_variance=infl), 1000,
                            seed=0).std()
    exact = sd(ForwardMap(f, space), False)
    sparse_fwd = _gp_problem(5)[2]
    s_off, s_on = sd(sparse_fwd, False), sd(sparse_fwd, True)
    assert np.all(s_on > 3.0 * s_off) and np.all(s_on > 3.0 * exact)  # predictive var is large
    dense = _gp_problem(100)[2]
    d_off, d_on = sd(dense, False), sd(dense, True)
    assert np.allclose(d_on, exact, rtol=0.1) and np.allclose(d_off, exact, rtol=0.1)
    assert np.allclose(d_on, d_off, rtol=0.02)  # inflation vanishes with the design
    # posterior predictive replicates include the surrogate variance
    lp = LogPosterior(sparse_fwd, y, noise, surrogate_variance=True)
    post = laplace(lp, n_samples=200)
    rep = posterior_predictive(lp, post, n=100, rng=np.random.default_rng(0))["y_rep"]
    assert rep.std() > 0.05


def _field_setup(n_inv=250, n_true=800, radius=0.15):
    inv = SyntheticFieldModel(n_inv, seed=0)
    tru = SyntheticFieldModel(n_true, seed=7)  # different node set (and size)
    for m in (inv, tru):
        m.space = as_calibrate(m.space, ["cx", "cy", "s"], {"A": 1.2})
    g = np.linspace(0.15, 0.85, 5)
    sensors = np.array([[a, b] for a in g for b in g])
    Hi = sensor_operator(inv.coords, inv.weights, sensors, radius)
    Ht = sensor_operator(tru.coords, tru.weights, sensors, radius)
    return (ForwardMap(inv, operator=Hi, output="u"), ForwardMap(tru, operator=Ht, output="u"),
            Hi)


def test_field_calibration_sparse_operator_and_inverse_crime_guard():
    f_inv, f_true, H = _field_setup()
    assert H.shape == (25, 250) and f_inv.n_obs == 25
    theta = np.array([0.45, 0.58, 0.12])
    sigma = 0.08  # of the order of the mesh-to-mesh model error (checked below)
    noise = NoiseModel.iid(sigma)
    rng = np.random.default_rng(1)
    with pytest.raises(InverseCrimeError):
        synthetic_data(f_inv, theta, noise, rng, inversion=f_inv)
    y, clean = synthetic_data(f_true, theta, noise, rng, inversion=f_inv)
    merr = np.abs(f_inv(theta) - clean).max()
    assert 1e-4 < merr < 3 * sigma  # a genuine (small) discretisation mismatch, not zero
    lp = LogPosterior(f_inv, y, noise)
    assert not lp.forward.has_analytic_jacobian  # FD Jacobians through the model
    la = laplace(lp)
    mp = map_estimate(lp)
    assert np.allclose(mp.samples[0], la.diagnostics["theta_map"], atol=1e-5)
    mean, sd = la.diagnostics["theta_map"], np.sqrt(np.diag(la.diagnostics["cov_theta"]))
    assert np.all(np.abs(mean - theta) < 4 * sd) and np.all(sd < [0.03, 0.03, 0.02])
    am = adaptive_metropolis(lp, 2500, n_chains=3, x0=la.diagnostics["z_map"], seed=0,
                             adapt_start=100)
    assert np.all(am.diagnostics["rhat"] < 1.05)
    assert np.allclose(am.mean(), mean, atol=1.0 * sd) and np.allclose(am.std(), sd, rtol=0.25)
    ens = ensemble_sampler(lp, n_walkers=12, n_steps=500, n_burn=250,
                           x0=la.diagnostics["z_map"], seed=0)
    assert np.allclose(ens.mean(), mean, atol=1.0 * sd)
    ppc = posterior_predictive(lp, la, n=100, rng=np.random.default_rng(0))
    assert 0.02 < ppc["tail_probabilities"]["discrepancy"]["p"] < 0.98


def test_field_calibration_scalar_qoi_selection_and_dense_operator():
    f_inv, _, H = _field_setup()
    model = f_inv.source
    theta = np.array([0.4, 0.6, 0.11])
    # scalar outputs ('mass','peak') as observations
    fs = ForwardMap(model, output=["mass", "peak"])
    assert fs(theta).shape == (2,)
    r = model.evaluate(np.array([0.4, 0.6, 0.11, 1.2]))
    assert np.allclose(fs(theta), [r.scalars["mass"], r.scalars["peak"]])
    # dense and sparse operators give the same map; 'select' picks entries of the flat field
    fd = ForwardMap(model, operator=H.toarray(), output="u")
    assert np.allclose(fd(theta), f_inv(theta))
    from uqkit.calibrate import ObservationOperator
    sel = ForwardMap(model, operator=ObservationOperator.select([3, 10], model.n_nodes),
                     output="u")
    assert np.allclose(sel(theta), r.fields["u"][[3, 10], 0])
    with pytest.raises(ValueError):
        ForwardMap(model, operator=np.ones((2, 5)), output="u")


def test_failed_model_runs_have_zero_density_and_engines_cope():
    from uqkit.testing import FlakyModel

    f_inv, _, H = _field_setup()
    base = f_inv.source
    flaky = FlakyModel(base, p=0.3, mode="status")
    fm = ForwardMap(flaky, operator=H, output="u")
    theta = np.array([0.45, 0.58, 0.12])
    y = f_inv(theta) + 0.05
    lp = LogPosterior(fm, y, NoiseModel.iid(0.05))
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((40, 3)) * 0.3
    ll = lp.loglik_z(Z)
    failed = np.array([flaky.fails(base.space.embed(t, fm.calibrate_space))
                       for t in lp.theta_of_z(Z)])
    assert failed.any() and (~failed).any()
    assert np.all(np.isneginf(ll[failed])) and np.all(np.isfinite(ll[~failed]))
    assert np.all(lp.grad_z(Z)[failed] == 0.0)
    post = tempered_smc(lp, 300, seed=0)  # survives zero-likelihood particles
    assert np.all(np.isfinite(post.logp))

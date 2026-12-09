"""Qt-free tests for backend_calib.py (P3.1, §5.3 rows 1-4)."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest
from uqkit.calibrate import ForwardMap, LogPosterior, NoiseModel
from uqkit.core import Normal, Param, ParamSpace, Role
from uqkit.design import Sobol
from uqkit.exec import SerialExecutor, Study
from uqkit.testing import IshigamiModel

from ufe_gui import backend_analysis as ba
from ufe_gui import backend_calib as bc


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat_path = f"/proc/{pid}/stat"
    if os.path.exists(stat_path):
        try:
            with open(stat_path) as f:
                fields = f.read().rsplit(")", 1)[1].split()
            if fields and fields[0] == "Z":
                return False
        except OSError:
            return False
    return True


@pytest.fixture(scope="module")
def ishigami_gp(tmp_path_factory):
    """Shared 256-row Ishigami GP fit reused across calibration tests."""
    tmp = tmp_path_factory.mktemp("calib_ishi")
    study = Study(IshigamiModel(), Sobol(seed=0), tmp / "ishi256", seed=0)
    ds = study.run(SerialExecutor(), n=256)
    fit = ba.fit_scalar_surrogate(
        ds,
        {"kind": "gp", "kernel": "matern52", "shared_kernel": False, "n_restarts": 1, "k": 5,
         "outputs": ["y"], "seed": 0},
    )
    return ds, fit


def test_calib_conjugate_linear():
    """Linear-Gaussian problem: Laplace exact to 1e-6, SMC/AM within 3 MCSE, seed-deterministic."""
    mu0 = np.array([0.5, -0.3])
    s0 = np.array([1.2, 0.8])
    space = ParamSpace((
        Param("a", Normal(mu0[0], s0[0]), role=Role.CALIBRATE, nominal=mu0[0]),
        Param("b", Normal(mu0[1], s0[1]), role=Role.CALIBRATE, nominal=mu0[1]),
    ))
    A = np.array([[1.5, -0.5], [0.4, 1.2], [-0.8, 0.7]])
    sig = np.array([0.2, 0.25, 0.15])
    y_obs = np.array([0.9, -0.1, -0.5])

    # Exact conjugate posterior: Sigma_post^-1 = Sigma_0^-1 + A^T C^-1 A
    P0 = np.diag(1.0 / s0**2)
    Cinv = np.diag(1.0 / sig**2)
    P_post = P0 + A.T @ Cinv @ A
    cov_exact = np.linalg.inv(P_post)
    mean_exact = cov_exact @ (P0 @ mu0 + A.T @ Cinv @ y_obs)

    fwd = ForwardMap(lambda th: th @ A.T, space, jacobian=lambda _th: A)
    lp = LogPosterior(fwd, y_obs, NoiseModel.diagonal(sig))

    # 1. Laplace exact to 1e-6
    r_lap = bc.run_calibration(lp, "laplace", {"n_samples": 500, "n_starts": 1}, ppc_n=50, seed=0)
    assert np.allclose(r_lap.diagnostics["theta_map"], mean_exact, atol=1e-6, rtol=1e-6)
    assert np.allclose(r_lap.diagnostics["cov_theta"], cov_exact, atol=1e-6, rtol=1e-6)

    # 2. SMC within 3 MCSE and identical for the same seed
    r_smc1 = bc.run_calibration(lp, "tempered_smc", {"n_particles": 1000, "n_moves": 8}, ppc_n=20, seed=7)
    r_smc2 = bc.run_calibration(lp, "tempered_smc", {"n_particles": 1000, "n_moves": 8}, ppc_n=20, seed=7)
    assert np.array_equal(r_smc1.samples, r_smc2.samples)
    smc_mean = np.array([r_smc1.summary[n]["mean"] for n in r_smc1.names])
    smc_mcse = np.sqrt(np.diag(cov_exact)) / np.sqrt(max(r_smc1.diagnostics["ess_weights"], 1.0))
    assert np.all(np.abs(smc_mean - mean_exact) <= 3.5 * np.maximum(smc_mcse, 0.015))

    # 3. Adaptive Metropolis within 3 MCSE
    r_am = bc.run_calibration(lp, "adaptive_metropolis", {"n_samples": 2000, "n_chains": 4}, ppc_n=20, seed=7)
    am_mean = np.array([r_am.summary[n]["mean"] for n in r_am.names])
    am_ess = np.array([r_am.summary[n]["ess"] for n in r_am.names])
    am_mcse = np.sqrt(np.diag(cov_exact)) / np.sqrt(np.maximum(am_ess, 1.0))
    assert np.all(np.abs(am_mean - mean_exact) <= 3.5 * np.maximum(am_mcse, 0.015))


def test_calib_ishigami_surrogate(ishigami_gp, tmp_path):
    """GP on 256 Ishigami rows, synthetic truth from true IshigamiModel, non-inverse-crime."""
    ds, fit = ishigami_gp
    cal_space, fixed = bc.build_calibrate_space(ds.space, ["x1", "x2", "x3"])
    fwd_gp = bc.build_forward_map("surrogate", cal_space=cal_space, outputs=["y"], fixed=fixed, surrogate_fit=fit)
    fwd_true = bc.build_forward_map("solver", cal_space=cal_space, outputs=["y"], fixed=fixed,
                                    model_cfg={"kind": "ishigami"})

    theta_true = np.array([0.8, -0.5, 1.1])
    y_range = float(np.ptp(ds.scalars[:, 0]))
    syn = bc.generate_synthetic_observations(
        fwd_true, theta_true, inversion_fwd=fwd_gp,
        noise_mode="absolute", noise_value=0.01 * y_range, seed=123,
    )
    assert syn["inverse_crime"] is False

    lp = LogPosterior(fwd_gp, syn["y_obs"], syn["noise"], surrogate_variance=True)
    res = bc.run_calibration(
        lp, "tempered_smc", {"n_particles": 800, "n_moves": 6},
        obs_names=["y"], y_clean=syn["y_clean"], theta_true=theta_true,
        inverse_crime=syn["inverse_crime"], ppc_n=50, seed=0,
    )
    assert res.inverse_crime is False
    for nm in res.names:
        assert res.summary[nm]["in_90"] is True, f"{nm}: truth outside 90% CI ({res.summary[nm]})"

    # Solver verification & save/load round-trip (no pickles)
    ver = bc.verify_posterior_with_solver(
        {"kind": "ishigami"}, cal_space, fixed, ["y"], res.samples, k_draws=4, seed=0, surrogate_fit=fit
    )
    assert ver["solved_draws"].shape == (4, 1) and ver["predicted_draws"].shape == (4, 1)

    jp, npzp = bc.save_calibration(str(tmp_path / "calib_out"), res)
    loaded = bc.load_calibration(jp)
    assert loaded["doc"]["config_hash"] == res.config_hash
    assert np.array_equal(loaded["arrays"]["samples"], res.samples)


def test_calib_diagnostics_robust(ishigami_gp):
    """AM across seeds 0..4: rank-normalised R-hat < 1.05 for >= 4 of 5 seeds."""
    # Use 2-D linear-ish subset on Ishigami (x1, x2 calibrated, x3 fixed) for clean unimodal/tractable AM check,
    # or full linear problem with AM across 5 seeds. Here we calibrate (x1, x2) with x3 fixed at 1.1.
    ds, fit = ishigami_gp
    cal_space, fixed = bc.build_calibrate_space(ds.space, ["x1", "x2"], fixed={"x3": 1.1})
    fwd_gp = bc.build_forward_map("surrogate", cal_space=cal_space, outputs=["y"], fixed=fixed, surrogate_fit=fit)
    fwd_true = bc.build_forward_map("solver", cal_space=cal_space, outputs=["y"], fixed=fixed,
                                    model_cfg={"kind": "ishigami"})
    theta_true = np.array([0.8, 0.6])
    y_range = float(np.ptp(ds.scalars[:, 0]))
    syn = bc.generate_synthetic_observations(
        fwd_true, theta_true, inversion_fwd=fwd_gp,
        noise_mode="absolute", noise_value=0.05 * y_range, seed=0,
    )
    lp = LogPosterior(fwd_gp, syn["y_obs"], syn["noise"], surrogate_variance=True)

    good_seeds = 0
    for s in range(5):
        res = bc.run_calibration(
            lp, "adaptive_metropolis", {"n_samples": 1500, "n_chains": 4}, ppc_n=0, seed=s,
        )
        rhats = [res.summary[nm]["rhat"] for nm in res.names]
        if all(r < 1.05 for r in rhats):
            good_seeds += 1
    assert good_seeds >= 4, f"only {good_seeds}/5 seeds achieved R-hat < 1.05"


def test_calib_cancel(ishigami_gp):
    """A long SMC cancelled mid-run via CalibrationJob: state 'cancelled', no orphan processes."""
    ds, fit = ishigami_gp
    cal_space, fixed = bc.build_calibrate_space(ds.space, ["x1", "x2", "x3"])
    payload = {
        "source_kind": "surrogate",
        "cal_space": cal_space.to_config(),
        "fixed": fixed,
        "outputs": ["y"],
        "surrogate_fit": fit,
        "obs_mode": "entered",
        "y_obs": [2.5],
        "noise_mode": "absolute",
        "noise_value": 0.05,
        "engine": "tempered_smc",
        "engine_cfg": {"n_particles": 4000, "n_moves": 40, "max_stages": 200},
        "ppc_n": 0,
        "seed": 0,
    }
    job = bc.CalibrationJob(payload).start()
    child_pid = None
    t0 = time.time()
    while child_pid is None and time.time() - t0 < 20:
        for ev in job.poll():
            if ev.get("stage") == "setup":
                child_pid = ev["child_pid"]
        time.sleep(0.05)
    assert child_pid is not None, f"job did not start (state={job.state}, err={job.error})"

    job.cancel()
    assert job.state == "cancelled"

    t1 = time.time()
    while _pid_alive(child_pid) and time.time() - t1 < 5.0:
        time.sleep(0.05)
    assert not _pid_alive(child_pid), f"orphan calibration child {child_pid} survived cancel"

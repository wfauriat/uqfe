"""S5 tests: consistent mass matrix, FieldGrid metadata, refined lift crossings, phase-invariant scalar/field
extraction, online accumulation, and runner integration."""

import os

import numpy as np
import pytest
import scipy.sparse as sp

from ufe.cases import PRESETS, cylinder_channel
from ufe.config import SCHEMA_VERSION, RunConfig
from ufe.qoi import (
    OnlineFieldStats,
    evaluate_phase_cycle,
    field_grid,
    fit_phase_cycle,
    lift_crossings,
    strouhal,
    unsteady_qois,
)
from ufe.runner import load_result, run
from ufe.status import Status


def test_consistent_p1_mass_and_field_grid(dfg2d1):
    setup = cylinder_channel.setup(dfg2d1)
    ops = setup.ops
    M1 = ops.M1
    assert sp.issparse(M1) and M1.shape == (ops.nv, ops.nv)
    assert abs(M1 - M1.T).max() == 0.0
    # Row sums of consistent P1 mass equal the lumped P1 mass m1 to round-off
    np.testing.assert_allclose(np.asarray(M1.sum(axis=1)).ravel(), ops.m1, rtol=1e-13, atol=1e-15)
    # Integral of 1 equals channel area minus circle area (curved isoparametric P2)
    g = cylinder_channel.DFG
    exact_area = g["L"] * g["H"] - np.pi * g["R"] ** 2
    assert abs(float(ops.m1.sum()) - exact_area) < 1e-4

    g1 = field_grid(ops, space="p1", mass="consistent")
    g1_lump = field_grid(ops, space="p1", mass="lumped")
    g2 = field_grid(ops, space="p2", mass="consistent")
    g2_lump = field_grid(ops, space="p2", mass="lumped")
    assert g1.n_nodes == ops.nv and g1.coords.shape == (ops.nv, 2) and g1.mesh_id == setup.mesh.mesh_id
    assert g1_lump.weights.shape == (ops.nv,) and np.all(g1_lump.weights > 0)
    assert g2.n_nodes == ops.nd and g2.coords.shape == (ops.nd, 2) and sp.issparse(g2.weights)
    assert g2_lump.weights.shape == (ops.nd,) and np.all(g2_lump.weights > 0)


def test_refined_crossings_eliminate_fractional_period_bias():
    # Non-integer number of periods in the window (3.37 periods) with non-zero mean lift
    P = 0.37
    f = 1.0 / P
    t = np.linspace(1.0, 1.0 + 3.37 * P, 4000)
    mu = 0.08
    cl = mu + 0.9 * np.sin(2 * np.pi * f * (t - 1.05))
    tz_raw = lift_crossings(t, cl, refine=False)
    tz_ref = lift_crossings(t, cl, refine=True)
    # True upward zero crossings of cl - mu occur at 1.05 + k * P
    true_tz = 1.05 + np.arange(len(tz_ref)) * P
    assert np.max(np.abs(tz_ref - true_tz)) < 1e-5
    # Raw unrefined crossing has a noticeable fractional-period shift from biased cl.mean()
    assert np.max(np.abs(tz_ref - true_tz)) < 0.05 * np.max(np.abs(tz_raw[:len(true_tz)] - true_tz))
    # Strouhal matches exact value
    D, Ubar = 0.1, 1.0
    assert abs(strouhal(t, cl, D, Ubar) - D / (Ubar * P)) < 1e-5


def test_unsteady_qois_analytic_periodic():
    P = 0.4
    f = 1.0 / P
    # Deliberately choose a non-integer window (5.43 periods) to verify zero leakage
    t = np.linspace(2.0, 2.0 + 5.43 * P, 8000)
    phi = 2 * np.pi * f * (t - 2.07)
    cd = 3.1 + 0.05 * np.cos(2 * phi)
    cl = 0.02 + 1.0 * np.sin(phi) + 0.1 * np.sin(3 * phi)
    dp = 2.4 + 0.08 * np.cos(phi)
    q = unsteady_qois(t, cd, cl, dp, D=0.1, Ubar=1.0, t_min=2.0)
    assert q["n_periods"] == 5
    assert abs(q["period"] - P) < 1e-5 and q["period_std"] < 1e-5
    assert abs(q["St"] - 0.1 / P) < 1e-5
    assert abs(q["cd_mean"] - 3.1) < 1e-5
    assert abs(q["cd_rms"] - 0.05 / np.sqrt(2)) < 1e-5
    assert abs(q["cd_amp"] - 0.05) < 1e-4
    assert abs(q["cl_mean"] - 0.02) < 1e-5
    assert abs(q["cl_rms"] - np.sqrt(0.5 * (1.0 ** 2 + 0.1 ** 2))) < 1e-4
    assert abs(q["dp_mean"] - 2.4) < 1e-5
    assert abs(q["cl_growth"] - 1.0) < 1e-2
    assert np.isfinite(q["dp_half"])


def test_phase_cycle_fit_and_harmonics_analytic():
    P = 0.35
    f = 1.0 / P
    t_fine = np.linspace(0.0, 4.6 * P, 6000)
    t_shift = 0.04
    cl = 0.03 + 1.0 * np.sin(2 * np.pi * f * (t_fine - t_shift))

    # Subsampled field snapshots with known spatial modes for mean + harmonics 1 and 2
    snap_t = t_fine[::15]
    phi_s = (snap_t - t_shift) / P
    rng = np.random.default_rng(7)
    n_nodes, n_comp = 12, 2
    c0_true = rng.normal(size=(n_nodes, n_comp))
    a1_true, b1_true = rng.normal(size=(n_nodes, n_comp)), rng.normal(size=(n_nodes, n_comp))
    a2_true, b2_true = 0.3 * rng.normal(size=(n_nodes, n_comp)), 0.3 * rng.normal(size=(n_nodes, n_comp))
    ang1 = (2 * np.pi * phi_s)[:, None, None]
    ang2 = (4 * np.pi * phi_s)[:, None, None]
    snap_data = (c0_true[None] + a1_true[None] * np.cos(ang1) + b1_true[None] * np.sin(ang1)
                 + a2_true[None] * np.cos(ang2) + b2_true[None] * np.sin(ang2))

    fit = fit_phase_cycle(t_fine, cl, snap_t, snap_data, K=16, H=4)
    assert fit is not None
    assert fit.n_periods == 4 and fit.cycle.shape == (16, n_nodes, n_comp)
    assert fit.harmonics.shape == (4, n_nodes, n_comp)
    assert fit.residual_rms < 1e-4
    np.testing.assert_allclose(fit.mean, c0_true, atol=1e-4)
    np.testing.assert_allclose(fit.harmonics[0], a1_true - 1j * b1_true, atol=1e-4)
    np.testing.assert_allclose(fit.harmonics[1], a2_true - 1j * b2_true, atol=1e-4)
    np.testing.assert_allclose(fit.harmonics[2:], 0.0, atol=1e-4)
    # Parseval identity: RMS = sqrt(0.5 * sum_h |harm_h|^2)
    rms_parseval = np.sqrt(0.5 * np.sum(np.abs(fit.harmonics) ** 2, axis=0))
    np.testing.assert_allclose(fit.rms, rms_parseval, rtol=1e-3, atol=1e-4)
    # evaluate_phase_cycle reproduces fit.cycle at fit.phases and arbitrary phase
    np.testing.assert_allclose(evaluate_phase_cycle(fit.mean, fit.harmonics, fit.phases), fit.cycle, atol=1e-12)
    phi_test = 0.317
    exact_val = (c0_true + a1_true * np.cos(2 * np.pi * phi_test) + b1_true * np.sin(2 * np.pi * phi_test)
                 + a2_true * np.cos(4 * np.pi * phi_test) + b2_true * np.sin(4 * np.pi * phi_test))
    np.testing.assert_allclose(evaluate_phase_cycle(fit.mean, fit.harmonics, phi_test), exact_val, atol=1e-4)


def test_online_field_stats_matches_numpy():
    rng = np.random.default_rng(0)
    X = rng.normal(loc=2.5, scale=0.7, size=(50, 10, 2))
    acc = OnlineFieldStats((10, 2))
    for row in X:
        acc.update(row)
    np.testing.assert_allclose(acc.mean, X.mean(axis=0), rtol=1e-13)
    np.testing.assert_allclose(acc.rms, X.std(axis=0), rtol=1e-13)


def test_schema_v2_loads_into_v3(dfg2d2):
    d = dfg2d2.to_dict()
    for k in ("t_avg", "avg_every", "cycle_phases", "cycle_harmonics",
              "require_shedding", "min_cl_amp", "save_inst_fields"):
        d["outputs"].pop(k)
    d["schema_version"] = "ufe.run/2"
    cfg = RunConfig.from_dict(d)
    assert cfg == dfg2d2 and cfg.schema_version == SCHEMA_VERSION


def test_runner_steady_and_unsteady_fields_and_require_shedding(dfg2d1, dfg2d2, tmp_path):
    # Steady run with save_fields populates res.fields and writes/reloads fields.npz
    rs = run(dfg2d1.replace(outputs={"save_fields": True}), str(tmp_path / "steady"))
    assert rs.ok and {"vel", "p", "omega"} <= set(rs.fields)
    nv = rs.fields["p"].shape[0]
    assert rs.fields["vel"].shape == (nv, 2) and rs.fields["omega"].shape == (nv, 1)
    assert os.path.exists(os.path.join(rs.path, "fields.npz"))
    reloaded = load_result(rs.path)
    np.testing.assert_array_equal(reloaded.fields["vel"], rs.fields["vel"])

    # Short unsteady run with t_avg + online mode (cycle_phases=0) and save_inst_fields
    cfg_on = dfg2d2.replace(numerics={"T": 0.04}, outputs={"t_avg": 0.02, "avg_every": 4, "cycle_phases": 0,
                                                           "save_inst_fields": True})
    ru = run(cfg_on, str(tmp_path / "online"))
    assert ru.ok and {"vel_mean", "vel_rms", "p_mean", "omega_mean", "vel_inst"} <= set(ru.fields)
    assert "cd_rms" in ru.summary and "cl_amp" in ru.summary
    assert load_result(ru.path).fields.keys() == ru.fields.keys()

    # require_shedding=True on a too-short run reports NO_CONVERGENCE (never NaN with OK)
    cfg_req = dfg2d2.replace(numerics={"T": 0.04}, outputs={"t_avg": 0.02, "avg_every": 4, "require_shedding": True})
    rfail = run(cfg_req)
    assert rfail.status == Status.NO_CONVERGENCE and "no periodic shedding" in rfail.message


@pytest.mark.slow
def test_unsteady_re_sweep_phase_invariant_smoothness():
    """S5 gate (slow): phase-invariant QoIs and limit-cycle fields extracted cleanly on real shedding runs."""
    Ubars = [0.85, 1.00, 1.15]
    sts, cd_means, cl_rmss = [], [], []
    for Ubar in Ubars:
        cfg = PRESETS["dfg-2d2"].replace(
            physics={"Ubar": Ubar, "nu": 1e-3},
            numerics={"dt": 3.5e-4, "T": 8.0},
            outputs={"t_avg": 5.0, "avg_every": 10, "cycle_phases": 16, "cycle_harmonics": 4,
                     "require_shedding": True, "save_state": False},
        )
        r = run(cfg)
        assert r.ok, r.message
        assert r.summary["n_periods"] >= 6
        assert r.summary["cycle_residual_rms"] < 0.05
        assert r.fields["vel_cycle"].shape[0] == 16 and r.fields["vel_harm"].shape[0] == 4
        sts.append(r.summary["St"])
        cd_means.append(r.summary["cd_mean"])
        cl_rmss.append(r.summary["cl_rms"])
    # Monotone increase of St and cl_rms with Re across [85, 115]
    assert sts[0] < sts[1] < sts[2]
    assert cl_rmss[0] < cl_rmss[1] < cl_rmss[2]
    assert np.all(np.isfinite(cd_means))


def test_inverse_map_reports_non_convergence():
    from ufe.qoi import _inverse_map

    # Curved P2 triangle: vertices + edge midpoints (with curved hypotenuse midpoint)
    X = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.5, 0.0],
        [0.6, 0.6],
        [0.0, 0.5],
    ])
    xi = _inverse_map(X, np.array([0.3, 0.3]))
    assert np.all(np.isfinite(xi))
    with pytest.raises(RuntimeError, match="did not converge"):
        _inverse_map(X, np.array([0.3, 0.3]), maxit=1, tol=1e-15)

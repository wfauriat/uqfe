"""Qt-free tests for backend_robust.py (P3.3, §5.3 rows 5-7)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from uqkit.robust import evaluate_risk
from uqkit.testing import functions_u6 as u6

from ufe_gui import backend_robust as br
from ufe_gui import backend_study as bs


def test_robust_linear_known_answer():
    """linear_problem with Mean, MeanStd, Quantile, CVaR: optimum within 1e-3 of exact linear_optimum."""
    cases = [
        ("Mean", 0.0, "mean", 0.0),
        ("MeanStd", 1.0, "meanstd", 1.0),
        ("Quantile", 0.9, "quantile", 0.9),
        ("CVaR", 0.9, "cvar", 0.9),
    ]
    for risk_name, param, c_kind, c_arg in cases:
        prob = br.build_test_problem(
            "linear",
            objective_cfg={"output": "J", "risk": risk_name, "param": param, "sense": "min"},
        )
        xi = br.build_uncertain_sample(prob, n=4096, seed=0, method="sobol")
        res = br.run_robust_solve(prob, xi, method="saa_solve", method_cfg={"n_starts": 4, "n_boot": 20}, seed=0)
        x_exact = u6.linear_optimum(u6.linear_risk_constant(c_kind, c_arg))
        assert res.x_opt[0] == pytest.approx(x_exact, abs=1e-3), f"{risk_name}: got {res.x_opt[0]} vs {x_exact}"


def test_robust_chance_constraint():
    """chance_problem: constraint satisfied at optimum by evaluate_risk on an independent sample."""
    prob = br.build_test_problem("chance")
    xi_train = br.build_uncertain_sample(prob, n=1024, seed=0, method="sobol")
    res = br.run_robust_solve(prob, xi_train, method="saa_solve", method_cfg={"n_starts": 4, "n_boot": 20}, seed=0)
    assert res.feasible

    xi_ind = br.build_uncertain_sample(prob, n=2048, seed=99, method="sobol")
    ev = evaluate_risk(prob, res.x_opt, xi_ind, n_boot=50, seed=1)
    # Margin >= 0 is feasible (allowing tiny Monte-Carlo noise of ~0.05 on independent sample)
    assert ev.margins[0] >= -0.05, f"chance constraint violated: margin={ev.margins[0]}"


def test_robust_surrogate_saa_design_map_verify_and_io(tmp_path):
    """Analytic 2-D tail problem: surrogate_saa, 2-D design map, verify histograms, JSON+CSV round-trip, RobustJob."""
    prob = br.build_test_problem("tail")
    xi = br.build_uncertain_sample(prob, n=64, seed=0, method="sobol")
    res = br.run_robust_solve(
        prob, xi, method="surrogate_saa",
        method_cfg={"n_init": 12, "n_iter": 2, "batch": 2, "min_iter": 1, "n_starts": 2},
        seed=0,
    )
    assert res.x_opt.shape == (2,)
    assert res.surrogates is not None and len(res.history) >= 1

    gmap = br.design_map_grid(res, prob, xi, ix=0, iy=1, n_grid=9)
    assert gmap["ndim"] == 2 and gmap["obj"].shape == (9, 9)

    xi_v = br.build_uncertain_sample(prob, n=32, seed=7, method="sobol")
    ver = br.verify_robust_designs(prob, res.x_opt, res.x_nom, xi_v, seed=7)
    assert ver["rob_samples"].shape == (32, 1)
    assert ver["nom_samples"] is not None

    jp, cp = br.save_robust(str(tmp_path / "rob_tail"), res)
    assert Path(jp).is_file() and cp is not None and Path(cp).is_file()
    loaded = br.load_robust(jp)
    assert loaded["config_hash"] == res.config_hash

    # One RobustJob spawn check on linear problem
    job = br.RobustJob({
        "prob_cfg": {"source_kind": "test", "test_problem": "linear"},
        "method": "saa_solve",
        "method_cfg": {"n_starts": 2, "n_boot": 10},
        "n_xi": 128,
        "seed": 0,
    }).start()
    job.wait(timeout=30)
    assert job.state == "done", job.error
    assert job.result["result"].x_opt.shape == (1,)


def test_robust_max_sense_physical_sign_and_operating_point_nominal():
    """sense='max' returns physical sign in table/map/verify; nominal_xi overrides box midpoint u=0.5."""
    prob_max = br.build_test_problem(
        "linear",
        objective_cfg={"output": "J", "risk": "Mean", "param": 0.0, "sense": "max"},
    )
    xi = br.build_uncertain_sample(prob_max, n=256, seed=0, method="sobol")
    res_op = br.run_robust_solve(
        prob_max, xi, method="saa_solve", method_cfg={"n_starts": 2, "n_boot": 10}, seed=0,
        nominal_xi={"xi": 0.8},
    )
    assert res_op.objective_sense == "max"
    assert "operating point" in res_op.nominal_xi_label and "xi=0.8" in res_op.nominal_xi_label
    assert res_op.nominal_xi == {"xi": 0.8}
    assert res_op.objective_ci[0] <= res_op.objective_ci[1]

    # Physical sign: verify samples and design map match raw physical J(x, xi), not negated -J
    gmap = br.design_map_grid(res_op, prob_max, xi, n_grid=5)
    ver = br.verify_robust_designs(prob_max, res_op.x_opt, res_op.x_nom, xi, seed=1)
    assert ver["source"] == "callable"
    assert np.isclose(ver["rob_objective"], float(np.mean(ver["rob_samples"][:, 0])), atol=1e-6)
    assert np.isclose(res_op.objective_risk, ver["rob_objective"], atol=1e-4)
    assert np.max(gmap["obj"]) >= res_op.objective_risk - 1e-2

    # Operating-point nominal shifts x_nom away from box midpoint on chance_problem (g = xi - x <= 0)
    prob_ch = br.build_test_problem("chance")
    xi_ch = br.build_uncertain_sample(prob_ch, n=128, seed=0, method="sobol")
    r_mid = br.run_robust_solve(prob_ch, xi_ch, method="saa_solve", method_cfg={"n_starts": 2, "n_boot": 10}, seed=0)
    r_hi = br.run_robust_solve(
        prob_ch, xi_ch, method="saa_solve", method_cfg={"n_starts": 2, "n_boot": 10}, seed=0,
        nominal_xi={"xi": 1.2},
    )
    assert abs(r_hi.x_nom[0] - 1.2) < 0.05 and abs(r_hi.x_nom[0] - r_mid.x_nom[0]) > 0.5


@pytest.mark.slow
def test_robust_cylinder_smoke(tmp_path):
    """U6-I steady level0 seeded with campaign/design_stability.csv, verified by the real solver (N=32, pool)."""
    import os

    from uqkit.exec import LocalPoolExecutor

    csv_path = Path(__file__).resolve().parents[1] / "campaign" / "design_stability.csv"
    ds = bs.import_campaign_csv(str(csv_path))
    preset = br.u6i_preset_config()
    sp, fixed = br.build_robust_space(ds.space, preset["design_names"], preset["uncertain_names"])
    prob_cfg = {
        "source_kind": "solver",
        "model_cfg": preset["model_cfg"],
        "space": sp.to_config(),
        "fixed": fixed,
        "objective": preset["objective"],
        "constraints": preset["constraints"],
        "failure": "penalize",
    }
    workers = min(4, os.cpu_count() or 1)
    with LocalPoolExecutor(workers=workers, blas_threads=1) as ex:
        prob = br.build_robust_problem(prob_cfg, executor=ex)
        xi = br.build_uncertain_sample(prob, n=64, seed=0, law=preset["law"])
        res = br.run_robust_solve(
            prob,
            xi,
            method="surrogate_saa",
            method_cfg={"n_iter": 5, "batch": 6, "n_explore": 2, "min_iter": 2, "max_runs": 32, "n_starts": 6},
            initial=ds,
            seed=0,
            nominal_xi=preset["nominal_xi"],
            law=preset["law"],
        )
        assert res.n_evals <= 32
        assert res.x_opt.shape == (2,)
        assert res.objective_risk > 0.0  # physical sign of cd (sense="max")
        assert res.x_nom is not None and "operating point" in res.nominal_xi_label
        # Nominal optimum at Ubar=0.42 is near (aspect ~ 0.84, angle ~ -0.3)
        assert 0.80 <= res.x_nom[0] <= 0.92

        # Real solver verification of robust optimum x* on independent N=32 sample
        xi_v = br.build_uncertain_sample(prob, n=32, seed=101, law=preset["law"])
        ver = br.verify_robust_designs(prob, res.x_opt, None, xi_v, seed=101)

    assert ver["source"] == "model"
    assert ver["rob_samples"].shape == (32, 2)
    assert ver["rob_objective"] > 0.0
    lam_idx = ver["outputs"].index("lambda1_re")
    shed_rob = (ver["rob_samples"][:, lam_idx] > 0.0).astype(float)
    p_shed = float(np.mean(shed_rob))
    # 95% bootstrap risk band for ExceedProb(0.0) on the N=32 solver sample
    rng = np.random.default_rng(101)
    boot = np.mean(shed_rob[rng.integers(0, len(shed_rob), size=(500, len(shed_rob)))], axis=1)
    half_band = float(np.quantile(boot, 0.95) - p_shed)
    print(
        f"[test_robust_cylinder_smoke] x*={np.round(res.x_opt, 4).tolist()} "
        f"x_nom={np.round(res.x_nom, 4).tolist()} evals={res.n_evals} "
        f"cd_risk_surr={res.objective_risk:.4f} cd_risk_solver={ver['rob_objective']:.4f} "
        f"P(shed)={p_shed:.4f} band={half_band:.4f}",
        flush=True,
    )
    assert p_shed <= 0.05 + max(half_band, 1e-9), (
        f"P(shedding)={p_shed:.4f} exceeded 0.05 + band ({0.05 + half_band:.4f}); x*={res.x_opt}"
    )


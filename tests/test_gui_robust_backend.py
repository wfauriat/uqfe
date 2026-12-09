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


@pytest.mark.slow
def test_robust_cylinder_smoke(tmp_path):
    """U6-I style steady level0 seeded with campaign/design_stability.csv, verification histograms produced."""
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
    prob = br.build_robust_problem(prob_cfg)
    xi = br.build_uncertain_sample(prob, n=64, seed=0, law=preset["law"])
    res = br.run_robust_solve(
        prob, xi, method="surrogate_saa",
        method_cfg={"n_iter": 1, "batch": 2, "n_explore": 0, "min_iter": 1, "max_runs": 4, "n_starts": 4},
        initial=ds, seed=0,
    )
    assert res.n_evals <= 4
    assert res.x_opt.shape == (2,)
    # Verify on surrogate (or small independent sample) that P(shedding) <= 0.05 + band
    xi_v = br.build_uncertain_sample(prob, n=32, seed=101, law=preset["law"])
    sprob = br.build_robust_problem(
        dict(prob_cfg, source_kind="surrogate"), surrogate_map=res.surrogates
    )
    ver = br.verify_robust_designs(sprob, res.x_opt, res.x_nom, xi_v, seed=101)
    lam_idx = ver["outputs"].index("lambda1_re")
    p_shed = float(np.mean(ver["rob_samples"][:, lam_idx] > 0.0))
    assert p_shed <= 0.15, f"P(shedding) too high at robust optimum: {p_shed}"

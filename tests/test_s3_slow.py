"""S3 long checks (spec docs/specs/S3_SPEC.md §6: a2 on levels 1-2, a5, c4, c5), marked slow.

    pytest -m slow tests/test_s3_slow.py
"""

import numpy as np
import pytest

from ufe.cases import PRESETS
from ufe.runner import run
from ufe.solvers.stability import critical_reynolds

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("level", ["level1", "level2"])
def test_newton_dfg2d1_quadratic_fine_levels(level):                                               # a2
    r = run(PRESETS["dfg-2d1"].replace(mesh={"level": level}))
    assert r.ok and r.summary["stages"] == "newton" and r.n_steps <= 7, r.summary
    assert min(r.steady_state.orders[-2:]) >= 1.8, r.steady_state.orders


@pytest.mark.parametrize("Re", [1, 5, 10, 20, 30, 40, 45, 100, 150])
def test_robustness_over_re(Re):                                                                   # a5
    r = run(PRESETS["dfg-2d1"].replace(physics={"nu": 0.02 / Re}))
    assert r.ok, r.message
    if Re <= 45:
        assert "continuation" not in r.summary["stages"], r.summary["stages"]


@pytest.mark.parametrize("tilt", [-0.3, 0.3])
def test_robustness_tilt(tilt):                                                                    # a5
    r = run(PRESETS["dfg-2d1"].replace(physics={"nu": 0.02 / 40, "tilt": tilt}))
    assert r.ok and r.summary["stages"] == "newton", (r.message, r.summary.get("stages"))


def test_critical_reynolds_mesh_convergence():                                                     # c4
    cps = {lv: critical_reynolds(PRESETS["dfg-2d1"].replace(mesh={"level": lv})) for lv in ("level0", "level1",
                                                                                            "level2")}
    for cp in cps.values():
        assert 48.0 <= cp.Re_c <= 49.5 and 0.26 <= cp.St_c <= 0.275, cp
    assert abs(cps["level1"].Re_c / cps["level2"].Re_c - 1) <= 5e-3
    assert abs(cps["level0"].Re_c / cps["level2"].Re_c - 1) <= 1e-2


def test_ipcs_growth_rate_matches_leading_eigenvalue():                                            # c5
    from ufe.verification import hopf_growth

    r = hopf_growth(level="level0", Re=55.0, Ubar=1.0, dt=5e-4, T=10.0)
    assert abs(r["sigma_ipcs"] / r["lambda_re"] - 1) < 0.05, r
    assert abs(r["omega_ipcs"] / r["lambda_im"] - 1) < 0.01, r
    assert r["amp_last"] < 0.05 and np.isfinite(r["cl_mean"])          # still in the linear stage

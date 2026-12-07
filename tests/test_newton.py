"""S3a: steady Newton solver (spec docs/specs/S3_SPEC.md §6, criteria a1-a4, a6) and the steady runner outputs."""

import json
import os

import numpy as np

from ufe.config import RunConfig
from ufe.runner import run
from ufe.status import Status


def test_jacobian_matches_finite_differences(steady_l0, rng):                                       # a1
    s = steady_l0.solver
    x, d = s.lift() + 0.1 * rng.standard_normal(s.N), rng.standard_normal(s.N)
    e = 1e-4
    fd = (s.residual(x + e * d) - s.residual(x - e * d)) / (2 * e)
    assert np.linalg.norm(fd - s.jacobian(x) @ d) / np.linalg.norm(fd) < 1e-8


def test_newton_dfg2d1_quadratic(steady_l0_solution):                                              # a2
    r = steady_l0_solution
    assert r.method == "newton" and r.stages == "newton" and r.iterations <= 7, (r.iterations, r.stages)
    assert min(r.orders[-2:]) >= 1.8, r.orders
    assert r.residual < 1e-10 * 2.6e-2


def test_newton_equals_picard(steady_l0, steady_l0_solution):                                      # a3
    rn = steady_l0_solution
    rp = steady_l0.solver.solve(method="picard")
    assert np.max(np.abs(rn.U - rp.U)) / np.max(np.abs(rp.U)) < 1e-8
    qn, qp = steady_l0.qoi(rn.forces, rn.p), steady_l0.qoi(rp.forces, rp.p)
    for k in qn:      # C_L ~ 0.01 is a small difference of forces: 1e-9 absolute error at the default tolerance
        assert abs(qn[k] / qp[k] - 1) < (1e-7 if k == "cl" else 1e-8), (k, qn[k], qp[k])


def test_warm_start_and_continuation_restore_nu(steady_l0, steady_l0_solution):
    from ufe.solvers.continuation import branch, reach

    s = steady_l0.solver
    nu = s.nu
    r = s.solve(x0=steady_l0_solution.x)
    assert r.iterations <= 1
    rs = branch(s, [0.02 / 30, 0.02 / 40])
    assert s.nu == nu and [x.nu for x in rs] == [0.02 / 30, 0.02 / 40]
    r40, path = reach(s, 0.02 / 40, 0.02 / 30, x0=rs[0].x)
    assert s.nu == nu and path[-1][0] == 0.02 / 40
    assert np.max(np.abs(r40.U - rs[-1].U)) < 1e-9


def test_newton_failure_is_reported(dfg2d1):                                                       # a6
    cfg = dfg2d1.replace(physics={"nu": 0.02 / 1e4}, numerics={"maxit": 5, "continuation": False})
    r = run(cfg)
    assert r.status == Status.NO_CONVERGENCE, (r.status, r.message)
    assert "newton:" in r.message and "picard5+newton:" in r.message
    assert all(np.isfinite(v) for v in r.summary.values() if isinstance(v, float))


def test_steady_run_outputs(dfg2d1, tmp_path):
    cfg = dfg2d1.replace(outputs={"sensitivities": ["nu", "tilt"], "stability": 2, "save_fields": True})
    r = run(cfg, str(tmp_path))
    assert r.ok, r.message
    q = r.summary
    for k in ("cd", "cl", "dp", "La", "iterations", "residual", "dcd_dnu", "dLa_dtilt", "lambda1_re", "stable"):
        assert k in q, k
    assert q["stable"] is True and q["lambda1_re"] < 0 and r.n_steps == q["iterations"]
    z = np.load(os.path.join(r.path, "steady.npz"))
    assert {"U", "p", "dU_dnu", "dp_dtilt", "eigvals", "modes_re", "modes_im"} <= set(z.files)
    assert z["modes_re"].shape == (2, r.steady_state.U.shape[0], 2)
    assert json.load(open(os.path.join(r.path, "result.json")))["summary"]["stages"] == "newton"


def test_schema_v1_configs_are_read_with_new_defaults(dfg2d1):
    from ufe.config import SCHEMA_VERSION

    d = dfg2d1.to_dict()
    for k in ("steady_method", "picard_warmup", "continuation"):
        d["numerics"].pop(k)
    for k in ("sensitivities", "stability", "save_fields", "t_avg", "avg_every",
              "cycle_phases", "cycle_harmonics", "require_shedding", "min_cl_amp", "save_inst_fields"):
        d["outputs"].pop(k)
    d["schema_version"] = "ufe.run/1"
    cfg = RunConfig.from_dict(d)
    assert cfg == dfg2d1 and cfg.schema_version == SCHEMA_VERSION
    assert RunConfig.from_json(dfg2d1.replace(outputs={"sensitivities": ["nu"]}).to_json()).outputs.sensitivities \
        == ("nu",)

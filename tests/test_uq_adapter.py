"""S6 tests: ``ufe.uq.CylinderModel`` contract, picklability, warm-worker speedup, resumable ``Study`` with
consistent sparse mass matrix, analytic S3 gradients in ``uqkit.calibrate.ForwardModel``, and failure propagation."""

import pickle

import numpy as np
import pytest
import scipy.sparse as sp

uq_core = pytest.importorskip("uqkit.core")
uq_exec = pytest.importorskip("uqkit.exec")
uq_design = pytest.importorskip("uqkit.design")
uq_reduce = pytest.importorskip("uqkit.reduce")
uq_surr = pytest.importorskip("uqkit.surrogate")
uq_cal = pytest.importorskip("uqkit.calibrate")

from uqkit.calibrate import ForwardMap, ObservationOperator  # noqa: E402
from uqkit.core import Model, Param, ParamSpace, Role, Status, Uniform  # noqa: E402
from uqkit.design import Sobol  # noqa: E402
from uqkit.exec import LocalPoolExecutor, SerialExecutor, Study  # noqa: E402
from uqkit.reduce import FieldPCA  # noqa: E402
from uqkit.surrogate import FieldSurrogate, GaussianProcess  # noqa: E402

from ufe.uq import CylinderModel, default_space  # noqa: E402


def test_model_protocol_and_picklability():
    ms = CylinderModel(mode="steady", level="level0", mass="consistent")
    mu = CylinderModel(mode="unsteady", level="level0", mass="lumped", T=0.05, t_avg=0.02, cycle_phases=8)
    assert isinstance(ms, Model) and isinstance(mu, Model)
    assert ms.fidelity == 0 and mu.fidelity == 0
    assert sp.issparse(ms.field_specs["vel"].weights)
    assert not sp.issparse(mu.field_specs["vel_mean"].weights)
    assert mu.field_specs["vel_cycle"].sample_shape[0] == 8
    assert callable(getattr(ms, "gradient", None))
    assert not callable(getattr(mu, "gradient", None))

    # Pickle round-trip (required by spawn pools)
    ms2 = pickle.loads(pickle.dumps(ms))
    mu2 = pickle.loads(pickle.dumps(mu))
    assert ms2.config() == ms.config()
    assert mu2.config() == mu.config()
    assert callable(getattr(ms2, "gradient", None))
    assert not callable(getattr(mu2, "gradient", None))


def test_steady_study_resumable_and_field_surrogate_with_sparse_mass(tmp_path):
    model = CylinderModel(mode="steady", level="level0", mass="consistent", fields=("vel", "p", "omega"))
    store = tmp_path / "steady_study"
    study = Study(model, Sobol(), store, seed=42, chunk_size=3)

    # Run 4 points with spawn pool, then resume to 6 points
    with LocalPoolExecutor(workers=2, blas_threads=1) as ex:
        ds4 = study.run(ex, n=4)
        assert ds4.n == 4 and int((ds4.status == Status.OK).sum()) == 4
        ds6 = study.run(ex, n=6)
    assert ds6.n == 6 and int((ds6.status == Status.OK).sum()) == 6
    assert sp.issparse(ds6.field_specs["vel"].weights)
    np.testing.assert_allclose(ds6.scalars[:4], ds4.scalars)

    # Fit consistent-M1 weighted POD + GP field surrogate directly on the dataset
    U = ds6.U
    fs = FieldSurrogate(FieldPCA(), GaussianProcess, rank=3).fit(U, ds6.fields["vel"], ds6.field_specs["vel"])
    pred = fs.predict_field(U[:2])
    assert pred.shape == ds6.fields["vel"][:2].shape
    assert np.all(np.isfinite(pred))


def test_steady_analytic_gradient_and_forward_map():
    space = ParamSpace((Param("Ubar", Uniform(0.15, 0.25), role=Role.CALIBRATE),
                        Param("nu", Uniform(0.8e-3, 1.2e-3), role=Role.CALIBRATE),
                        Param("tilt", Uniform(-0.2, 0.2), role=Role.CALIBRATE)))
    model = CylinderModel(mode="steady", level="level0", space=space, fields=("vel", "p", "omega"))
    theta = np.array([0.20, 1.0e-3, 0.05])
    grad = model.gradient(theta)

    # Check exact S3 scalar + field gradients against central finite differences
    steps = np.array([1e-5, 1e-7, 1e-5])
    for j, eps in enumerate(steps):
        tp, tm = theta.copy(), theta.copy()
        tp[j] += eps
        tm[j] -= eps
        rp, rm = model.evaluate(tp), model.evaluate(tm)
        assert rp.ok and rm.ok
        for k in ("cd", "cl", "dp", "La"):
            fd = (rp.scalars[k] - rm.scalars[k]) / (2 * eps)
            assert abs(grad[k][j] - fd) <= 1e-5 * max(1.0, abs(fd)), f"d{k}/d{space.names[j]}: {grad[k][j]} vs {fd}"
        for fk in ("vel", "p", "omega"):
            fd_f = (rp.fields[fk] - rm.fields[fk]) / (2 * eps)
            rel = np.linalg.norm(grad[fk][..., j] - fd_f) / max(1.0, np.linalg.norm(fd_f))
            assert rel < 1e-5, f"d{fk}/d{space.names[j]} rel={rel}"

    # Verify seamless integration with uqkit.calibrate.ForwardMap (scalars and field sensors)
    fwd_sc = ForwardMap(model, output=("cd", "cl", "dp"))
    assert fwd_sc.has_analytic_jacobian
    J_sc = fwd_sc.jacobian(theta)
    assert J_sc.shape == (3, 3)
    np.testing.assert_allclose(J_sc[0], grad["cd"], rtol=1e-12)

    spec_p = model.field_specs["p"]
    obs = ObservationOperator.select([0, 10, 20], spec_p.n_nodes)
    fwd_p = ForwardMap(model, output="p", operator=obs)
    assert fwd_p.has_analytic_jacobian
    J_p = fwd_p.jacobian(theta)
    assert J_p.shape == (3, 3)
    np.testing.assert_allclose(J_p, grad["p"][[0, 10, 20], 0, :], rtol=1e-12)


def test_failure_propagation_cfl_and_no_shedding(tmp_path):
    # Deliberately unstable dt -> Status.CFL_BLOWUP recorded cleanly in Study
    m_blow = CylinderModel(mode="unsteady", level="level0", dt=5e-3, T=2.0, t_avg=1.0,
                           fields=("vel_mean", "vel_rms"), cycle_phases=0, require_shedding=False)
    res_blow = m_blow.evaluate(np.array([1.0, 1e-3, 0.0]))
    assert res_blow.status == Status.CFL_BLOWUP

    # Too-short unsteady run with require_shedding=True -> Status.NO_CONVERGENCE in Dataset
    m_short = CylinderModel(mode="unsteady", level="level0", dt=5e-4, T=0.04, t_avg=0.02, avg_every=4,
                            fields=("vel_mean", "vel_cycle"), cycle_phases=8, require_shedding=True)
    study = Study(m_short, Sobol(), tmp_path / "fail_study", seed=0)
    ds = study.run(SerialExecutor(), n=2)
    assert ds.n == 2 and np.all(ds.status == Status.NO_CONVERGENCE)


def test_steady_stability_and_vel_p2():
    model = CylinderModel(mode="steady", level="level0", stability=2, fields=("vel_p2", "p"))
    assert "stable" in model.scalar_names and "lambda1_re" in model.scalar_names
    r = model.evaluate(np.array([0.20, 1e-3, 0.0]))
    assert r.ok and r.scalars["stable"] == 1.0 and r.scalars["lambda1_re"] < 0.0
    assert r.fields["vel_p2"].shape == model.field_specs["vel_p2"].sample_shape


def test_core_ufe_does_not_import_uqkit():
    """Verify track separation: importing core ufe modules never pulls uqkit."""
    import subprocess
    import sys

    code = (
        "import sys, ufe, ufe.runner, ufe.qoi, ufe.cases, ufe.solvers, ufe.mesh; "
        "assert not any(m == 'uqkit' or m.startswith('uqkit.') for m in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_geometry_uq_model_surrogate_fail_guard_and_fd_forward_map(tmp_path):
    """S4 + S6 integration: morphed geometry parameters in CylinderModel, fixed template FieldSpecs,
    MESH_FAIL corner handling, and ForwardMap central-FD Jacobian fallback."""
    sp_default_geo = default_space("steady", include_geometry=True)
    assert tuple(sp_default_geo.names[3:]) == ("R", "cy", "aspect", "angle")

    space = ParamSpace(
        (
            Param("Ubar", Uniform(0.16, 0.24), role=Role.CALIBRATE),
            Param("R", Uniform(0.04, 0.06), role=Role.CALIBRATE),
            Param("cy", Uniform(0.16, 0.25), role=Role.CALIBRATE),
            Param("aspect", Uniform(0.8, 1.3), role=Role.UNCERTAIN, nominal=1.0),
            Param("angle", Uniform(-0.25, 0.25), role=Role.UNCERTAIN, nominal=0.0),
        )
    )
    model = CylinderModel(mode="steady", level="level0", space=space, fields=("vel", "p", "omega"))
    assert not callable(getattr(model, "gradient", None))

    # Pickle round-trip preserves gradient=None and template FieldSpecs
    m_pickled = pickle.loads(pickle.dumps(model))
    assert not callable(getattr(m_pickled, "gradient", None))
    assert m_pickled.field_specs["vel"].mesh_id == model.field_specs["vel"].mesh_id

    # Run 6 geometry-varying samples and fit consistent-M1 weighted POD + GP field surrogate
    ds = Study(model, Sobol(), tmp_path / "geo_study", seed=11).run(SerialExecutor(), n=6)
    assert ds.n == 6 and int((ds.status == Status.OK).sum()) == 6
    fs = FieldSurrogate(FieldPCA(), GaussianProcess, rank=3).fit(ds.U, ds.fields["vel"], ds.field_specs["vel"])
    pred = fs.predict_field(ds.U[:2])
    assert pred.shape == ds.fields["vel"][:2].shape and np.all(np.isfinite(pred))

    # ForwardMap cleanly falls back to central FD over morphed meshes when geometry parameters are calibrated
    fwd = ForwardMap(model, output=("cd", "cl"))
    assert not fwd.has_analytic_jacobian
    theta_cal = np.array([0.20, 0.05, 0.20])
    J = fwd.jacobian(theta_cal)
    assert J.shape == (2, 3) and np.all(np.isfinite(J))
    assert J[0, 1] > 0.0  # larger R increases confinement drag cd at Re ~ 20
    assert J[1, 2] < 0.0  # moving cylinder upward toward upper wall shifts steady lift cl negative

    # Out-of-domain overlapping geometry sample returns Status.MESH_FAIL cleanly
    res_fail = model.evaluate(np.array([0.20, 0.06, 0.04, 1.0, 0.0]))
    assert res_fail.status == Status.MESH_FAIL
    assert "overlaps" in res_fail.meta.get("message", "")

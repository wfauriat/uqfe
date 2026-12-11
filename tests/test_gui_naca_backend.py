"""Qt-free tests for Tab 8 backend (``ufe_gui.backend_naca``) and NACA ``RunBundle`` / ``RunJob`` support."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ufe.runner import run
from ufe.status import Status
from ufe_gui import backend as be
from ufe_gui import backend_naca as bn


def test_naca_presets_derived_and_view_bounds():
    for key in bn.NACA_PRESET_LABELS:
        cfg = bn.naca_preset(key)
        assert cfg.case == "airfoil_channel"
        d = bn.naca_derived(cfg)
        assert d["Re"] > 0 and d["chord"] > 0 and len(d["hash"]) == 16
        if cfg.numerics.solver != "steady":
            assert d["nsteps"] > 0

    sa_cfg = bn.naca_preset("naca0012-sa")
    assert sa_cfg.turbulence.model == "sa_neg"
    assert "SA-neg" in bn.naca_derived(sa_cfg)["regime"]

    info = bn.naca_param_info()
    assert {"aoa", "thickness", "camber", "camber_pos", "chord", "nu", "Ubar"} <= set(info)
    assert info["thickness"].default == pytest.approx(0.12)

    assert bn.suggest_naca_dt("level0", 1.0, 0.2) == pytest.approx(5.0e-4)
    assert bn.suggest_naca_dt("level1", 2.0, 0.2) == pytest.approx(1.75e-4)

    sa_c = bn.default_sa_constants()
    assert set(sa_c) == set(bn.NACA_SA_KEYS)
    assert sa_c["cb1"] == pytest.approx(0.1355)

    assert bn.naca_view_bounds(sa_cfg, "full channel") is None
    (x0, x1), (y0, y1) = bn.naca_view_bounds(sa_cfg, "airfoil")
    assert x0 < x1 and y0 < y1
    (wx0, wx1), (wy0, wy1) = bn.naca_view_bounds(sa_cfg, "near wake")
    assert wx1 > x1 and wy0 < y0 and wy1 > y1


def test_naca_outline_and_mesh_preview():
    cfg = bn.naca_preset("naca0012-steady")
    poly = bn.naca_outline(cfg, n_per_side=40)
    assert poly is not None and poly.shape == (81, 2)
    assert np.allclose(poly[0], poly[-1], atol=1e-6)

    # Invalid thickness -> outline returns None
    bad_thick = cfg.replace(mesh={"geometry": {"thickness": -0.1}})
    assert bn.naca_outline(bad_thick) is None

    # Valid mesh preview
    prev = bn.naca_mesh_preview(cfg)
    assert prev.ok and prev.points is not None and prev.cells is not None
    assert prev.quality["nt"] == len(prev.cells)
    assert prev.quality["min_angle_deg"] > 10.0

    # Airfoil intersecting channel wall -> MESH_FAIL as data
    bad_wall = cfg.replace(mesh={"geometry": {"cy": 0.02, "aoa": math.radians(15.0)}})
    prev_bad = bn.naca_mesh_preview(bad_wall)
    assert not prev_bad.ok and prev_bad.status == Status.MESH_FAIL.name and prev_bad.points is None


def test_naca_steady_job_and_bundle_roundtrip(tmp_path):
    cfg = bn.naca_preset("naca0012-steady")
    job = be.RunJob(cfg).start()
    events = job.wait(timeout=180)
    assert job.state == "done", job.error
    assert events and events[0]["stage"] == "setup"
    b = job.bundle
    assert b is not None and b.ok and b.steady
    assert b.summary["cd"] > 0 and b.summary["cl"] > 0

    views = b.field_views()
    assert {"|u|", "pressure", "vorticity"} <= set(views)
    assert views["|u|"].values.shape == (len(b.points),) and views["|u|"].vector is not None

    path = b.save(str(tmp_path / "naca_steady"))
    b2 = be.RunBundle.load(path)
    assert b2.config.hash == b.config.hash
    assert b2.config.case == "airfoil_channel"
    assert np.array_equal(b2.cells, b.cells)
    assert np.array_equal(b2.fields["vel"], b.fields["vel"])


def test_naca_sa_bundle_exposes_eddy_viscosity_view(tmp_path):
    cfg = bn.naca_preset("naca0012-sa").replace(
        physics={"nu": 2e-4, "Ubar": 1.0, "ramp": 0.0},
        numerics={"rans_tol": 1e-6, "rans_maxit": 40},
        outputs={"save_fields": True},
    )
    res = run(cfg)
    assert res.ok, res.message
    b = be.RunBundle.from_result(res)
    views = b.field_views()
    assert "nu_t / nu" in views
    nut_ratio = views["nu_t / nu"].values
    assert nut_ratio.shape == (len(b.points),) and np.all(np.isfinite(nut_ratio))
    assert float(nut_ratio.max()) > 0.0

    b2 = be.RunBundle.load(b.save(str(tmp_path / "naca_sa.npz")))
    assert "nu_t / nu" in b2.field_views()
    assert np.allclose(b2.field_views()["nu_t / nu"].values, nut_ratio)

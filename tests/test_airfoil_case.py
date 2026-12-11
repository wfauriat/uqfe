"""Tests for Naca4 curve descriptor, airfoil DistMesh template, morphing, and laminar steady/unsteady runs (P1)."""

from __future__ import annotations

import numpy as np
import pytest

from ufe.cases import FAMILIES, PRESETS, airfoil_channel
from ufe.config import MeshConfig, NumericsConfig, PhysicsConfig, RunConfig
from ufe.mesh import Mesh, Naca4
from ufe.runner import run
from ufe.status import Status


def test_naca4_curve_projection_and_sdf():
    c = Naca4(cx=0.5, cy=0.6, chord=0.2, thickness=0.12, camber=0.02, camber_pos=0.4, angle=np.radians(8.0))
    # LE and TE project onto themselves and have zero SDF
    le, te = c.le_point(), c.te_point()
    pts_end = np.vstack([le, te])
    assert np.max(c.distance(pts_end)) < 1e-13
    assert np.max(np.abs(c.project(pts_end) - pts_end)) < 1e-13

    # Points on upper and lower surfaces have zero SDF and project back to themselves
    s = np.linspace(0.02, 0.98, 25)
    up = c.surface(s, 1.0)
    lo = c.surface(s, -1.0)
    assert np.max(c.distance(up)) < 1e-12
    assert np.max(c.distance(lo)) < 1e-12
    assert np.max(np.linalg.norm(c.project(up) - up, axis=1)) < 1e-11
    assert np.max(np.linalg.norm(c.project(lo) - lo, axis=1)) < 1e-11

    # Chord midpoint is strictly inside (negative SDF), far point is outside (positive SDF)
    mid_in = c.body_to_world(np.array([0.05 * c.chord]), np.array([0.0]))
    far_out = np.array([[0.5, 1.1], [2.0, 0.6]])
    assert c.sdf(mid_in)[0] < -1e-3
    assert np.all(c.sdf(far_out) > 0.1)


def test_naca4_mesh_save_load_roundtrip(tmp_path):
    tmpl = airfoil_channel.template_mesh(MeshConfig(level="level0"))
    assert "airfoil" in tmpl.curves
    assert isinstance(tmpl.curves["airfoil"], Naca4)
    p = tmp_path / "airfoil.npz"
    tmpl.save(p)
    loaded = Mesh.load(p)
    assert loaded.mesh_id == tmpl.mesh_id
    assert loaded.template_id == tmpl.template_id
    assert loaded.curves["airfoil"] == tmpl.curves["airfoil"]


@pytest.mark.parametrize(
    "geom",
    [
        {"aoa": np.radians(10.0)},
        {"aoa": np.radians(-10.0)},
        {"aoa": np.radians(15.0)},
        {"thickness": 0.08, "camber": 0.02},
        {"thickness": 0.18, "camber": 0.04, "aoa": np.radians(6.0)},
        {"chord": 0.25, "cx": 0.55, "cy": 0.65},
    ],
)
def test_airfoil_morph_preserves_topology_and_quality(geom):
    tmpl = airfoil_channel.template_mesh(MeshConfig(level="level0"))
    m, qual = airfoil_channel.make_mesh_with_quality(MeshConfig(level="level0", geometry=geom))
    assert m.template_id == tmpl.template_id
    assert m.nv == tmpl.nv and m.nt == tmpl.nt
    assert np.array_equal(m.cells, tmpl.cells)
    assert qual.ok(min_angle=10.0, min_det_ratio=0.05)
    # Morphed airfoil vertices lie on the exact target Naca4 curve
    curve = m.curves["airfoil"]
    foil_pts = m.points[m.vertices_of("airfoil")]
    assert np.max(curve.distance(foil_pts)) < 1e-12


def test_airfoil_overlap_raises_mesh_fail():
    cfg = RunConfig(
        case="airfoil_channel",
        mesh=MeshConfig(level="level0", geometry={"cy": 0.01}),
        physics=PhysicsConfig(nu=2e-3, Ubar=1.0, ramp=0.0),
        numerics=NumericsConfig(solver="steady", T=0.0),
    )
    r = run(cfg)
    assert r.status == Status.MESH_FAIL


def test_airfoil_steady_symmetry_and_lift():
    assert "airfoil_channel" in FAMILIES
    # Symmetric NACA 0012 at AoA = 0, Re_c = 100 -> C_L ~ 0, C_D > 0, quadratic Newton convergence
    cfg0 = RunConfig(
        case="airfoil_channel",
        mesh=MeshConfig(level="level0", geometry={"aoa": 0.0}),
        physics=PhysicsConfig(nu=2e-3, Ubar=1.0, ramp=0.0),
        numerics=NumericsConfig(solver="steady", T=0.0),
    )
    r0 = run(cfg0)
    assert r0.ok, r0.message
    assert abs(r0.summary["cl"]) < 5e-3
    assert 0.1 < r0.summary["cd"] < 2.0
    assert r0.steady_state.orders and max(r0.steady_state.orders) > 1.7

    # Positive AoA = 6 deg -> positive lift, positive L/D
    cfg6 = cfg0.replace(mesh={"geometry": {"aoa": float(np.radians(6.0))}})
    r6 = run(cfg6)
    assert r6.ok, r6.message
    assert r6.summary["cl"] > 0.1
    assert r6.summary["ld"] > 0.2


def test_airfoil_steady_sensitivities_vs_fd():
    cfg = PRESETS["naca0012-steady"].replace(outputs={"sensitivities": ("nu", "Ubar", "tilt")})
    r = run(cfg)
    assert r.ok, r.message
    eps = 1e-5
    for name, base, upd in (
        ("nu", cfg.physics.nu, lambda v: cfg.replace(physics={"nu": v}, outputs={"sensitivities": ()})),
        ("Ubar", cfg.physics.Ubar, lambda v: cfg.replace(physics={"Ubar": v}, outputs={"sensitivities": ()})),
        ("tilt", cfg.physics.tilt, lambda v: cfg.replace(physics={"tilt": v}, outputs={"sensitivities": ()})),
    ):
        h = eps * max(abs(base), 1.0)
        rp = run(upd(base + h))
        rm = run(upd(base - h))
        assert rp.ok and rm.ok
        for q in ("cd", "cl", "dp"):
            fd = (rp.summary[q] - rm.summary[q]) / (2.0 * h)
            an = r.summary[f"d{q}_d{name}"]
            assert np.isclose(an, fd, rtol=1e-4, atol=1e-6), f"d{q}/d{name}: an={an}, fd={fd}"


def test_airfoil_unsteady_ipcs_short():
    # Short unsteady IPCS smoke run at AoA = 15 deg, Re_c = 200
    cfg = RunConfig(
        case="airfoil_channel",
        mesh=MeshConfig(level="level0", geometry={"aoa": float(np.radians(15.0))}),
        physics=PhysicsConfig(nu=1e-3, Ubar=1.0, ramp=0.05),
        numerics=NumericsConfig(solver="ipcs", dt=1e-3, T=0.05),
    )
    r = run(cfg)
    assert r.ok, r.message
    assert len(r.history["cl"]) > 10
    assert np.all(np.isfinite(r.history["cd"]))
    assert np.all(np.isfinite(r.history["cl"]))

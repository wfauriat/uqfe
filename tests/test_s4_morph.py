"""S4 tests: Ellipse curve descriptor, stiffened harmonic-extension mesh morphing, mesh-quality guards,
declarative CaseSpec & tag registry, fixed-topology geometry sweeps, and morphed-vs-DistMesh agreement."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ufe.cases import (
    FAMILIES,
    PRESETS,
    CaseSpec,
    get_case_spec,
    register_family,
)
from ufe.cases import cylinder_channel as cc
from ufe.config import SCHEMA_VERSION, MeshConfig, RunConfig
from ufe.fem import Space
from ufe.mesh import (
    Circle,
    Ellipse,
    HarmonicMorpher,
    Mesh,
    MeshError,
    annulus,
    check_mesh_quality,
    morph_mesh,
    rectangle,
)
from ufe.runner import load_result, run
from ufe.status import Status


def _elliptical_annulus(nr: int, nt: int, rx_in=0.5, ry_in=0.35, rx_out=1.1, ry_out=0.75, angle=0.35) -> Mesh:
    """Deform the structured annulus verification mesh onto concentric rotated ellipses."""
    base = annulus(nr, nt, r0=0.5, r1=1.0)
    P = base.points.copy()
    r = np.hypot(P[:, 0], P[:, 1])
    phi = np.arctan2(P[:, 1], P[:, 0])
    s = (r - 0.5) / 0.5
    rx = (1.0 - s) * rx_in + s * rx_out
    ry = (1.0 - s) * ry_in + s * ry_out
    ca, sa = np.cos(angle), np.sin(angle)
    ex, ey = rx * np.cos(phi), ry * np.sin(phi)
    P_ell = np.column_stack([ca * ex - sa * ey, sa * ex + ca * ey])
    curves = {
        "inner": Ellipse(0.0, 0.0, rx_in, ry_in, angle),
        "outer": Ellipse(0.0, 0.0, rx_out, ry_out, angle),
    }
    return Mesh(P_ell, base.cells, base.facets, base.facet_tags, curves)


def test_ellipse_projection_distance_area_order4_and_io(tmp_path, rng):
    ell = Ellipse(0.22, 0.19, 0.07, 0.04, angle=0.42)
    ca, sa = np.cos(ell.angle), np.sin(ell.angle)

    def pt_at(phi):
        ex, ey = ell.rx * np.cos(phi), ell.ry * np.sin(phi)
        return np.column_stack([ell.cx + ca * ex - sa * ey, ell.cy + sa * ex + ca * ey])

    # Chord midpoint between phi1 and phi2 projects to exact parametric midpoint (phi1 + phi2) / 2
    phi1 = np.linspace(-2.5, 2.0, 25)
    phi2 = phi1 + 0.18
    mid_chord = 0.5 * (pt_at(phi1) + pt_at(phi2))
    proj = ell.project(mid_chord)
    np.testing.assert_allclose(proj, pt_at(0.5 * (phi1 + phi2)), atol=1e-15)
    np.testing.assert_allclose(ell.distance(proj), 0.0, atol=1e-15)

    # Reduces identically to Circle when rx == ry
    circ = Circle(0.2, 0.2, 0.05)
    ell_c = Ellipse(0.2, 0.2, 0.05, 0.05, angle=0.7)
    pts = rng.uniform([0.1, 0.1], [0.3, 0.3], size=(30, 2))
    np.testing.assert_allclose(ell_c.project(pts), circ.project(pts), atol=1e-15)
    np.testing.assert_allclose(ell_c.distance(pts), circ.distance(pts), atol=1e-14)

    # Distance matches dense brute-force minimum distance on arbitrary points
    grid_phi = np.linspace(0.0, 2.0 * np.pi, 20000, endpoint=False)
    curve_pts = pt_at(grid_phi)
    qpts = rng.uniform([0.05, 0.05], [0.4, 0.35], size=(15, 2))
    brute = np.min(np.hypot(qpts[:, None, 0] - curve_pts[None, :, 0], qpts[:, None, 1] - curve_pts[None, :, 1]), axis=1)
    np.testing.assert_allclose(ell.distance(qpts), brute, atol=5e-7)

    # Isoparametric P2 area of elliptical annulus converges at O(h^4)
    exact_area = np.pi * (1.1 * 0.75 - 0.5 * 0.35)
    errs = []
    for n in (8, 16, 32):
        m = _elliptical_annulus(n // 4, n)
        S = Space(m, 2, 2)
        errs.append(abs(S.integrate(np.ones(S.ndof), 8) - exact_area))
    rates = np.log2(np.array(errs[:-1]) / errs[1:])
    assert rates.min() > 3.8, rates

    # Save/load round-trip preserves Ellipse, mesh_id, and template_id
    m_ell = _elliptical_annulus(2, 12)
    m_morphed = Mesh(m_ell.points * 1.01, m_ell.cells, m_ell.facets, m_ell.facet_tags,
                     {"inner": Ellipse(0.0, 0.0, 0.505, 0.3535, 0.35),
                      "outer": Ellipse(0.0, 0.0, 1.111, 0.7575, 0.35)},
                     template_id=m_ell.template_id)
    assert m_morphed.template_id == m_ell.mesh_id and m_morphed.mesh_id != m_ell.mesh_id
    p = tmp_path / "ell.npz"
    m_morphed.save(p)
    loaded = Mesh.load(p)
    assert loaded.mesh_id == m_morphed.mesh_id
    assert loaded.template_id == m_ell.template_id
    assert loaded.curves == m_morphed.curves


def test_harmonic_morpher_exact_invariants_and_wall_sliding():
    tmpl = cc.template_mesh(MeshConfig(level="level0"))
    morpher = HarmonicMorpher(tmpl, stiff_tags=("cylinder",), stiff_power=1.0)

    # 1. Zero displacement -> identically zero
    d0 = morpher.displacement({})
    assert np.array_equal(d0, np.zeros_like(tmpl.points))

    # 2. Rigid translation reproduced to round-off for non-uniform kappa
    shift = np.array([0.073, -0.041])
    d_tr = morpher.displacement({t: shift for t in tmpl.tags})
    np.testing.assert_allclose(d_tr, np.broadcast_to(shift, tmpl.points.shape), atol=1e-13)

    # 3. General affine displacement reproduced to round-off for uniform kappa (stiff_power=0)
    m_rect = rectangle(6, 5, 0.0, 2.0, 0.0, 1.0, jitter=0.15)
    morph_uni = HarmonicMorpher(m_rect, stiff_tags=(), stiff_power=0.0)
    A = np.array([[0.08, -0.03], [0.02, -0.05]])
    b = np.array([0.1, -0.04])
    aff = lambda x: x @ A.T + b  # noqa: E731
    d_aff = morph_uni.displacement({t: aff for t in m_rect.tags})
    np.testing.assert_allclose(d_aff, aff(m_rect.points), atol=1e-13)

    # 4. Incompatible corner displacements rejected
    with pytest.raises(MeshError, match="incompatible boundary displacements"):
        morph_uni.displacement({"left": np.array([0.1, 0.0]), "bottom": np.array([0.0, 0.0])})

    # 5. Tangential wall sliding gives better quality on large streamwise shift and preserves straight walls
    mc_fix = MeshConfig(level="level0", geometry={"cx": 0.34}, wall_slide=False, min_angle=5.0)
    mc_sld = MeshConfig(level="level0", geometry={"cx": 0.34}, wall_slide=True, min_angle=5.0)
    m_fix, q_fix = cc.make_mesh_with_quality(mc_fix)
    m_sld, q_sld = cc.make_mesh_with_quality(mc_sld)
    assert q_sld.min_angle_deg > q_fix.min_angle_deg + 8.0
    v_wall = m_sld.vertices_of("wall")
    y_wall = m_sld.points[v_wall, 1]
    assert np.all((np.abs(y_wall) < 1e-14) | (np.abs(y_wall - cc.DFG["H"]) < 1e-14))
    assert m_fix.template_id == tmpl.template_id == m_sld.template_id


def test_quality_guards_and_runner_mesh_fail(dfg2d1):
    tmpl = cc.template_mesh(dfg2d1.mesh)

    # 1. Obstacle overlapping channel wall -> Status.MESH_FAIL
    r_overlap = run(dfg2d1.replace(mesh={"geometry": {"cy": 0.04, "R": 0.05}}))
    assert r_overlap.status == Status.MESH_FAIL and "overlaps channel wall" in r_overlap.message

    # Rotated high-aspect ellipse overlapping wall via vertical extent ey
    r_ell_overlap = run(dfg2d1.replace(mesh={"geometry": {"cy": 0.08, "R": 0.05, "aspect": 3.0, "angle": 1.5}}))
    assert r_ell_overlap.status == Status.MESH_FAIL and "overlaps channel wall" in r_ell_overlap.message

    # 2. Angle threshold violation -> Status.MESH_FAIL
    r_ang = run(dfg2d1.replace(mesh={"geometry": {"R": 0.035}, "min_angle": 35.0}))
    assert r_ang.status == Status.MESH_FAIL and "min angle" in r_ang.message

    # 3. Inverted interior triangle caught by check_mesh_quality
    bad_pts = tmpl.points.copy()
    c0 = tmpl.cells[0]
    bad_pts[c0[0]] = 2.0 * bad_pts[c0[1]] - bad_pts[c0[0]]
    with pytest.raises(MeshError, match="inverted"):
        check_mesh_quality(bad_pts, tmpl)

    # 4. Folded isoparametric P2 curved cell (wildly offset circle projecting edge midpoints across cells)
    with pytest.raises(MeshError, match="folded|detJ"):
        morph_mesh(tmpl, {}, curves={"cylinder": Circle(0.2, 0.2, 0.40)})


def test_case_spec_tag_registry_and_schema_compat(dfg2d1, dfg2d2):
    spec = get_case_spec(FAMILIES, "cylinder_channel")
    assert isinstance(spec, CaseSpec) and spec is cc.CASE_SPEC
    assert spec.tag_names == ("cylinder", "inflow", "outflow", "wall")
    assert spec.obstacle_tags == ("cylinder",)
    assert spec.sensitivity_params == ("nu", "Ubar", "tilt")
    assert set(spec.geometry_params) == {"L", "H", "cx", "cy", "R", "aspect", "angle"}

    # Unknown geometry key rejected as MESH_FAIL (never silently ignored)
    r_bad_key = run(dfg2d1.replace(mesh={"geometry": {"radius_typo": 0.06}}))
    assert r_bad_key.status == Status.MESH_FAIL and "unknown geometry parameter" in r_bad_key.message

    # Unregistered / missing mesh boundary tags rejected by validate_mesh
    m_rect = rectangle(3, 3)
    with pytest.raises(MeshError, match="mesh tag mismatch"):
        spec.validate_mesh(m_rect)

    # Invalid case plugin rejected by register_family
    reg = {}
    with pytest.raises(TypeError, match="CASE_SPEC"):
        register_family(reg, SimpleNamespace(setup=lambda cfg: None))

    # Schema v1, v2, v3 configs load cleanly into v4
    for sv in ("ufe.run/1", "ufe.run/2", "ufe.run/3"):
        d = dfg2d2.to_dict()
        for k in ("morph", "wall_slide", "min_angle", "min_det_ratio"):
            d["mesh"].pop(k)
        d["schema_version"] = sv
        loaded = RunConfig.from_dict(d)
        assert loaded == dfg2d2 and loaded.schema_version == SCHEMA_VERSION


def test_topology_invariance_smooth_sweeps_and_morphed_vs_distmesh(tmp_path):
    base = PRESETS["dfg-2d1"]
    tmpl = cc.template_mesh(base.mesh)
    assert cc.make_mesh(base.mesh) is tmpl
    assert tmpl.mesh_id == tmpl.template_id

    # 1. cy sweep across channel centreline y = H/2 = 0.205: invariant connectivity + monotone sign-flipping lift
    cys = [0.16, 0.205, 0.25]
    cls = []
    for cy in cys:
        r = run(base.replace(mesh={"geometry": {"cy": cy}}, outputs={"save_fields": True}))
        assert r.ok, r.message
        assert r.template_id == tmpl.template_id and r.mesh_id != tmpl.mesh_id
        assert r.fields["vel"].shape == (tmpl.nv, 2)
        cls.append(r.summary["cl"])
    assert cls[0] > 0.10 and abs(cls[1]) < 5e-3 and cls[2] < -0.10

    # 2. Ellipse pitch-angle sweep + persistence of template_id
    r_neg = run(base.replace(mesh={"geometry": {"aspect": 1.35, "angle": -0.3}}), str(tmp_path / "ell_neg"))
    r_pos = run(base.replace(mesh={"geometry": {"aspect": 1.35, "angle": +0.3}}))
    assert r_neg.ok and r_pos.ok
    assert r_neg.template_id == tmpl.template_id == r_pos.template_id
    assert r_neg.summary["cl"] > 0.5 and r_pos.summary["cl"] < -0.5
    assert load_result(r_neg.path).template_id == tmpl.template_id

    # 3. Morphed (fixed nv) vs independent fresh DistMesh (varying nv) agreement at R = 0.06
    cfg_morph = base.replace(mesh={"geometry": {"R": 0.06}, "morph": True})
    cfg_fresh = base.replace(mesh={"geometry": {"R": 0.06}, "morph": False})
    m_morph = cc.make_mesh(cfg_morph.mesh)
    m_fresh = cc.make_mesh(cfg_fresh.mesh)
    assert m_morph.nv == tmpl.nv and np.array_equal(m_morph.cells, tmpl.cells)
    assert m_fresh.nv != tmpl.nv
    rm = run(cfg_morph)
    rf = run(cfg_fresh)
    assert rm.ok and rf.ok
    assert abs(rm.summary["cd"] - rf.summary["cd"]) / rf.summary["cd"] < 1e-3
    assert abs(rm.summary["dp"] - rf.summary["dp"]) / rf.summary["dp"] < 5e-3
    assert abs(rm.summary["La"] - rf.summary["La"]) / rf.summary["La"] < 5e-3

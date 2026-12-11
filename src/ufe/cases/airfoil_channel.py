"""Case family ``airfoil_channel``: 2D flow past a NACA 4-digit airfoil in a channel.

Boundary tags (registered in ``CASE_SPEC``): ``inflow`` (x = 0), ``outflow`` (x = L), ``wall`` (y = 0, H, free-slip
``u_y = 0`` by default for low-blockage open-flow approximation), ``airfoil`` (closed-TE :class:`~ufe.mesh.Naca4`).
Inflow: uniform speed ``Ubar * (1 + tilt * (2y/H - 1))`` (flow-rate preserving), cosine ramp over ``ramp`` time units;
no-slip on the airfoil; do-nothing outflow with ``p = 0``.

Geometry parameters (``MeshConfig.geometry``): ``L, H, cx, cy, chord, thickness, camber, camber_pos, aoa`` (``aoa`` in
radians, positive = nose-up into ``+x`` flow).  With ``MeshConfig.morph = True`` (default), geometry variations deform
one cached NACA 0012 template mesh at ``DEFAULT_GEOMETRY`` by stiffened harmonic extension
(:class:`~ufe.mesh.HarmonicMorpher`), keeping connectivity and ``template_id`` invariant across parameter space.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ufe.cases.spec import CaseSpec, ParamSpec, TagSpec
from ufe.config import MeshConfig, RunConfig, canonical_json
from ufe.fem import GeometryMap, Space
from ufe.mesh import (
    HarmonicMorpher,
    Mesh,
    MeshError,
    MeshQuality,
    Naca4,
    check_mesh_quality,
    distmesh,
    drect,
    mesh_quality,
)
from ufe.physics import SAConstants, SAOperators, TaylorHoodOperators
from ufe.qoi import force_coefficients, point_matrix
from ufe.solvers import IPCS, SteadyNS, SteadyRANS
from ufe.solvers.sensitivity import force_sensitivities, state_sensitivities
from ufe.solvers.stability import leading_eigenpairs
from ufe.status import SolverFailure

__all__ = [
    "AirfoilSetup",
    "CASE_SPEC",
    "DEFAULT_GEOMETRY",
    "GEOMETRY_PARAMS",
    "LEVELS",
    "SENSITIVITY_PARAMS",
    "ST_ONSET",
    "airfoil_probes",
    "distmesh_airfoil",
    "geometry",
    "inflow_profile",
    "inflow_profile_dtilt",
    "make_mesh",
    "make_mesh_with_quality",
    "setup",
    "template_mesh",
]

DEFAULT_GEOMETRY = dict(
    L=2.6,
    H=1.2,
    cx=0.5,
    cy=0.6,
    chord=0.2,
    thickness=0.12,
    camber=0.0,
    camber_pos=0.4,
    aoa=0.0,
)

# Mesh levels: level0 (~2.2k-3.2k cells, fast UQ/tests), level1 (~4.5k-6k), level2 (~8.5k-11k)
LEVELS = {
    "level0": dict(
        h_le=0.005, h_te=0.005, h_foil=0.009, grow=0.26, h_wake=0.028, wake_grow=0.24, h_max=0.095, wake_len=1.8,
    ),
    "level1": dict(
        h_le=0.0032, h_te=0.0032, h_foil=0.006, grow=0.22, h_wake=0.020, wake_grow=0.19, h_max=0.070, wake_len=1.9,
    ),
    "level2": dict(
        h_le=0.0022, h_te=0.0022, h_foil=0.0042, grow=0.17, h_wake=0.014, wake_grow=0.15, h_max=0.052, wake_len=2.0,
    ),
}

SENSITIVITY_PARAMS = ("nu", "Ubar", "tilt")
GEOMETRY_PARAMS = ("cx", "cy", "chord", "thickness", "camber", "camber_pos", "aoa", "H", "L")
ST_ONSET = 0.22

CASE_SPEC = CaseSpec(
    name="airfoil_channel",
    tags={
        "inflow": TagSpec("inflow", "inflow", curved=False, slide_axis=0, description="Uniform channel inlet x = 0"),
        "outflow": TagSpec("outflow", "outflow", curved=False, slide_axis=0, description="Natural outflow x = L"),
        "wall": TagSpec("wall", "symmetry", curved=False, slide_axis=1, description="Free-slip walls y = 0, H"),
        "airfoil": TagSpec("airfoil", "obstacle", curved=True, slide_axis=None, description="NACA 4-digit airfoil"),
    },
    params={
        "nu": ParamSpec("nu", "physics", 1.0e-3, (1.0e-5, 5.0e-3), analytic_sensitivity=True,
                        description="Kinematic viscosity"),
        "Ubar": ParamSpec("Ubar", "physics", 1.0, (0.1, 2.0), analytic_sensitivity=True,
                          description="Free-stream inflow speed"),
        "tilt": ParamSpec("tilt", "physics", 0.0, (-0.3, 0.3), analytic_sensitivity=True,
                          description="Flow-rate-preserving inflow shear"),
        "ramp": ParamSpec("ramp", "physics", 0.5, (0.0, 2.0), analytic_sensitivity=False,
                          description="Cosine start-up ramp duration"),
        "cx": ParamSpec("cx", "geometry", 0.5, (0.35, 0.70), description="Quarter-chord x"),
        "cy": ParamSpec("cy", "geometry", 0.6, (0.40, 0.80), description="Quarter-chord y"),
        "chord": ParamSpec("chord", "geometry", 0.2, (0.14, 0.28), description="Airfoil chord length c"),
        "thickness": ParamSpec("thickness", "geometry", 0.12, (0.08, 0.20), description="Max thickness ratio t/c"),
        "camber": ParamSpec("camber", "geometry", 0.0, (-0.04, 0.06), description="Max camber ratio m/c"),
        "camber_pos": ParamSpec("camber_pos", "geometry", 0.4, (0.25, 0.60), description="Max camber position p/c"),
        "aoa": ParamSpec("aoa", "geometry", 0.0, (-0.35, 0.35), description="Angle of attack (rad, positive nose-up)"),
        "H": ParamSpec("H", "geometry", 1.2, (0.9, 1.6), description="Channel height"),
        "L": ParamSpec("L", "geometry", 2.6, (2.0, 3.4), description="Channel length"),
    },
    default_geometry=DEFAULT_GEOMETRY,
    levels=tuple(LEVELS),
    description="2D flow past a NACA 4-digit airfoil in a free-slip wind-tunnel channel.",
)


def geometry(mc: MeshConfig) -> dict[str, float]:
    """Validate and merge ``mc.geometry`` onto :data:`DEFAULT_GEOMETRY`."""
    return CASE_SPEC.validate_geometry(mc.geometry)


def _airfoil_curve(g: Mapping[str, float]) -> Naca4:
    """Validate physical clearances of ``g`` and return the :class:`~ufe.mesh.Naca4` curve."""
    L, H = float(g["L"]), float(g["H"])
    if L <= 0.0 or H <= 0.0:
        raise MeshError(f"channel dimensions must be positive, got L={L}, H={H}")
    curve = Naca4(
        cx=float(g["cx"]),
        cy=float(g["cy"]),
        chord=float(g["chord"]),
        thickness=float(g["thickness"]),
        camber=float(g["camber"]),
        camber_pos=float(g["camber_pos"]),
        angle=float(g["aoa"]),
    )
    # Check bounding box of airfoil surface stays strictly inside (0, L) x (0, H)
    s = np.linspace(0.0, 1.0, 65)
    pts = np.vstack([curve.surface(s, 1.0), curve.surface(s, -1.0)])
    xmin, ymin = float(pts[:, 0].min()), float(pts[:, 1].min())
    xmax, ymax = float(pts[:, 0].max()), float(pts[:, 1].max())
    if xmin <= 0.0 or xmax >= L:
        raise MeshError(f"airfoil overlaps inflow/outflow: x in [{xmin:.4g}, {xmax:.4g}] outside (0, {L:.4g})")
    if ymin <= 0.0 or ymax >= H:
        raise MeshError(f"airfoil overlaps channel wall: y in [{ymin:.4g}, {ymax:.4g}] outside (0, {H:.4g})")
    return curve


def airfoil_probes(g: Mapping[str, float]) -> list[tuple[float, float]]:
    """Leading-edge and trailing-edge coordinates ``[LE, TE]`` (pinned mesh vertices)."""
    c = _airfoil_curve(g)
    le, te = c.le_point(), c.te_point()
    return [(float(le[0]), float(le[1])), (float(te[0]), float(te[1]))]


def size_airfoil(
    p: np.ndarray,
    g: Mapping[str, float],
    curve: Naca4,
    *,
    h_le: float = 0.005,
    h_te: float = 0.005,
    h_foil: float = 0.009,
    grow: float = 0.26,
    h_wake: float = 0.028,
    wake_grow: float = 0.24,
    h_max: float = 0.095,
    wake_len: float = 1.8,
) -> np.ndarray:
    """Target edge length: finest at LE/TE, fine along foil chord, refined wake corridor, capped at ``h_max``."""
    le, te = curve.le_point(), curve.te_point()
    d_le = np.hypot(p[:, 0] - le[0], p[:, 1] - le[1])
    d_te = np.hypot(p[:, 0] - te[0], p[:, 1] - te[1])
    # Fast distance to chord segment [LE, TE] (approximates surface distance to O(t/2) in 0.05 ms)
    v = te - le
    v2 = float(v[0] * v[0] + v[1] * v[1])
    t_seg = np.clip(((p[:, 0] - le[0]) * v[0] + (p[:, 1] - le[1]) * v[1]) / v2, 0.0, 1.0)
    d_chord = np.hypot(p[:, 0] - (le[0] + t_seg * v[0]), p[:, 1] - (le[1] + t_seg * v[1]))
    d_foil = np.maximum(d_chord - 0.5 * curve.thickness * curve.chord, 0.0)
    h1 = np.minimum(h_le + grow * d_le, h_te + grow * d_te)
    h2 = h_foil + grow * d_foil
    xs = np.clip(p[:, 0], te[0], min(float(g["L"]), te[0] + wake_len))
    dw = np.hypot(p[:, 0] - xs, p[:, 1] - te[1])
    h3 = h_wake + wake_grow * dw
    return np.minimum(np.minimum(np.minimum(h1, h2), h3), h_max)


def distmesh_airfoil(g: Mapping[str, float], maxit: int = 500, seed: int = 1, min_angle: float = 10.0, **hkw):
    """DistMesh triangulation of the airfoil channel; pins 4 outer corners + exact LE and TE vertices."""
    L, H = float(g["L"]), float(g["H"])
    curve = _airfoil_curve(g)
    le, te = curve.le_point(), curve.te_point()
    seg_a, seg_b = curve.polyline_segments(n_per_side=64)

    def sdf(p: np.ndarray) -> np.ndarray:
        return np.maximum(drect(p, L, H), -curve.fast_sdf(p, seg_a, seg_b))

    def hf(p: np.ndarray) -> np.ndarray:
        return size_airfoil(p, g, curve, **hkw)

    pfix = np.array([[0.0, 0.0], [L, 0.0], [0.0, H], [L, H], [le[0], le[1]], [te[0], te[1]]], float)
    nfix = len(pfix)
    h0 = float(min(hf(le[None, :])[0], hf(te[None, :])[0]))

    def snap(p: np.ndarray, hp: np.ndarray) -> np.ndarray:
        p = p.copy()
        # Keep pfix untouched (corners + exact LE/TE)
        q = p[nfix:]
        hq = hp[nfix:]
        for c, val in ((0, 0.0), (0, L), (1, 0.0), (1, H)):
            m = np.abs(q[:, c] - val) < 0.3 * hq
            q[m, c] = val
        d_foil = np.abs(curve.fast_sdf(q, seg_a, seg_b))
        m_foil = d_foil < 0.35 * hq
        if np.any(m_foil):
            q[m_foil] = curve.project(q[m_foil])
        p[nfix:] = q
        return p

    return distmesh(sdf, hf, (0.0, 0.0, L, H), pfix, h0=h0, snap_fn=snap, maxit=maxit, seed=seed, min_angle=min_angle)


def _tagger(g: Mapping[str, float], curve: Naca4, tol: float = 1e-7):
    def tag(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        t = np.full(len(a), "", dtype=object)
        on = lambda v, c: (np.abs(a[:, c] - v) < tol) & (np.abs(b[:, c] - v) < tol)  # noqa: E731
        t[on(0.0, 1) | on(g["H"], 1)] = "wall"
        t[on(0.0, 0)] = "inflow"
        t[on(g["L"], 0)] = "outflow"
        rem = t == ""
        if np.any(rem):
            da = curve.distance(a[rem])
            db = curve.distance(b[rem])
            ok = (da < 1e-5) & (db < 1e-5)
            idx = np.where(rem)[0]
            t[idx[ok]] = "airfoil"
        return t.astype(str)

    return tag


@lru_cache(maxsize=8)
def _template_bundle(
    level: str, params_key: str, seed: int, wall_slide: bool
) -> tuple[Mesh, HarmonicMorpher, MeshQuality, np.ndarray, np.ndarray, np.ndarray]:
    if level not in LEVELS:
        raise MeshError(f"unknown mesh level {level!r} (have {sorted(LEVELS)})")
    hkw = dict(LEVELS[level])
    hkw.update(json.loads(params_key))
    g0 = DEFAULT_GEOMETRY
    curve0 = _airfoil_curve(g0)
    P, T = distmesh_airfoil(g0, seed=seed, **hkw)
    tmpl = Mesh.from_triangulation(P, T, _tagger(g0, curve0), {"airfoil": curve0})
    CASE_SPEC.validate_mesh(tmpl)
    slide = CASE_SPEC.slide_tags if wall_slide else None
    morpher = HarmonicMorpher(tmpl, stiff_tags=CASE_SPEC.obstacle_tags, stiff_power=1.5, slide_tags=slide)
    qual = mesh_quality(tmpl, tmpl, tmpl.curves, geometry_order=2)
    # Cache (s, side) on the reference airfoil vertices for smooth closed-form morphing
    foil_v = tmpl.vertices_of("airfoil")
    foil_pts = tmpl.points[foil_v]
    s_tmpl, side_tmpl = curve0.classify_vertices(foil_pts)
    # Pin exact LE / TE parameters
    le0, te0 = curve0.le_point(), curve0.te_point()
    s_tmpl = np.where(np.hypot(foil_pts[:, 0] - le0[0], foil_pts[:, 1] - le0[1]) < 1e-10, 0.0, s_tmpl)
    s_tmpl = np.where(np.hypot(foil_pts[:, 0] - te0[0], foil_pts[:, 1] - te0[1]) < 1e-10, 1.0, s_tmpl)
    return tmpl, morpher, qual, foil_v, s_tmpl, side_tmpl


def template_mesh(mc: MeshConfig | None = None) -> Mesh:
    """Reference NACA 0012 template mesh at :data:`DEFAULT_GEOMETRY`."""
    mc = MeshConfig() if mc is None else mc
    return _template_bundle(mc.level, canonical_json(mc.params), mc.seed, mc.wall_slide)[0]


@lru_cache(maxsize=16)
def _make_mesh_with_quality_cached(key: str) -> tuple[Mesh, MeshQuality]:
    mc = MeshConfig(**json.loads(key))
    if mc.level not in LEVELS:
        raise MeshError(f"unknown mesh level {mc.level!r} (have {sorted(LEVELS)})")
    g = geometry(mc)
    curve = _airfoil_curve(g)

    if mc.morph:
        tmpl, morpher, tmpl_qual, foil_v, s_tmpl, side_tmpl = _template_bundle(
            mc.level, canonical_json(mc.params), mc.seed, mc.wall_slide
        )
        g0 = DEFAULT_GEOMETRY
        if all(g[k] == g0[k] for k in g0):
            check_mesh_quality(
                tmpl, tmpl, tmpl.curves, geometry_order=mc.geometry_order,
                min_angle=mc.min_angle, min_det_ratio=mc.min_det_ratio,
            )
            return tmpl, tmpl_qual

        sx, sy = g["L"] / g0["L"] - 1.0, g["H"] / g0["H"] - 1.0

        def outer_disp(pts: np.ndarray) -> np.ndarray:
            return np.column_stack([sx * pts[:, 0], sy * pts[:, 1]])

        # Target positions for every airfoil vertex (in the same order as tmpl.vertices_of("airfoil"))
        target_foil = curve.surface(s_tmpl, side_tmpl)
        disp_foil = target_foil - tmpl.points[foil_v]

        disp = {t: outer_disp for t in CASE_SPEC.outer_tags}
        disp["airfoil"] = disp_foil
        m, qual = morpher.morph(
            disp,
            curves={"airfoil": curve},
            geometry_order=mc.geometry_order,
            min_angle=mc.min_angle,
            min_det_ratio=mc.min_det_ratio,
        )
        CASE_SPEC.validate_mesh(m)
        return m, qual

    hkw = dict(LEVELS[mc.level])
    hkw.update(mc.params)
    P, T = distmesh_airfoil(g, seed=mc.seed, min_angle=mc.min_angle, **hkw)
    m = Mesh.from_triangulation(P, T, _tagger(g, curve), {"airfoil": curve})
    CASE_SPEC.validate_mesh(m)
    qual = check_mesh_quality(
        m, m, m.curves, geometry_order=mc.geometry_order,
        min_angle=mc.min_angle, min_det_ratio=mc.min_det_ratio,
    )
    return m, qual


def make_mesh_with_quality(mc: MeshConfig) -> tuple[Mesh, MeshQuality]:
    return _make_mesh_with_quality_cached(canonical_json(mc))


def make_mesh(mc: MeshConfig) -> Mesh:
    return make_mesh_with_quality(mc)[0]


def inflow_profile(g: Mapping[str, float], Ubar: float, tilt: float = 0.0, ramp: float = 0.5):
    """Uniform free-stream inflow with optional linear shear ``tilt`` (flow-rate preserving) and cosine ramp."""
    H = float(g["H"])

    def u_in(x: np.ndarray, t: float) -> np.ndarray:
        s = 1.0 if ramp <= 0.0 or t >= ramp else 0.5 * (1.0 - np.cos(np.pi * t / ramp))
        y = x[:, 1]
        ux = s * Ubar * (1.0 + tilt * (2.0 * y / H - 1.0))
        return np.column_stack([ux, np.zeros_like(ux)])

    return u_in


def inflow_profile_dtilt(g: Mapping[str, float], Ubar: float):
    """Derivative of the steady inflow profile with respect to ``tilt``."""
    H = float(g["H"])

    def du_in(x: np.ndarray, _t: float) -> np.ndarray:
        y = x[:, 1]
        return np.column_stack([Ubar * (2.0 * y / H - 1.0), np.zeros_like(y)])

    return du_in


@dataclass
class AirfoilSetup:
    cfg: RunConfig
    mesh: Mesh
    V: Space
    Q: Space
    ops: TaylorHoodOperators
    solver: IPCS | SteadyNS
    D: float                  # chord length c (runner uses setup.D for Strouhal number)
    u_peak: float
    probes: object
    mesh_quality: MeshQuality | None = None

    def qoi(self, forces=None, p=None) -> dict[str, float]:
        f = self.solver.forces["airfoil"] if forces is None else forces["airfoil"]
        cd, cl = force_coefficients(f, self.cfg.physics.Ubar, self.D)
        pp = self.probes @ (self.solver.p if p is None else p)
        return dict(cd=float(cd), cl=float(cl), dp=float(pp[0] - pp[1]))

    def pitching_moment(self, x: np.ndarray) -> float:
        """Variational pitching moment coefficient ``C_M`` about quarter-chord (positive = nose-up)."""
        if not isinstance(self.solver, SteadyNS):
            return float("nan")
        g = geometry(self.cfg.mesh)
        R = self.solver.residual(x)
        c = self.solver._force_rows["airfoil"]
        coords = self.V.dof_coords[c]
        fx = -R[c]
        fy = -R[self.solver.nd + c]
        # Nose-up (CW in (x, y)) torque about (cx, cy): (y - cy) * fx - (x - cx) * fy
        M = float(np.sum((coords[:, 1] - g["cy"]) * fx - (coords[:, 0] - g["cx"]) * fy))
        return 2.0 * M / (self.cfg.physics.Ubar ** 2 * self.D ** 2)

    @property
    def omega_guess(self) -> float:
        return 2.0 * np.pi * ST_ONSET * self.cfg.physics.Ubar / self.D

    def default_shifts(self) -> tuple[complex, ...]:
        w = self.omega_guess
        return (0.0, 1j * w, 2j * w)

    def param_derivatives(self, r, names) -> dict[str, tuple]:
        s, g, ph = self.solver, geometry(self.cfg.mesh), self.cfg.physics
        out = {}
        for name in names:
            if name == "nu":
                out[name] = (s.dR_dnu(r.x), None)
            elif name == "Ubar":
                bc = {"inflow": inflow_profile(g, 1.0, ph.tilt, ramp=0.0), "airfoil": 0.0}
                out[name] = (None, s.bc_values(bc=bc))
            elif name == "tilt":
                bc = {"inflow": inflow_profile_dtilt(g, ph.Ubar), "airfoil": 0.0}
                out[name] = (None, s.bc_values(bc=bc))
            else:
                raise ValueError(f"unknown sensitivity parameter {name!r} (have {SENSITIVITY_PARAMS})")
        return out

    def qoi_sensitivities(self, r, names) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        s, Ubar = self.solver, self.cfg.physics.Ubar
        pd = self.param_derivatives(r, names)
        dxs = state_sensitivities(s, r, pd)
        cd, cl = force_coefficients(r.forces["airfoil"], Ubar, self.D)
        out = {}
        for name, dx in dxs.items():
            dF = force_sensitivities(s, r, dx, pd[name][0], "airfoil")
            dC = 2.0 * dF / (Ubar ** 2 * self.D)
            if name == "Ubar":
                dC = dC - 2.0 * np.array([cd, cl]) / Ubar
            _, dp = s.split(dx)
            pp = self.probes @ dp
            out[f"dcd_d{name}"], out[f"dcl_d{name}"] = float(dC[0]), float(dC[1])
            out[f"ddp_d{name}"] = float(pp[0] - pp[1])
        return out, dxs

    def solve_steady(self) -> tuple[dict[str, float], object]:
        nm, oc, ph, tb = self.cfg.numerics, self.cfg.outputs, self.cfg.physics, self.cfg.turbulence
        if isinstance(self.solver, SteadyRANS):
            nu0 = ph.Ubar * self.D / 200.0 if nm.continuation else None
            r = self.solver.solve(
                chi_inf=tb.chi_inf, tol=nm.rans_tol, maxit=nm.rans_maxit,
                relax_u=nm.rans_relax_u, ptc_dtau0=nm.ptc_dtau0, continuation_nu0=nu0,
            )
            q = self.qoi(r.forces, r.p)
            ns_s = self.solver.ns
            # Pitching moment from variable-nu residual
            g = geometry(self.cfg.mesh)
            R = ns_s.residual(r.x)
            c = ns_s._force_rows["airfoil"]
            coords = self.V.dof_coords[c]
            fx, fy = -R[c], -R[ns_s.nd + c]
            M = float(np.sum((coords[:, 1] - g["cy"]) * fx - (coords[:, 0] - g["cx"]) * fy))
            cm = 2.0 * M / (ph.Ubar ** 2 * self.D ** 2)
            ld = float(q["cl"] / q["cd"]) if abs(q["cd"]) > 1e-15 else float("nan")
            nut_max = float(np.max(r.nu_t) / ph.nu) if r.nu_t is not None else 0.0
            q.update(
                cm=cm, ld=ld, nut_max_ratio=nut_max, iterations=r.iterations,
                method=r.method, stages=r.stages, residual=r.residual,
                sa_residual=r.sa_residuals[-1] if r.sa_residuals else float("nan"),
            )
            if self.mesh_quality is not None:
                q.update(min_angle_deg=self.mesh_quality.min_angle_deg, min_det_ratio=self.mesh_quality.min_det_ratio)
            return q, r

        nu0 = ph.Ubar * self.D / 20.0 if nm.continuation else None
        r = self.solver.solve(
            tol=nm.tol, maxit=nm.maxit, method=nm.steady_method,
            picard_warmup=nm.picard_warmup, continuation_nu0=nu0,
        )
        q = self.qoi(r.forces, r.p)
        cm = self.pitching_moment(r.x)
        ld = float(q["cl"] / q["cd"]) if abs(q["cd"]) > 1e-15 else float("nan")
        q.update(cm=cm, ld=ld, iterations=r.iterations, method=r.method, stages=r.stages, residual=r.residual)
        if self.mesh_quality is not None:
            q.update(min_angle_deg=self.mesh_quality.min_angle_deg, min_det_ratio=self.mesh_quality.min_det_ratio)
        try:
            if oc.sensitivities:
                dq, dxs = self.qoi_sensitivities(r, oc.sensitivities)
                q.update(dq)
                if oc.save_fields:
                    for name, dx in dxs.items():
                        dU, dp = self.solver.split(dx)
                        r.extras[f"dU_d{name}"], r.extras[f"dp_d{name}"] = dU, dp
            if oc.stability > 0:
                ep = leading_eigenpairs(self.solver, r, n_eig=oc.stability, shifts=self.default_shifts())
                lam = ep.leading
                q.update(lambda1_re=lam.real, lambda1_im=lam.imag, stable=ep.stable,
                         St_lin=abs(lam.imag) * self.D / (2.0 * np.pi * ph.Ubar))
                if oc.save_fields:
                    nd = self.solver.nd
                    m = ep.modes[:2 * nd].T.reshape(-1, 2, nd).transpose(0, 2, 1)
                    r.extras.update(eigvals=ep.values, modes_re=m.real, modes_im=m.imag)
        except SolverFailure as e:
            raise SolverFailure(e.status, f"steady solution converged, but: {e.message}", summary=q) from e
        return q, r


@lru_cache(maxsize=8)
def _build_base_cached(mc_key: str, quad_degree: int):
    mc = MeshConfig(**json.loads(mc_key))
    g = geometry(mc)
    mesh, qual = make_mesh_with_quality(mc)
    geo = GeometryMap(mesh, mc.geometry_order)
    V, Q = Space(mesh, 2, geo), Space(mesh, 1, geo)
    ops = TaylorHoodOperators(V, Q, degree=quad_degree)
    probes = point_matrix(Q, airfoil_probes(g))
    return mesh, V, Q, ops, probes, qual


def setup(cfg: RunConfig, mesh: Mesh | None = None) -> AirfoilSetup:
    mc, ph, nm, tb = cfg.mesh, cfg.physics, cfg.numerics, cfg.turbulence
    g = geometry(mc)
    if mesh is None:
        mesh, V, Q, ops, probes, qual = _build_base_cached(canonical_json(mc), nm.quad_degree)
    else:
        CASE_SPEC.validate_mesh(mesh, require_curves=(mc.geometry_order == 2))
        qual = mesh_quality(mesh, mesh, mesh.curves, geometry_order=mc.geometry_order)
        geo = GeometryMap(mesh, mc.geometry_order)
        V, Q = Space(mesh, 2, geo), Space(mesh, 1, geo)
        ops = TaylorHoodOperators(V, Q, degree=nm.quad_degree)
        probes = point_matrix(Q, airfoil_probes(g))
    if nm.solver == "ipcs":
        if tb.model != "none":
            raise NotImplementedError(f"turbulence model {tb.model!r} is supported for steady RANS only")
        bc = {"inflow": inflow_profile(g, ph.Ubar, ph.tilt, ph.ramp), "airfoil": 0.0}
        solver = IPCS(
            ops, ph.nu, nm.dt, bc, pressure_dirichlet=("outflow",),
            lumped_projection=nm.lumped_projection, convect=nm.convect,
            force_tags=("airfoil",), slip_y_tags=("wall",),
        )
    elif nm.solver == "steady":
        bc = {"inflow": inflow_profile(g, ph.Ubar, ph.tilt, ramp=0.0), "airfoil": 0.0}
        ns_solver = SteadyNS(
            ops, ph.nu, bc, pin_pressure=False, force_tags=("airfoil",),
            method=nm.steady_method, slip_y_tags=("wall",),
        )
        if tb.model == "none":
            solver = ns_solver
        elif tb.model == "sa_neg":
            S = Q if tb.sa_order == 1 else V
            sa_ops = SAOperators(
                V, S, wall_tags=("airfoil",), degree=nm.quad_degree,
                constants=SAConstants.from_overrides(tb.params), supg=tb.supg,
            )
            sa_bc = {"inflow": tb.chi_inf * ph.nu, "airfoil": 0.0}
            solver = SteadyRANS(ns_solver, sa_ops, sa_bc)
        else:
            raise ValueError(f"unknown turbulence model {tb.model!r} (have: 'none', 'sa_neg')")
    else:
        raise NotImplementedError(f"solver {nm.solver!r} for airfoil_channel (have: ipcs, steady)")
    u_peak = ph.Ubar * (1.0 + abs(ph.tilt))
    return AirfoilSetup(cfg, mesh, V, Q, ops, solver, g["chord"], u_peak, probes, qual)

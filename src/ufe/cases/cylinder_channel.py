"""Case family ``cylinder_channel``: flow past a circular/elliptical cylinder in a channel (DFG benchmark by default).

Boundary tags (registered in ``CASE_SPEC``): ``inflow`` (x = 0), ``outflow`` (x = L), ``wall`` (y = 0, H),
``cylinder`` (exact :class:`~ufe.mesh.Circle` or :class:`~ufe.mesh.Ellipse`).
Inflow: parabolic profile of mean ``Ubar`` times ``(1 + tilt (2y/H - 1))`` (the tilt keeps the flow rate), cosine
ramp over ``ramp`` time units; no-slip on walls and cylinder; do-nothing outflow with p = 0.

Geometry parameters (S4, ``MeshConfig.geometry``): ``L, H, cx, cy, R, aspect, angle``, with semi-axes
``rx = R * sqrt(aspect)``, ``ry = R / sqrt(aspect)`` (area ``pi R^2``, reference scale ``D = 2 R``).  With
``MeshConfig.morph = True`` (default), geometry variations deform one cached template mesh at ``DEFAULT_GEOMETRY``
by stiffened harmonic extension (:class:`~ufe.mesh.HarmonicMorpher`), keeping vertex/edge/cell connectivity and
``template_id`` invariant across parameter space.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from ufe.cases.spec import CaseSpec, ParamSpec, TagSpec
from ufe.config import MeshConfig, RunConfig, canonical_json
from ufe.fem import GeometryMap, Space
from ufe.mesh import (
    Circle,
    Curve,
    Ellipse,
    HarmonicMorpher,
    Mesh,
    MeshError,
    MeshQuality,
    check_mesh_quality,
    distmesh_channel,
    mesh_quality,
)
from ufe.physics import TaylorHoodOperators
from ufe.qoi import force_coefficients, point_matrix
from ufe.solvers import IPCS, SteadyNS
from ufe.solvers.sensitivity import force_sensitivities, state_sensitivities
from ufe.solvers.stability import leading_eigenpairs
from ufe.status import SolverFailure

__all__ = [
    "CASE_SPEC",
    "CylinderSetup",
    "DEFAULT_GEOMETRY",
    "DFG",
    "GEOMETRY_PARAMS",
    "LEVELS",
    "SENSITIVITY_PARAMS",
    "ST_ONSET",
    "geometry",
    "inflow_profile",
    "inflow_profile_dtilt",
    "make_mesh",
    "make_mesh_with_quality",
    "mesh_from_points",
    "obstacle_probes",
    "recirculation_length",
    "recirculation_point",
    "setup",
    "template_mesh",
    "wake_origin_x",
]

DFG = dict(L=2.2, H=0.41, cx=0.2, cy=0.2, R=0.05)
DEFAULT_GEOMETRY = dict(L=2.2, H=0.41, cx=0.2, cy=0.2, R=0.05, aspect=1.0, angle=0.0)

# mesh levels: ~2.9k cells (UQ campaigns), ~4.8k cells, ~9.0k cells (verification)
LEVELS = {
    "level0": {},
    "level1": dict(h_cyl=0.003, grow=0.2, h_wake=0.010, wake_grow=0.18, h_max=0.040),
    "level2": dict(h_cyl=0.002, grow=0.15, h_wake=0.007, wake_grow=0.15, h_max=0.030),
}
SENSITIVITY_PARAMS = ("nu", "Ubar", "tilt")
GEOMETRY_PARAMS = ("cx", "cy", "R", "aspect", "angle", "H", "L")
ST_ONSET = 0.27         # Strouhal number of the leading mode near onset (S3 probe: 0.267): the eigen-solve shift guess

CASE_SPEC = CaseSpec(
    name="cylinder_channel",
    tags={
        "inflow": TagSpec("inflow", "inflow", curved=False, slide_axis=0, description="Parabolic channel inlet x = 0"),
        "outflow": TagSpec("outflow", "outflow", curved=False, slide_axis=0, description="Natural outflow x = L"),
        "wall": TagSpec("wall", "wall", curved=False, slide_axis=1, description="No-slip walls y = 0, H"),
        "cylinder": TagSpec("cylinder", "obstacle", curved=True, slide_axis=None, description="Obstacle boundary"),
    },
    params={
        "nu": ParamSpec("nu", "physics", 1.0e-3, (0.5e-3, 2.0e-3), analytic_sensitivity=True,
                        description="Kinematic viscosity"),
        "Ubar": ParamSpec("Ubar", "physics", 1.0, (0.05, 1.5), analytic_sensitivity=True,
                          description="Mean inflow speed"),
        "tilt": ParamSpec("tilt", "physics", 0.0, (-0.3, 0.3), analytic_sensitivity=True,
                          description="Flow-rate-preserving inflow asymmetry"),
        "ramp": ParamSpec("ramp", "physics", 0.5, (0.0, 2.0), analytic_sensitivity=False,
                          description="Cosine start-up ramp duration"),
        "cx": ParamSpec("cx", "geometry", 0.2, (0.14, 0.30), description="Obstacle centre x"),
        "cy": ParamSpec("cy", "geometry", 0.2, (0.12, 0.29), description="Obstacle centre y"),
        "R": ParamSpec("R", "geometry", 0.05, (0.03, 0.08), description="Area-equivalent obstacle radius"),
        "aspect": ParamSpec("aspect", "geometry", 1.0, (0.65, 1.5), description="Semi-axis ratio rx / ry"),
        "angle": ParamSpec("angle", "geometry", 0.0, (-0.4, 0.4), description="CCW obstacle rotation (rad)"),
        "H": ParamSpec("H", "geometry", 0.41, (0.34, 0.50), description="Channel height"),
        "L": ParamSpec("L", "geometry", 2.2, (1.6, 2.8), description="Channel length"),
    },
    default_geometry=DEFAULT_GEOMETRY,
    levels=tuple(LEVELS),
    description="2D flow past a circular or elliptical cylinder in a planar channel (DFG benchmark family).",
)


def geometry(mc: MeshConfig) -> dict[str, float]:
    """Validate and merge ``mc.geometry`` onto :data:`DEFAULT_GEOMETRY`."""
    return CASE_SPEC.validate_geometry(mc.geometry)


def _obstacle_axes_and_curve(g: Mapping[str, float]) -> tuple[float, float, float, float, Curve]:
    """Validate physical clearances of ``g`` and return ``(rx, ry, cos(angle), sin(angle), curve)``."""
    L, H = float(g["L"]), float(g["H"])
    cx, cy, R = float(g["cx"]), float(g["cy"]), float(g["R"])
    aspect, angle = float(g.get("aspect", 1.0)), float(g.get("angle", 0.0))
    if L <= 0 or H <= 0:
        raise MeshError(f"channel dimensions must be positive, got L={L}, H={H}")
    if R <= 0 or aspect <= 0:
        raise MeshError(f"obstacle radius and aspect must be positive, got R={R}, aspect={aspect}")
    rx = R * float(np.sqrt(aspect))
    ry = R / float(np.sqrt(aspect))
    ca, sa = float(np.cos(angle)), float(np.sin(angle))
    ex = float(np.hypot(rx * ca, ry * sa))
    ey = float(np.hypot(rx * sa, ry * ca))
    if cx - ex <= 0.0 or cx + ex >= L:
        raise MeshError(
            f"obstacle overlaps inflow/outflow: cx={cx:.4g} +- ex={ex:.4g} outside (0, {L:.4g})"
        )
    if cy - ey <= 0.0 or cy + ey >= H:
        raise MeshError(
            f"obstacle overlaps channel wall: cy={cy:.4g} +- ey={ey:.4g} outside (0, {H:.4g})"
        )
    curve: Curve = Circle(cx, cy, R) if (aspect == 1.0 and angle == 0.0) else Ellipse(cx, cy, rx, ry, angle)
    return rx, ry, ca, sa, curve


def obstacle_probes(g: Mapping[str, float]) -> list[tuple[float, float]]:
    """Front and rear obstacle apex coordinates ``[x_a, x_e]`` (coincide with morphed probe vertices)."""
    rx = float(g["R"]) * float(np.sqrt(g.get("aspect", 1.0)))
    angle = float(g.get("angle", 0.0))
    ca, sa = float(np.cos(angle)), float(np.sin(angle))
    cx, cy = float(g["cx"]), float(g["cy"])
    return [(cx - ca * rx, cy - sa * rx), (cx + ca * rx, cy + sa * rx)]


def wake_origin_x(g: Mapping[str, float]) -> float:
    """Downstream x-intersection of the horizontal line ``y = cy`` with the obstacle boundary."""
    R = float(g["R"])
    aspect = float(g.get("aspect", 1.0))
    angle = float(g.get("angle", 0.0))
    if aspect == 1.0 and angle == 0.0:
        return float(g["cx"]) + R
    rx = R * float(np.sqrt(aspect))
    ry = R / float(np.sqrt(aspect))
    ca, sa = float(np.cos(angle)), float(np.sin(angle))
    return float(g["cx"]) + 1.0 / float(np.hypot(ca / rx, sa / ry))


def _tagger(g, tol=1e-9):
    def tag(a, b):
        m = 0.5 * (a + b)
        t = np.full(len(m), "", dtype=object)
        on = lambda v, c: (np.abs(a[:, c] - v) < tol) & (np.abs(b[:, c] - v) < tol)  # noqa: E731
        t[on(0.0, 1) | on(g["H"], 1)] = "wall"
        t[on(0.0, 0)] = "inflow"
        t[on(g["L"], 0)] = "outflow"
        ra = np.hypot(a[:, 0] - g["cx"], a[:, 1] - g["cy"])
        rb = np.hypot(b[:, 0] - g["cx"], b[:, 1] - g["cy"])
        t[(np.abs(ra - g["R"]) < tol) & (np.abs(rb - g["R"]) < tol)] = "cylinder"
        _ = m
        return t.astype(str)
    return tag


def mesh_from_points(P, tri, g=DFG) -> Mesh:
    """Tag an existing triangulation of the circular cylinder channel (e.g. the prototype's)."""
    m = Mesh.from_triangulation(P, tri, _tagger(g), {"cylinder": Circle(g["cx"], g["cy"], g["R"])})
    CASE_SPEC.validate_mesh(m)
    return m


@lru_cache(maxsize=8)
def _template_bundle(
    level: str, params_key: str, probe_vertices: bool, seed: int, wall_slide: bool
) -> tuple[Mesh, HarmonicMorpher, MeshQuality]:
    if level not in LEVELS:
        raise MeshError(f"unknown mesh level {level!r} (have {sorted(LEVELS)})")
    hkw = dict(LEVELS[level])
    hkw.update(json.loads(params_key))
    g0 = DEFAULT_GEOMETRY
    extra = [(g0["cx"] - g0["R"], g0["cy"]), (g0["cx"] + g0["R"], g0["cy"])] if probe_vertices else None
    P, T = distmesh_channel(g0, seed=seed, extra_fixed=extra, **hkw)
    tmpl = mesh_from_points(P, T, g0)
    slide = CASE_SPEC.slide_tags if wall_slide else None
    morpher = HarmonicMorpher(tmpl, stiff_tags=CASE_SPEC.obstacle_tags, stiff_power=1.0, slide_tags=slide)
    qual = mesh_quality(tmpl, tmpl, tmpl.curves, geometry_order=2)
    return tmpl, morpher, qual


def template_mesh(mc: MeshConfig | None = None) -> Mesh:
    """Reference template mesh at :data:`DEFAULT_GEOMETRY` for the given ``MeshConfig``'s level/seed."""
    mc = MeshConfig() if mc is None else mc
    return _template_bundle(mc.level, canonical_json(mc.params), mc.probe_vertices, mc.seed, mc.wall_slide)[0]


@lru_cache(maxsize=16)
def _make_mesh_with_quality_cached(key: str) -> tuple[Mesh, MeshQuality]:
    mc = MeshConfig(**json.loads(key))
    if mc.level not in LEVELS:
        raise MeshError(f"unknown mesh level {mc.level!r} (have {sorted(LEVELS)})")
    g = geometry(mc)
    rx, ry, ca, sa, curve = _obstacle_axes_and_curve(g)

    if mc.morph:
        tmpl, morpher, tmpl_qual = _template_bundle(
            mc.level, canonical_json(mc.params), mc.probe_vertices, mc.seed, mc.wall_slide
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

        def cyl_disp(pts: np.ndarray) -> np.ndarray:
            u = (pts - np.array([g0["cx"], g0["cy"]])) / g0["R"]
            ex, ey = rx * u[:, 0], ry * u[:, 1]
            p_new = np.column_stack([g["cx"] + ca * ex - sa * ey, g["cy"] + sa * ex + ca * ey])
            return p_new - pts

        disp = {t: outer_disp for t in CASE_SPEC.outer_tags}
        disp["cylinder"] = cyl_disp
        m, qual = morpher.morph(
            disp,
            curves={"cylinder": curve},
            geometry_order=mc.geometry_order,
            min_angle=mc.min_angle,
            min_det_ratio=mc.min_det_ratio,
        )
        CASE_SPEC.validate_mesh(m)
        return m, qual

    # morph=False: independent fresh DistMesh triangulation (circular obstacle only)
    if g["aspect"] != 1.0 or g["angle"] != 0.0:
        raise MeshError(
            "fresh DistMesh (morph=False) supports circular cylinders only (aspect=1, angle=0); use morph=True"
        )
    hkw = dict(LEVELS[mc.level])
    hkw.update(mc.params)
    extra = [(g["cx"] - g["R"], g["cy"]), (g["cx"] + g["R"], g["cy"])] if mc.probe_vertices else None
    P, T = distmesh_channel(g, seed=mc.seed, extra_fixed=extra, min_angle=mc.min_angle, **hkw)
    m = mesh_from_points(P, T, g)
    qual = check_mesh_quality(
        m, m, m.curves, geometry_order=mc.geometry_order,
        min_angle=mc.min_angle, min_det_ratio=mc.min_det_ratio,
    )
    return m, qual


def make_mesh_with_quality(mc: MeshConfig) -> tuple[Mesh, MeshQuality]:
    """Build or morph the mesh for ``mc`` and return ``(mesh, quality)`` (cached in-process)."""
    return _make_mesh_with_quality_cached(canonical_json(mc))


def make_mesh(mc: MeshConfig) -> Mesh:
    """Mesh for a ``MeshConfig`` (deterministic; cached in-process by the canonical config)."""
    return make_mesh_with_quality(mc)[0]


def inflow_profile(g, Ubar, tilt=0.0, ramp=0.5):
    """``g(x, t) -> (n, 2)``: ramped, tilted parabolic inflow with mean ``Ubar``."""
    H = g["H"]

    def gfun(x, t):
        s = 0.5 * (1 - np.cos(np.pi * min(t / ramp, 1.0))) if ramp > 0 else 1.0
        y = x[:, 1]
        u = 4 * 1.5 * Ubar * y * (H - y) / H ** 2
        if tilt:
            u = u * (1 + tilt * (2 * y / H - 1))
        return np.column_stack([s * u, np.zeros_like(u)])

    return gfun


def inflow_profile_dtilt(g, Ubar):
    """Derivative of the (unramped) inflow profile with respect to the tilt."""
    H = g["H"]

    def gfun(x, t):
        y = x[:, 1]
        u = 4 * 1.5 * Ubar * y * (H - y) / H ** 2 * (2 * y / H - 1)
        return np.column_stack([u, np.zeros_like(u)])

    return gfun


def recirculation_point(V: Space, U, g=DFG, n=200, length=0.5) -> tuple[float, float, float]:
    """``(L_a, x_r, du_x/dx at x_r)``: x_r is the first zero of u_x on the axis y = cy behind the obstacle, located
    between n samples and refined to round-off on the P2 function (Brent); ``L_a = x_r - x_0``.
    ``(0, nan, nan)`` without recirculation, all NaN if the bubble is longer than ``length``."""
    x0, cy = wake_origin_x(g), float(g["cy"])
    L_dom = float(g.get("L", DFG["L"]))
    eff_len = min(float(length), max(1e-5, L_dom - x0 - 1e-5))
    is_circle = float(g.get("aspect", 1.0)) == 1.0 and float(g.get("angle", 0.0)) == 0.0
    eps0 = 1e-9 if is_circle else 1e-6
    xs = x0 + np.linspace(eps0, eff_len, n)
    ux = point_matrix(V, np.column_stack([xs, np.full(n, cy)])) @ U[:, 0]
    i = np.where((ux[:-1] < 0) & (ux[1:] >= 0))[0]
    if ux[1] >= 0 and len(i) == 0:
        return 0.0, float("nan"), float("nan")
    if len(i) == 0:
        return float("nan"), float("nan"), float("nan")
    k = i[0]

    def f(x):
        return float((point_matrix(V, [(x, cy)]) @ U[:, 0])[0])

    xr = xs[k + 1] if ux[k + 1] == 0 else brentq(f, xs[k], xs[k + 1], xtol=1e-15, rtol=1e-15)
    eps = 1e-6 * eff_len                               # central difference: exact for the quadratic P2 trace
    slope = (f(xr + eps) - f(xr - eps)) / (2 * eps)
    return float(xr - x0), float(xr), float(slope)


def recirculation_length(V: Space, U, g=DFG, n=200, length=0.5) -> float:
    """L_a (see :func:`recirculation_point`)."""
    return recirculation_point(V, U, g, n, length)[0]


@dataclass
class CylinderSetup:
    cfg: RunConfig
    mesh: Mesh
    V: Space
    Q: Space
    ops: TaylorHoodOperators
    solver: IPCS | SteadyNS
    D: float
    u_peak: float
    probes: object
    mesh_quality: MeshQuality | None = None

    def qoi(self, forces=None, p=None) -> dict[str, float]:
        f = self.solver.forces["cylinder"] if forces is None else forces["cylinder"]
        cd, cl = force_coefficients(f, self.cfg.physics.Ubar, self.D)
        pp = self.probes @ (self.solver.p if p is None else p)
        return dict(cd=float(cd), cl=float(cl), dp=float(pp[0] - pp[1]))

    @property
    def omega_guess(self) -> float:
        """Angular frequency of the leading mode near onset (shift of the eigen-solves)."""
        return 2 * np.pi * ST_ONSET * self.cfg.physics.Ubar / self.D

    def default_shifts(self) -> tuple[complex, ...]:
        w = self.omega_guess
        return (0.0, 1j * w, 2j * w)

    def param_derivatives(self, r, names) -> dict[str, tuple]:
        """``{θ: (∂R/∂θ, dg_B/dθ)}`` for the steady solver (``SENSITIVITY_PARAMS``)."""
        s, g, ph = self.solver, geometry(self.cfg.mesh), self.cfg.physics
        out = {}
        for name in names:
            if name == "nu":
                out[name] = (s.dR_dnu(r.x), None)
            elif name == "Ubar":                          # the inflow is linear in Ubar
                bc = {"inflow": inflow_profile(g, 1.0, ph.tilt, ramp=0.0), "wall": 0.0, "cylinder": 0.0}
                out[name] = (None, s.bc_values(bc=bc))
            elif name == "tilt":
                bc = {"inflow": inflow_profile_dtilt(g, ph.Ubar), "wall": 0.0, "cylinder": 0.0}
                out[name] = (None, s.bc_values(bc=bc))
            else:
                raise ValueError(f"unknown sensitivity parameter {name!r} (have {SENSITIVITY_PARAMS})")
        return out

    def qoi_sensitivities(self, r, names, La_point=None) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """``({f"d{q}_d{θ}": value}, {θ: dx/dθ})`` for q in cd, cl, dp, La."""
        s, Ubar = self.solver, self.cfg.physics.Ubar
        g = geometry(self.cfg.mesh)
        pd = self.param_derivatives(r, names)
        dxs = state_sensitivities(s, r, pd)
        La, xr, slope = recirculation_point(self.V, r.U, g) if La_point is None else La_point
        cd, cl = force_coefficients(r.forces["cylinder"], Ubar, self.D)
        Exr = point_matrix(self.V, [(xr, g["cy"])]) if np.isfinite(xr) else None
        out = {}
        for name, dx in dxs.items():
            dF = force_sensitivities(s, r, dx, pd[name][0], "cylinder")
            dC = 2 * dF / (Ubar ** 2 * self.D)
            if name == "Ubar":
                dC = dC - 2 * np.array([cd, cl]) / Ubar
            dU, dp = s.split(dx)
            pp = self.probes @ dp
            out[f"dcd_d{name}"], out[f"dcl_d{name}"] = float(dC[0]), float(dC[1])
            out[f"ddp_d{name}"] = float(pp[0] - pp[1])
            out[f"dLa_d{name}"] = float(-(Exr @ dU[:, 0])[0] / slope) if Exr is not None else 0.0 if La == 0 else \
                float("nan")
        return out, dxs

    def solve_steady(self) -> tuple[dict[str, float], object]:
        nm, oc, ph = self.cfg.numerics, self.cfg.outputs, self.cfg.physics
        nu0 = ph.Ubar * self.D / 20.0 if nm.continuation else None
        r = self.solver.solve(tol=nm.tol, maxit=nm.maxit, method=nm.steady_method, picard_warmup=nm.picard_warmup,
                              continuation_nu0=nu0)
        q = self.qoi(r.forces, r.p)
        La_point = recirculation_point(self.V, r.U, geometry(self.cfg.mesh))
        q.update(La=La_point[0], iterations=r.iterations, method=r.method, stages=r.stages, residual=r.residual)
        if self.mesh_quality is not None:
            q.update(min_angle_deg=self.mesh_quality.min_angle_deg, min_det_ratio=self.mesh_quality.min_det_ratio)
        try:
            if oc.sensitivities:
                dq, dxs = self.qoi_sensitivities(r, oc.sensitivities, La_point)
                q.update(dq)
                if oc.save_fields:
                    for name, dx in dxs.items():
                        dU, dp = self.solver.split(dx)
                        r.extras[f"dU_d{name}"], r.extras[f"dp_d{name}"] = dU, dp
            if oc.stability > 0:
                ep = leading_eigenpairs(self.solver, r, n_eig=oc.stability, shifts=self.default_shifts())
                lam = ep.leading
                q.update(lambda1_re=lam.real, lambda1_im=lam.imag, stable=ep.stable,
                         St_lin=abs(lam.imag) * self.D / (2 * np.pi * ph.Ubar))
                if oc.save_fields:
                    nd = self.solver.nd
                    m = ep.modes[:2 * nd].T.reshape(-1, 2, nd).transpose(0, 2, 1)     # (n_eig, nd, 2)
                    r.extras.update(eigvals=ep.values, modes_re=m.real, modes_im=m.imag)
        except SolverFailure as e:            # the steady solution converged; a requested output did not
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
    probes = point_matrix(Q, obstacle_probes(g))
    return mesh, V, Q, ops, probes, qual


def setup(cfg: RunConfig, mesh: Mesh | None = None) -> CylinderSetup:
    mc, ph, nm = cfg.mesh, cfg.physics, cfg.numerics
    g = geometry(mc)
    if mesh is None:
        mesh, V, Q, ops, probes, qual = _build_base_cached(canonical_json(mc), nm.quad_degree)
    else:
        CASE_SPEC.validate_mesh(mesh, require_curves=(mc.geometry_order == 2))
        qual = mesh_quality(mesh, mesh, mesh.curves, geometry_order=mc.geometry_order)
        geo = GeometryMap(mesh, mc.geometry_order)
        V, Q = Space(mesh, 2, geo), Space(mesh, 1, geo)
        ops = TaylorHoodOperators(V, Q, degree=nm.quad_degree)
        probes = point_matrix(Q, obstacle_probes(g))
    if nm.solver == "ipcs":
        bc = {"inflow": inflow_profile(g, ph.Ubar, ph.tilt, ph.ramp), "wall": 0.0, "cylinder": 0.0}
        solver = IPCS(ops, ph.nu, nm.dt, bc, pressure_dirichlet=("outflow",), lumped_projection=nm.lumped_projection,
                      convect=nm.convect, force_tags=("cylinder",))
    elif nm.solver == "steady":                       # do-nothing outflow is natural: no pressure condition
        bc = {"inflow": inflow_profile(g, ph.Ubar, ph.tilt, ramp=0.0), "wall": 0.0, "cylinder": 0.0}
        solver = SteadyNS(ops, ph.nu, bc, pin_pressure=False, force_tags=("cylinder",), method=nm.steady_method)
    else:
        raise NotImplementedError(f"solver {nm.solver!r} for cylinder_channel (have: ipcs, steady)")
    u_peak = 1.5 * ph.Ubar * (1 + abs(ph.tilt))
    return CylinderSetup(cfg, mesh, V, Q, ops, solver, 2 * g["R"], u_peak, probes, qual)

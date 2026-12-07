"""Case family ``cylinder_channel``: flow past a cylinder in a channel (DFG benchmark geometry by default).

Boundary tags: ``inflow`` (x = 0), ``outflow`` (x = L), ``wall`` (y = 0, H), ``cylinder`` (exact circle).
Inflow: parabolic profile of mean ``Ubar`` times ``(1 + tilt (2y/H - 1))`` (the tilt keeps the flow rate), cosine
ramp over ``ramp`` time units; no-slip on walls and cylinder; do-nothing outflow with p = 0.
QoIs: C_D, C_L (variational forces on the cylinder), Δp = p(cx - R, cy) - p(cx + R, cy), and for steady runs the
recirculation length L_a.  Steady runs can also report the derivatives of these QoIs with respect to the parameters
``nu``, ``Ubar``, ``tilt`` (``SENSITIVITY_PARAMS``) and the leading eigenvalues of the linearised operator.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from ufe.config import MeshConfig, RunConfig, canonical_json
from ufe.fem import GeometryMap, Space
from ufe.mesh import Circle, Mesh, MeshError, distmesh_channel
from ufe.physics import TaylorHoodOperators
from ufe.qoi import force_coefficients, point_matrix
from ufe.solvers import IPCS, SteadyNS
from ufe.solvers.sensitivity import force_sensitivities, state_sensitivities
from ufe.solvers.stability import leading_eigenpairs
from ufe.status import SolverFailure

__all__ = ["DFG", "LEVELS", "SENSITIVITY_PARAMS", "ST_ONSET", "make_mesh", "mesh_from_points", "inflow_profile",
           "inflow_profile_dtilt", "setup", "CylinderSetup", "recirculation_length", "recirculation_point"]

DFG = dict(L=2.2, H=0.41, cx=0.2, cy=0.2, R=0.05)
# mesh levels: ~2.9k cells (UQ campaigns), ~4.8k cells, ~9.0k cells (verification)
LEVELS = {"level0": {},
          "level1": dict(h_cyl=0.003, grow=0.2, h_wake=0.010, wake_grow=0.18, h_max=0.040),
          "level2": dict(h_cyl=0.002, grow=0.15, h_wake=0.007, wake_grow=0.15, h_max=0.030)}
SENSITIVITY_PARAMS = ("nu", "Ubar", "tilt")
ST_ONSET = 0.27         # Strouhal number of the leading mode near onset (S3 probe: 0.267): the eigen-solve shift guess


def geometry(mc: MeshConfig) -> dict[str, float]:
    g = dict(DFG)
    g.update(mc.geometry)
    return g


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
    """Tag an existing triangulation of the cylinder channel (e.g. the prototype's)."""
    return Mesh.from_triangulation(P, tri, _tagger(g), {"cylinder": Circle(g["cx"], g["cy"], g["R"])})


@lru_cache(maxsize=8)
def _make_mesh_cached(key: str) -> Mesh:
    import json
    mc = MeshConfig(**json.loads(key))
    g = geometry(mc)
    if mc.level not in LEVELS:
        raise MeshError(f"unknown mesh level {mc.level!r} (have {sorted(LEVELS)})")
    hkw = dict(LEVELS[mc.level])
    hkw.update(mc.params)
    extra = [(g["cx"] - g["R"], g["cy"]), (g["cx"] + g["R"], g["cy"])] if mc.probe_vertices else None
    P, T = distmesh_channel(g, seed=mc.seed, extra_fixed=extra, **hkw)
    return mesh_from_points(P, T, g)


def make_mesh(mc: MeshConfig) -> Mesh:
    """Mesh for a ``MeshConfig`` (deterministic; cached in-process by the canonical config)."""
    return _make_mesh_cached(canonical_json(mc))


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
    """``(L_a, x_r, du_x/dx at x_r)``: x_r is the first zero of u_x on the axis y = cy behind the cylinder, located
    between n samples and refined to round-off on the P2 function (Brent); ``L_a = x_r - (cx + R)``.
    ``(0, nan, nan)`` without recirculation, all NaN if the bubble is longer than ``length``."""
    x0, cy = g["cx"] + g["R"], g["cy"]
    xs = x0 + np.linspace(1e-9, length, n)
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
    eps = 1e-6 * length                                # central difference: exact for the quadratic P2 trace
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
    solver: IPCS
    D: float
    u_peak: float
    probes: object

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
        pd = self.param_derivatives(r, names)
        dxs = state_sensitivities(s, r, pd)
        La, xr, slope = recirculation_point(self.V, r.U, geometry(self.cfg.mesh)) if La_point is None else La_point
        cd, cl = force_coefficients(r.forces["cylinder"], Ubar, self.D)
        Exr = point_matrix(self.V, [(xr, geometry(self.cfg.mesh)["cy"])]) if np.isfinite(xr) else None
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
    import json
    mc = MeshConfig(**json.loads(mc_key))
    g = geometry(mc)
    mesh = make_mesh(mc)
    geo = GeometryMap(mesh, mc.geometry_order)
    V, Q = Space(mesh, 2, geo), Space(mesh, 1, geo)
    ops = TaylorHoodOperators(V, Q, degree=quad_degree)
    probes = point_matrix(Q, [(g["cx"] - g["R"], g["cy"]), (g["cx"] + g["R"], g["cy"])])
    return mesh, V, Q, ops, probes


def setup(cfg: RunConfig, mesh: Mesh | None = None) -> CylinderSetup:
    mc, ph, nm = cfg.mesh, cfg.physics, cfg.numerics
    g = geometry(mc)
    if mesh is None:
        mesh, V, Q, ops, probes = _build_base_cached(canonical_json(mc), nm.quad_degree)
    else:
        geo = GeometryMap(mesh, mc.geometry_order)
        V, Q = Space(mesh, 2, geo), Space(mesh, 1, geo)
        ops = TaylorHoodOperators(V, Q, degree=nm.quad_degree)
        probes = point_matrix(Q, [(g["cx"] - g["R"], g["cy"]), (g["cx"] + g["R"], g["cy"])])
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
    return CylinderSetup(cfg, mesh, V, Q, ops, solver, 2 * g["R"], u_peak, probes)

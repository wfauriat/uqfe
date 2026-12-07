"""Case family ``cylinder_channel``: flow past a cylinder in a channel (DFG benchmark geometry by default).

Boundary tags: ``inflow`` (x = 0), ``outflow`` (x = L), ``wall`` (y = 0, H), ``cylinder`` (exact circle).
Inflow: parabolic profile of mean ``Ubar`` times ``(1 + tilt (2y/H - 1))`` (the tilt keeps the flow rate), cosine
ramp over ``ramp`` time units; no-slip on walls and cylinder; do-nothing outflow with p = 0.
QoIs: C_D, C_L (variational forces on the cylinder), Δp = p(cx - R, cy) - p(cx + R, cy).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ufe.config import MeshConfig, RunConfig, canonical_json
from ufe.fem import GeometryMap, Space
from ufe.mesh import Circle, Mesh, MeshError, distmesh_channel
from ufe.physics import TaylorHoodOperators
from ufe.qoi import force_coefficients, point_matrix
from ufe.solvers import IPCS, SteadyNS

__all__ = ["DFG", "LEVELS", "make_mesh", "mesh_from_points", "inflow_profile", "setup", "CylinderSetup",
           "recirculation_length"]

DFG = dict(L=2.2, H=0.41, cx=0.2, cy=0.2, R=0.05)
# mesh levels: ~2.9k cells (UQ campaigns), ~4.8k cells, ~9.0k cells (verification)
LEVELS = {"level0": {},
          "level1": dict(h_cyl=0.003, grow=0.2, h_wake=0.010, wake_grow=0.18, h_max=0.040),
          "level2": dict(h_cyl=0.002, grow=0.15, h_wake=0.007, wake_grow=0.15, h_max=0.030)}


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


def recirculation_length(V: Space, U, g=DFG, n=2000, length=0.5) -> float:
    """L_a = x_r - (cx + R): first zero of u_x on the axis y = cy behind the cylinder (P2 evaluation, linear
    interpolation between n samples); 0 if there is no recirculation, NaN if it is longer than ``length``."""
    x0 = g["cx"] + g["R"]
    xs = x0 + np.linspace(1e-9, length, n)
    ux = point_matrix(V, np.column_stack([xs, np.full(n, g["cy"])])) @ U[:, 0]
    i = np.where((ux[:-1] < 0) & (ux[1:] >= 0))[0]
    if ux[1] >= 0 and len(i) == 0:
        return 0.0
    if len(i) == 0:
        return float("nan")
    k = i[0]
    return float(xs[k] - ux[k] * (xs[k + 1] - xs[k]) / (ux[k + 1] - ux[k]) - x0)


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

    def solve_steady(self) -> tuple[dict[str, float], object]:
        nm = self.cfg.numerics
        r = self.solver.solve(tol=nm.tol, maxit=nm.maxit)
        q = self.qoi(r.forces, r.p)
        q.update(La=recirculation_length(self.V, r.U, geometry(self.cfg.mesh)), iterations=r.iterations)
        return q, r


def setup(cfg: RunConfig, mesh: Mesh | None = None) -> CylinderSetup:
    mc, ph, nm = cfg.mesh, cfg.physics, cfg.numerics
    g = geometry(mc)
    mesh = mesh if mesh is not None else make_mesh(mc)
    geo = GeometryMap(mesh, mc.geometry_order)
    V, Q = Space(mesh, 2, geo), Space(mesh, 1, geo)
    ops = TaylorHoodOperators(V, Q, degree=nm.quad_degree)
    if nm.solver == "ipcs":
        bc = {"inflow": inflow_profile(g, ph.Ubar, ph.tilt, ph.ramp), "wall": 0.0, "cylinder": 0.0}
        solver = IPCS(ops, ph.nu, nm.dt, bc, pressure_dirichlet=("outflow",), lumped_projection=nm.lumped_projection,
                      convect=nm.convect, force_tags=("cylinder",))
    elif nm.solver == "steady":                       # do-nothing outflow is natural: no pressure condition
        bc = {"inflow": inflow_profile(g, ph.Ubar, ph.tilt, ramp=0.0), "wall": 0.0, "cylinder": 0.0}
        solver = SteadyNS(ops, ph.nu, bc, pin_pressure=False, force_tags=("cylinder",))
    else:
        raise NotImplementedError(f"solver {nm.solver!r} for cylinder_channel (have: ipcs, steady)")
    probes = point_matrix(Q, [(g["cx"] - g["R"], g["cy"]), (g["cx"] + g["R"], g["cy"])])
    u_peak = 1.5 * ph.Ubar * (1 + abs(ph.tilt))
    return CylinderSetup(cfg, mesh, V, Q, ops, solver, 2 * g["R"], u_peak, probes)

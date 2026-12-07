"""Consistency checks between the mathematics stated in docs/theory/theory.tex and the code: part 1 on the frozen
prototype toy/, part 2 on the solver package src/ufe (isoparametric geometry, curved-cell operators, steady solver).

Run (repository root):  unset PYTHONPATH; .venv/bin/python docs/theory/checks/code_consistency.py
(about 10 s; prints one line per check).  Nothing in toy/ or src/ is modified; this script only imports them.
"""
import os
import sys
from math import factorial as fac

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "toy"))
import numpy as np  # noqa: E402

from fem import TaylorHood, p2_basis, quad7  # noqa: E402
from mesh import DFG, distmesh, quality  # noqa: E402
from ns import IPCS  # noqa: E402

# 1. quadrature degree: exact on all monomials of degree <= 5, not on degree 6
Lq, w = quad7()
for deg in (5, 6):
    worst = 0.0
    for a in range(deg + 1):
        for b in range(deg + 1 - a):
            c = deg - a - b
            exact = 2 * fac(a) * fac(b) * fac(c) / fac(a + b + c + 2)       # area-normalised integral of L0^a L1^b L2^c
            worst = max(worst, abs((w * Lq[:, 0] ** a * Lq[:, 1] ** b * Lq[:, 2] ** c).sum() - exact))
    print(f"[quad7] max error on degree-{deg} monomials: {worst:.2e}")

# 2. P2 basis: Kronecker property at the six local nodes (0,1,2 vertices; 3,4,5 midpoints of (1,2),(2,0),(0,1))
nodes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
phi, _ = p2_basis(nodes)
print(f"[p2_basis] max |phi_a(node_b) - delta_ab| = {np.abs(phi - np.eye(6)).max():.1e}")

# 3. mean-preserving inflow tilt
H = DFG["H"]; y = np.linspace(0, H, 200001); u0 = 4 * y * (H - y) / H ** 2
for tilt in (0.0, 0.3, -0.3):
    print(f"[tilt={tilt:+.1f}] mean(profile)/mean(parabola) = {np.trapezoid(u0 * (1 + tilt * (2 * y / H - 1)), y) / np.trapezoid(u0, y):.12f}")

# 4. operators on the level-0 mesh
P, tri = distmesh(DFG, verbose=False)
fe = TaylorHood(P, tri, DFG)
print(f"[level0] {len(tri)} triangles, nv={fe.nv} P1 dofs, nd={fe.nd} P2 dofs, ne={fe.ne} edges, min angle {quality(P, tri).min():.1f} deg")
print(f"[level0] velocity Dirichlet dofs {len(fe.vel_dir)}, cylinder dofs {len(fe.cyl_dofs)}, pressure Dirichlet (outflow) vertices {len(fe.p_dir)}")
bnd = np.unique(np.concatenate([np.where(fe.on[k])[0] for k in fe.on] + [fe.mid[k] for k in fe.mid]))
interior = np.setdiff1d(np.arange(fe.nd), bnd)
Z = (fe.Gx + fe.Dx.T).tocsr()
print(f"[G vs -D^T] max|G_x + D_x^T| on interior velocity rows {abs(Z[interior]).max():.1e}; on boundary rows {abs(Z[bnd]).max():.1e}")
ones2 = np.ones(fe.nd)
print(f"[mass] 1^T M 1 = {ones2 @ fe.M2 @ ones2:.7f}, sum(lumped P1 mass) = {fe.m1.sum():.7f}, area of exact domain = {DFG['L'] * DFG['H'] - np.pi * DFG['R'] ** 2:.7f}")
Kn = fe.K2 @ np.ones(fe.nd); print(f"[K] max |K 1| (constants in the kernel) = {abs(Kn).max():.1e}")

# 5. one stretch of the solver: outflow pressure, approximate projection
s = IPCS(fe, 1e-3, 5e-4, 1.0, ramp=0.05)
for _ in range(600):
    s.step()
div = fe.Dx @ s.U[:, 0] + fe.Dy @ s.U[:, 1]
gradnorm = np.sqrt(s.U[:, 0] @ (fe.K2 @ s.U[:, 0]) + s.U[:, 1] @ (fe.K2 @ s.U[:, 1]))
print(f"[ipcs, Re=100 level 0, t={s.t:.2f}] max|p| on outflow vertices = {abs(s.p[fe.p_dir]).max():.1e};"
      f" weighted ||D u|| = {np.sqrt((div[fe.p_free] ** 2 / fe.m1[fe.p_free]).sum()):.2e} vs ||grad u|| = {gradnorm:.2f}")
print(f"[ipcs] max |u_x| on outflow midpoints (velocity is free there) = {abs(s.U[fe.mid['outflow'], 0]).max():.2f}")

# =====================================================================================================================
# Part 2 (S2): checks of the isoparametric geometry, the operators on curved cells and the steady solver in src/ufe.
# Read-only use of the installed package ``ufe``; run with the repository venv (``.venv/bin/python``).
# =====================================================================================================================
import scipy.sparse as sp  # noqa: E402

from ufe.cases.cylinder_channel import DFG as UDFG, make_mesh  # noqa: E402
from ufe.config import MeshConfig  # noqa: E402
from ufe.fem import GeometryMap, Space  # noqa: E402
from ufe.fem.elements import lagrange  # noqa: E402
from ufe.fem.quadrature import triangle_rule  # noqa: E402
from ufe.physics import TaylorHoodOperators  # noqa: E402
from ufe.qoi import _cell_nodes, _inverse_map  # noqa: E402
from ufe.solvers import SteadyNS  # noqa: E402

# 6. collapsed (Duffy) Gauss-Jacobi rules: exact up to their degree
for deg in (8, 9):
    Lc, wc = triangle_rule(deg)
    worst = 0.0
    for a in range(deg + 1):
        for b in range(deg + 1 - a):
            c = deg - a - b
            exact = 2 * fac(a) * fac(b) * fac(c) / fac(a + b + c + 2)
            worst = max(worst, abs((wc * Lc[:, 0] ** a * Lc[:, 1] ** b * Lc[:, 2] ** c).sum() - exact))
    print(f"[collapsed rule, degree {deg}, {len(wc)} points] max error on degree-{deg} monomials: {worst:.2e}")

# 7. ufe level-0 DFG mesh (with probe vertices) and its isoparametric geometry map
mesh = make_mesh(MeshConfig(level="level0"))
geo2, geo1 = GeometryMap(mesh, 2), GeometryMap(mesh, 1)
cc = geo2.curved_cells
cyl_edges = np.array([e for e, t in mesh.edge_tags.items() if t == "cylinder"])
Xe = geo2.edge_nodes[cyl_edges]
r = np.hypot(Xe[:, 0] - UDFG["cx"], Xe[:, 1] - UDFG["cy"])
A_, B_ = mesh.points[mesh.edge_vertices[cyl_edges, 0]], mesh.points[mesh.edge_vertices[cyl_edges, 1]]
eq = np.abs(np.hypot(*(Xe - A_).T) - np.hypot(*(Xe - B_).T)).max()
sag = np.abs(geo2.edge_nodes[cyl_edges] - geo1.edge_nodes[cyl_edges]).max()
print(f"[ufe level0] {mesh.nt} cells, nv={mesh.nv}, ne={mesh.ne}, nd={mesh.nv + mesh.ne}; {len(cyl_edges)} cylinder edges, "
      f"{len(cc)} curved cells")
print(f"[iso edge nodes] max | |X_e - x_c| - R | = {np.abs(r - UDFG['R']).max():.1e}; equidistant from the edge ends to "
      f"{eq:.1e} (arc midpoint); max shift from the chord midpoint (sagitta) {sag:.2e}")
# Jacobian at quadrature points of curved cells versus central finite differences of the map x(xi)
Lq5, w5 = triangle_rule(5)
gq = geo2.at(Lq5, w5)
worst, eps = 0.0, 1e-6
for c in cc[:20]:
    X6 = np.vstack([mesh.points[mesh.cells[c]], geo2.edge_nodes[mesh.cell_edges[c]]])
    for q in range(len(w5)):
        xi = Lq5[q, 1:]
        def xmap(z):
            ph, _ = lagrange(2, np.array([[1 - z[0] - z[1], z[0], z[1]]]))
            return ph[0] @ X6
        Jfd = np.column_stack([(xmap(xi + eps * e) - xmap(xi - eps * e)) / (2 * eps) for e in np.eye(2)])
        worst = max(worst, np.abs(Jfd - gq.J[c, q]).max() / np.abs(gq.J[c, q]).max())
print(f"[iso Jacobian] max rel |J - finite difference of x(xi)| over 20 curved cells x 7 points: {worst:.1e}; "
      f"min det J = {gq.detJ.min():.2e}; affine cells: J constant per cell "
      f"{np.abs(np.delete(gq.J, cc, axis=0) - np.delete(gq.J, cc, axis=0)[:, :1]).max():.1e}")
# J is not constant on a curved cell
print(f"[iso Jacobian] variation of det J inside curved cells: max (max-min)/mean = "
      f"{((gq.detJ[cc].max(1) - gq.detJ[cc].min(1)) / gq.detJ[cc].mean(1)).max():.2e}")
# domain area: straight chords versus isoparametric versus exact
area_exact = UDFG["L"] * UDFG["H"] - np.pi * UDFG["R"] ** 2
a1, a2 = geo1.at(Lq5, w5).wdet.sum(), gq.wdet.sum()
print(f"[area] straight {a1:.10f} (err {a1 - area_exact:.2e}), isoparametric {a2:.10f} (err {a2 - area_exact:.2e}), "
      f"exact {area_exact:.10f}")
# inverse isoparametric map (Newton) at random points of curved cells
rng = np.random.default_rng(0)
Vsp = Space(mesh, 2, geo2)
err = 0.0
for c in cc[:50]:
    l = rng.dirichlet(np.ones(3))
    X6 = _cell_nodes(Vsp, c)
    ph, _ = lagrange(2, l[None])
    x = ph[0] @ X6
    xi = _inverse_map(X6, x)
    err = max(err, np.abs(xi - l[1:]).max())
print(f"[inverse map] max |xi_Newton - xi| at 50 random points of curved cells: {err:.1e}")

# 8. operators with curved cells: G = -D^T on interior rows; mixed forms are exactly integrated by the degree-5 rule
V2, Q2 = Space(mesh, 2, geo2), Space(mesh, 1, geo2)
ops = TaylorHoodOperators(V2, Q2)
bnd2 = V2.dofs_on(mesh.tags)
int2 = np.setdiff1d(np.arange(V2.ndof), bnd2)
Z2 = (ops.Gx + ops.Dx.T).tocsr()
Z2y = (ops.Gy + ops.Dy.T).tocsr()
print(f"[ufe G vs -D^T, curved] max|G + D^T| on interior rows {max(abs(Z2[int2]).max(), abs(Z2y[int2]).max()):.1e}; "
      f"on boundary rows {abs(Z2[bnd2]).max():.1e}")
o8v, o8q = V2.ops(8), Q2.ops(8)
from ufe.fem import form  # noqa: E402
Dx8 = form(o8q.val, o8v.dx, o8v.wq)
M8 = form(o8v.val, o8v.val, o8v.wq)
K8 = form(o8v.dx, o8v.dx, o8v.wq) + form(o8v.dy, o8v.dy, o8v.wq)
cdofs = np.unique(V2.cell_dofs[cc])                       # rows of dofs touching curved cells
cpd = np.unique(Q2.cell_dofs[cc])
rel = lambda A, B: abs(A - B).max() / abs(B).max()  # noqa: E731
print(f"[quadrature on curved cells] degree-5 vs degree-8 rule, max rel. difference on curved-cell rows: "
      f"D {rel(ops.Dx[cpd], Dx8[cpd]):.1e}, M {rel(ops.M2[cdofs], M8[cdofs]):.1e}, K {rel(ops.K2[cdofs], K8[cdofs]):.1e}")
# do-nothing outflow fixes the pressure level: D^T 1 vanishes on interior rows, not on free outflow rows
DT1 = ops.Dx.T @ np.ones(ops.nv)
out_all = V2.dofs_on("outflow")
out_free = np.setdiff1d(out_all, V2.dofs_on(["wall", "inflow", "cylinder"]))
print(f"[do-nothing] max |(D_x^T 1)_i| interior rows {abs(DT1[int2]).max():.1e}; sum over all outflow rows "
      f"{DT1[out_all].sum():.6f} (= int_out n_x ds = H = {UDFG['H']:.2f}); free outflow rows: min |.| "
      f"{abs(DT1[out_free]).min():.1e} > 0, so the constant pressure is not in the kernel of the free rows")

# 9. steady block system: signs and blocks as stated in the theory document
nu = 1e-3
st = SteadyNS(ops, nu, {"inflow": 0.0, "wall": 0.0, "cylinder": 0.0})
W = rng.standard_normal((ops.nd, 2))
S = st._system(W)
nd, nvp = ops.nd, ops.nv
Cw = st.convection_matrix(W)
blk = lambda i0, i1, j0, j1: S[i0:i1][:, j0:j1]  # noqa: E731
e1 = abs(blk(0, nd, 0, nd) - (nu * ops.K2 + Cw)).max()
e2 = abs(blk(nd, 2 * nd, nd, 2 * nd) - (nu * ops.K2 + Cw)).max()
e3 = abs(blk(0, nd, nd, 2 * nd)).max() if blk(0, nd, nd, 2 * nd).nnz else 0.0
e4 = abs(blk(0, nd, 2 * nd, 2 * nd + nvp) + ops.Dx.T).max()
e5 = abs(blk(2 * nd, 2 * nd + nvp, nd, 2 * nd) + ops.Dy).max()
e6 = abs(blk(2 * nd, 2 * nd + nvp, 2 * nd, 2 * nd + nvp)).max() if blk(2 * nd, 2 * nd + nvp, 2 * nd, 2 * nd + nvp).nnz else 0.0
print(f"[steady blocks] |A11-(nu K+C(w))| {e1:.1e}, |A22-(nu K+C(w))| {e2:.1e}, |A12| {e3:.1e}, "
      f"|B_x^T + D_x^T| {e4:.1e}, |B_y + D_y| {e5:.1e}, |C_pp| {e6:.1e}")
S0 = st._system(None)
print(f"[steady blocks] Stokes matrix symmetric: max|S - S^T| = {abs(S0 - S0.T).max():.1e}; "
      f"C(u) u = N(u): max rel diff {np.abs(Cw @ W - ops.convect(W)).max() / np.abs(ops.convect(W)).max():.1e}")

# 10. sizes of the ufe DFG mesh levels and of the Taylor-Hood system (quoted in the text)
for lev in ("level0", "level1", "level2"):
    ml = make_mesh(MeshConfig(level=lev))
    Vl = Space(ml, 2, GeometryMap(ml, 2))
    nB = len(Vl.dofs_on(["inflow", "wall", "cylinder"]))
    print(f"[ufe {lev}] {ml.nt} cells, nv={ml.nv}, nd={ml.nv + ml.ne}, unknowns 2nd+nv={2 * (ml.nv + ml.ne) + ml.nv}, "
          f"velocity Dirichlet dofs {nB}, cylinder dofs {len(Vl.dofs_on('cylinder'))}, "
          f"outflow vertices {len(ml.vertices_of('outflow'))}, curved cells {len(GeometryMap(ml, 2).curved_cells)}")

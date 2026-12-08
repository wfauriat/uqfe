"""Consistency checks between the mathematics stated in docs/theory/theory.tex and the code: part 1 on the frozen
prototype toy/, part 2 on the solver package src/ufe (isoparametric geometry, curved-cell operators, steady solver),
part 3 on the S3 additions (Newton Jacobian, parametric sensitivities, linear stability), part 4 on the S4 additions
(declarative case spec & tag registry, Ellipse curved geometry, stiffened harmonic-extension mesh morphing), part 5 on the S5
additions (consistent P1 mass matrix, zero-crossing period detection, complete-period QoIs, phase-cycle harmonic fit, streaming
statistics) and part 6 on the S6 additions (CylinderModel / uqkit contract, exact gradients, weighted POD, calibration wiring).

Run (repository root):  unset PYTHONPATH; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    .venv/bin/python docs/theory/checks/code_consistency.py
(about 2-3 min, most of it in parts 3 and 6; prints one line per check).  Nothing in toy/ or src/ is modified; this script only imports them.
"""
import os
import sys
from math import factorial as fac

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):     # pinned BLAS threads (S3 eigen-solves)
    os.environ.setdefault(_v, "1")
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
xW = np.concatenate([W.T.ravel(), np.zeros(ops.nv)])
S = st.jacobian(xW, newton=False)                         # Picard-Oseen matrix at transport velocity w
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
S0 = st.jacobian(np.zeros(st.N), newton=False)               # Stokes matrix (w = 0)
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

# =====================================================================================================================
# Part 3 (S3): Newton Jacobian, parametric sensitivities and linear stability in src/ufe (level 0, DFG 2D-1 data:
# Ubar = 0.2, D = 0.1, nu = 1e-3, Re = 20).  Read-only use of ``ufe``.
# =====================================================================================================================
import time  # noqa: E402

from ufe.cases import PRESETS  # noqa: E402
from ufe.cases.cylinder_channel import geometry, inflow_profile, recirculation_length  # noqa: E402
from ufe.cases.cylinder_channel import setup as cyl_setup  # noqa: E402
from ufe.qoi import force_coefficients  # noqa: E402
from ufe.solvers.sensitivity import force_sensitivities  # noqa: E402
from ufe.solvers.stability import leading_eigenpairs, mass_matrix  # noqa: E402

t_part3 = time.time()
cfg3 = PRESETS["dfg-2d1"]
S3 = cyl_setup(cfg3)
s3, ops3 = S3.solver, S3.ops
nd3, nv3, N3, F3 = s3.nd, s3.nv, s3.N, s3.free
nrm = np.linalg.norm

# 11. convection Jacobian [[C + C'_xx, C'_xy], [C'_yx, C + C'_yy]] = derivative of the convective vector N(u).
#     N is quadratic in u, so the central difference is exact (up to round-off) for every step size.
W3, dW3 = rng.standard_normal((nd3, 2)), rng.standard_normal((nd3, 2))
Jd = ops3.convection_jacobian(W3) @ dW3.T.ravel()
out = []
for eps in (1e-3, 1.0):
    fd = ((ops3.convect(W3 + eps * dW3) - ops3.convect(W3 - eps * dW3)) / (2 * eps)).T.ravel()
    out.append(f"eps={eps:g}: {nrm(fd - Jd) / nrm(fd):.1e}")
print(f"[S3 convection_jacobian] rel |C_full(w) dw - central FD of convect| ({', '.join(out)}); "
      f"convect_fast vs convect {np.abs(ops3.convect_fast(W3) - ops3.convect(W3)).max() / np.abs(ops3.convect(W3)).max():.1e}")
Cw3 = ops3.convection_matrix(W3)
Cp = (ops3.convection_jacobian(W3) - sp.block_diag([Cw3, Cw3])).tocsr()
o3 = ops3._ov
Cp_ref = sp.bmat([[form(o3.val, o3.val, ops3.wq, (o3.dx if d == 0 else o3.dy) @ W3[:, c]) for d in range(2)]
                  for c in range(2)]).tocsr()
print(f"[S3 C'] C'_cd = Phi^T W diag(d_d w_c) Phi: max diff {abs(Cp - Cp_ref).max():.1e}; C' symmetric? "
      f"max|C' - C'^T| / max|C'| = {abs(Cp - Cp.T).max() / abs(Cp).max():.1e} (no: the Jacobian is non-symmetric)")

# 12. full Newton Jacobian (all rows, Dirichlet rows included) = central FD of the residual (quadratic in x)
x3 = s3.lift() + 0.1 * rng.standard_normal(N3)
d3 = rng.standard_normal(N3)
fd = (s3.residual(x3 + 1e-3 * d3) - s3.residual(x3 - 1e-3 * d3)) / 2e-3
J3 = s3.jacobian(x3)
print(f"[S3 jacobian] rel |J d - central FD of R| = {nrm(fd - J3 @ d3) / nrm(fd):.1e} (all rows); "
      f"Dirichlet rows only {nrm((fd - J3 @ d3)[s3.fixed]) / nrm(fd[s3.fixed]):.1e}; "
      f"structure: J_pp = 0 ({abs(J3[2 * nd3:, 2 * nd3:]).max() if J3[2 * nd3:, 2 * nd3:].nnz else 0.0:.1e}), "
      f"J_up = J_pu^T = -D^T ({abs(J3[:2 * nd3, 2 * nd3:] - J3[2 * nd3:, :2 * nd3].T).max():.1e})")

# 13. dR/dnu = [K u_x; K u_y; 0]: the residual is affine in nu
nu3 = s3.nu
h = 1e-3 * nu3
s3.set_nu(nu3 + h); Rp = s3.residual(x3)
s3.set_nu(nu3 - h); Rm = s3.residual(x3)
s3.set_nu(nu3)
print(f"[S3 dR_dnu] rel |dR_dnu - central FD in nu| = {nrm((Rp - Rm) / (2 * h) - s3.dR_dnu(x3)) / nrm(s3.dR_dnu(x3)):.1e}; "
      f"pressure rows {abs(s3.dR_dnu(x3)[2 * nd3:]).max():.1e}")

# 14. scale invariance of the discrete equations: (u, p, nu) -> (g u, g^2 p, g nu) multiplies the momentum residual by
#     g^2, the continuity residual by g, and the velocity-velocity block of the Jacobian by g (eigenvalues scale by g).
gam = 5.0
xs = np.concatenate([gam * x3[:2 * nd3], gam ** 2 * x3[2 * nd3:]])
R1 = s3.residual(x3)
s3.set_nu(gam * nu3)
Rs, Js = s3.residual(xs), s3.jacobian(xs)
s3.set_nu(nu3)
em = nrm(Rs[:2 * nd3] - gam ** 2 * R1[:2 * nd3]) / nrm(gam ** 2 * R1[:2 * nd3])
ec = nrm(Rs[2 * nd3:] - gam * R1[2 * nd3:]) / nrm(gam * R1[2 * nd3:])
eJ = abs(Js[:2 * nd3, :2 * nd3] - gam * J3[:2 * nd3, :2 * nd3]).max() / abs(gam * J3[:2 * nd3, :2 * nd3]).max()
eJp = abs(Js[:, 2 * nd3:] - J3[:, 2 * nd3:]).max() + abs(Js[2 * nd3:, :] - J3[2 * nd3:, :]).max()
print(f"[S3 scale invariance, gamma={gam:g}] momentum rows R(gu, g^2p; g nu) vs g^2 R: {em:.1e}; continuity vs g R: "
      f"{ec:.1e}; J_uu(g) vs g J_uu: {eJ:.1e}; pressure columns / continuity rows unchanged: {eJp:.1e}")

# 15. Newton versus Picard on DFG 2D-1 (Stokes start, default tolerances)
t0 = time.time()
rN = s3.solve()
tN = time.time() - t0
r_ref = nrm(s3.residual(s3.lift())[F3])
t0 = time.time()
rP = s3.solve(method="picard")
tP = time.time() - t0
qN, qP = S3.qoi(rN.forces, rN.p), S3.qoi(rP.forces, rP.p)
print(f"[S3 Newton 2D-1] stages {rN.stages!r}, {rN.iterations} iterations, |R_F| history "
      f"{', '.join(f'{v:.1e}' for v in rN.residuals)}; orders {', '.join(f'{v:.2f}' for v in rN.orders)}; "
      f"reference |R_F(x_lift)| = {r_ref:.2e} (stop at 1e-10 x this + 1e-13)")
print(f"[S3 Newton vs Picard] Picard {rP.iterations} iterations (final |R_F| {rP.residual:.1e}); "
      f"max|U_N - U_P|/max|U_P| = {np.abs(rN.U - rP.U).max() / np.abs(rP.U).max():.1e}; relative QoI differences "
      + ", ".join(f"{k} {abs(qN[k] / qP[k] - 1):.1e}" for k in ("cd", "cl", "dp"))
      + f"; force magnitude |F| = {nrm(rN.forces['cylinder']):.3e}, |F_L| = {abs(rN.forces['cylinder'][1]):.2e}"
      f"; wall {tN:.1f} s vs {tP:.1f} s (indicative)")

# 16. force derivative from the full Jacobian rows: dF = -sum_cyl (J dx + dR/dtheta) equals the central FD of the
#     variational force along (x + e dx, nu + e) (exact for this quadratic-in-e function)
pd3 = S3.param_derivatives(rN, ("nu", "Ubar", "tilt"))
n_fact0 = s3.n_factorizations
dq3, dxs3 = S3.qoi_sensitivities(rN, ("nu", "Ubar", "tilt"))
n_fact = s3.n_factorizations - n_fact0
dx = dxs3["nu"]
dF = force_sensitivities(s3, rN, dx, pd3["nu"][0], "cylinder")
e = 1e-3 * nu3
s3.set_nu(nu3 + e); Fp = s3.forces_at(rN.x + e * dx)["cylinder"]
s3.set_nu(nu3 - e); Fm = s3.forces_at(rN.x - e * dx)["cylinder"]
s3.set_nu(nu3)
print(f"[S3 force derivative] |dF/dnu (Jacobian rows) - FD of forces_at along (dx, dnu)| / |dF| = "
      f"{nrm(dF - (Fp - Fm) / (2 * e)) / nrm(dF):.1e}; boundary values of dx/dUbar = g_B/Ubar: "
      f"{np.abs(dxs3['Ubar'][s3.B] - rN.x[s3.B] / cfg3.physics.Ubar).max():.1e}")
print(f"[S3 sensitivity cost] factorisations {n_fact} (J at the converged state), back-solves {rN.factor.n_solves} "
      f"for 3 parameters")

# 17. dimensional-analysis identity: nu dq/dnu + Ubar dq/dUbar = 0 (cd, cl, La) and = 2 dp (dp)
Ub3 = cfg3.physics.Ubar
qN["La"] = recirculation_length(S3.V, rN.U, geometry(cfg3.mesh))
ident = []
for k in ("cd", "cl", "La", "dp"):
    a, b = nu3 * dq3[f"d{k}_dnu"], Ub3 * dq3[f"d{k}_dUbar"]
    target = 2 * qN["dp"] if k == "dp" else 0.0
    ident.append(f"{k} {abs(a + b - target) / abs(a):.1e}")
print(f"[S3 identity nu d/dnu + Ubar d/dUbar] relative residual (w.r.t. |nu dq/dnu|): {', '.join(ident)}")


# 18. sensitivities versus central FD of full Newton solves (rtol 1e-12, relative step 1e-4; tilt step 1e-4)
def solve_at(nu, Ubar, tilt):
    g, inflow0 = geometry(cfg3.mesh), s3.velocity_bc["inflow"]
    try:
        s3.set_nu(nu)
        s3.velocity_bc["inflow"] = inflow_profile(g, Ubar, tilt, ramp=0.0)
        r = s3.solve(x0=rN.x, tol=1e-12)
    finally:
        s3.set_nu(nu3)
        s3.velocity_bc["inflow"] = inflow0
    cd, cl = force_coefficients(r.forces["cylinder"], Ubar, S3.D)
    pp = S3.probes @ r.p
    return dict(cd=cd, cl=cl, dp=pp[0] - pp[1], La=recirculation_length(S3.V, r.U, g))


base3 = dict(nu=nu3, Ubar=Ub3, tilt=cfg3.physics.tilt)
fdres = []
for par in ("nu", "Ubar", "tilt"):
    hh = 1e-4 * base3[par] if base3[par] else 1e-4
    qp, qm = solve_at(**{**base3, par: base3[par] + hh}), solve_at(**{**base3, par: base3[par] - hh})
    worst = {k: abs(dq3[f"d{k}_d{par}"] - (qp[k] - qm[k]) / (2 * hh)) / abs((qp[k] - qm[k]) / (2 * hh))
             for k in ("cd", "cl", "dp", "La")}
    fdres.append(f"{par}: " + " ".join(f"{k} {v:.0e}" for k, v in worst.items()))
print(f"[S3 sensitivities vs FD of Newton solves] relative differences: {'; '.join(fdres)}")
print("[S3 sensitivities, Re = 20, level 0] " + ", ".join(f"{k} {v:.5g}" for k, v in dq3.items()))

# 19. stability mass matrix blockdiag(M2, M2, 0): structure and the count of infinite eigenvalues
Mb = mass_matrix(s3)
Mf = Mb[F3][:, F3]
nfv = int(np.sum(F3 < 2 * nd3))
print(f"[S3 mass_matrix] |M_uu - blockdiag(M2, M2)| = {abs(Mb[:2 * nd3, :2 * nd3] - sp.block_diag([ops3.M2, ops3.M2])).max():.1e}; "
      f"pressure rows/cols nnz {Mb[2 * nd3:].nnz + Mb[:, 2 * nd3:].nnz}; symmetric {abs(Mb - Mb.T).max():.1e}; "
      f"free unknowns {len(F3)} = {nfv} velocity + {len(F3) - nfv} pressure: rank(M_FF) = {nfv}; finite eigenvalues "
      f"on divergence-free velocities: {nfv} - {len(F3) - nfv} = {nfv - (len(F3) - nfv)}; infinite: "
      f"2 x {len(F3) - nfv} (index 2), mapped to mu = 0 by shift-invert")

# 20. eigenpairs at Re = 45 (stable side): independent residuals, conjugate pairs, divergence-free modes
s3.set_nu(Ub3 * S3.D / 45)
try:
    r45 = s3.solve()
finally:
    s3.set_nu(nu3)
t0 = time.time()
ep = leading_eigenpairs(s3, r45, n_eig=4, shifts=S3.default_shifts())
tE = time.time() - t0
Jf = s3.jacobian_at(r45)[F3][:, F3]
res_ind, res_conj, divm = [], [], []
for lam, v in zip(ep.values, ep.modes.T, strict=True):
    vf = v[F3]
    res_ind.append(nrm(Jf @ vf + lam * (Mf @ vf)) / (abs(lam) * nrm(Mf @ vf) + nrm(Jf @ vf)))
    res_conj.append(nrm(Jf @ vf.conj() + np.conj(lam) * (Mf @ vf.conj())) / (abs(lam) * nrm(Mf @ vf) + nrm(Jf @ vf)))
    divm.append(nrm(ops3.Dx @ v[:nd3] + ops3.Dy @ v[nd3:2 * nd3]) / nrm(v[:2 * nd3]))
print(f"[S3 eigenpairs, Re = 45, shifts 0, i w_g, 2i w_g (w_g = {S3.omega_guess:.3f})] lambda = "
      + ", ".join(f"{v.real:+.5f}{v.imag:+.5f}i" for v in ep.values)
      + f"; residuals (independent) max {max(res_ind):.1e} (code: {ep.residuals.max():.1e}); conjugate pairs "
      f"max {max(res_conj):.1e}; |D v_u| / |v_u| max {max(divm):.1e}; stable = {ep.stable}; {tE:.1f} s")

# 21. scale invariance of the eigenvalues at fixed Re: lambda(Ubar = 1, nu = 0.1/45) = 5 lambda(Ubar = 0.2, nu = 0.02/45)
S1 = cyl_setup(cfg3.replace(physics={"Ubar": 1.0, "nu": 0.1 / 45}), mesh=S3.mesh)
ep1 = leading_eigenpairs(S1.solver, S1.solver.solve(), n_eig=1, shifts=(1j * S1.omega_guess,))
ep02 = leading_eigenpairs(s3, r45, n_eig=1, shifts=(1j * S3.omega_guess,))
print(f"[S3 eigenvalue scale invariance, Re = 45] lambda(Ubar=1) = {ep1.leading:.6f}, 5 lambda(Ubar=0.2) = "
      f"{5 * ep02.leading:.6f}, relative difference {abs(ep1.leading - 5 * ep02.leading) / abs(ep1.leading):.1e}; "
      f"single-shift vs three-shift leading eigenvalue {abs(ep02.leading - ep.leading) / abs(ep.leading):.1e}")

# 22. unstable branch: Re = 100 by Newton with the continuation stage, leading eigenvalue (single onset shift)
s3.set_nu(Ub3 * S3.D / 100)
try:
    r100 = s3.solve(continuation_nu0=Ub3 * S3.D / 20)
finally:
    s3.set_nu(nu3)
ep100 = leading_eigenpairs(s3, r100, n_eig=1, shifts=(1j * S3.omega_guess,))
print(f"[S3 Re = 100, steady branch] stages {r100.stages!r}, final |R_F| {r100.residual:.1e}; lambda_1 = "
      f"{ep100.leading:.4f} (stable = {ep100.stable}); C_D = {S3.qoi(r100.forces, r100.p)['cd']:.4f} on the unstable branch "
      f"({r100.iterations} Newton iterations)")
print(f"[S3 part 3 wall time] {time.time() - t_part3:.0f} s")

# =====================================================================================================================
# Part 4 (S4): CaseSpec tag registry, Ellipse curved boundary, and stiffened harmonic-extension mesh morphing.
# =====================================================================================================================
from ufe.cases import FAMILIES, get_case_spec  # noqa: E402
from ufe.cases.cylinder_channel import make_mesh_with_quality, template_mesh  # noqa: E402
from ufe.mesh import Ellipse, HarmonicMorpher, rectangle  # noqa: E402

# 23. Ellipse parametric chord-midpoint projection and distance
ell4 = Ellipse(0.22, 0.19, 0.07, 0.04, angle=0.38)
ca4, sa4 = np.cos(ell4.angle), np.sin(ell4.angle)
phi_a = np.linspace(-2.0, 2.0, 32)
phi_b = phi_a + 0.15
pa = np.column_stack([ell4.cx + ca4 * ell4.rx * np.cos(phi_a) - sa4 * ell4.ry * np.sin(phi_a),
                      ell4.cy + sa4 * ell4.rx * np.cos(phi_a) + ca4 * ell4.ry * np.sin(phi_a)])
pb = np.column_stack([ell4.cx + ca4 * ell4.rx * np.cos(phi_b) - sa4 * ell4.ry * np.sin(phi_b),
                      ell4.cy + sa4 * ell4.rx * np.cos(phi_b) + ca4 * ell4.ry * np.sin(phi_b)])
pm_exact = np.column_stack([ell4.cx + ca4 * ell4.rx * np.cos(0.5 * (phi_a + phi_b)) - sa4 * ell4.ry * np.sin(0.5 * (phi_a + phi_b)),
                            ell4.cy + sa4 * ell4.rx * np.cos(0.5 * (phi_a + phi_b)) + ca4 * ell4.ry * np.sin(0.5 * (phi_a + phi_b))])
pm_proj = ell4.project(0.5 * (pa + pb))
print(f"[S4 Ellipse] max |project(chord_mid) - arc_mid| = {np.max(np.abs(pm_proj - pm_exact)):.1e}; "
      f"max distance(projected) = {np.max(ell4.distance(pm_proj)):.1e}")

# 24. HarmonicMorpher invariants: zero, rigid translation (non-uniform kappa), affine map (uniform kappa)
tmpl4 = template_mesh(MeshConfig(level="level0"))
morph4 = HarmonicMorpher(tmpl4, stiff_tags=("cylinder",), stiff_power=1.0)
d_zero = morph4.displacement({})
shift4 = np.array([0.05, -0.03])
d_tr4 = morph4.displacement({t: shift4 for t in tmpl4.tags})
m_r4 = rectangle(5, 4, 0.0, 2.0, 0.0, 1.0, jitter=0.15)
morph_u4 = HarmonicMorpher(m_r4, stiff_tags=(), stiff_power=0.0)
aff4 = lambda x: x @ np.array([[0.07, -0.02], [0.03, -0.04]]).T + np.array([0.1, -0.05])  # noqa: E731
d_aff4 = morph_u4.displacement({t: aff4 for t in m_r4.tags})
print(f"[S4 HarmonicMorpher] l0={morph4.stiff_scale:.5f}, d_min={morph4.stiff_floor:.5f}; "
      f"|d(0)|={np.max(np.abs(d_zero)):.1e}; translation err={np.max(np.abs(d_tr4 - shift4)):.1e}; "
      f"uniform-kappa affine err={np.max(np.abs(d_aff4 - aff4(m_r4.points))):.1e}")

# 25. CaseSpec tag registry and fixed-topology invariance across circle/ellipse/channel deformations
cs4 = get_case_spec(FAMILIES, "cylinder_channel")
m_e4, q_e4 = make_mesh_with_quality(MeshConfig(level="level0", geometry={"R": 0.06, "cy": 0.16, "aspect": 1.35, "angle": -0.3, "H": 0.44}))
print(f"[S4 CaseSpec & morph] tags={cs4.tag_names}, geom_params={cs4.geometry_params}; "
      f"same connectivity={np.array_equal(m_e4.cells, tmpl4.cells)}, same template_id={m_e4.template_id == tmpl4.template_id}, "
      f"min_angle={q_e4.min_angle_deg:.2f} deg, min_det_ratio={q_e4.min_det_ratio:.3f}")

# =====================================================================================================================
# Part 5 (S5): consistent P1 mass matrix, period detection, complete-period QoIs, phase-cycle fit, streaming statistics.
# =====================================================================================================================
import scipy.linalg as sla  # noqa: E402

from ufe.qoi import (  # noqa: E402
    OnlineFieldStats, evaluate_phase_cycle, field_grid, fit_phase_cycle, lift_crossings, unsteady_qois,
)

# 26. consistent P1 mass matrix M1 on the level-0 mesh (operators ``ops`` of part 2)
M1 = ops.M1
M1d = M1.toarray()
area_h = geo2.at(Lq5, w5).wdet.sum()
xv, yv = mesh.points[:, 0], mesh.points[:, 1]
int_x_exact = UDFG["L"] ** 2 * UDFG["H"] / 2 - np.pi * UDFG["R"] ** 2 * UDFG["cx"]
print(f"[S5 M1] symmetric {abs(M1 - M1.T).max():.1e}; Cholesky ok, min eigenvalue/max diagonal "
      f"{np.linalg.eigvalsh(M1d).min() / M1d.diagonal().max():.2e}; row sums vs lumped m1 {np.abs(M1d.sum(1) - ops.m1).max():.1e}; "
      f"1^T M1 1 = {np.ones(ops.nv) @ M1 @ np.ones(ops.nv):.10f} (area of Omega_h {area_h:.10f}, exact {area_exact:.10f}); "
      f"1^T M1 x - int x = {np.ones(ops.nv) @ M1 @ xv - int_x_exact:.1e}; lumped 1^T m1 x - int x = {ops.m1 @ xv - int_x_exact:.1e}")
fgrid = field_grid(ops, "p1", "consistent")
print(f"[S5 FieldGrid] n_nodes {fgrid.n_nodes} = nv {ops.nv}; weights is ops.M1: {fgrid.weights is ops.M1}; mesh_id equals mesh: "
      f"{fgrid.mesh_id == mesh.mesh_id}; consistent vs lumped norm of the smooth field sin(pi x): "
      f"{np.sqrt(np.sin(np.pi * xv) @ M1 @ np.sin(np.pi * xv)):.6f} vs {np.sqrt(ops.m1 @ np.sin(np.pi * xv) ** 2):.6f}")

# 27. period detection and complete-period QoIs on a synthetic lift with a non-integer number of cycles in the window
f0, Acl, mu_cl, psi = 0.37, 0.8, 0.11, 0.9           # frequency, amplitude, offset, phase of C_L = mu + A sin(2 pi f t + psi)
dt5 = 2.0e-3
t5 = np.arange(0.0, 10.0 + dt5 / 2, dt5)
tmin5 = 2.3
cl5 = mu_cl + Acl * np.sin(2 * np.pi * f0 * t5 + psi)
cd5 = 1.4 + 0.03 * np.cos(2 * np.pi * 2 * f0 * t5 + 2 * psi - 0.4)
dp5 = 2.0 + 0.2 * np.sin(2 * np.pi * f0 * t5 + psi)
k_ex = np.arange(np.ceil(-psi / (2 * np.pi)), 60)
tz_ex = (2 * np.pi * k_ex - psi) / (2 * np.pi * f0)  # exact upward crossings of C_L - mu
tz_ex = tz_ex[(tz_ex >= tmin5) & (tz_ex <= t5[-1])]
win5 = t5 >= tmin5
raw_mean = cl5[win5].mean()
tz1 = lift_crossings(t5, cl5, t_min=tmin5, refine=False)
tz2 = lift_crossings(t5, cl5, t_min=tmin5, refine=True)
n_ex = min(len(tz2), len(tz_ex))
uq5 = unsteady_qois(t5, cd5, cl5, dp5, D=0.1, Ubar=0.2, t_min=tmin5)
St_ex = 0.1 * f0 / 0.2
print(f"[S5 period detection] window holds {(t5[-1] - tmin5) * f0:.3f} periods: raw window mean of C_L is off by {raw_mean - mu_cl:+.1e}; "
      f"crossing error one pass {np.abs(tz1[:n_ex] - tz_ex[:n_ex]).max():.1e}, two passes {np.abs(tz2[:n_ex] - tz_ex[:n_ex]).max():.1e}")
print(f"[S5 unsteady_qois] n_periods {uq5['n_periods']:.0f}; period err {abs(uq5['period'] - 1 / f0):.1e}; St err {abs(uq5['St'] - St_ex):.1e}; "
      f"cl_mean err {abs(uq5['cl_mean'] - mu_cl):.1e}; cl_rms err {abs(uq5['cl_rms'] - Acl / np.sqrt(2)):.1e}; cl_amp err {abs(uq5['cl_amp'] - Acl):.1e}; "
      f"cd_mean err {abs(uq5['cd_mean'] - 1.4):.1e}; cd_rms err {abs(uq5['cd_rms'] - 0.03 / np.sqrt(2)):.1e}; dp_mean err {abs(uq5['dp_mean'] - 2.0):.1e}; "
      f"cl_growth {uq5['cl_growth']:.4f}")

# 28. phase-locked harmonic fit on synthetic fields: S = c0 + sum_h a_h cos(2 pi h phi) + b_h sin(2 pi h phi), phi = phase from the lift crossing
rngp = np.random.default_rng(5)
nn5, nc5, H5, K5 = 40, 2, 4, 16
c0s = rngp.standard_normal((nn5, nc5))
ah = rngp.standard_normal((H5, nn5, nc5)) * np.array([1.0, 0.4, 0.1, 0.02])[:, None, None]
bh = rngp.standard_normal((H5, nn5, nc5)) * np.array([1.0, 0.4, 0.1, 0.02])[:, None, None]
snap_t5 = t5[win5][::5]
phi5 = f0 * snap_t5 + psi / (2 * np.pi)
S5 = np.broadcast_to(c0s, (len(snap_t5), nn5, nc5)).copy()
for h in range(1, H5 + 1):
    S5 += (np.cos(2 * np.pi * h * phi5)[:, None, None] * ah[h - 1] + np.sin(2 * np.pi * h * phi5)[:, None, None] * bh[h - 1])
fit5 = fit_phase_cycle(t5, cl5, snap_t5, S5, K=K5, H=H5, t_min=tmin5)
phk = np.arange(K5) / K5
cyc_ex = np.broadcast_to(c0s, (K5, nn5, nc5)).copy()
for h in range(1, H5 + 1):
    cyc_ex += np.cos(2 * np.pi * h * phk)[:, None, None] * ah[h - 1] + np.sin(2 * np.pi * h * phk)[:, None, None] * bh[h - 1]
rms_ex = np.sqrt(0.5 * np.sum(ah ** 2 + bh ** 2, axis=0))
naive_mean = S5.mean(axis=0)
print(f"[S5 phase fit] {fit5.n_periods} complete periods; |c0 - exact| {np.abs(fit5.mean - c0s).max():.1e} (naive window mean {np.abs(naive_mean - c0s).max():.1e}); "
      f"|harmonics - (a - ib)| {np.abs(fit5.harmonics - (ah - 1j * bh)).max():.1e}; |cycle - exact| {np.abs(fit5.cycle - cyc_ex).max():.1e}; "
      f"|evaluate_phase_cycle - cycle| {np.abs(evaluate_phase_cycle(fit5.mean, fit5.harmonics, phk) - fit5.cycle).max():.1e}; "
      f"rms vs Parseval sqrt(sum |S_h|^2 / 2) {np.abs(fit5.rms - rms_ex).max():.1e}; relative LSQ residual {fit5.residual_rms:.1e}")

# 29. streaming (Welford) statistics versus the batch formulas
Xs = rngp.standard_normal((300, 7, 3)) + 2.0
ons = OnlineFieldStats((7, 3))
for x_ in Xs:
    ons.update(x_)
print(f"[S5 OnlineFieldStats] |mean - batch| {np.abs(ons.mean - Xs.mean(0)).max():.1e}; |rms - batch population std| {np.abs(ons.rms - Xs.std(0)).max():.1e}")

# =====================================================================================================================
# Part 6 (S6): ufe.uq.CylinderModel and the uqkit contract; exact gradients; weighted POD; calibration wiring.
# =====================================================================================================================
import dataclasses  # noqa: E402

from uqkit.calibrate import ForwardMap, LogPosterior, NoiseModel  # noqa: E402
from uqkit.calibrate.forward import InverseCrimeError, is_inverse_crime, synthetic_data  # noqa: E402
from uqkit.core import Model, ParamSpace, Role  # noqa: E402
from uqkit.core import Status as UQStatus  # noqa: E402
from uqkit.reduce import FieldPCA  # noqa: E402

from ufe.status import Status as UfeStatus  # noqa: E402
from ufe.uq import CylinderModel, default_space  # noqa: E402

t_part6 = time.time()
# 30. Status contract (same names and integers on both sides) and the Model protocol
same_status = {s.name: int(s) for s in UfeStatus} == {s.name: int(s) for s in UQStatus}
SC6 = ["cd", "cl", "dp", "La"]
m6 = CylinderModel(mode="steady", level="level0", mass="consistent", fields=("vel", "p", "omega"))
fs_v = m6.field_specs["vel"]
print(f"[S6 contract] ufe.Status == uqkit.Status (names and integers): {same_status}; isinstance(model, uqkit Model): {isinstance(m6, Model)}; "
      f"space {m6.space.names}; scalars {m6.scalar_names}; fields {[(k, v.sample_shape) for k, v in m6.field_specs.items()]}")
tm6 = template_mesh(MeshConfig(level="level0"))
print(f"[S6 FieldSpec] weights is the consistent M1 of the template operators: "
      f"{abs(fs_v.weights - cyl_setup(m6.base_config.replace(mesh={'geometry': {}})).ops.M1).max() == 0.0}; mesh_id equals template mesh_id: "
      f"{fs_v.mesh_id == tm6.mesh_id}; template_id {m6._template_id}; lumped option gives a 1-D weight vector: "
      f"{CylinderModel(mode='steady', fields=('p',), mass='lumped').field_specs['p'].is_diagonal}")
mu6 = CylinderModel(mode="unsteady", level="level0")
print(f"[S6 unsteady specs] vel_cycle sample shape {mu6.field_specs['vel_cycle'].sample_shape} (K = {mu6.base_config.outputs.cycle_phases} phases, nv = {tm6.nv}); "
      f"vel_mean {mu6.field_specs['vel_mean'].sample_shape}; scalars {mu6.scalar_names}; gradient disabled: {mu6.gradient is None}")

# 31. exact S3 gradients wired through the adapter versus central differences of the adapter (Newton solves, level 0)
th6 = np.array([0.2, 1.0e-3, 0.05])
g6 = m6.gradient(th6)
rel6 = {k: 0.0 for k in SC6}
fd6 = {}
for j, (nm_, h_) in enumerate(zip(m6.space.names, (1e-4 * th6[0], 1e-4 * th6[1], 1e-3))):
    tp, tm_ = th6.copy(), th6.copy()
    tp[j] += h_
    tm_[j] -= h_
    rp, rm = m6.evaluate(tp), m6.evaluate(tm_)
    assert rp.ok and rm.ok
    for k in SC6:
        fd6.setdefault(k, np.zeros(3))[j] = (rp.scalars[k] - rm.scalars[k]) / (2 * h_)
    for k in ("vel", "p", "omega"):
        fd6.setdefault(k, np.zeros((*m6.field_specs[k].sample_shape, 3)))[..., j] = (rp.fields[k] - rm.fields[k]) / (2 * h_)
sc_err = {k: np.abs(g6[k] - fd6[k]).max() / np.abs(fd6[k]).max() for k in SC6}
fl_err = {k: np.sqrt(sum(float(m6.field_specs[k].inner(g6[k][..., j] - fd6[k][..., j], g6[k][..., j] - fd6[k][..., j]))
                         for j in range(3)) / sum(float(m6.field_specs[k].inner(fd6[k][..., j], fd6[k][..., j])) for j in range(3)))
          for k in ("vel", "p", "omega")}
print("[S6 gradient vs central FD of evaluate] scalars (max rel. over parameters): " + ", ".join(f"{k} {v:.1e}" for k, v in sc_err.items())
      + "; fields (W-norm rel.): " + ", ".join(f"{k} {v:.1e}" for k, v in fl_err.items()))

# 32. calibration wiring: ForwardMap uses the analytic Jacobian only for physics parameters; z-space gradient of the posterior
cal6 = ParamSpace(tuple(dataclasses.replace(p, role=Role.CALIBRATE) for p in m6.space.params))
mcal = CylinderModel(mode="steady", level="level0", space=cal6, fields=())
fwd6 = ForwardMap(mcal, output=tuple(SC6))
J6 = fwd6.jacobian(th6)
print(f"[S6 ForwardMap] has_analytic_jacobian {fwd6.has_analytic_jacobian}; |J - stack of model.gradient| = "
      f"{np.abs(J6 - np.vstack([mcal.gradient(th6)[k] for k in SC6])).max():.1e}")
mgeo = CylinderModel(mode="steady", space=default_space("steady", include_geometry=("R", "cy")), fields=())
print(f"[S6 geometry parameters] model.gradient is None: {mgeo.gradient is None}; ForwardMap.has_analytic_jacobian "
      f"{ForwardMap(mgeo, space=ParamSpace(tuple(dataclasses.replace(p, role=Role.CALIBRATE) for p in mgeo.space.params)), output=tuple(SC6)).has_analytic_jacobian}")
y_obs6 = np.array([5.58, 0.0104, 0.117, 0.084]) * (1 + 0.01 * np.array([1.0, -1.0, 0.5, -0.5]))
lp6 = LogPosterior(fwd6, y_obs6, NoiseModel.diagonal(0.01 * np.maximum(np.abs(y_obs6), 0.02)))
z6 = np.array([[0.1, -0.2, 0.3]])
g_an = lp6.grad_z(z6)[0]
g_fd = np.array([(lp6.logpdf_z(z6 + 1e-4 * e)[0] - lp6.logpdf_z(z6 - 1e-4 * e)[0]) / 2e-4 for e in np.eye(3)])
print(f"[S6 LogPosterior.grad_z] analytic (chain rule d theta/dz and model.gradient) vs central FD of logpdf_z: "
      f"max rel diff {np.abs(g_an - g_fd).max() / np.abs(g_fd).max():.1e} (gradient magnitude {np.abs(g_fd).max():.2e})")

# 33. non-inverse-crime guard: level 0 against level 1 differ in mesh and fidelity; the same model twice is an inverse crime
m6_l1 = CylinderModel(mode="steady", level="level1", space=cal6, fields=())
f_l0, f_l1 = ForwardMap(mcal, output=tuple(SC6)), ForwardMap(m6_l1, output=tuple(SC6))
try:
    synthetic_data(f_l0, th6, NoiseModel.diagonal(np.full(4, 1e-3)), np.random.default_rng(0), inversion=f_l0)
    raised = False
except InverseCrimeError:
    raised = True
print(f"[S6 inverse crime] level0 vs level0: {is_inverse_crime(f_l0, ForwardMap(CylinderModel(mode='steady', level='level0', space=cal6, fields=()), output=tuple(SC6)))}; "
      f"level0 vs level1: {is_inverse_crime(f_l0, f_l1)} (fidelity {mcal.fidelity} vs {m6_l1.fidelity}); synthetic_data refuses the same model: {raised}")

# 34. weighted POD in the consistent M1 norm: W-orthonormal modes, Eckart-Young tail equals the training error (independent dense SVD)
rng6 = np.random.default_rng(11)
nsn = 24
Xp = np.zeros((nsn, ops.nv, 1))
for i in range(nsn):
    a_ = rng6.uniform(0.5, 2.0, 4)
    Xp[i, :, 0] = a_[0] * np.sin(np.pi * xv) * np.cos(2 * np.pi * yv / UDFG["H"]) + a_[1] * np.exp(-((xv - 0.6 - 0.2 * a_[2]) ** 2 + (yv - 0.2) ** 2) / 0.02) \
        + a_[3] * xv * (UDFG["L"] - xv) * yv * (UDFG["H"] - yv)
spec6 = m6.field_specs["omega"]
r6 = 5
pca6 = FieldPCA().fit(Xp, spec6, rank=r6)
Lw = np.linalg.cholesky(M1d)                      # M1 = L L^T, so x^T M1 x = |L^T x|^2
Zs = (Xp[:, :, 0] - Xp[:, :, 0].mean(0)) @ Lw
sv = np.linalg.svd(Zs, compute_uv=False)
Xr = pca6.reconstruct(Xp)
tr_err = np.sqrt(float(np.sum(spec6.inner(Xp - Xr, Xp - Xr))))
Phi6 = np.asarray(pca6.modes)[:r6].reshape(r6, -1) if np.asarray(pca6.modes).ndim > 1 else None
gram = Phi6 @ M1d @ Phi6.T if Phi6 is not None else np.eye(r6)
Pe = np.linalg.svd(Xp[:, :, 0] - Xp[:, :, 0].mean(0), full_matrices=False)[2][:r6]
Xe = Xp[:, :, 0].mean(0) + (Xp[:, :, 0] - Xp[:, :, 0].mean(0)) @ Pe.T @ Pe
eu_err = np.sqrt(float(np.sum(spec6.inner((Xp[:, :, 0] - Xe)[:, :, None], (Xp[:, :, 0] - Xe)[:, :, None]))))
print(f"[S6 weighted POD, M1 norm, rank {r6}] modes W-orthonormal |Phi^T M1 Phi - I| {np.abs(gram - np.eye(r6)).max():.1e}; training error {tr_err:.6e} vs "
      f"Eckart-Young tail sqrt(sum_(k>r) s_k^2) of the independent SVD of Xc L {np.sqrt(np.sum(sv[r6:] ** 2)):.6e}; reported tail_bound {pca6.tail_bound:.6e}; "
      f"Euclidean-SVD basis of the same rank has W-error {eu_err:.6e} (>= optimum)")
print(f"[S6 part 6 wall time] {time.time() - t_part6:.0f} s")

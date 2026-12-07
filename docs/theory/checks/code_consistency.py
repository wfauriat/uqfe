"""Consistency checks between the mathematics stated in docs/theory/theory.tex and the code in toy/ (read-only use of toy/).

Run:  python3 docs/theory/checks/code_consistency.py       (about 10 s; prints one line per check)
Nothing in toy/ is modified; this script only imports it.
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

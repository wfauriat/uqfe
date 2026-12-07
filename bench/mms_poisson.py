"""Brick-0 verification: P2 Poisson, manufactured solution, convergence order (expect ~3 in L2)."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, scipy.sparse.linalg as spla
from fe_mini import rect_mesh, P2Space, assemble_p2

u_ex = lambda x, y: np.sin(np.pi * x) * np.sin(2 * np.pi * y)
f = lambda x, y: 5 * np.pi ** 2 * np.sin(np.pi * x) * np.sin(2 * np.pi * y)

def run(nt):
    P, tri = rect_mesh(nt, 1.0, 1.0, jitter=0.2)
    S = P2Space(P, tri)
    K, M, b = assemble_p2(S, f)
    i = S.idofs
    u = np.zeros(S.ndof)
    u[i] = spla.spsolve(K[i][:, i].tocsc(), b[i])
    ue = u_ex(S.dof_xy[:, 0], S.dof_xy[:, 1])
    e = u - ue
    h = np.sqrt(1.0 / (nt / 2))
    return h, np.sqrt(e @ (M @ e)), S.ndof

if __name__ == "__main__":
    prev = None
    for nt in [200, 800, 3200, 12800, 51200]:
        h, err, nd = run(nt)
        rate = "" if prev is None else f"  order={np.log(prev[1]/err)/np.log(prev[0]/h):.2f}"
        print(f"nt={nt:6d} ndof={nd:7d} h={h:.4f} L2err={err:.3e}{rate}")
        prev = (h, err)

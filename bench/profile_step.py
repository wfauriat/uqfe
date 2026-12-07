"""Where does one IPCS step spend its time, and how many bytes does it stream? Usage: python profile_step.py [level0|level1]"""
import os, sys, time, cProfile, pstats, io
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "toy"))
import numpy as np
from mesh import distmesh, DFG
from fem import TaylorHood
from ns import IPCS
LV = {"level0": (dict(), 5e-4), "level1": (dict(h_cyl=0.003, grow=0.2, h_wake=0.010, wake_grow=0.18, h_max=0.040), 3.5e-4)}
name = sys.argv[1] if len(sys.argv) > 1 else "level1"
kw, dt = LV[name]
P, tri = distmesh(DFG, verbose=False, **kw)
fe = TaylorHood(P, tri, DFG); s = IPCS(fe, 1e-3, dt, 1.0, ramp=0.05)
for _ in range(100): s.step()
mb = lambda m: (m.data.nbytes + m.indices.nbytes + m.indptr.nbytes) / 1e6
lu = lambda f: (f.L.nnz + f.U.nnz) * 12 / 1e6
traffic = {
    "LU back-solve, velocity (2 RHS)": lu(s.lu_A), "LU back-solve, mass (2 RHS)": lu(s.lu_M), "LU back-solve, pressure": lu(s.lu_P),
    "convect(): PhiQ,GxQ,GyQ + PhiQ^T (x1 per step)": 4 * mb(fe.PhiQ),
    "Rhs @ U (CN rhs)": mb(s.Rhs), "A_fb @ ub": mb(s.A_fb),
    "Dx,Dy (div) + Dx^T,Dy^T (grad p)": 4 * mb(fe.Dx), "Gx,Gy (projection)": 2 * mb(fe.Gx),
    "force residual: M2, K2": mb(fe.M2) + mb(fe.K2),
}
print(f"{name}: {len(tri)} tri; per-step matrix/factor bytes streamed (MB), counted once per use:")
tot = 0
for k, v in traffic.items(): print(f"  {v:7.2f}  {k}"); tot += v
print(f"  {tot:7.2f}  TOTAL per step  (L2 = 22 MB shared by 2 cores in groups of 4 on the user's CPU; L3 18 MB total)")
pr = cProfile.Profile(); n = 400; pr.enable()
t0 = time.perf_counter()
for _ in range(n): s.step()
el = time.perf_counter() - t0; pr.disable()
print(f"\n{1e3*el/n:.2f} ms/step => {tot/(el/n)/1e3:.1f} GB/s effective streaming per worker")
st = io.StringIO(); pstats.Stats(pr, stream=st).sort_stats("tottime").print_stats(8)
print("\n".join(l for l in st.getvalue().splitlines() if l.strip())[:2500])

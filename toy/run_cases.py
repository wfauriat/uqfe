"""Run the toy cylinder-in-channel cases (DFG-benchmark-like). Usage: python run_cases.py steady|re100 [nt_scale]"""
import os, sys, time, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mesh import distmesh, DFG, quality
from fem import TaylorHood
from ns import IPCS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

CASES = {
    # DFG 2D-1: steady, Re = Ubar D / nu = 20
    "steady": dict(Ubar=0.2, nu=1e-3, dt=4e-3, T=30.0, every=0.5),
    # DFG 2D-2: periodic von Karman street, Re = 100
    "re100": dict(Ubar=1.0, nu=1e-3, dt=1e-3, T=8.0, every=0.02),
}


def make_mesh(level):
    kw = dict(level0=dict(), level1=dict(h_cyl=0.003, grow=0.2, h_wake=0.010, wake_grow=0.18, h_max=0.040))[level]
    P, tri = distmesh(DFG, verbose=False, **kw)
    return P, tri


def run(case, level="level0", T=None, dt=None):
    c = dict(CASES[case]); c["T"] = T or c["T"]; c["dt"] = dt or c["dt"]
    P, tri = make_mesh(level)
    fe = TaylorHood(P, tri, DFG)
    print(f"[{case}/{level}] {len(tri)} tri, {fe.nv} P1 + {fe.nd} P2 dofs (velocity dofs {2*fe.nd}), "
          f"min angle {quality(P,tri).min():.1f} deg", flush=True)
    s = IPCS(fe, c["nu"], c["dt"], c["Ubar"])
    nsteps = int(round(c["T"] / c["dt"])); every = max(1, int(round(c["every"] / c["dt"])))
    hist, snaps, tsn = [], [], []
    t0 = time.time()
    for n in range(nsteps):
        cd, cl, dp = s.step()
        hist.append((s.t, cd, cl, dp))
        if not np.isfinite(cd):
            raise RuntimeError(f"blow-up at t={s.t:.3f}")
        if (n + 1) % every == 0:
            om = fe.vorticity_p1(s.U)
            snaps.append(np.stack([s.U[:fe.nv, 0], s.U[:fe.nv, 1], s.p, om]).astype(np.float32)); tsn.append(s.t)
        if (n + 1) % max(1, nsteps // 10) == 0:
            print(f"  t={s.t:6.3f}  cd={cd:8.4f} cl={cl:8.4f} dp={dp:8.4f}  ({time.time()-t0:.0f}s)", flush=True)
    wall = time.time() - t0
    print(f"  done: {nsteps} steps in {wall:.0f}s ({1e3*wall/nsteps:.1f} ms/step)")
    np.savez_compressed(os.path.join(OUT, f"{case}_{level}.npz"), hist=np.array(hist), snaps=np.array(snaps),
                        tsn=np.array(tsn), P=P, tri=tri, U=s.U, p=s.p, cfg=json.dumps(c), wall=wall)
    return np.array(hist)


if __name__ == "__main__":
    case = sys.argv[1]
    level = sys.argv[2] if len(sys.argv) > 2 else "level0"
    T = float(sys.argv[3]) if len(sys.argv) > 3 else None
    h = run(case, level, T)
    print("final:", h[-1])

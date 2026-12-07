"""Micro-benchmark: cost of one IPCS-type time step on P2/P1 meshes, and parallel throughput.

Per time step (fractional step, constant matrices):
   2 x P2 Helmholtz back-solve (M/dt + nu K, both velocity components as 2 RHS)
 + 1 x P1 Poisson solve (pressure)
 + ~10 sparse mat-vecs (convection via gradient operators, divergence, correction)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys, time, json, resource
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import multiprocessing as mp
import pyamg
from fe_mini import rect_mesh, P2Space, assemble_p2, assemble_p1_stiffness

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
NU, DT = 1e-3, 1e-3


def tic():
    return time.perf_counter()


def best(fn, n=3):
    ts = []
    for _ in range(n):
        t0 = tic(); fn(); ts.append(tic() - t0)
    return min(ts)


def build(nt):
    t0 = tic(); P, tri = rect_mesh(nt); t_mesh = tic() - t0
    S = P2Space(P, tri)
    t0 = tic(); K, M, _ = assemble_p2(S); K1 = assemble_p1_stiffness(P, tri); t_asm = tic() - t0
    i = S.idofs
    Av = (M / DT + NU * K)[i][:, i].tocsc()
    # P1 Poisson with Dirichlet on boundary vertices only on the right side (outflow) -> use all-boundary for simplicity
    bv = np.unique(S.edge_vertices[np.where(np.bincount(S.tri_edges.ravel(), minlength=S.ne) == 1)[0]].ravel())
    mask = np.ones(S.nv, bool); mask[bv] = False
    Ap = K1[mask][:, mask].tocsc()
    return dict(S=S, K=K, Av=Av, Ap=Ap, t_mesh=t_mesh, t_asm=t_asm, nt=len(tri))


def lu_stats(A, spec):
    t0 = tic(); lu = spla.splu(A, permc_spec=spec); tf = tic() - t0
    nnz = lu.L.nnz + lu.U.nnz
    return lu, tf, nnz


def step_workload(lu_v, lu_p, K, rhs_v, rhs_p, nspmv=10):
    """One IPCS-like step cost proxy."""
    u = lu_v.solve(rhs_v)
    p = lu_p.solve(rhs_p)
    x = rhs_v[:, 0]
    for _ in range(nspmv):
        x = K @ x
    return u, p, x


# ----------------------------------------------------------------- serial scaling study
def serial_study(sizes):
    rows = []
    for nt in sizes:
        d = build(nt)
        Av, Ap, K = d["Av"], d["Ap"], d["K"]
        r = dict(nt=d["nt"], ndof_p2=Av.shape[0], ndof_p1=Ap.shape[0],
                 t_mesh=d["t_mesh"], t_asm=d["t_asm"], nnz=Av.nnz)
        for spec in ["COLAMD", "MMD_AT_PLUS_A"]:
            lu, tf, nnzlu = lu_stats(Av, spec)
            rhs = np.random.default_rng(0).standard_normal((Av.shape[0], 2))
            ts = best(lambda: lu.solve(rhs))
            r[f"fac_{spec}"], r[f"nnzlu_{spec}"], r[f"sol_{spec}"] = tf, nnzlu, ts
        # pick the better ordering for the rest
        spec = min(["COLAMD", "MMD_AT_PLUS_A"], key=lambda s: r[f"fac_{s}"])
        r["best_spec"] = spec
        lu_v, _, _ = lu_stats(Av, spec)
        lu_p, tfp, nnzp = lu_stats(Ap, spec)
        rp = np.random.default_rng(1).standard_normal(Ap.shape[0])
        r["fac_p"], r["sol_p"], r["nnzlu_p"] = tfp, best(lambda: lu_p.solve(rp)), nnzp
        # AMG alternative for Poisson
        t0 = tic(); ml = pyamg.smoothed_aggregation_solver(Ap.tocsr()); r["amg_setup"] = tic() - t0
        res = []
        def amg_solve():
            res.clear(); return ml.solve(rp, tol=1e-8, accel="cg", residuals=res)
        r["amg_solve"] = best(amg_solve); r["amg_iters"] = len(res) - 1
        # spmv
        x = np.random.default_rng(2).standard_normal(K.shape[0])
        r["spmv"] = best(lambda: K @ x, 20)
        # one full step proxy
        rhs_v = np.random.default_rng(3).standard_normal((Av.shape[0], 2))
        r["step_lu"] = best(lambda: step_workload(lu_v, lu_p, K[d["S"].idofs][:, d["S"].idofs].tocsr(), rhs_v, rp), 3)
        r["rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        rows.append(r)
        print(f"nt={r['nt']:7d} dofP2={r['ndof_p2']:7d} asm={r['t_asm']:.2f}s "
              f"fac[{spec[:4]}]={r['fac_'+spec]:.2f}s nnz(LU)={r['nnzlu_'+spec]/1e6:.1f}M "
              f"solve(2rhs)={r['sol_'+spec]*1e3:.1f}ms | Poisson LU solve={r['sol_p']*1e3:.1f}ms "
              f"AMG={r['amg_solve']*1e3:.1f}ms ({r['amg_iters']} it) | spmv={r['spmv']*1e3:.2f}ms "
              f"| step={r['step_lu']*1e3:.1f}ms | maxrss={r['rss_gb']:.2f}GB", flush=True)
    return rows


# ----------------------------------------------------------------- parallel throughput
def _worker(nt, nsteps, barrier, q):
    d = build(nt)
    Av, Ap, K, S = d["Av"], d["Ap"], d["K"], d["S"]
    Ki = K[S.idofs][:, S.idofs].tocsr()
    lu_v = spla.splu(Av, permc_spec="COLAMD")
    lu_p = spla.splu(Ap, permc_spec="COLAMD")
    rng = np.random.default_rng(os.getpid())
    rv = rng.standard_normal((Av.shape[0], 2)); rp = rng.standard_normal(Ap.shape[0])
    step_workload(lu_v, lu_p, Ki, rv, rp)                 # warm-up
    barrier.wait()                                        # all workers start timing together
    t0 = tic()
    for _ in range(nsteps):
        step_workload(lu_v, lu_p, Ki, rv, rp)
    dt = tic() - t0
    q.put((dt / nsteps, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))


def parallel_study(nt, nsteps, plist):
    out = []
    ctx = mp.get_context("fork")
    for p in plist:
        barrier, q = ctx.Barrier(p), ctx.Queue()
        procs = [ctx.Process(target=_worker, args=(nt, nsteps, barrier, q)) for _ in range(p)]
        [pr.start() for pr in procs]
        res = [q.get() for _ in range(p)]
        [pr.join() for pr in procs]
        per_step = float(np.mean([r[0] for r in res]))
        rss = float(np.max([r[1] for r in res]))
        out.append(dict(p=p, per_step=per_step, rss_gb=rss, agg=p / per_step))
        print(f"  p={p:2d}: {per_step*1e3:6.1f} ms/step/worker  aggregate={p/per_step:7.1f} steps/s  "
              f"worker maxrss={rss:.2f}GB", flush=True)
    return out


if __name__ == "__main__":
    ncpu = os.cpu_count()
    print(f"cpus={ncpu}")
    sizes = [2500, 5000, 10000, 20000, 40000, 80000, 160000]
    print("== serial scaling ==")
    serial_file = os.path.join(OUT, "serial.json")
    if "--reuse-serial" in sys.argv:
        serial = json.load(open(serial_file))
    else:
        serial = serial_study(sizes)
        json.dump(serial, open(serial_file, "w"), indent=1)
    print("== parallel throughput (nt=20000, independent workers) ==")
    par = parallel_study(20000, 150, [p for p in (1, 2, 3, 4) if p <= ncpu])
    print("== parallel throughput (nt=80000) ==")
    par2 = parallel_study(80000, 60, [p for p in (1, 2, 4) if p <= ncpu])
    json.dump(dict(cpus=ncpu, serial=serial, par20k=par, par80k=par2), open(os.path.join(OUT, "bench.json"), "w"), indent=1)

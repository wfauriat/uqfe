"""Parallel throughput of the ACTUAL toy solver (Re=100 IPCS step) with 1..N independent workers.

Each worker owns its own FE operators, factorisations and state (as in a real UQ campaign).
Usage:  uv run python par_toy.py [max_workers]        (default: all cores)
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import sys, time, resource
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "toy"))

# (label, mesh kwargs, dt, steps of one T=8 run)
LEVELS = {
    "level0": (dict(), 5e-4, 16000),
    "level1": (dict(h_cyl=0.003, grow=0.2, h_wake=0.010, wake_grow=0.18, h_max=0.040), 3.5e-4, 22857),
}


def worker(P, tri, dt, nsteps, barrier, q):
    import numpy as np
    from mesh import DFG
    from fem import TaylorHood
    from ns import IPCS
    fe = TaylorHood(P, tri, DFG)
    s = IPCS(fe, 1e-3, dt, 1.0, ramp=0.05)
    for _ in range(100):                      # warm-up (also moves flow off the impulsive start)
        s.step()
    barrier.wait()
    t0 = time.perf_counter()
    for _ in range(nsteps):
        s.step()
    el = time.perf_counter() - t0
    q.put((el / nsteps, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))


def main():
    from mesh import distmesh, DFG
    ncpu = os.cpu_count()
    pmax = int(sys.argv[1]) if len(sys.argv) > 1 else ncpu
    plist = sorted({p for p in (1, 2, 4, 7, 10, 12, 14, pmax) if p <= pmax})
    ctx = mp.get_context("spawn")
    print(f"cpus reported: {ncpu}; testing workers {plist}", flush=True)
    for name, (kw, dt, steps_run) in LEVELS.items():
        P, tri = distmesh(DFG, verbose=False, **kw)
        print(f"\n== {name}: {len(tri)} triangles, dt={dt} ({steps_run} steps per T=8 run) ==")
        base = None
        for p in plist:
            barrier, q = ctx.Barrier(p), ctx.Queue()
            procs = [ctx.Process(target=worker, args=(P, tri, dt, 800, barrier, q)) for _ in range(p)]
            [pr.start() for pr in procs]
            res = [q.get() for _ in range(p)]
            [pr.join() for pr in procs]
            ms = 1e3 * sum(r[0] for r in res) / p
            worst = 1e3 * max(r[0] for r in res)
            rss = max(r[1] for r in res)
            base = base or ms
            agg = p / (ms / 1e3)
            runs_day = agg * 86400 / steps_run
            print(f"  p={p:2d}: mean {ms:6.2f} ms/step (slowest {worst:6.2f})  efficiency {100*base/ms:5.1f}%  "
                  f"aggregate {agg:7.1f} steps/s  ~{runs_day:7.0f} runs/day  rss {rss:.2f} GB", flush=True)


if __name__ == "__main__":
    main()

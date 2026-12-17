"""Shared helpers for the diagnostics (does not touch src/)."""
from __future__ import annotations
import os, json, time, pickle
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor

DATA = Path(__file__).resolve().parent / "data"
D_CYL = 0.1
# study settings (scripts/run_unsteady_study.py)
CAMP = dict(level="campaign", dt=0.00075, t_end=6.0, t_stats_start=4.0, t_ramp=0.2, quad_degree=5)

def re_of(U, nu, D=D_CYL):
    return (2.0 / 3.0) * U * D / nu

def run_one(job):
    """job: dict(key, params, settings). Saves history + scalars to DATA/<key>.pkl (resumable)."""
    from ufe.periodic_stats import run_periodic_case
    key = job["key"]
    f = DATA / f"{key}.pkl"
    if f.exists():
        return key, "cached"
    s = dict(CAMP); s.update(job.get("settings", {}))
    t0 = time.perf_counter()
    res = run_periodic_case(job["params"], **s)
    out = dict(key=key, params=job["params"], settings=s, status=str(res.status),
               runtime=time.perf_counter() - t0, dt=res.dt,
               topology_hash=res.topology_hash,
               history={k: np.asarray(v) for k, v in res.history.items()},
               scalars=res.outputs.scalars_dict() if res.outputs is not None else {},
               err=res.error_message)
    tmp = f.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(out, fh)
    tmp.rename(f)
    return key, f"done {out['runtime']:.0f}s"

def run_jobs(jobs, workers=4):
    DATA.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(workers) as ex:
        for key, msg in ex.map(run_one, jobs):
            print(key, msg, flush=True)

def load(key):
    with open(DATA / f"{key}.pkl", "rb") as fh:
        return pickle.load(fh)

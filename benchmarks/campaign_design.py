"""Joint steady/unsteady UQ campaign: LHS design + linear-stability classification of every candidate point.

Box (physics + geometry, level0): see BOX below.  For every LHS point a steady Newton solve + leading eigenvalue
(S3 linear stability) is computed; the sign of Re(lambda1) labels the regime (stable -> steady, unstable -> unsteady).
Writes campaign/design_stability.csv (one row per point; failures kept with their status) and prints a summary.

    uv run python benchmarks/campaign_design.py --n 128 --workers 4 [--level level0] [--limit 4]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import qmc  # noqa: E402

BOX = {
    "Ubar": (0.2, 1.1), "nu": (0.9e-3, 1.1e-3), "tilt": (-0.3, 0.3),
    "R": (0.040, 0.060), "cy": (0.16, 0.25), "aspect": (0.8, 1.25), "angle": (-0.3, 0.3),
}
NAMES = tuple(BOX)


def design(n: int, seed: int = 0) -> np.ndarray:
    u = qmc.LatinHypercube(d=len(NAMES), seed=seed).random(n)
    lo = np.array([BOX[k][0] for k in NAMES])
    hi = np.array([BOX[k][1] for k in NAMES])
    return lo + u * (hi - lo)


def _one(args):
    from ufe.cases import PRESETS
    from ufe.runner import run

    i, theta, level, out = args
    th = dict(zip(NAMES, map(float, theta), strict=True))
    phys = {k: th[k] for k in ("Ubar", "nu", "tilt")}
    geom = {k: th[k] for k in ("R", "cy", "aspect", "angle")}
    base = PRESETS["dfg-2d1"]
    cfg = base.replace(mesh={"level": level, "geometry": {**dict(base.mesh.geometry), **geom}, "morph": True},
                       physics=phys, outputs={"stability": 4, "save_state": False})
    t0 = time.time()
    try:
        r = run(cfg, out)
        s = r.summary
        row = dict(status=r.status.name, cd=s.get("cd"), cl=s.get("cl"), lam_re=s.get("lambda1_re"),
                   lam_im=s.get("lambda1_im"), stable=s.get("stable"), St_lin=s.get("St_lin"),
                   min_angle=s.get("min_angle_deg"), msg=r.message[:60])
    except Exception as e:  # keep failures as data
        row = dict(status="EXCEPTION", msg=f"{type(e).__name__}: {e}"[:60])
    row["wall"] = round(time.time() - t0, 1)
    row["i"] = i
    row["Re"] = th["Ubar"] * 2 * th["R"] / th["nu"]
    row.update(th)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", default="level0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="only the first LIMIT points (timing test)")
    ap.add_argument("--out", default="campaign")
    a = ap.parse_args(argv)
    X = design(a.n, a.seed)
    if a.limit:
        X = X[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    jobs = [(i, x, a.level, os.path.join(a.out, "runs")) for i, x in enumerate(X)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        rows = list(ex.map(_one, jobs, chunksize=1))
    keys = ["i", *NAMES, "Re", "status", "stable", "lam_re", "lam_im", "St_lin", "cd", "cl", "min_angle", "wall", "msg"]
    path = os.path.join(a.out, "design_stability.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["status"] == "OK" and r.get("lam_re") is not None]
    uns = [r for r in ok if r["lam_re"] > 0]
    print(f"{len(rows)} points, {len(ok)} OK ({len(uns)} unstable / {len(ok) - len(uns)} stable); "
          f"failed: {[(r['i'], r['status']) for r in rows if r not in ok]}; wall {time.time() - t0:.0f}s -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

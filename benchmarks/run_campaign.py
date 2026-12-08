"""Joint steady/unsteady campaign runner (resumable, N workers).

Reads ``campaign/design_stability.csv`` (from ``campaign_design.py``): points with Re(lambda_1) <= 0 are run as steady
Newton solves, the others as unsteady IPCS runs.  Per run it stores the QoIs and the phase-invariant fields
(``fields.npz``: mean / rms / harmonics / 16-phase cycle) and, for unsteady runs, two snapshot sets (``snapshots.npz``):
  * a transient record: one snapshot every ``--snap-dt`` time units over [0, T];
  * a cycle window: ``--snap-per-period`` snapshots per predicted period over the last ``--snap-periods`` periods.
The period and the time to saturation come from the linear stability analysis:
  P = 2 pi / Im(lambda_1),  t_sat = 1 + ln_growth / Re(lambda_1)  (1 s ramp-up + ``--ln-growth`` e-foldings),
  T = min(T_max, t_sat + 12 P),  t_avg = min(max(t_sat, T - 8 P), T - 3 P);
  ``t_avg_ok`` is False for runs whose window starts before the predicted saturation (near-critical points
  capped by ``--max-T``; raise it or treat them as suspect).
The time step is dt = 5e-4 * min(1, 1/Ubar) (the CFL-safe value verified on DFG 2D-2 at Ubar = 1).

    uv run python benchmarks/run_campaign.py --workers 6                # everything (resumable: re-run to continue)
    uv run python benchmarks/run_campaign.py --dry-run                  # plan, T per point, cost estimate
    uv run python benchmarks/run_campaign.py --only steady --workers 6
    uv run python benchmarks/run_campaign.py --limit 4 --max-T 8        # smoke test of the pipeline
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402

PHYS = ("Ubar", "nu", "tilt")
GEOM = ("R", "cy", "aspect", "angle")
STEP_COST = 3.7e-3        # s per time step at level0 (measured on one core)


def read_design(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in (*PHYS, *GEOM, "Re", "lam_re", "lam_im"):
            r[k] = float(r[k]) if r.get(k) not in (None, "", "None") else float("nan")
        r["i"] = int(r["i"])
    return rows


def plan_unsteady(r, a):
    P = 2 * math.pi / r["lam_im"]
    lam = max(r["lam_re"], 1e-3)
    t_sat = 1.0 + a.ln_growth / lam
    T = min(a.max_T, t_sat + 12 * P)
    t_avg = min(max(t_sat, T - 8 * P), T - 3 * P)          # at least 3 periods in the window
    dt = 5e-4 * min(1.0, 1.0 / r["Ubar"])
    snaps = list(np.arange(a.snap_dt, T + 1e-9, a.snap_dt))
    w0 = T - a.snap_periods * P
    snaps += list(w0 + (np.arange(1, a.snap_periods * a.snap_per_period + 1)) * P / a.snap_per_period)
    snaps = [round(float(t), 6) for t in snaps if 0 < t <= T + 1e-9]
    return dict(P=P, t_sat=t_sat, T=round(T, 4), t_avg=round(t_avg, 4), dt=dt, snaps=snaps,
                t_avg_ok=bool(t_avg >= t_sat), cost=T / dt * STEP_COST)


def make_config(r, level, pl=None):
    from ufe.cases import PRESETS

    base = PRESETS["dfg-2d1" if pl is None else "dfg-2d2"]
    mesh = {"level": level, "geometry": {**dict(base.mesh.geometry), **{k: r[k] for k in GEOM}}, "morph": True}
    phys = {k: r[k] for k in PHYS}
    if pl is None:
        return base.replace(mesh=mesh, physics=phys, outputs={"save_fields": True, "stability": 4})
    return base.replace(mesh=mesh, physics=phys, numerics={"T": pl["T"], "dt": pl["dt"]},
                        outputs={"t_avg": pl["t_avg"], "save_fields": True, "snapshot_times": tuple(pl["snaps"]),
                                 "save_state": False})


def work(job):
    from ufe.runner import run

    r, level, pl, out = job
    t0 = time.time()
    try:
        res = run(make_config(r, level, pl), out)
        s = res.summary
        row = dict(status=res.status.name, msg=res.message[:80], n_snap=len(res.snapshots.get("t", [])),
                   St=s.get("St"), cd=s.get("cd", s.get("cd_mean")), cd_mean=s.get("cd_mean"),
                   cl_amp=s.get("cl_amp"), cl_growth=s.get("cl_growth"), path=res.path)
    except Exception as e:  # noqa: BLE001 - failures are data
        row = dict(status="EXCEPTION", msg=f"{type(e).__name__}: {e}"[:80])
    row.update(i=r["i"], regime="steady" if pl is None else "unsteady", wall=round(time.time() - t0, 1),
               **({} if pl is None else dict(T=pl["T"], t_avg=pl["t_avg"], t_avg_ok=pl["t_avg_ok"], dt=pl["dt"])))
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default="campaign/design_stability.csv")
    ap.add_argument("--out", default="campaign")
    ap.add_argument("--level", default="level0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", choices=("steady", "unsteady"))
    ap.add_argument("--limit", type=int, help="first LIMIT points of each regime")
    ap.add_argument("--max-T", type=float, default=40.0)
    ap.add_argument("--ln-growth", type=float, default=8.0, help="e-foldings assumed from perturbation to saturation")
    ap.add_argument("--snap-dt", type=float, default=0.5)
    ap.add_argument("--snap-periods", type=int, default=3)
    ap.add_argument("--snap-per-period", type=int, default=24)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    design = read_design(a.design)
    jobs = []
    for r in design:
        if r["status"] != "OK":
            continue
        uns = r["lam_re"] > 0
        if (a.only == "steady" and uns) or (a.only == "unsteady" and not uns):
            continue
        jobs.append((r, a.level, plan_unsteady(r, a) if uns else None, os.path.join(a.out, "runs")))
    if a.limit:
        keep = {"steady": 0, "unsteady": 0}
        sel = []
        for j in jobs:
            k = "steady" if j[2] is None else "unsteady"
            if keep[k] < a.limit:
                sel.append(j)
                keep[k] += 1
        jobs = sel
    jobs.sort(key=lambda j: -(0 if j[2] is None else j[2]["cost"]))        # longest first
    cost = sum(10.0 if j[2] is None else j[2]["cost"] for j in jobs)
    ns = sum(j[2] is None for j in jobs)
    print(f"{len(jobs)} runs ({ns} steady, {len(jobs) - ns} unsteady); est. CPU {cost / 3600:.1f} h -> "
          f"~{cost / a.workers / 60:.0f} min on {a.workers} workers")
    bad = [j[0]["i"] for j in jobs if j[2] is not None and not j[2]["t_avg_ok"]]
    print(f"unsteady runs with a shortened averaging window (T capped at {a.max_T}): {len(bad)} -> {bad}")
    if a.dry_run:
        for j in jobs[:8]:
            if j[2]:
                print(f"  i={j[0]['i']:3d} Re={j[0]['Re']:6.1f} lam_re={j[0]['lam_re']:.3f} P={j[2]['P']:.3f} "
                      f"T={j[2]['T']} t_avg={j[2]['t_avg']} dt={j[2]['dt']:.2e} snaps={len(j[2]['snaps'])}")
        return 0

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.csv")
    keys = ["i", "regime", "status", "msg", "wall", "T", "t_avg", "t_avg_ok", "dt", "St", "cd", "cd_mean", "cl_amp",
            "cl_growth", "n_snap", "path"]
    t0 = time.time()
    rows = []
    with open(path, "w", newline="") as f, ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        futs = [ex.submit(work, j) for j in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            row = fu.result()
            rows.append(row)
            w.writerow(row)
            f.flush()
            print(f"[{k}/{len(jobs)} {time.time() - t0:6.0f}s] i={row['i']:3d} {row['regime']:8s} {row['status']:14s} "
                  f"wall={row['wall']}s St={row.get('St')}", flush=True)
    nok = sum(r["status"] == "OK" for r in rows)
    print(f"done: {nok}/{len(rows)} OK in {time.time() - t0:.0f}s -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

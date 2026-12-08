"""Render every run of the joint campaign (PNG + GIF) with campaign-wide colour scales, and write a manifest.

Wraps ``tools/render_fields.py`` and ``tools/render_snapshots.py`` (called in-process, N workers) and adds a
force-history plot.  Assets are named by **design index** (not by run hash) so that the interactive viewer can map a
design point to its images.  Fields are dimensionless by default (u/Ubar, p/Ubar^2, omega D/Ubar, D = 2R) so that one
colour scale serves the whole parameter box; the scales are computed in a first pass over all runs.

Per design point i (``ASSETS/i{iii}_*``):
  * ``fields.png``       steady: |u| + streamlines, p, omega;  unsteady: mean |u| + streamlines, rms |u|, rms omega,
                         1st-harmonic |omega|  (from ``fields.npz``)
  * ``history.png``      unsteady only: C_D, C_L (t) with the averaging window shaded
  * ``cycle_<f>.gif``    unsteady only: the last 3 periods (24 snapshots per period, as scheduled by run_campaign.py)
  * ``transient_<f>.gif`` unsteady only, with ``--transient``: the snapshot record every 0.5 time units
``MANIFEST`` (``OUT/manifest.json``): design parameters, Re, linear-stability data, regime, status, suspect flag,
scalar QoIs, asset paths, colour scales.  Resumable: existing assets are kept unless ``--force``.

    uv run python tools/render_campaign.py --workers 6                      # everything -> campaign/viewer/
    uv run python tools/render_campaign.py --only unsteady --gif-fields omega speed --transient
    uv run python tools/render_campaign.py --limit 4 --force                # quick look at a few points
    uv run python tools/render_campaign.py --manifest-only                  # refresh manifest.json, no rendering
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "benchmarks")]

from campaign_analysis import load_runs, read_design, suspects  # noqa: E402
from campaign_design import BOX, NAMES  # noqa: E402

SNAP_DT, SNAP_PERIODS, SNAP_PER_PERIOD = 0.5, 3, 24       # run_campaign.py defaults (snapshot schedule)
STEADY_KEYS = ("cd", "cl", "dp", "La", "lambda1_re", "lambda1_im", "St_lin", "iterations")
UNSTEADY_KEYS = ("St", "period", "n_periods", "cd_mean", "cd_rms", "cd_amp", "cl_mean", "cl_rms", "cl_amp",
                 "dp_mean", "dp_rms", "cl_growth", "cycle_residual_rms", "cfl_max")
SYM = {"p", "omega", "gif_omega", "gif_p", "gif_v"}         # signed fields: symmetric colour scales
VORT = {"omega", "gif_omega"}                               # signed vorticity: lower percentile (see --pct-omega)


def scales(r: dict, d: dict) -> tuple[float, float]:
    return float(d["Ubar"]), 2.0 * float(d["R"])


def nd(name: str, arr: np.ndarray, U: float, D: float) -> np.ndarray:
    return arr / {"vel": U, "p": U * U, "omega": U / D}[name.split("_")[0]]


def panel_values(path: str, U: float, D: float) -> dict[str, np.ndarray]:
    """Dimensionless values of every rendered panel (keys as in render_fields --limits)."""
    with np.load(os.path.join(path, "fields.npz")) as z:
        f = {k: z[k] for k in z.files}
    if "vel" in f:
        return {"speed": np.hypot(*nd("vel", f["vel"], U, D).T), "p": nd("p", f["p"], U, D).ravel(),
                "omega": nd("omega", f["omega"], U, D).ravel()}
    out = {"speed_mean": np.hypot(*nd("vel", f["vel_mean"], U, D).T),
           "speed_rms": np.hypot(*nd("vel", f["vel_rms"], U, D).T),
           "omega_rms": nd("omega", f["omega_rms"], U, D).ravel()}
    if "omega_harm" in f:
        out["omega_harm1"] = np.abs(nd("omega", f["omega_harm"][0], U, D)).ravel()
    return out


def snapshot_values(path: str, field: str, U: float, D: float, idx: np.ndarray) -> np.ndarray:
    with np.load(os.path.join(path, "snapshots.npz")) as z:
        F = np.hypot(z["u"], z["v"]) if field == "speed" else z[field]
        F = F[idx]
    return F / {"omega": U / D, "p": U * U}.get(field, U)


def snapshot_sets(r: dict, d: dict) -> dict[str, np.ndarray]:
    """Indices of the cycle window and of the transient record in ``snapshots.npz``."""
    sp = os.path.join(r["path"], "snapshots.npz")
    if not os.path.exists(sp):
        return {}
    with np.load(sp) as z:
        t = z["t"]
    T, dt = float(r["T"]), float(r["dt"])
    P = 2 * math.pi / d["lam_im"] if d["lam_im"] > 0 else float(r["summary"].get("period", np.nan))
    out = {}
    if np.isfinite(P):
        want = T - SNAP_PERIODS * P + np.arange(1, SNAP_PERIODS * SNAP_PER_PERIOD + 1) * P / SNAP_PER_PERIOD
        k = np.clip(np.searchsorted(t, want), 1, len(t) - 1)
        k = np.where(np.abs(t[k - 1] - want) < np.abs(t[k] - want), k - 1, k)
        k = np.unique(k[np.abs(t[k] - want) <= dt])
        out["cycle"] = k
    on_grid = np.abs(t / SNAP_DT - np.round(t / SNAP_DT)) * SNAP_DT <= 0.6 * dt
    out["transient"] = np.flatnonzero(on_grid)
    return out


def common_limits(items, gif_fields, pct: float, pct_omega: float) -> dict:
    """Campaign-wide colour scales: percentile ``pct`` of |values| (signed fields, symmetric) or [0, pct]
    (magnitudes, rms, harmonic amplitudes); signed vorticity uses ``pct_omega`` (the boundary layer dominates the
    top percentiles and would wash out the wake)."""
    acc: dict[str, list] = {}
    for r, d in items:
        U, D = scales(r, d)
        for k, v in panel_values(r["path"], U, D).items():
            acc.setdefault(k, []).append(np.abs(v) if k in SYM else v)
        if r["regime"] == "unsteady":
            sets = snapshot_sets(r, d)
            if "cycle" in sets and len(sets["cycle"]):
                for g in gif_fields:
                    v = snapshot_values(r["path"], g, U, D, sets["cycle"])
                    acc.setdefault(f"gif_{g}", []).append(np.abs(v).ravel() if f"gif_{g}" in SYM else v.ravel())
    lims = {}
    for k, vs in acc.items():
        x = float(np.percentile(np.concatenate(vs), pct_omega if k in VORT else pct))
        lims[k] = [-x, x] if k in SYM else [0.0, x]
    return lims


def history_png(r: dict, d: dict, out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(os.path.join(r["path"], "history.npz")) as z:
        t, cd, cl = z["t"], z["cd"], z["cl"]
    fig, ax = plt.subplots(2, 1, figsize=(7, 3.4), sharex=True, layout="constrained")
    for a, y, lab in ((ax[0], cd, "$C_D$"), (ax[1], cl, "$C_L$")):
        a.plot(t, y, lw=0.6)
        if r["t_avg"] is not None:
            a.axvspan(float(r["t_avg"]), t[-1], color="C1", alpha=0.12, lw=0)
        a.set_ylabel(lab)
    if np.isfinite(d.get("cl", np.nan)):
        ax[1].axhline(d["cl"], color="k", lw=0.6, ls="--", label="steady base flow")
        ax[1].legend(frameon=False, fontsize=7, loc="lower right")
    ax[1].set_xlabel("t")
    ax[0].set_title(f"i={d['i']}  Re={d['Re']:.1f}  Re$\\lambda_1$={d['lam_re']:.3f}  (shaded: averaging window)",
                    fontsize=8)
    fig.savefig(out, dpi=90)
    plt.close(fig)


def render_one(job) -> dict:
    import render_fields
    import render_snapshots

    r, d, assets, lim_file, lims, a = job
    i = d["i"]
    U, D = scales(r, d)
    tag = f"i{i:03d}"
    made, t0 = {}, time.time()
    try:
        p = os.path.join(assets, f"{tag}_fields.png")
        if a.force or not os.path.exists(p):
            render_fields.main([r["path"], "--zoom", "0", str(a.xmax), "--nondim", str(U), str(D),
                                "--limits", lim_file, "--dpi", str(a.dpi), "--out", p,
                                "--title", f"i={i} ({r['regime']})  Re={d['Re']:.1f}  " + "  ".join(
                                    f"{k}={d[k]:.4g}" for k in NAMES)])
        made["fields"] = os.path.basename(p)
        if r["regime"] == "unsteady":
            p = os.path.join(assets, f"{tag}_history.png")
            if a.force or not os.path.exists(p):
                history_png(r, d, p)
            made["history"] = os.path.basename(p)
            sets = snapshot_sets(r, d)
            kinds = ["cycle"] + (["transient"] if a.transient else [])
            for kind in kinds:
                idx = sets.get(kind)
                if idx is None or len(idx) < 2:
                    continue
                for g in a.gif_fields:
                    name = f"{tag}_{kind}_{g}.gif"
                    if a.force or not os.path.exists(os.path.join(assets, name)):
                        vmin, vmax = lims.get(f"gif_{g}", [None, None])
                        argv = [r["path"], "--field", g, "--nondim", str(U), str(D), "--xmax", str(a.xmax),
                                "--name", name, "--out", assets, "--fps", str(a.fps), "--dpi", str(a.dpi),
                                "--title", f"i={i} {kind}: ", "--indices", *map(str, idx)]
                        if vmin is not None and kind == "cycle":       # transient: own scale (start-up is larger)
                            argv += ["--vmin", str(vmin), "--vmax", str(vmax)]
                        render_snapshots.main(argv)
                    made[f"{kind}_{g}"] = name
        status = "ok"
    except Exception as e:  # noqa: BLE001 - keep going, report
        status = f"{type(e).__name__}: {e}"[:120]
    return dict(i=i, status=status, assets=made, wall=round(time.time() - t0, 1))


def manifest_entry(r, d, sus, assets) -> dict:
    keys = STEADY_KEYS if r["regime"] == "steady" else UNSTEADY_KEYS
    s = r["summary"]
    q = {k: (None if not isinstance(s.get(k), (int, float)) or not np.isfinite(s.get(k)) else float(s[k]))
         for k in keys if k in s}
    return dict(i=d["i"], params={k: d[k] for k in NAMES}, Re=d["Re"], lam_re=d["lam_re"], lam_im=d["lam_im"],
                St_lin=d["St_lin"], regime=r["regime"], status=r["status"], suspect=sus.get(d["i"]),
                T=r["T"], dt=r["dt"], t_avg=r["t_avg"], qoi=q, assets=assets, run=os.path.basename(r["path"]))


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", default="campaign")
    ap.add_argument("--out", help="viewer directory (default CAMPAIGN/viewer); assets in OUT/assets")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", choices=("steady", "unsteady"))
    ap.add_argument("--limit", type=int, help="first LIMIT points of each regime")
    ap.add_argument("--gif-fields", nargs="+", default=["omega"], choices=("omega", "speed", "p", "u", "v"))
    ap.add_argument("--transient", action="store_true", help="also a GIF of the transient record")
    ap.add_argument("--xmax", type=float, default=1.2, help="crop the channel at x = XMAX (2.2 = full)")
    ap.add_argument("--dpi", type=int, default=90)
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--pct", type=float, default=99.0, help="percentile defining the common colour scales")
    ap.add_argument("--pct-omega", type=float, default=90.0, help="same, for signed vorticity")
    ap.add_argument("--force", action="store_true", help="re-render existing assets")
    ap.add_argument("--manifest-only", action="store_true")
    a = ap.parse_args(argv)

    out = a.out or os.path.join(a.campaign, "viewer")
    assets = os.path.join(out, "assets")
    os.makedirs(assets, exist_ok=True)
    design = read_design(os.path.join(a.campaign, "design_stability.csv"))
    runs, meta = load_runs(os.path.join(a.campaign, "runs"), design)
    sus = suspects(runs)
    ok = sorted(i for i, r in runs.items() if r["status"] == "OK")
    print(f"{len(runs)} runs matched ({len(ok)} OK, {len(meta['duplicates'])} points with duplicates)")

    items = [(runs[i], design[i]) for i in ok]
    t0 = time.time()
    lims = common_limits(items, a.gif_fields, a.pct, a.pct_omega)
    lim_file = os.path.join(out, "colour_limits.json")
    Path(lim_file).write_text(json.dumps(lims, indent=1) + "\n")
    print(f"colour scales from {len(items)} runs in {time.time() - t0:.0f} s -> {lim_file}")

    sel = [it for it in items if not a.only or it[0]["regime"] == a.only]
    if a.limit:
        sel = [it for g in ("steady", "unsteady") for it in [x for x in sel if x[0]["regime"] == g][: a.limit]]
    results = {}
    if not a.manifest_only:
        jobs = [(r, d, assets, lim_file, lims, a) for r, d in sel]
        jobs.sort(key=lambda j: j[0]["regime"] != "unsteady")          # GIFs (slow) first
        t0 = time.time()
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(render_one, j) for j in jobs]
            for k, fu in enumerate(as_completed(futs), 1):
                res = fu.result()
                results[res["i"]] = res
                print(f"[{k}/{len(jobs)} {time.time() - t0:5.0f}s] i={res['i']:3d} {res['status']} "
                      f"{sorted(res['assets'])} ({res['wall']} s)", flush=True)

    # manifest: every OK run, with whatever assets exist on disk
    entries = []
    for r, d in items:
        tag = f"i{d['i']:03d}"
        found = {}
        for fn in sorted(os.listdir(assets)):
            if fn.startswith(tag + "_"):
                found[fn[len(tag) + 1:].rsplit(".", 1)[0]] = f"assets/{fn}"
        entries.append(manifest_entry(r, d, sus, found))
    man = dict(created=time.strftime("%Y-%m-%d %H:%M"), campaign=os.path.abspath(a.campaign),
               names=list(NAMES), box={k: list(v) for k, v in BOX.items()},
               nondim="u/Ubar, p/Ubar^2, omega*D/Ubar with D = 2R", xmax=a.xmax, colour_limits=lims,
               failures={i: r["status"] for i, r in runs.items() if r["status"] != "OK"}, points=entries)
    Path(out, "manifest.json").write_text(json.dumps(_clean(man), indent=1) + "\n")
    bad = {i: v["status"] for i, v in results.items() if v["status"] != "ok"}
    size = sum(f.stat().st_size for f in Path(assets).iterdir()) / 1e6
    print(f"manifest: {len(entries)} points -> {out}/manifest.json; assets {size:.0f} MB; "
          f"render errors: {bad or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Quick local sanity check of the ``ufe`` install: one steady and one unsteady run + field contour plots.

    python tools/smoke.py                       # both regimes, level0 (~1 min), PNGs in runs/smoke/
    python tools/smoke.py --steady-only         # ~10 s
    python tools/smoke.py --level level1 --T 10 # finer mesh / longer unsteady run
Exit code 0 iff both runs have status OK (and, unsteady, a shedding frequency was found).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402

from ufe.cases import PRESETS  # noqa: E402
from ufe.runner import run  # noqa: E402


def _tri(res):
    z = np.load(os.path.join(res.path, "mesh.npz"))
    P, T = z["points"], z["cells"]
    return mtri.Triangulation(P[:, 0], P[:, 1], T[:, :3])    # corner vertices (P1 view of the P2 mesh)


def _panel(ax, tri, f, title, cmap, sym=False, ncol=40):
    f = np.asarray(f).ravel()[: len(tri.x)]
    lim = np.nanpercentile(np.abs(f), 95) if sym else None
    cs = ax.tricontourf(tri, f, ncol, cmap=cmap, **(dict(vmin=-lim, vmax=lim) if sym else {}), extend="both")
    plt.colorbar(cs, ax=ax, orientation="horizontal", pad=0.12, fraction=0.08)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(0, 2.2)
    ax.set_ylim(0, 0.41)


def _plot(res, panels, out):
    tri = _tri(res)
    fig, axs = plt.subplots(len(panels), 1, figsize=(10, 2.6 * len(panels)))
    for ax, (f, title, cmap, sym) in zip(np.atleast_1d(axs), panels, strict=True):
        _panel(ax, tri, f, title, cmap, sym)
    fig.suptitle(out and os.path.basename(out), fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("  plot ->", out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", default="level0")
    ap.add_argument("--out", default="runs/smoke")
    ap.add_argument("--T", type=float, default=6.0, help="unsteady end time (shedding needs T >~ 6)")
    ap.add_argument("--steady-only", action="store_true")
    ap.add_argument("--unsteady-only", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    ok = True

    if not a.unsteady_only:
        t0 = time.time()
        r = run(PRESETS["dfg-2d1"].replace(mesh={"level": a.level}, outputs={"save_fields": True}), a.out)
        print(f"steady   (DFG 2D-1, Re=20, {a.level}): status={r.status.name} cd={r.summary.get('cd'):.4f} "
              f"cl={r.summary.get('cl'):.4f} dp={r.summary.get('dp'):.4f} [{time.time() - t0:.1f}s]  "
              "(level0 reference: cd 5.578)")
        ok &= bool(r.ok)
        if r.ok:
            f = r.fields
            _plot(r, [(np.hypot(*f["vel"].T), "|u|", "viridis", False), (f["p"], "pressure", "coolwarm", True),
                      (f["omega"], "vorticity", "RdBu_r", True)], os.path.join(a.out, "steady.png"))

    if not a.steady_only:
        t0 = time.time()
        cfg = PRESETS["dfg-2d2"].replace(mesh={"level": a.level}, numerics={"T": a.T},
                                         outputs={"t_avg": a.T / 2, "save_fields": True, "save_inst_fields": True})
        r = run(cfg, a.out)
        St = r.summary.get("St")
        print(f"unsteady (DFG 2D-2, Re=100, {a.level}, T={a.T}): status={r.status.name} St={St} "
              f"cd_mean={r.summary.get('cd_mean')} cl_amp={r.summary.get('cl_amp')} [{time.time() - t0:.1f}s]  "
              "(reference St ~ 0.30)")
        ok &= bool(r.ok) and St is not None
        if r.ok and r.fields:
            f = r.fields
            _plot(r, [(f["omega_inst"], "vorticity, last instant", "RdBu_r", True),
                      (np.hypot(*f["vel_mean"].T), "mean |u|", "viridis", False),
                      (np.hypot(*f["vel_rms"].T), "rms of u (fluctuation)", "magma", False)],
                  os.path.join(a.out, "unsteady.png"))
    print("SMOKE", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

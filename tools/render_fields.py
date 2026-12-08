"""Plot the stored fields of a run (``fields.npz`` + ``mesh.npz``) as one PNG.

    python tools/render_fields.py RUN_DIR                # steady: |u| + streamlines, pressure, vorticity
    # (unsteady runs: mean |u| + streamlines, rms of u, rms of vorticity, 1st harmonic of vorticity)
    python tools/render_fields.py RUN_DIR --zoom 0.1 0.9 # x-range (crop to the near wake)
    python tools/render_fields.py RUN_DIR --mesh         # add a mesh panel
    python tools/render_fields.py RUN_DIR --nondim 0.8 0.1 --limits lims.json   # u/U, p/U^2, omega D/U; fixed scales
RUN_DIR: a run directory (campaign/runs/<hash16>/); steady runs need ``outputs.save_fields`` (the campaign sets it).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402


def _panel(fig, ax, tri, f, title, cmap, sym, xlim, stream=None, clim=None):
    f = np.asarray(f).ravel()
    if clim is not None:                         # fixed colour scale (e.g. common to a whole campaign)
        cs = ax.tricontourf(tri, f, np.linspace(clim[0], clim[1], 41), cmap=cmap, extend="both")
    else:
        lim = np.nanpercentile(np.abs(f), 95) if sym else None
        cs = ax.tricontourf(tri, f, 40, cmap=cmap, extend="both", **({"vmin": -lim, "vmax": lim} if sym else {}))
    cb = fig.colorbar(cs, ax=ax, orientation="vertical", pad=0.01, fraction=0.025)
    cb.ax.tick_params(labelsize=7)
    if stream is not None:
        u, v = stream
        gx, gy = np.linspace(0, 2.2, 440), np.linspace(0, 0.41, 90)
        X, Y = np.meshgrid(gx, gy)
        ui, vi = (np.ma.filled(mtri.LinearTriInterpolator(tri, c)(X, Y), 0.0) for c in (u, v))
        ax.streamplot(gx, gy, ui, vi, color="w", linewidth=0.5, density=2.2, arrowsize=0.5)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 0.41)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--zoom", type=float, nargs=2, default=(0.0, 2.2), metavar=("XMIN", "XMAX"))
    ap.add_argument("--mesh", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--nondim", type=float, nargs=2, metavar=("UBAR", "D"),
                    help="plot u/UBAR, p/UBAR^2, omega*D/UBAR")
    ap.add_argument("--limits", help="JSON file {panel key: [vmin, vmax]}; keys: speed, p, omega (steady), "
                    "speed_mean, speed_rms, omega_rms, omega_harm1 (unsteady)")
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--title", help="figure title (default: run directory name)")
    a = ap.parse_args(argv)

    fp = os.path.join(a.run_dir, "fields.npz")
    if not os.path.exists(fp):
        print(f"{fp} not found (run without save_fields?)", file=sys.stderr)
        return 1
    f = dict(np.load(fp))
    if a.nondim:
        U, D = a.nondim
        for k in list(f):
            sc = {"vel": U, "p": U * U, "omega": U / D}.get(k.split("_")[0])
            if sc:
                f[k] = f[k] / sc
    lims = json.load(open(a.limits)) if a.limits else {}
    m = np.load(os.path.join(a.run_dir, "mesh.npz"))
    tri = mtri.Triangulation(m["points"][:, 0], m["points"][:, 1], m["cells"][:, :3])
    xl = tuple(a.zoom)
    if "vel" in f:           # steady
        sp = np.hypot(*f["vel"].T)
        panels = [(sp, "|u| and streamlines", "viridis", False, f["vel"].T, "speed"),
                  (f["p"], "pressure", "coolwarm", True, None, "p"),
                  (f["omega"], "vorticity", "RdBu_r", True, None, "omega")]
        kind = "steady"
    else:                    # unsteady (phase-invariant fields)
        panels = [(np.hypot(*f["vel_mean"].T), "mean |u| and streamlines", "viridis", False, f["vel_mean"].T,
                   "speed_mean"),
                  (np.hypot(*f["vel_rms"].T), "rms of u", "magma", False, None, "speed_rms"),
                  (f["omega_rms"], "rms of vorticity", "magma", False, None, "omega_rms"),
                  ]
        if "omega_harm" in f:
            panels.append((np.abs(f["omega_harm"][0]), "vorticity, 1st harmonic amplitude", "magma", False, None,
                           "omega_harm1"))
        kind = "unsteady (phase-invariant)"
    n = len(panels) + int(a.mesh)
    span = xl[1] - xl[0]
    fig, axs = plt.subplots(n, 1, figsize=(10.5, n * (0.41 / span * 8.0 + 0.9)))
    axs = np.atleast_1d(axs)
    for ax, (fld, title, cmap, sym, stream, key) in zip(axs, panels, strict=False):
        if a.nondim:
            title += " (dimensionless)"
        _panel(fig, ax, tri, fld, title, cmap, sym, xl, stream, lims.get(key))
    if a.mesh:
        axs[-1].triplot(tri, lw=0.25, color="k")
        axs[-1].set_title(f"mesh ({len(tri.x)} vertices, {len(tri.triangles)} cells)", fontsize=9)
        axs[-1].set_aspect("equal")
        axs[-1].set_xlim(*xl)
        axs[-1].set_ylim(0, 0.41)
    fig.suptitle(a.title or f"{kind}: {os.path.basename(os.path.normpath(a.run_dir))}", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = a.out or os.path.join(a.run_dir, "fields.png")
    fig.savefig(out, dpi=a.dpi)
    print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

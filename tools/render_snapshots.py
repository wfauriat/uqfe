"""Render the snapshots of an unsteady run (``snapshots.npz`` + ``mesh.npz``) as PNG frames and/or an animated GIF.

    python tools/render_snapshots.py RUN_DIR                        # vorticity GIF -> RUN_DIR/snapshots_omega.gif
    python tools/render_snapshots.py RUN_DIR --field speed --png    # also one PNG per frame in RUN_DIR/frames_speed/
    python tools/render_snapshots.py RUN_DIR --t-min 30 --fps 12 --every 2
    python tools/render_snapshots.py RUN_DIR --nondim 0.8 0.1 --vmin -40 --vmax 40 --xmax 1.2 --name c.gif --indices 3 4
RUN_DIR is a run directory (campaign/runs/<hash16>/, produced with ``outputs.snapshot_times`` or ``snapshot_every``).
Fields: omega (vorticity), p (pressure), speed (|u|), u, v.  The colour scale is fixed over all frames.
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

CMAPS = {"omega": ("RdBu_r", True), "p": ("coolwarm", True), "speed": ("viridis", False),
         "u": ("viridis", False), "v": ("RdBu_r", True)}


def load(run_dir):
    s = np.load(os.path.join(run_dir, "snapshots.npz"))
    m = np.load(os.path.join(run_dir, "mesh.npz"))
    P, T = m["points"], m["cells"]
    tri = mtri.Triangulation(P[:, 0], P[:, 1], T[:, :3])    # corner vertices of the P2 cells
    return s, tri


def field(s, name):
    return np.hypot(s["u"], s["v"]) if name == "speed" else s[name]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--field", default="omega", choices=sorted(CMAPS))
    ap.add_argument("--png", action="store_true", help="also write one PNG per frame")
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--t-min", type=float)
    ap.add_argument("--t-max", type=float)
    ap.add_argument("--every", type=int, default=1, help="keep every n-th snapshot")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--dpi", type=int, default=90)
    ap.add_argument("--out", help="output directory (default: RUN_DIR)")
    ap.add_argument("--name", help="GIF file name (default: snapshots_<field>.gif)")
    ap.add_argument("--indices", type=int, nargs="+", help="explicit snapshot indices (after --t-min/--t-max)")
    ap.add_argument("--nondim", type=float, nargs=2, metavar=("UBAR", "D"),
                    help="plot u/UBAR, p/UBAR^2, omega*D/UBAR")
    ap.add_argument("--vmin", type=float, help="fixed colour scale (with --vmax)")
    ap.add_argument("--vmax", type=float)
    ap.add_argument("--xmax", type=float, default=2.2, help="crop the channel at x = XMAX")
    ap.add_argument("--title", default="", help="prefix of the frame titles")
    a = ap.parse_args(argv)

    s, tri = load(a.run_dir)
    t = np.asarray(s["t"])
    sel = np.ones(len(t), bool)
    if a.t_min is not None:
        sel &= t >= a.t_min
    if a.t_max is not None:
        sel &= t <= a.t_max
    idx = np.flatnonzero(sel)
    if a.indices:
        idx = np.intersect1d(idx, np.asarray(a.indices, int))
    idx = idx[:: max(1, a.every)]
    if not len(idx):
        print("no snapshot in the requested range", file=sys.stderr)
        return 1
    F = field(s, a.field)
    if a.nondim:
        U, D = a.nondim
        F = F / {"omega": U / D, "p": U * U}.get(a.field, U)
    cmap, sym = CMAPS[a.field]
    if a.vmin is not None and a.vmax is not None:
        vmin, vmax = a.vmin, a.vmax
    else:
        lim = float(np.percentile(np.abs(F[idx]), 90 if a.field == "omega" else 99.5))
        vmin, vmax = (-lim, lim) if sym else (float(F[idx].min()), float(F[idx].max()))
    levels = np.linspace(vmin, vmax, 41)
    out = a.out or a.run_dir
    os.makedirs(out, exist_ok=True)
    fdir = os.path.join(out, f"frames_{a.field}")
    if a.png:
        os.makedirs(fdir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10 * a.xmax / 2.2 + 0.6, 2.5))
    cs = ax.tricontourf(tri, F[idx[0]], levels, cmap=cmap, extend="both")
    cb = fig.colorbar(cs, ax=ax, orientation="horizontal", pad=0.22, fraction=0.07, label=a.field)
    cb.set_ticks(np.linspace(vmin, vmax, 5))
    cb.ax.set_xticklabels([f"{v:.3g}" for v in np.linspace(vmin, vmax, 5)])
    frames = []
    for k, i in enumerate(idx):
        ax.clear()
        ax.tricontourf(tri, F[i], levels, cmap=cmap, extend="both")
        ax.set_aspect("equal")
        ax.set_xlim(0, a.xmax)
        ax.set_ylim(0, 0.41)
        ax.set_title(f"{a.title}{a.field}{' (dimensionless)' if a.nondim else ''}   t = {t[i]:.3f}", fontsize=9)
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        if a.png:
            fig.savefig(os.path.join(fdir, f"frame_{k:04d}.png"), dpi=a.dpi)
    plt.close(fig)
    if not a.no_gif:
        path = os.path.join(out, a.name or f"snapshots_{a.field}.gif")
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
        print(f"{len(frames)} frames -> {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    if a.png:
        print(f"PNG frames -> {fdir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

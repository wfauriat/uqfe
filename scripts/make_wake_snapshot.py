#!/usr/bin/env python3
"""Instantaneous DFG 2D-2 wake snapshot (Re = 100): speed, vorticity, pressure.

Runs the owned unsteady solver (``ufe.unsteady.solve_dfg_unsteady``) up to
``t_end``, stores the final fields, then renders:

  - docs/figures/wake_re100_snapshot.png      (3 panels, English labels)
  - docs/fr/figures/fr_accroche_sillage.png  (2-panel French hook visual)

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/make_wake_snapshot.py run  --level fine
    uv run python scripts/make_wake_snapshot.py plot --level fine
    (``all`` does both.)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402

from ufe.geometry import DFGGeometry  # noqa: E402
from ufe.mesh import generate_dfg_mesh  # noqa: E402
from ufe.postprocess import compute_vorticity, p2_subtriangles  # noqa: E402
from ufe.unsteady import DFGUnsteadyConfig, solve_dfg_unsteady  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs" / "wake_snapshot"
FIG_EN = ROOT / "docs" / "figures" / "wake_re100_snapshot.png"
FIG_FR = ROOT / "docs" / "fr" / "figures" / "fr_accroche_sillage.png"

# Time step per mesh level (CFL-safe values used by the test suite / studies).
DT = {"coarse": 0.002, "campaign": 0.001, "fine": 0.000625, "verify": 0.0005}

SPEED_CMAP = LinearSegmentedColormap.from_list(
    "speed", ["#f8fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"]
)
VORT_CMAP = LinearSegmentedColormap.from_list(
    "vort", ["#08306b", "#2171b5", "#9ecae1", "#f1f1f1", "#fdae6b", "#e6550d", "#7f2704"]
)
PRES_CMAP = LinearSegmentedColormap.from_list("pres", ["#f8fbff", "#9ecae1", "#2171b5", "#08306b"])


def npz_path(level: str, t_end: float) -> Path:
    return RUN_DIR / f"dfg2d2_{level}_t{t_end:g}.npz"


def run(level: str, t_end: float) -> Path:
    cfg = DFGUnsteadyConfig(level=level, dt=DT[level], t_end=t_end, t_stats_start=max(0.0, t_end - 3.0))
    t0 = time.perf_counter()
    res = solve_dfg_unsteady(cfg)
    wall = time.perf_counter() - t0
    un = res.unsteady
    if un.status != "OK":
        raise RuntimeError(f"Solver status {un.status} at t={un.t:.3f}")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    out = npz_path(level, t_end)
    stats = res.stats.__dict__ if res.stats is not None else {}
    meta = {"level": level, "dt": cfg.dt, "t_end": un.t, "steps": un.step, "wall_s": wall,
            "config_hash": res.config_hash, "stats": {k: float(v) for k, v in stats.items()
                                                      if isinstance(v, (int, float))}}
    np.savez_compressed(out, u=un.u, v=un.v, p=un.p, t_hist=np.asarray(un.history["t"]),
                        cl_hist=np.asarray(un.history["cl"]), meta=json.dumps(meta))
    print(json.dumps(meta, indent=2))
    return out


def _load(level: str, t_end: float):
    data = np.load(npz_path(level, t_end))
    meta = json.loads(str(data["meta"]))
    mesh = generate_dfg_mesh(level=level)
    u, v, p_p1 = data["u"], data["v"], data["p"]
    speed = np.hypot(u, v)
    omega = compute_vorticity(mesh, u, v)
    # Pressure is P1: extend linearly to edge midpoints for the P2 sub-triangulation.
    n1 = mesh.n_p1_nodes
    p = np.empty(mesh.nodes.shape[0])
    p[:n1] = p_p1[:n1]
    t = mesh.triangles
    for (a, b), m in (((0, 1), 3), ((1, 2), 4), ((2, 0), 5)):
        p[t[:, m]] = 0.5 * (p_p1[t[:, a]] + p_p1[t[:, b]])
    p -= np.median(p[mesh.boundary_nodes["outlet"]]) if "outlet" in mesh.boundary_nodes else 0.0
    tri = Triangulation(mesh.nodes[:, 0], mesh.nodes[:, 1], p2_subtriangles(mesh))
    return meta, tri, speed, omega, p


def _cylinder(ax) -> None:
    g = DFGGeometry()
    ax.add_patch(Circle((g.cx, g.cy), g.rx, facecolor="#d9d9d9", edgecolor="#555555", lw=0.8, zorder=5))


def _style(ax) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(0, 2.2)
    ax.set_ylim(0, 0.41)
    for s in ax.spines.values():
        s.set_color("#cbd5e1")


def plot(level: str, t_end: float, vort_clip: float = 45.0) -> None:
    meta, tri, speed, omega, p = _load(level, t_end)
    t_shown = meta["t_end"]
    om = np.clip(omega, -vort_clip, vort_clip)
    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 9})
    # The English figure is drawn at IEEE column width, so font sizes are printed sizes.
    en_rc = {"font.size": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6}

    # --- English 3-panel figure (single column)
    s_hi = 0.4 * np.ceil(speed.max() / 0.4)
    p_lo, p_hi = 0.6 * np.floor(p.min() / 0.6), 0.6 * np.ceil(p.max() / 0.6)
    panels = [
        (speed, SPEED_CMAP, np.linspace(0, s_hi, 21), np.linspace(0, s_hi, 3),
         f"(a) Velocity magnitude |u|, t = {t_shown:.0f} s"),
        (om, VORT_CMAP, np.linspace(-vort_clip, vort_clip, 25), np.array([-vort_clip, 0, vort_clip]),
         f"(b) Vorticity ω (clipped at ±{vort_clip:g})"),
        (p, PRES_CMAP, np.linspace(p_lo, p_hi, 21), np.array([p_lo, 0, p_hi]),
         "(c) Pressure p (relative to outlet)"),
    ]
    with plt.rc_context(en_rc):
        fig, axes = plt.subplots(3, 1, figsize=(3.5, 2.8), facecolor="white", layout="constrained")
        for ax, (f, cmap, levels, ticks, title) in zip(axes, panels, strict=True):
            cs = ax.tricontourf(tri, f, levels=levels, cmap=cmap, extend="both")
            _cylinder(ax)
            _style(ax)
            ax.set_yticks([0, 0.2, 0.4])
            ax.set_xticks(np.arange(0, 2.1, 0.5))
            ax.tick_params(length=2, pad=1)
            if ax is not axes[-1]:
                ax.set_xticklabels([])
            ax.set_title(title, loc="left", fontsize=8, pad=2)
            cb = fig.colorbar(cs, ax=ax, fraction=0.04, pad=0.02, aspect=8, ticks=ticks)
            cb.ax.set_yticklabels([f"{t:g}" for t in ticks])
            cb.ax.tick_params(length=2, pad=1)
        FIG_EN.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_EN, dpi=400)
        plt.close(fig)

    # --- French 2-panel hook visual
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 4.55), dpi=200, facecolor="white")
    fr = [
        (speed, SPEED_CMAP, np.linspace(0, 0.1 * np.ceil(10 * speed.max()), 21), "Vitesse de l'écoulement",
         "bleu foncé : fluide rapide · blanc : fluide presque immobile"),
        (om, VORT_CMAP, np.linspace(-vort_clip, vort_clip, 25),
         "Tourbillons détachés en alternance : l'« allée de von Kármán »",
         "orange : rotation dans le sens antihoraire · bleu : sens horaire"),
    ]
    for ax, (f, cmap, levels, title, legend) in zip(axes, fr, strict=True):
        ax.tricontourf(tri, f, levels=levels, cmap=cmap, extend="both")
        _cylinder(ax)
        _style(ax)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, loc="left", fontsize=10.5, weight="bold", color="#0f172a", pad=4)
        ax.text(2.2, 0.425, legend, ha="right", va="bottom", fontsize=7.8, color="#64748b")
    ax = axes[1]
    ax.annotate("", xy=(0.42, -0.055), xytext=(0.02, -0.055),
                arrowprops=dict(arrowstyle="-|>", color="#0f172a", lw=1.2), annotation_clip=False)
    ax.text(0.45, -0.055, "sens de l'écoulement", va="center", fontsize=7.8, color="#0f172a")
    ax.text(2.2, -0.055,
            f"canal de 2,2 m × 0,41 m · cylindre de 10 cm · Re = 100 · instant t = {t_shown:.0f} s",
            ha="right", va="center", fontsize=7.8, color="#64748b")
    fig.tight_layout(h_pad=1.4)
    fig.subplots_adjust(bottom=0.08)
    FIG_FR.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_FR, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"omega range [{omega.min():.1f}, {omega.max():.1f}], speed max {speed.max():.3f}")
    print("Wrote", FIG_EN, "and", FIG_FR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "plot", "all"])
    ap.add_argument("--level", default="fine", choices=sorted(DT))
    ap.add_argument("--t-end", type=float, default=8.0)
    a = ap.parse_args()
    if a.stage in ("run", "all"):
        run(a.level, a.t_end)
    if a.stage in ("plot", "all"):
        plot(a.level, a.t_end)

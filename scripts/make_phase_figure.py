#!/usr/bin/env python3
"""Column-width redraw of the phase-hazard figure of the unsteady study (for the paper).

The maps are the first sample of the study's Sobol design, recomputed on the
``campaign`` mesh (one run, cached under ``runs/``). The Q^2 scores are those
reported in ``docs/STUDY_UNSTEADY.md``; the cross-validation is not rerun.

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/make_phase_figure.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402

from run_unsteady_study import evaluate_unsteady_campaign, make_parameter_space  # noqa: E402
from ufe.geometry import DFGGeometry  # noqa: E402
from ufe.mesh import generate_dfg_mesh  # noqa: E402
from uqkit.doe import sample_sobol  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs" / "phase_figure" / "sample0.npz"
FIG = ROOT / "docs" / "figures" / "unsteady_phase_column.png"

# 5-fold cross-validated Q^2, docs/STUDY_UNSTEADY.md section 3.1.
Q2 = {
    r"$\bar{u}$": 0.9972,
    r"$\bar{v}$": 0.9989,
    "TKE": 0.9926,
    r"$|u_1|$": 0.9797,
    "aligned\n$u$": 0.9982,
    "raw\n$u$": 0.9227,
}
MAPS = (
    ("u_mean", r"(a) Time mean $\bar{u}$", "viridis"),
    ("tke_2d", "(b) Fluctuation energy (TKE)", "viridis"),
    ("u_harm1_amp", r"(c) First-harmonic amplitude $|u_1|$", "magma"),
)


def sample_zero() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if not CACHE.exists():
        space = make_parameter_space()
        x = sample_sobol(space, n=28, seed=42)[0]
        params = dict(zip(("U_max", "nu", "cy"), map(float, x), strict=True))
        res = evaluate_unsteady_campaign(params)
        if res.status != "OK":
            raise RuntimeError(f"Solver status {res.status}")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE, x=x, **{k: res.fields[k] for k, _, _ in MAPS})
    data = np.load(CACHE)
    return data["x"], {k: data[k] for k, _, _ in MAPS}


def main() -> None:
    x, fields = sample_zero()
    geom = DFGGeometry(cy=float(x[2]))
    mesh = generate_dfg_mesh(level="campaign", geometry=geom)
    n1 = mesh.n_p1_nodes
    tri = Triangulation(mesh.nodes[:n1, 0], mesh.nodes[:n1, 1], mesh.triangles[:, :3])

    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
    fig = plt.figure(figsize=(3.5, 4.3), layout="constrained")
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 2.0])

    for i, (key, title, cmap) in enumerate(MAPS):
        ax = fig.add_subplot(gs[i])
        cs = ax.tricontourf(tri, fields[key][:n1], levels=24, cmap=cmap)
        ax.add_patch(Circle((geom.cx, geom.cy), geom.rx, facecolor="white", edgecolor="#555555", lw=0.6))
        ax.set_aspect("equal")
        ax.set_title(title, loc="left", fontsize=8, pad=2)
        ax.set_yticks([0, 0.2, 0.4])
        ax.set_xticks(np.arange(0, 2.1, 0.5))
        ax.tick_params(length=2, pad=1)
        if i < len(MAPS) - 1:
            ax.set_xticklabels([])
        lo, hi = cs.levels[0], cs.levels[-1]
        cb = fig.colorbar(cs, ax=ax, fraction=0.04, pad=0.02, aspect=8, ticks=[lo, hi])
        cb.ax.set_yticklabels([f"{round(t, 2) + 0.0:g}" for t in (lo, hi)])
        cb.ax.tick_params(length=2, pad=1)

    ax = fig.add_subplot(gs[3])
    colors = ["#2b7bba"] * (len(Q2) - 1) + ["#d62728"]
    bars = ax.bar(list(Q2), list(Q2.values()), color=colors, width=0.7)
    ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=1)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel(r"CV $Q^2$")
    ax.tick_params(length=2, pad=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(r"(d) Field-surrogate accuracy", loc="left", fontsize=8, pad=2)

    fig.savefig(FIG, dpi=400)
    plt.close(fig)
    print("sample", x, "->", FIG)


if __name__ == "__main__":
    main()

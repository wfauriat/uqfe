"""Qt-free backend for Tab 8 (NACA 4-digit airfoil + Spalart-Allmaras SA-neg).

All calls to ``ufe.cases.airfoil_channel`` and ``ufe.physics.SAConstants`` live here so Tab 8's logic is fully
testable without Qt.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from ufe.cases import PRESETS, airfoil_channel
from ufe.config import RunConfig
from ufe.mesh import MeshError, Naca4
from ufe.physics import SAConstants
from ufe_gui.backend import MeshPreview, ParamInfo

__all__ = [
    "NACA_DEFAULT_GEOMETRY",
    "NACA_GEOMETRY_KEYS",
    "NACA_LEVEL_NAMES",
    "NACA_PRESET_LABELS",
    "NACA_SA_KEYS",
    "naca_derived",
    "naca_mesh_preview",
    "naca_outline",
    "naca_param_info",
    "naca_preset",
    "naca_view_bounds",
    "suggest_naca_dt",
]

NACA_DEFAULT_GEOMETRY = dict(airfoil_channel.DEFAULT_GEOMETRY)
NACA_LEVEL_NAMES = tuple(airfoil_channel.LEVELS)
NACA_GEOMETRY_KEYS = ("aoa", "thickness", "camber", "camber_pos", "chord", "cx", "cy", "H", "L")
NACA_SA_KEYS = ("cb1", "cv1", "kappa", "sigma")
NACA_DT_BY_LEVEL = {"level0": 5.0e-4, "level1": 3.5e-4, "level2": 2.5e-4}

NACA_PRESET_LABELS: dict[str, str] = {
    "naca0012-steady": "NACA 0012: laminar steady, Re = 100, AoA = 4 deg (Newton)",
    "naca0012-sa": "NACA 0012: turbulent SA-neg RANS, Re = 4000, AoA = 4 deg",
    "naca0012-stall": "NACA 0012: stalled unsteady, Re = 400, AoA = 18 deg (IPCS)",
}


def naca_param_info() -> dict[str, ParamInfo]:
    """Parameters of ``airfoil_channel`` (defaults, advisory bounds, descriptions) from ``CASE_SPEC``."""
    out: dict[str, ParamInfo] = {}
    for k, p in airfoil_channel.CASE_SPEC.params.items():
        default = NACA_DEFAULT_GEOMETRY.get(k, p.default) if p.section == "geometry" else p.default
        out[k] = ParamInfo(k, p.section, float(default), (float(p.bounds[0]), float(p.bounds[1])), p.description)
    return out


def naca_preset(name: str) -> RunConfig:
    """Return a GUI-ready :class:`RunConfig` for a NACA preset."""
    if name == "naca0012-sa":
        # Fast interactive default Re_c = 4000 on level0 (converges reliably in ~1-2 min)
        return PRESETS["naca0012-sa"].replace(
            physics={"nu": 5e-5, "Ubar": 1.0, "ramp": 0.0},
            numerics={"rans_tol": 1e-7, "rans_maxit": 60},
            outputs={"save_fields": True},
        )
    if name == "naca0012-stall":
        return PRESETS["naca0012-stall"].replace(
            physics={"nu": 5e-4, "Ubar": 1.0, "ramp": 0.25},
            numerics={"dt": 5e-4, "T": 2.4},
            outputs={"history_every": 4, "snapshot_every": 80, "save_state": False},
        )
    cfg = PRESETS[name]
    if cfg.numerics.solver == "steady":
        return cfg.replace(outputs={"save_fields": True})
    return cfg.replace(outputs={"history_every": 4, "snapshot_every": 80, "save_state": False})


def suggest_naca_dt(level: str, Ubar: float, chord: float = 0.2) -> float:
    """CFL-scaled IPCS time step for ``airfoil_channel``."""
    base = NACA_DT_BY_LEVEL.get(level, NACA_DT_BY_LEVEL["level0"])
    dt = base / max(float(Ubar), 1e-6) * min(1.0, float(chord) / 0.2)
    return float(min(dt, 5e-3))


def naca_derived(cfg: RunConfig) -> dict[str, Any]:
    """Live derived quantities shown next to the NACA form."""
    g = dict(NACA_DEFAULT_GEOMETRY)
    g.update(cfg.mesh.geometry)
    c = float(g["chord"])
    aoa_deg = float(math.degrees(g["aoa"]))
    re_c = float(cfg.physics.Ubar) * c / max(float(cfg.physics.nu), 1e-30)
    if cfg.numerics.solver == "steady":
        regime = "steady SA-neg RANS" if cfg.turbulence.model == "sa_neg" else "steady laminar (Newton)"
    else:
        regime = "unsteady laminar (IPCS)"
    out: dict[str, Any] = {
        "chord": c,
        "aoa_deg": aoa_deg,
        "Re": re_c,
        "regime": regime,
        "hash": cfg.hash[:16],
    }
    if cfg.numerics.solver != "steady":
        out["nsteps"] = int(round(cfg.numerics.T / max(cfg.numerics.dt, 1e-12)))
    return out


def naca_outline(cfg: RunConfig, n_per_side: int = 80) -> np.ndarray | None:
    """Closed ``(2 * n_per_side + 1, 2)`` polygon of the exact NACA 4-digit surface (None if invalid)."""
    g = dict(NACA_DEFAULT_GEOMETRY)
    g.update(cfg.mesh.geometry)
    try:
        curve = Naca4(
            cx=float(g["cx"]),
            cy=float(g["cy"]),
            chord=float(g["chord"]),
            thickness=float(g["thickness"]),
            camber=float(g["camber"]),
            camber_pos=float(g["camber_pos"]),
            angle=float(g["aoa"]),
        )
    except (MeshError, ValueError):
        return None
    u = np.linspace(0.0, np.pi, n_per_side + 1)
    s = np.sin(0.5 * u) ** 2
    up = curve.surface(s, 1.0)
    lo = curve.surface(s[::-1], -1.0)
    return np.vstack([up, lo[1:]])


def naca_mesh_preview(cfg: RunConfig) -> MeshPreview:
    """Build (or morph) the ``airfoil_channel`` mesh; geometric/quality failures are returned as ``MESH_FAIL``."""
    t0 = time.time()
    try:
        m, q = airfoil_channel.make_mesh_with_quality(cfg.mesh)
    except (MeshError, ValueError) as e:
        return MeshPreview("MESH_FAIL", str(e), wall=time.time() - t0)
    qual = {
        k: float(getattr(q, k))
        for k in (
            "n_inverted",
            "min_angle_deg",
            "max_angle_deg",
            "min_area_ratio",
            "max_area_ratio",
            "min_det_ratio",
            "min_curved_jac_ratio",
        )
    }
    qual["nv"], qual["nt"] = float(m.nv), float(m.nt)
    return MeshPreview("OK", "", m.points.copy(), m.cells.copy(), qual, time.time() - t0)


def naca_view_bounds(cfg: RunConfig, region: str) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Return ``((xmin, xmax), (ymin, ymax))`` for a named airfoil zoom region (or ``None`` for full channel)."""
    if region == "full channel":
        return None
    g = dict(NACA_DEFAULT_GEOMETRY)
    g.update(cfg.mesh.geometry)
    cx, cy, c = float(g["cx"]), float(g["cy"]), float(g["chord"])
    L, H = float(g["L"]), float(g["H"])
    if region == "airfoil":
        x0, x1 = max(0.0, cx - 0.8 * c), min(L, cx + 1.4 * c)
        y0, y1 = max(0.0, cy - 0.8 * c), min(H, cy + 0.8 * c)
        return (x0, x1), (y0, y1)
    # "near wake" default
    x0, x1 = max(0.0, cx - 1.2 * c), min(L, cx + 5.5 * c)
    y0, y1 = max(0.0, cy - 1.8 * c), min(H, cy + 1.8 * c)
    return (x0, x1), (y0, y1)


def default_sa_constants() -> dict[str, float]:
    """Default NASA TMR values for the editable SA closure constants."""
    c = SAConstants()
    return {k: float(getattr(c, k)) for k in NACA_SA_KEYS}

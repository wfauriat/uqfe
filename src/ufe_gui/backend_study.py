"""Qt-free backend for Tab 3 (Campaign): models, parameter spaces, designs, StudyJob, dataset I/O."""

from __future__ import annotations

import csv
import itertools
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from uqkit.core import (
    Dataset,
    DatasetStore,
    LogNormal,
    Normal,
    Param,
    ParamSpace,
    Result,
    Status,
    TruncNormal,
    Uniform,
    config_hash,
)
from uqkit.design import (
    Halton,
    LatinHypercube,
    MonteCarlo,
    MorrisTrajectories,
    Sobol,
    describe,
)
from uqkit.exec import ConfigMismatchError, LocalPoolExecutor, SerialExecutor, Study
from uqkit.testing import FlakyModel, IshigamiModel, SyntheticFieldModel

from ufe.cases.cylinder_channel import CASE_SPEC, DEFAULT_GEOMETRY, make_mesh_with_quality
from ufe.config import RunConfig
from ufe.uq import (
    DEFAULT_BOUNDS,
    GEOMETRY_PARAMS,
    SUPPORTED_PARAMS,
    CylinderModel,
    default_space,
)
from ufe_gui import backend as be
from ufe_gui.backend import ProcessJob

__all__ = [
    "CAMPAIGN_BOX",
    "CAMPAIGN_NAMES",
    "DESIGN_NAMES",
    "MODEL_KINDS",
    "STEADY_FIELDS",
    "STEADY_SCALARS",
    "STEADY_STABILITY_SCALARS",
    "UNSTEADY_FIELDS",
    "UNSTEADY_SCALARS",
    "PilotJob",
    "StudyJob",
    "StudyResult",
    "build_design",
    "build_model",
    "build_study_payload",
    "check_store_compatibility",
    "default_outputs",
    "default_param_rows",
    "default_store_dir",
    "estimate_cost",
    "export_dataset_csv",
    "import_campaign_csv",
    "load_store",
    "preview_design",
    "record_study_config",
    "row_to_run_config",
    "rows_to_space_and_fixed",
    "space_to_param_rows",
    "study_config_hash",
    "study_config_record",
    "template_mesh_for_level",
    "validate_geometry_corners",
]

MODEL_KINDS = ("cylinder", "ishigami", "synthetic_field")
DESIGN_NAMES = ("Sobol", "LatinHypercube", "Halton", "MonteCarlo", "MorrisTrajectories")

STEADY_SCALARS = ("cd", "cl", "dp", "La")
STEADY_STABILITY_SCALARS = ("lambda1_re", "lambda1_im", "St_lin", "stable")
UNSTEADY_SCALARS = (
    "St", "period", "cd_mean", "cd_rms", "cd_amp", "cl_mean", "cl_rms", "cl_amp", "dp_mean", "cl_growth",
)
STEADY_FIELDS = ("vel", "p", "omega")
UNSTEADY_FIELDS = ("vel_mean", "vel_rms", "p_mean", "omega_mean", "omega_rms", "vel_cycle", "omega_cycle")

# Joint campaign parameter box (benchmarks/campaign_design.py: BOX)
CAMPAIGN_BOX: dict[str, tuple[float, float]] = {
    "Ubar": (0.2, 1.1),
    "nu": (0.9e-3, 1.1e-3),
    "tilt": (-0.3, 0.3),
    "R": (0.040, 0.060),
    "cy": (0.16, 0.25),
    "aspect": (0.8, 1.25),
    "angle": (-0.3, 0.3),
}
CAMPAIGN_NAMES = tuple(CAMPAIGN_BOX)

_LEVEL_MULT = {"level0": 1.0, "level1": 2.5, "level2": 9.0}


# ---------------------------------------------------------------------------------------------------------------------
# Outputs and template mesh
# ---------------------------------------------------------------------------------------------------------------------
def default_outputs(kind: str, mode: str = "steady", stability: int = 0) -> tuple[list[str], list[str]]:
    """Return ``(scalar_names, field_names)`` defaults for a model kind and mode."""
    if kind == "ishigami":
        return ["y"], []
    if kind == "synthetic_field":
        return ["mass", "peak"], ["u"]
    if mode == "steady":
        sc = list(STEADY_SCALARS)
        if int(stability) > 0:
            sc += list(STEADY_STABILITY_SCALARS)
        return sc, list(STEADY_FIELDS)
    return list(UNSTEADY_SCALARS), list(UNSTEADY_FIELDS)


def template_mesh_for_level(level: str = "level0") -> tuple[np.ndarray, np.ndarray]:
    """Return ``(points, cells)`` of the reference template mesh for ``level``."""
    cfg = be.preset("dfg-2d1").replace(mesh={"level": level, "geometry": {}, "morph": True})
    m, _ = make_mesh_with_quality(cfg.mesh)
    return m.points.copy(), m.cells.copy()


# ---------------------------------------------------------------------------------------------------------------------
# Parameter-space rows <-> ParamSpace + fixed
# ---------------------------------------------------------------------------------------------------------------------
def _dist_to_row_fields(dist) -> dict[str, Any]:
    if isinstance(dist, Uniform):
        return {"dist": "Uniform", "p1": float(dist.a), "p2": float(dist.b),
                "low": float(dist.a), "high": float(dist.b)}
    if isinstance(dist, Normal):
        return {"dist": "Normal", "p1": float(dist.mu), "p2": float(dist.sigma),
                "low": float(dist.mu - 3 * dist.sigma), "high": float(dist.mu + 3 * dist.sigma)}
    if isinstance(dist, LogNormal):
        return {"dist": "LogNormal", "p1": float(dist.mu), "p2": float(dist.sigma),
                "low": 0.0, "high": float(math.exp(dist.mu + 3 * dist.sigma))}
    if isinstance(dist, TruncNormal):
        return {"dist": "TruncNormal", "p1": float(dist.mu), "p2": float(dist.sigma),
                "low": float(dist.low), "high": float(dist.high)}
    raise TypeError(f"unsupported distribution {type(dist).__name__}")


def _row_to_dist(row: dict[str, Any]):
    dname = row.get("dist", "Uniform")
    p1 = float(row["p1"])
    p2 = float(row["p2"])
    if dname == "Uniform":
        if not p1 < p2:
            raise ValueError(f"{row['name']}: Uniform requires a < b (got {p1}, {p2})")
        return Uniform(p1, p2)
    if dname == "Normal":
        if not p2 > 0:
            raise ValueError(f"{row['name']}: Normal requires sigma > 0 (got {p2})")
        return Normal(p1, p2)
    if dname == "LogNormal":
        if not p2 > 0:
            raise ValueError(f"{row['name']}: LogNormal requires sigma > 0 (got {p2})")
        return LogNormal(p1, p2)
    if dname == "TruncNormal":
        lo, hi = float(row["low"]), float(row["high"])
        if not p2 > 0 or not lo < hi:
            raise ValueError(f"{row['name']}: TruncNormal requires sigma > 0 and low < high")
        return TruncNormal(p1, p2, lo, hi)
    raise ValueError(f"unknown distribution {dname!r}")


def default_param_rows(kind: str, mode: str = "steady", include_geometry: bool = False) -> list[dict[str, Any]]:
    """Default editable rows for :class:`~ufe_gui.widgets.ParamTable`."""
    if kind == "ishigami":
        sp = IshigamiModel().space
        return space_to_param_rows(sp)
    if kind == "synthetic_field":
        sp = SyntheticFieldModel().space
        return space_to_param_rows(sp)

    active = set(default_space(mode, include_geometry=include_geometry).names)
    bounds = DEFAULT_BOUNDS[mode]
    rows: list[dict[str, Any]] = []
    for name in SUPPORTED_PARAMS:
        lo, hi = bounds[name]
        default = float(DEFAULT_GEOMETRY[name]) if name in DEFAULT_GEOMETRY else float(CASE_SPEC.params[name].default)
        nom = float(np.clip(default, lo, hi)) if name in active else default
        rows.append({
            "name": name,
            "unit": "",
            "include": name in active,
            "dist": "Uniform",
            "p1": float(lo),
            "p2": float(hi),
            "low": float(lo),
            "high": float(hi),
            "nominal": nom,
        })
    return rows


def space_to_param_rows(space: ParamSpace, fixed: dict[str, float] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in space.params:
        df = _dist_to_row_fields(p.dist)
        nom = float(p.nominal) if p.nominal is not None else float(p.dist.ppf(0.5))
        rows.append({"name": p.name, "unit": p.unit, "include": True, "nominal": nom, **df})
    for name, val in (fixed or {}).items():
        rows.append({
            "name": name,
            "unit": "",
            "include": False,
            "dist": "Uniform",
            "p1": float(val),
            "p2": float(val) + 1.0,
            "low": float(val),
            "high": float(val) + 1.0,
            "nominal": float(val),
        })
    return rows


def rows_to_space_and_fixed(rows: list[dict[str, Any]]) -> tuple[ParamSpace, dict[str, float]]:
    """Convert :class:`ParamTable` rows to ``(active_space, fixed_dict)``."""
    params: list[Param] = []
    fixed: dict[str, float] = {}
    for r in rows:
        name = str(r["name"])
        nom = float(r["nominal"])
        if r.get("include", True):
            dist = _row_to_dist(r)
            # Clip nominal inside support if slightly outside (e.g. after editing bounds)
            if not np.isfinite(dist.logpdf(np.array([nom]))[0]):
                lo_s, hi_s = float(dist.ppf(0.01)), float(dist.ppf(0.99))
                nom = float(np.clip(nom, lo_s, hi_s))
            params.append(Param(name, dist, unit=str(r.get("unit", "")), nominal=nom))
        else:
            fixed[name] = nom
    if not params:
        raise ValueError("at least one parameter must be active")
    return ParamSpace(tuple(params)), fixed


def _param_box_bounds(row: dict[str, Any]) -> tuple[float, float]:
    """Representative [lo, hi] interval of a parameter row for corner checks and Re range."""
    if not row.get("include", True):
        v = float(row["nominal"])
        return v, v
    dist = _row_to_dist(row)
    if isinstance(dist, Uniform):
        return float(dist.a), float(dist.b)
    if isinstance(dist, TruncNormal):
        return float(dist.low), float(dist.high)
    return float(dist.ppf(0.01)), float(dist.ppf(0.99))


def validate_geometry_corners(model_cfg: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Check mesh quality at box corners and compute the Reynolds number range of the parameter box."""
    by_name = {r["name"]: r for r in rows}
    u_lo, u_hi = _param_box_bounds(by_name["Ubar"]) if "Ubar" in by_name else (0.2, 0.2)
    nu_lo, nu_hi = _param_box_bounds(by_name["nu"]) if "nu" in by_name else (1e-3, 1e-3)
    r_lo, r_hi = _param_box_bounds(by_name["R"]) if "R" in by_name else (0.05, 0.05)
    re_min = float(u_lo * 2.0 * r_lo / max(nu_hi, 1e-12))
    re_max = float(u_hi * 2.0 * r_hi / max(nu_lo, 1e-12))
    straddles = re_min < be.RE_CRITICAL_DFG < re_max

    if model_cfg.get("kind", "cylinder") != "cylinder":
        return {"n_checked": 0, "n_failed": 0, "failures": [], "re_min": re_min,
                "re_max": re_max, "straddles_hopf": False}

    active_geo = [r for r in rows if r["name"] in GEOMETRY_PARAMS and r.get("include", True)]
    fixed_geo = {
        r["name"]: float(r["nominal"])
        for r in rows
        if r["name"] in GEOMETRY_PARAMS and not r.get("include", True)
        and not math.isclose(float(r["nominal"]), DEFAULT_GEOMETRY[r["name"]])
    }
    level = model_cfg.get("level", "level0")
    base = be.preset("dfg-2d1").replace(mesh={"level": level, "morph": True})

    corners: list[dict[str, float]] = []
    if not active_geo:
        corners = [dict(fixed_geo)]
    else:
        bounds_list = [_param_box_bounds(r) for r in active_geo]
        names_g = [r["name"] for r in active_geo]
        if len(active_geo) <= 4:
            for bits in itertools.product((0, 1), repeat=len(active_geo)):
                c = dict(fixed_geo)
                for nm, bnd, b in zip(names_g, bounds_list, bits, strict=True):
                    c[nm] = float(bnd[b])
                corners.append(c)
        else:
            rng = np.random.default_rng(0)
            for _ in range(16):
                c = dict(fixed_geo)
                for nm, bnd in zip(names_g, bounds_list, strict=True):
                    c[nm] = float(bnd[int(rng.integers(0, 2))])
                corners.append(c)

    failures: list[tuple[dict[str, float], str]] = []
    for c in corners:
        pv = be.mesh_preview(base.replace(mesh={"geometry": c, "morph": True}))
        if not pv.ok:
            failures.append((c, pv.message))

    return {
        "n_checked": len(corners),
        "n_failed": len(failures),
        "failures": failures,
        "re_min": re_min,
        "re_max": re_max,
        "straddles_hopf": straddles,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Model & Design builders
# ---------------------------------------------------------------------------------------------------------------------
def _cylinder_model_space(active_space: ParamSpace, fixed: dict[str, float]) -> tuple[ParamSpace, dict[str, float]]:
    """Build the full ParamSpace for CylinderModel and the matching fixed dict for Study.

    Inactive geometry parameters left at their default values are omitted from the model space
    so that steady physics-only spaces retain exact analytic sensitivities (``model.gradient``).
    """
    params = list(active_space.params)
    active_names = set(active_space.names)
    study_fixed: dict[str, float] = {}
    for name, val in fixed.items():
        if name in active_names or name not in SUPPORTED_PARAMS:
            continue
        if name in DEFAULT_GEOMETRY and math.isclose(val, DEFAULT_GEOMETRY[name]):
            continue
        # Wrap fixed value in a tiny Uniform bracket containing it
        span = max(abs(val) * 0.1, 1e-3)
        params.append(Param(name, Uniform(val - span, val + span), nominal=val))
        study_fixed[name] = float(val)
    return ParamSpace(tuple(params)), study_fixed


def build_model(
    model_cfg: dict[str, Any],
    active_space: ParamSpace | None = None,
    fixed: dict[str, float] | None = None,
) -> tuple[Any, ParamSpace, dict[str, float]]:
    """Construct ``(model, study_space, study_fixed)`` from a JSON-serialisable ``model_cfg``."""
    kind = model_cfg.get("kind", "cylinder")
    fixed = dict(fixed or {})

    if kind == "ishigami":
        base = IshigamiModel(
            a=float(model_cfg.get("a", 7.0)),
            b=float(model_cfg.get("b", 0.1)),
            delay=float(model_cfg.get("delay", 0.0)),
        )
        study_space = active_space if active_space is not None else base.space
        study_fixed = {k: float(v) for k, v in fixed.items() if k in base.space.names and k not in study_space.names}
    elif kind == "synthetic_field":
        nt = model_cfg.get("nt")
        base = SyntheticFieldModel(
            n_nodes=int(model_cfg.get("n_nodes", 150)),
            seed=int(model_cfg.get("seed", 0)),
            n_comp=int(model_cfg.get("n_comp", 1)),
            nt=None if nt in (None, 0) else int(nt),
        )
        study_space = active_space if active_space is not None else base.space
        study_fixed = {k: float(v) for k, v in fixed.items() if k in base.space.names and k not in study_space.names}
    elif kind == "cylinder":
        mode = str(model_cfg.get("mode", "steady"))
        level = str(model_cfg.get("level", "level0"))
        if active_space is None:
            active_space = default_space(mode, include_geometry=bool(model_cfg.get("include_geometry", False)))
        model_space, study_fixed = _cylinder_model_space(active_space, fixed)
        study_space = active_space
        scalars = model_cfg.get("scalars")
        fields = model_cfg.get("fields")
        kw: dict[str, Any] = {
            "mode": mode,
            "level": level,
            "space": model_space,
            "mass": str(model_cfg.get("mass", "consistent")),
        }
        if scalars is not None:
            kw["scalars"] = list(scalars)
        if fields is not None:
            kw["fields"] = list(fields)
        if mode == "steady":
            kw["stability"] = int(model_cfg.get("stability", 0))
        else:
            T_val = float(model_cfg.get("T", 8.0))
            t_avg_val = float(model_cfg.get("t_avg", 5.0))
            if t_avg_val >= T_val:
                raise ValueError(f"t_avg ({t_avg_val}) must be strictly less than T ({T_val})")
            dt_val = model_cfg.get("dt")
            if dt_val is None:
                # Default dt = 5e-4 * min(1, 1/Ubar_max) as in benchmarks/run_campaign.py
                ubar_max = 1.0
                if "Ubar" in model_space.names:
                    p = model_space.params[model_space.index("Ubar")]
                    ubar_max = float(p.dist.b) if isinstance(p.dist, Uniform) else float(p.dist.ppf(0.99))
                dt_val = 5e-4 * min(1.0, 1.0 / max(ubar_max, 1e-6))
            kw.update(
                T=T_val,
                t_avg=t_avg_val,
                dt=float(dt_val),
                cycle_phases=int(model_cfg.get("cycle_phases", 16)),
                require_shedding=bool(model_cfg.get("require_shedding", True)),
            )
        base = CylinderModel(**kw)
    else:
        raise ValueError(f"unknown model kind {kind!r}")

    flaky_p = float(model_cfg.get("flaky_p", 0.0))
    if flaky_p > 0.0:
        model = FlakyModel(
            base,
            p=flaky_p,
            mode=str(model_cfg.get("flaky_mode", "status")),
            seed=int(model_cfg.get("flaky_seed", 0)),
        )
    else:
        model = base
    return model, study_space, study_fixed


def build_design(design_cfg: dict[str, Any]):
    name = str(design_cfg.get("name", "Sobol"))
    if name == "Sobol":
        return Sobol(seed=design_cfg.get("seed", 0), scramble=bool(design_cfg.get("scramble", True)))
    if name == "LatinHypercube":
        opt = design_cfg.get("optimize") or None
        return LatinHypercube(optimize=opt)
    if name == "Halton":
        return Halton(seed=design_cfg.get("seed", 0), scramble=bool(design_cfg.get("scramble", True)))
    if name == "MonteCarlo":
        return MonteCarlo()
    if name == "Pool":      # adaptive regime member: replays the pool saved by ufe_gui.backend_pair.plan_adaptive
        from ufe_gui.backend_pair import PoolDesign

        return PoolDesign.from_file(design_cfg["path"])
    if name == "MorrisTrajectories":
        return MorrisTrajectories(
            levels=int(design_cfg.get("levels", 4)),
            radial=bool(design_cfg.get("radial", False)),
        )
    raise ValueError(f"unknown design {name!r} (expected one of {DESIGN_NAMES})")


def preview_design(space: ParamSpace, design_cfg: dict[str, Any], n: int, seed: int = 0) -> dict[str, Any]:
    """Generate a preview plan (unit cube + physical values) and its space-filling metrics."""
    design = build_design(design_cfg)
    if isinstance(design, MorrisTrajectories):
        r = max(1, int(design_cfg.get("r", max(1, n // (space.d + 1)))))
        n_pts = design.n_points(r, space.d)
    else:
        n_pts = int(n)
    rng = np.random.default_rng([int(seed), 0])
    U = np.asarray(design.generate(space, n_pts, rng), dtype=float)
    theta = np.asarray(space.from_unit(U), dtype=float)
    metrics = describe(U)
    return {"U": U, "theta": theta, "metrics": metrics, "names": list(space.names), "n": n_pts}


def estimate_cost(
    model_cfg: dict[str, Any],
    n: int,
    workers: int,
    pilot_wall: float | None = None,
) -> dict[str, Any]:
    """Estimate campaign wall time and memory footprint."""
    workers = max(1, int(workers))
    n = max(1, int(n))
    if pilot_wall is not None and pilot_wall > 0:
        per_run = float(pilot_wall)
    else:
        kind = model_cfg.get("kind", "cylinder")
        if kind != "cylinder":
            per_run = max(float(model_cfg.get("delay", 0.0)), 0.005)
        else:
            mult = _LEVEL_MULT.get(str(model_cfg.get("level", "level0")), 1.0)
            if model_cfg.get("mode", "steady") == "steady":
                stab = int(model_cfg.get("stability", 0))
                per_run = (13.0 if stab > 0 else 2.0) * mult
            else:
                T_val = float(model_cfg.get("T", 8.0))
                dt_val = float(model_cfg.get("dt") or 5e-4)
                per_run = (T_val / max(dt_val, 1e-6)) * 3.7e-3 * mult
    total_s = per_run * n / workers
    return {
        "per_run_s": float(per_run),
        "total_s": float(total_s),
        "total_min": float(total_s / 60.0),
        "memory_mb": int(150 * workers),
    }


# ---------------------------------------------------------------------------------------------------------------------
# Pilot run & StudyJob (spawned child processes)
# ---------------------------------------------------------------------------------------------------------------------
def study_config_hash(study_cfg: dict[str, Any]) -> str:
    """16-hex reproducible hash of a study configuration dict."""
    return config_hash(study_cfg)[:16]


def default_store_dir(study_cfg: dict[str, Any], root: str = os.path.join("runs", "gui_studies")) -> str:
    h = study_config_hash(study_cfg)
    kind = study_cfg.get("model", {}).get("kind", "study")
    return os.path.join(root, f"{kind}_{h[:12]}")


def build_study_payload(
    model_cfg: dict[str, Any],
    space: ParamSpace,
    fixed: dict[str, float],
    design_cfg: dict[str, Any],
    n: int,
    seed: int,
    store_path: str,
    workers: int = 1,
    chunk_size: int | None = None,
    pair: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create the plain JSON-serialisable payload for :class:`StudyJob`.

    ``pair`` (``{"name": ..., "member": ...}``) tags the store as a member of a regime pair (``gui_pair``).
    """
    payload = {
        "model": dict(model_cfg),
        "space": space.to_config(),
        "fixed": {k: float(v) for k, v in fixed.items()},
        "design": dict(design_cfg),
        "n": int(n),
        "seed": int(seed),
        "store_path": str(store_path),
        "workers": max(1, int(workers)),
        "chunk_size": None if chunk_size is None else int(chunk_size),
    }
    if pair:
        payload["pair"] = {"name": str(pair["name"]), "member": str(pair["member"])}
    return payload


def _diff_dicts(a: dict[str, Any], b: dict[str, Any], prefix: str = "") -> list[str]:
    keys = sorted(set(a) | set(b))
    diffs: list[str] = []
    for k in keys:
        p = f"{prefix}.{k}" if prefix else str(k)
        va, vb = a.get(k), b.get(k)
        if isinstance(va, dict) and isinstance(vb, dict):
            diffs.extend(_diff_dicts(va, vb, p))
        elif va != vb:
            diffs.append(f"{p}: stored={va!r} vs current={vb!r}")
    return diffs


_RECORD_KEYS = ("model", "space", "fixed", "design", "seed")


def study_config_record(payload: dict[str, Any]) -> dict[str, Any]:
    """The part of a study payload kept in the store as ``gui_study_config`` (what identifies the campaign)."""
    return {k: payload[k] for k in _RECORD_KEYS if k in payload}


def record_study_config(store: DatasetStore, payload: dict[str, Any]) -> None:
    """Write ``gui_study_config`` (and ``gui_pair`` when the payload belongs to a regime pair) into the manifest.

    Called as soon as the store exists, not when the campaign ends, so an interrupted or cancelled campaign is still
    recognised by Tab 7 pairing and ``study_context``.  The pair tag is a sibling key, not part of
    ``gui_study_config``, so it never takes part in the config comparison of a resume.
    """
    extra: dict[str, Any] = {"gui_study_config": study_config_record(payload)}
    if payload.get("pair"):
        extra["gui_pair"] = dict(payload["pair"])
    store.update_extra(**extra)


def check_store_compatibility(store_path: str, payload: dict[str, Any]) -> list[str]:
    """Return a list of differing config keys if ``store_path`` exists with a different GUI config."""
    store = DatasetStore(Path(store_path))
    if not store.exists():
        return []
    extra = store.extra()
    stored_cfg = extra.get("gui_study_config")
    cur_cfg = study_config_record(payload)
    if stored_cfg is not None:
        return _diff_dicts(stored_cfg, cur_cfg)
    return []


def _run_pilot_job(payload: dict[str, Any], emit) -> dict[str, Any]:  # pragma: no cover - child process
    space = ParamSpace.from_config(payload["space"])
    fixed = payload.get("fixed") or {}
    model, study_space, study_fixed = build_model(payload["model"], space, fixed)
    nom_sub = np.array([p.nominal if p.nominal is not None else float(p.dist.ppf(0.5))
                        for p in study_space.params], dtype=float)
    theta_full = model.space.embed(nom_sub, study_space, study_fixed)
    emit({"stage": "setup", "child_pid": os.getpid()})
    t0 = time.perf_counter()
    res = model.evaluate(theta_full)
    wall = time.perf_counter() - t0
    return {
        "wall": float(wall),
        "status": Status(res.status).name,
        "scalars": {k: float(v) for k, v in res.scalars.items()},
        "message": str(res.meta.get("message", "")),
    }


class PilotJob(ProcessJob):
    """Run one nominal-point evaluation in a child process to measure per-run cost."""

    def __init__(self, model_cfg: dict[str, Any], space: ParamSpace, fixed: dict[str, float]) -> None:
        payload = {"model": dict(model_cfg), "space": space.to_config(),
                   "fixed": {k: float(v) for k, v in fixed.items()}}
        super().__init__("ufe_gui.backend_study._run_pilot_job", payload)


@dataclass
class StudyResult:
    store_path: str
    config_hash: str
    n_rows: int
    n_ok: int
    failures: dict[str, int]
    wall: float
    n_existing: int = 0
    n_computed: int = 0


def _run_study_job(payload: dict[str, Any], emit) -> StudyResult:  # pragma: no cover - child process
    t0 = time.perf_counter()
    space = ParamSpace.from_config(payload["space"])
    fixed = payload.get("fixed") or {}
    model, study_space, study_fixed = build_model(payload["model"], space, fixed)
    design = build_design(payload["design"])
    store_path = str(payload["store_path"])
    n = int(payload["n"])
    if isinstance(design, MorrisTrajectories):
        r = max(1, int(payload["design"].get("r", max(1, n // (study_space.d + 1)))))
        n = design.n_points(r, study_space.d)
    design_pool = getattr(design, "pool", None)
    if design_pool is not None:              # a Pool design cannot give more points than it holds
        n = min(n, len(design_pool))
    seed = int(payload.get("seed", 0))
    workers = max(1, int(payload.get("workers", 1)))
    chunk_size = payload.get("chunk_size")

    study = Study(model, design, store_path, seed=seed, chunk_size=chunk_size,
                  space=study_space, fixed=study_fixed)
    n_existing = int(study.store.n_rows) if study.store.exists() else 0
    emit({"stage": "setup", "child_pid": os.getpid(), "n": n, "n_existing": n_existing,
          "store": store_path, "config_hash": study.config_hash})

    last_emit = [0.0]

    def on_progress(done: int, total: int) -> None:
        now = time.time()
        if done >= total or now - last_emit[0] >= 0.1:
            last_emit[0] = now
            emit({"stage": "progress", "done": int(done), "n": int(total)})

    ex = SerialExecutor() if workers == 1 else LocalPoolExecutor(workers=workers, blas_threads=1)
    try:
        try:
            study.open()                                  # creates the store, or raises ConfigMismatchError
            record_study_config(study.store, payload)     # recorded now: an interrupted campaign stays identifiable
            ds = study.run(ex, n=n, progress=on_progress, progress_per_run=True)   # one event per finished run
        except ConfigMismatchError as exc:
            diffs = check_store_compatibility(store_path, payload)
            detail = ("\nDiffering keys:\n  " + "\n  ".join(diffs)) if diffs else ""
            raise ConfigMismatchError(f"{exc}{detail}") from exc
    except BaseException:
        # On cancellation (SystemExit), terminate pool workers immediately instead of waiting for tasks.
        pool = getattr(ex, "_pool", None)
        if pool is not None:
            pool.terminate()
            pool.join()
            ex._pool = None
        raise
    else:
        ex.close()

    emit({"stage": "progress", "done": int(ds.n), "n": int(n)})
    return StudyResult(
        store_path=store_path,
        config_hash=study.config_hash,
        n_rows=int(ds.n),
        n_ok=int(ds.valid().sum()),
        failures=ds.failures(),
        wall=float(time.perf_counter() - t0),
        n_existing=n_existing,
        n_computed=max(0, int(ds.n) - n_existing),
    )


class StudyJob(ProcessJob):
    """Run a resumable ``uqkit.exec.Study`` in a spawned child process with progress and orphan-free cancel."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.study_payload = dict(payload)
        self.store_path = str(payload["store_path"])
        super().__init__("ufe_gui.backend_study._run_study_job", self.study_payload)


# ---------------------------------------------------------------------------------------------------------------------
# Dataset loading, CSV export, campaign import, and "Open row as single run"
# ---------------------------------------------------------------------------------------------------------------------
def load_store(path: str) -> tuple[Dataset, dict[str, Any]]:
    """Load an existing ``uqkit`` :class:`DatasetStore` directory and its ``extra`` metadata."""
    store = DatasetStore(Path(path))
    if not store.exists():
        raise FileNotFoundError(f"no uqkit DatasetStore manifest found in {path}")
    ds = store.load(mmap=False)
    return ds, store.extra()


def export_dataset_csv(ds: Dataset, path: str) -> str:
    """Export a dataset's physical parameters, status, cost and scalars to CSV (stdlib ``csv``)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    headers = ["row", *ds.space.names, "status", "cost", *ds.scalar_names]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for i in range(ds.n):
            row = [
                i,
                *[float(x) for x in ds.theta[i]],
                Status(int(ds.status[i])).name,
                float(ds.cost[i]),
                *[float(x) for x in ds.scalars[i]],
            ]
            w.writerow(row)
    return path


def _parse_float(val: Any) -> float:
    if val in (None, "", "None", "nan", "NaN"):
        return float("nan")
    return float(val)


def _parse_status(name: str) -> Status:
    key = (name or "OTHER").strip().upper()
    try:
        return Status[key]
    except KeyError:
        return Status.OTHER


def import_campaign_csv(
    design_csv: str,
    results_csv: str | None = None,
    runs_dir: str | None = None,
) -> Dataset:
    """Import ``campaign/design_stability.csv`` (+ optional ``results.csv``) as a ``uqkit.core.Dataset``.

    Parameter space is the 7-D Uniform campaign box (``Ubar, nu, tilt, R, cy, aspect, angle``).
    """
    with open(design_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{design_csv} has no rows")

    # Optional unsteady/steady results.csv keyed by design index i
    extra_by_i: dict[int, dict[str, Any]] = {}
    extra_scalar_names: list[str] = []
    if results_csv and os.path.isfile(results_csv):
        with open(results_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if "i" in r and r["i"] != "":
                    extra_by_i[int(r["i"])] = r
        for cand in ("St", "cd_mean", "cl_amp", "cl_growth"):
            if any(cand in r for r in extra_by_i.values()):
                extra_scalar_names.append(cand)

    params = tuple(
        Param(name, Uniform(*CAMPAIGN_BOX[name]),
              nominal=float(np.clip(
                  DEFAULT_GEOMETRY[name] if name in DEFAULT_GEOMETRY else CASE_SPEC.params[name].default,
                  *CAMPAIGN_BOX[name],
              )))
        for name in CAMPAIGN_NAMES
    )
    space = ParamSpace(params)
    scalar_names = ["lambda1_re", "lambda1_im", "stable", "St_lin", "cd", "cl", "Re", "min_angle", *extra_scalar_names]

    ds = Dataset(
        space,
        scalar_names,
        field_specs={},
        meta={
            "source": "campaign_csv",
            "design_csv": os.path.abspath(design_csv),
            "config_hash": config_hash({"kind": "campaign_csv", "box": CAMPAIGN_BOX, "n": len(rows)}),
        },
    )

    thetas = np.empty((len(rows), space.d), dtype=float)
    results: list[Result] = []
    for k, r in enumerate(rows):
        thetas[k] = [float(r[nm]) for nm in CAMPAIGN_NAMES]
        st = _parse_status(r.get("status", "OK"))
        cost = _parse_float(r.get("wall", 0.0))
        if not np.isfinite(cost):
            cost = 0.0
        idx_i = int(r["i"]) if r.get("i") not in (None, "") else k
        meta = {"i": idx_i, "message": r.get("msg", "")}
        if st != Status.OK:
            results.append(Result.failed(st, meta["message"], cost=cost, meta=meta))
            continue

        stable_raw = str(r.get("stable", "")).strip().lower()
        if stable_raw in ("true", "1", "1.0"):
            stable_val = 1.0
        elif stable_raw in ("false", "0", "0.0"):
            stable_val = 0.0
        else:
            lam_re_tmp = _parse_float(r.get("lam_re"))
            stable_val = float(lam_re_tmp <= 0.0) if np.isfinite(lam_re_tmp) else float("nan")

        sc: dict[str, float] = {
            "lambda1_re": _parse_float(r.get("lam_re")),
            "lambda1_im": _parse_float(r.get("lam_im")),
            "stable": stable_val,
            "St_lin": _parse_float(r.get("St_lin")),
            "cd": _parse_float(r.get("cd")),
            "cl": _parse_float(r.get("cl")),
            "Re": _parse_float(r.get("Re")),
            "min_angle": _parse_float(r.get("min_angle")),
        }
        er = extra_by_i.get(idx_i, {})
        for ename in extra_scalar_names:
            sc[ename] = _parse_float(er.get(ename))
        # Preserve OK rows even if optional extra scalars (from partial results.csv) are missing
        if extra_scalar_names:
            for ename in extra_scalar_names:
                if not np.isfinite(sc[ename]):
                    sc[ename] = 0.0
        results.append(Result(scalars=sc, status=Status.OK, cost=cost, meta=meta))

    ds.append(thetas, results)
    return ds


def row_to_run_config(
    ds: Dataset,
    row_index: int,
    model_cfg: dict[str, Any] | None = None,
    fixed: dict[str, float] | None = None,
) -> RunConfig:
    """Build a :class:`RunConfig` for row ``row_index`` of a cylinder dataset ("Open as single run")."""
    if row_index < 0 or row_index >= ds.n:
        raise IndexError(f"row_index {row_index} out of range [0, {ds.n})")
    mcfg = dict(model_cfg or {"kind": "cylinder", "mode": "steady", "level": "level0"})
    if mcfg.get("kind", "cylinder") != "cylinder":
        raise ValueError("opening a row as a single run is only supported for CylinderModel datasets")
    unknown = [n for n in ds.space.names if n not in SUPPORTED_PARAMS]
    if unknown:
        raise ValueError(f"dataset parameters {unknown} are not CylinderModel parameters")
    model, study_space, study_fixed = build_model(mcfg, ds.space, fixed)
    theta_row = np.asarray(ds.theta[row_index], dtype=float)
    theta_full = model.space.embed(theta_row, study_space, study_fixed)
    return model.run_config(theta_full)

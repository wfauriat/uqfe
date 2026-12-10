"""Qt-free backend for Tab 7 (Workbench): surrogates of one campaign dataset, evaluated at any design point.

Fitting is delegated to the Tab 4 functions (``fit_scalar_surrogate``, ``fit_field_surrogate``); this module only
bundles every output of a dataset together and answers the questions the tab asks while a slider moves: prediction,
nearest campaign run, deformed mesh, QoI over a parameter plane, and the numba rasteriser that draws the fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit
from uqkit.core import Dataset, DatasetStore

from ufe.cases.cylinder_channel import make_mesh_with_quality
from ufe_gui import backend_analysis as ba
from ufe_gui import backend_study as bs
from ufe_gui.backend import ProcessJob

__all__ = ["FieldViewSpec", "FitWorkbenchJob", "Workbench", "WorkbenchFits", "fit_workbench",
           "list_stores", "rasterize", "study_context"]


def list_stores(root: str = "runs/gui_studies") -> list[str]:
    """Store directories under ``root``, newest first."""
    r = Path(root)
    if not r.is_dir():
        return []
    found = [p for p in r.iterdir() if (p / "manifest.json").is_file()]
    return [str(p) for p in sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)]


def study_context(store_path: str | None, model_cfg: dict[str, Any] | None) -> tuple[dict | None, dict]:
    """``(model_cfg, fixed)`` of a dataset: what the store recorded wins over the session's ``model_cfg``."""
    if store_path and Path(store_path).is_dir():
        store = DatasetStore(Path(store_path))
        if store.exists():
            g = store.extra().get("gui_study_config") or {}
            return g.get("model") or model_cfg, dict(g.get("fixed") or {})
    return model_cfg, {}


@dataclass
class WorkbenchFits:
    scalars: dict[str, ba.ScalarFitResult] = field(default_factory=dict)
    fields: dict[str, ba.FieldFitResult] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)


def fit_workbench(ds: Dataset, model_cfg: dict[str, Any] | None, rank: int = 10, emit=None) -> WorkbenchFits:
    """One GP per scalar and one POD+GP per field; an output that cannot be fitted is listed in ``skipped``."""
    out = WorkbenchFits()
    todo = [("scalar", n) for n in ds.scalar_names] + [("field", n) for n in ds.field_specs]
    n_ok = int(ds.valid().sum())
    for k, (kind, name) in enumerate(todo):
        if emit:
            emit({"stage": "progress", "done": k, "n": len(todo), "name": name})
        try:
            if kind == "scalar":
                cfg = {"outputs": [name], "n_restarts": 2}
                out.scalars[name] = ba.fit_scalar_surrogate(ds, cfg)
            else:
                cfg = {"field_name": name, "rank": max(1, min(int(rank), n_ok - 2)), "shared_kernel": True}
                out.fields[name] = ba.fit_field_surrogate(ds, cfg, model_cfg)
        except Exception as e:  # noqa: BLE001 - reported to the user, the other outputs stay usable
            out.skipped.append(f"{name}: {e}")
    return out


def _run_fit_workbench_job(payload: dict[str, Any], emit) -> WorkbenchFits:  # pragma: no cover - child process
    return fit_workbench(payload["dataset"], payload["model_cfg"], payload["rank"], emit)


class FitWorkbenchJob(ProcessJob):
    def __init__(self, ds: Dataset, model_cfg: dict[str, Any] | None, rank: int) -> None:
        super().__init__("ufe_gui.backend_workbench._run_fit_workbench_job",
                         {"dataset": ds, "model_cfg": model_cfg, "rank": int(rank)})


@dataclass(frozen=True)
class FieldViewSpec:
    """A drawable quantity derived from a dataset field (magnitude for vector fields)."""

    label: str
    source: str
    vector: bool
    animated: bool
    cmap: str
    lo: float
    hi: float

    def values(self, x: np.ndarray) -> np.ndarray:
        """``(n_nodes, nc)`` or ``(nt, n_nodes, nc)`` -> ``(n_nodes,)`` or ``(nt, n_nodes)``."""
        return np.hypot(x[..., 0], x[..., 1]) if self.vector else x[..., 0]


class Workbench:
    """Surrogates of one dataset plus the geometry model needed to draw them."""

    def __init__(self, ds: Dataset, fits: WorkbenchFits, model_cfg: dict[str, Any] | None = None,
                 fixed: dict[str, float] | None = None) -> None:
        self.ds, self.fits, self.space = ds, fits, ds.space
        self.model_cfg, self.fixed = model_cfg, dict(fixed or {})
        self.rows = np.flatnonzero(ds.valid())
        self.bounds = []
        for p in ds.space.params:
            lo, hi = float(p.dist.ppf(0.0)), float(p.dist.ppf(1.0))
            lo = lo if np.isfinite(lo) else float(p.dist.ppf(0.001))
            hi = hi if np.isfinite(hi) else float(p.dist.ppf(0.999))
            self.bounds.append((lo, hi))
        self._model = None
        if model_cfg and model_cfg.get("kind", "cylinder") == "cylinder" and fits.fields:
            self._model, self._study_space, self._study_fixed = bs.build_model(model_cfg, ds.space, self.fixed)
        first = next(iter(fits.fields.values()), None)
        self.template = None if first is None else first.points
        self.cells = None if first is None else np.ascontiguousarray(first.cells[:, :3], dtype=np.int64)
        self.views = self._make_views()

    def _make_views(self) -> dict[str, FieldViewSpec]:
        views = {}
        for name, fit in self.fits.fields.items():
            if self.template is None or self.ds.field_specs[name].n_nodes != len(self.template):
                continue
            x = np.asarray(self.ds.fields[name])[self.rows]
            vector, animated = x.shape[-1] == 2, x.ndim == 4
            v = np.hypot(x[..., 0], x[..., 1]) if vector else x[..., 0]
            signed = not vector and not name.endswith("_rms") and name.split("_")[0] in ("omega", "p")
            if signed:
                a = float(np.percentile(np.abs(v), 90 if name.startswith("omega") else 99)) or 1.0
                lo, hi, cmap = -a, a, "RdBu_r" if name.startswith("omega") else "coolwarm"
            else:
                lo, hi = min(0.0, float(v.min())), float(np.percentile(v, 99.5))
                hi = hi if hi > lo else lo + 1.0
                cmap = "magma" if name.endswith("_rms") else "viridis"
            label = f"|{name}|" if vector else name
            views[label] = FieldViewSpec(label, fit.field_name, vector, animated, cmap, lo, hi)
        return views

    # -- design point -------------------------------------------------------------------------------------------
    def unit(self, theta) -> np.ndarray:
        return np.clip(np.asarray(self.space.to_unit(np.asarray(theta, float)), float).ravel(), 0.0, 1.0)

    def predict_scalars(self, theta) -> dict[str, tuple[float, float]]:
        u = self.unit(theta)[None]
        out = {}
        for name, fit in self.fits.scalars.items():
            mu, sd = fit.surrogate.predict(u, return_std=True)
            out[name] = (float(np.ravel(mu)[0]), float(np.ravel(sd)[0]))
        return out

    def predict_field(self, view: FieldViewSpec, theta) -> tuple[np.ndarray, np.ndarray]:
        p = ba.predict_field_at_point(self.fits.fields[view.source], theta)
        return view.values(p["mean"]), view.values(p["std"])

    def run_field(self, view: FieldViewSpec, row: int) -> np.ndarray:
        return view.values(np.asarray(self.ds.fields[view.source][row], float))

    def nearest(self, theta) -> tuple[int, float] | None:
        """``(row, distance in the unit cube)`` of the closest successful run."""
        if len(self.rows) == 0:
            return None
        d = np.linalg.norm(np.asarray(self.ds.U)[self.rows] - self.unit(theta), axis=1)
        k = int(np.argmin(d))
        return int(self.rows[k]), float(d[k])

    def run_config(self, theta):
        """Solver configuration of a design point (cylinder campaigns only, else ``None``)."""
        if self._model is None:
            return None
        full = self._model.space.embed(np.asarray(theta, float), self._study_space, self._study_fixed)
        return self._model.run_config(full)

    def mesh_points(self, theta) -> tuple[np.ndarray, str]:
        """Vertex coordinates of the morphed mesh at ``theta``; on failure the template and the reason."""
        if self._model is None:
            return self.template, ""
        try:
            mesh, _ = make_mesh_with_quality(self.run_config(theta).mesh)
        except Exception as e:  # noqa: BLE001 - invalid geometry is information for the user
            return self.template, f"geometry rejected by the mesher ({e}); drawn on the template mesh"
        return mesh.points, ""

    def reynolds(self, theta) -> float | None:
        v = {**self.fixed, **dict(zip(self.space.names, np.asarray(theta, float), strict=True))}
        if "Ubar" not in v or "nu" not in v:
            return None
        return float(v["Ubar"] * 2.0 * v.get("R", 0.05) / v["nu"])

    def qoi_plane(self, name: str, ix: int, iy: int, theta, n: int = 40) -> np.ndarray:
        """Predicted mean of scalar ``name`` on an ``n x n`` grid (rows = y) of parameters ``ix, iy``."""
        U = np.repeat(self.unit(theta)[None], n * n, axis=0)
        g = np.linspace(0.0, 1.0, n)
        th = np.repeat(np.asarray(theta, float)[None], n * n, axis=0)
        (lx, hx), (ly, hy) = self.bounds[ix], self.bounds[iy]
        th[:, ix] = np.tile(lx + g * (hx - lx), n)
        th[:, iy] = np.repeat(ly + g * (hy - ly), n)
        U[:, [ix, iy]] = np.asarray(self.space.to_unit(th), float)[:, [ix, iy]]
        mu = self.fits.scalars[name].surrogate.predict(np.clip(U, 0.0, 1.0))
        return np.asarray(mu, float).reshape(n, n)


@njit(cache=True)
def rasterize(px, py, values, cells, width, height):
    """Linear (Gouraud) interpolation of nodal ``values`` on a pixel grid; NaN outside the mesh."""
    img = np.full((height, width), np.nan, dtype=np.float32)
    for t in range(cells.shape[0]):
        a, b, c = cells[t, 0], cells[t, 1], cells[t, 2]
        x0, y0, x1, y1, x2, y2 = px[a], py[a], px[b], py[b], px[c], py[c]
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if det == 0.0:
            continue
        for j in range(max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 2, height)):
            for i in range(max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 2, width)):
                dx, dy = i + 0.5 - x2, j + 0.5 - y2
                l0 = ((y1 - y2) * dx + (x2 - x1) * dy) / det
                l1 = ((y2 - y0) * dx + (x0 - x2) * dy) / det
                l2 = 1.0 - l0 - l1
                if l0 >= -1e-6 and l1 >= -1e-6 and l2 >= -1e-6:
                    img[j, i] = l0 * values[a] + l1 * values[b] + l2 * values[c]
    return img

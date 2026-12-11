"""Qt-free backend for Tab 7 (Workbench): surrogates of one campaign dataset, evaluated at any design point.

Fitting is delegated to the Tab 4 functions (``fit_scalar_surrogate``, ``fit_field_surrogate``); this module only
bundles every output of a dataset together and answers the questions the tab asks while a slider moves: prediction,
nearest campaign run, deformed mesh, QoI over a parameter plane, and the numba rasteriser that draws the fields.

A *regime pair* is a steady campaign run with linear stability and an unsteady campaign over the same parameter box:
the sign of a GP on ``lambda1_re`` selects which of the two surrogate sets describes the flow at a design point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit
from uqkit.core import Dataset, DatasetStore

from ufe.cases.cylinder_channel import make_mesh_with_quality
from ufe_gui import backend_analysis as ba
from ufe_gui import backend_pair as bp
from ufe_gui import backend_study as bs
from ufe_gui.backend import ProcessJob

__all__ = ["COUNTERPARTS", "FieldViewSpec", "FitWorkbenchJob", "MemberFits", "PairContext", "PairFits",
           "PairInputs", "RegimeClassifier", "Workbench", "WorkbenchFits", "compatible_partners", "counterpart",
           "fit_members", "fit_pair", "fit_workbench", "legacy_inputs", "list_stores", "load_pair_inputs",
           "rasterize", "regime_mask", "share_all_colour_limits", "share_colour_limits", "study_context"]

# steady name <-> unsteady (time-mean) name of the same physical quantity
COUNTERPARTS = (("cd", "cd_mean"), ("cl", "cl_mean"), ("dp", "dp_mean"), ("|vel|", "|vel_mean|"),
                ("p", "p_mean"), ("omega", "omega_mean"))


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


def counterpart(name: str, available) -> str | None:
    """``name`` if the other regime has it, else its steady / time-mean equivalent, else ``None``."""
    if name in available:
        return name
    for a, c in COUNTERPARTS:
        for x, y in ((a, c), (c, a)):
            if name == x and y in available:
                return y
    return None


def _study_extra(path: str) -> dict[str, Any] | None:
    try:
        return DatasetStore(Path(path)).extra().get("gui_study_config")
    except Exception:  # noqa: BLE001 - not a readable store: simply not a candidate
        return None


def compatible_partners(store_path: str | None, root: str = "runs/gui_studies") -> list[str]:
    """Stores that form a regime pair with ``store_path``: other mode, same parameter box, fixed values and mesh
    level, and linear stability computed on the steady side."""
    me = _study_extra(store_path) if store_path and Path(store_path).is_dir() else None
    if not me or me.get("model", {}).get("kind") != "cylinder":
        return []
    out = []
    for path in list_stores(root):
        other = _study_extra(path)
        if not other or Path(path).resolve() == Path(store_path).resolve():
            continue
        by_mode = {g.get("model", {}).get("mode"): g for g in (me, other)}
        if set(by_mode) != {"steady", "unsteady"} or not by_mode["steady"]["model"].get("stability"):
            continue
        def box(g):
            return {p["name"]: p["dist"] for p in g["space"]["params"]}
        if (box(me) == box(other) and me.get("fixed") == other.get("fixed")
                and me["model"].get("level") == other["model"].get("level")):
            out.append(path)
    return out


def regime_mask(ds: Dataset, mode: str) -> np.ndarray:
    """Rows of a paired campaign that describe the flow of that regime.

    Steady: linearly stable points only (above onset the Newton solution is not what is observed).  Unsteady:
    drop runs whose lift amplitude was still changing by more than 5 % (shedding not yet saturated).
    """
    mask = ds.valid().copy()
    name, keep = (("lambda1_re", lambda v: v < 0.0) if mode == "steady"
                  else ("cl_growth", lambda v: np.abs(v - 1.0) <= 0.05))
    if name in ds.scalar_names:
        v = np.asarray(ds.scalars[:, ds.scalar_names.index(name)], float)
        with np.errstate(invalid="ignore"):
            mask &= keep(v)
    return mask


@dataclass
class WorkbenchFits:
    scalars: dict[str, ba.ScalarFitResult] = field(default_factory=dict)
    fields: dict[str, ba.FieldFitResult] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)


# scalars that decide or filter the regime in a pair: used there, not offered as quantities of interest
_PAIR_DIAGNOSTICS = ("lambda1_re", "lambda1_im", "St_lin", "stable", "cl_growth")


def fit_workbench(ds: Dataset, model_cfg: dict[str, Any] | None, rank: int = 10, emit=None,
                  exclude: tuple[str, ...] = ()) -> WorkbenchFits:
    """One GP per scalar and one POD+GP per field; an output that cannot be fitted is listed in ``skipped``."""
    out = WorkbenchFits()
    todo = ([("scalar", n) for n in ds.scalar_names if n not in exclude]
            + [("field", n) for n in ds.field_specs])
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


@dataclass
class PairContext:
    """How the regimes of a pair map onto surrogate sets in the Workbench.

    A *key* names a regime in the UI and in ``Workbench`` look-ups: the member's mode (``steady`` / ``unsteady``) when
    the modes of the members are all different, else the member id.  ``keys[0]`` is the base member's regime.
    """

    keys: list[str]
    member: dict[str, str]          # key -> member id
    modes: dict[str, str]           # member id -> mode
    base: str                       # member id that carries the classifier
    positive: str                   # key chosen where the classifier predicts shedding (lambda1_re > 0)
    scalar: str = "lambda1_re"

    @property
    def base_key(self) -> str:
        return self.keys[0]

    @classmethod
    def from_spec(cls, spec: bp.PairSpec) -> PairContext:
        modes = {m.id: m.mode for m in spec.members}
        unique = len(set(modes.values())) == len(modes)
        key = {mid: (modes[mid] if unique else mid) for mid in modes}
        order = [spec.base.id] + [m.id for m in spec.members if m.id != spec.base.id]
        label = spec.classifier.get("positive_means", "shed")
        if label not in spec.regimes:
            raise bp.PairError(f"classifier positive_means {label!r} is not one of the regimes {list(spec.regimes)}")
        return cls(keys=[key[m] for m in order], member={key[m]: m for m in order}, modes=modes, base=spec.base.id,
                   positive=key[spec.regimes[label]], scalar=spec.classifier["scalar"])

    @classmethod
    def legacy(cls) -> PairContext:
        """Two stores paired by :func:`compatible_partners`: member ids are the modes."""
        return cls(keys=["steady", "unsteady"], member={"steady": "steady", "unsteady": "unsteady"},
                   modes={"steady": "steady", "unsteady": "unsteady"}, base="steady", positive="unsteady")


@dataclass
class PairInputs:
    """Everything the Workbench needs to fit and show a pair (datasets by member id)."""

    ctx: PairContext
    datasets: dict[str, Dataset]
    model_cfgs: dict[str, dict | None]
    fixed: dict[str, float]
    spec: bp.PairSpec | None = None


def load_pair_inputs(pair_dir: str) -> PairInputs:
    """Datasets and model configs of every member of a ``pair.json`` pair.

    Raises ``ValueError`` (message for the user) when an invariant is broken or a member has no runs yet.
    """
    spec = bp.load_pair(pair_dir)
    check = bp.check_members(pair_dir, spec)
    if not check.ok:
        raise ValueError("; ".join(check.errors))
    data, cfgs = {}, {}
    for m in spec.members:
        path = bp.store_path(pair_dir, m)
        store = DatasetStore(path)
        if not store.exists() or store.n_rows == 0:
            raise ValueError(f"member {m.id!r} has no runs yet: run or resume the pair in tab 3 first")
        data[m.id], _ = bs.load_store(str(path))
        cfgs[m.id] = study_context(str(path), None)[0]
    return PairInputs(PairContext.from_spec(spec), data, cfgs, dict(spec.invariants["fixed"]), spec)


def legacy_inputs(ds: Dataset, model_cfg: dict | None, fixed: dict, partner_path: str) -> PairInputs:
    """A loaded campaign plus its :func:`compatible_partners` store, as pair inputs (ids are the modes)."""
    other, _ = bs.load_store(partner_path)
    other_cfg = study_context(partner_path, None)[0]
    data, cfgs = {}, {}
    for d, cfg in ((ds, model_cfg), (other, other_cfg)):
        data[cfg["mode"]], cfgs[cfg["mode"]] = d, cfg
    return PairInputs(PairContext.legacy(), data, cfgs, dict(fixed or {}))


@dataclass
class PairFits:
    classifier: ba.ScalarFitResult
    steady: WorkbenchFits
    unsteady: WorkbenchFits


@dataclass
class MemberFits:
    """Classifier plus one surrogate set per member of a regime pair (keyed by member id)."""

    classifier: ba.ScalarFitResult
    members: dict[str, WorkbenchFits]


def fit_members(datasets: dict[str, Dataset], modes: dict[str, str], model_cfgs: dict[str, dict | None],
                classifier_member: str, scalar: str = "lambda1_re", rank: int = 10, emit=None) -> MemberFits:
    """Regime classifier on ``scalar`` of ``classifier_member`` plus one surrogate set per member.

    ``modes`` maps member id to ``"steady"`` / ``"unsteady"``: it selects which rows describe that member's regime
    (:func:`regime_mask`).  Progress names are prefixed with the member id.
    """
    classifier = ba.fit_scalar_surrogate(datasets[classifier_member], {"outputs": [scalar], "n_restarts": 3})
    fits = {}
    for mid, ds in datasets.items():
        mask = regime_mask(ds, modes[mid])
        if mask.sum() < 6:
            raise ValueError(f"only {int(mask.sum())} usable {mid} runs (need at least 6)")

        def tagged(msg, mid=mid):
            emit({**msg, "name": f"{mid}: {msg['name']}"})
        fits[mid] = fit_workbench(ds.subset(mask), model_cfgs.get(mid), rank, tagged if emit else None,
                                  exclude=_PAIR_DIAGNOSTICS)
    return MemberFits(classifier, fits)


def fit_pair(steady: Dataset, unsteady: Dataset, model_cfgs: dict[str, dict], rank: int = 10, emit=None) -> PairFits:
    """Two-member case of :func:`fit_members` (ids ``steady`` and ``unsteady``), kept for Tab 7."""
    out = fit_members({"steady": steady, "unsteady": unsteady}, {"steady": "steady", "unsteady": "unsteady"},
                      model_cfgs, "steady", "lambda1_re", rank, emit)
    return PairFits(out.classifier, out.members["steady"], out.members["unsteady"])


def _run_fit_workbench_job(payload: dict[str, Any], emit):  # pragma: no cover - child process
    if "members" in payload:
        return fit_members(payload["members"], payload["modes"], payload["model_cfgs"], payload["classifier_member"],
                           payload["scalar"], payload["rank"], emit)
    if "unsteady" in payload:
        return fit_pair(payload["steady"], payload["unsteady"], payload["model_cfgs"], payload["rank"], emit)
    return fit_workbench(payload["dataset"], payload["model_cfg"], payload["rank"], emit)


class FitWorkbenchJob(ProcessJob):
    """Surrogates of one campaign, of a steady/unsteady pair (:meth:`pair`) or of a member list (:meth:`members`)."""

    def __init__(self, ds: Dataset | None, model_cfg: dict[str, Any] | None, rank: int,
                 payload: dict[str, Any] | None = None) -> None:
        super().__init__("ufe_gui.backend_workbench._run_fit_workbench_job",
                         payload or {"dataset": ds, "model_cfg": model_cfg, "rank": int(rank)})

    @classmethod
    def pair(cls, steady: Dataset, unsteady: Dataset, model_cfgs: dict[str, dict], rank: int) -> FitWorkbenchJob:
        return cls(None, None, rank, {"steady": steady, "unsteady": unsteady, "model_cfgs": model_cfgs,
                                      "rank": int(rank)})

    @classmethod
    def members(cls, datasets: dict[str, Dataset], modes: dict[str, str], model_cfgs: dict[str, dict | None],
                classifier_member: str, rank: int, scalar: str = "lambda1_re") -> FitWorkbenchJob:
        return cls(None, None, rank, {"members": datasets, "modes": modes, "model_cfgs": model_cfgs,
                                      "classifier_member": classifier_member, "scalar": scalar, "rank": int(rank)})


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
                 fixed: dict[str, float] | None = None, mask: np.ndarray | None = None) -> None:
        """``mask`` restricts the runs used as references (nearest run, colour scales) to the training rows."""
        self.ds, self.fits, self.space = ds, fits, ds.space
        self.model_cfg, self.fixed = model_cfg, dict(fixed or {})
        self.rows = np.flatnonzero(ds.valid() if mask is None else ds.valid() & mask)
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


class RegimeClassifier:
    """Linear-stability GP: ``lambda1_re > 0`` means the flow sheds."""

    def __init__(self, fit: ba.ScalarFitResult, bench: Workbench) -> None:
        self.fit, self.bench = fit, bench
        self.q2 = float(fit.cv_metrics["lambda1_re"]["q2"])

    def predict(self, theta) -> tuple[float, float, float]:
        """``(mean, std, P(unsteady))`` at a design point."""
        mu, sd = self.fit.surrogate.predict(self.bench.unit(theta)[None], return_std=True)
        mu, sd = float(np.ravel(mu)[0]), float(np.ravel(sd)[0])
        return mu, sd, 0.5 * (1.0 + math.erf(mu / max(sd, 1e-12) / math.sqrt(2.0)))

    def critical_re(self, theta) -> float | None:
        """Re at onset for this design, varying ``Ubar`` over its range; ``None`` if there is no crossing."""
        names = list(self.bench.space.names)
        if "Ubar" not in names:
            return None
        j = names.index("Ubar")
        x = np.linspace(*self.bench.bounds[j], 201)
        th = np.repeat(np.asarray(theta, float)[None], len(x), axis=0)
        th[:, j] = x
        U = np.clip(np.asarray(self.bench.space.to_unit(th), float), 0.0, 1.0)
        mu = np.ravel(self.fit.surrogate.predict(U))
        k = np.flatnonzero((mu[:-1] <= 0.0) & (mu[1:] > 0.0))
        if len(k) == 0:
            return None
        i = int(k[0])
        th[i, j] = x[i] - mu[i] * (x[i + 1] - x[i]) / (mu[i + 1] - mu[i])
        return self.bench.reynolds(th[i])

    def plane(self, ix: int, iy: int, theta, n: int = 40) -> np.ndarray:
        proxy = replace_fits(self.bench, {"lambda1_re": self.fit})
        return proxy.qoi_plane("lambda1_re", ix, iy, theta, n)


def replace_fits(bench: Workbench, scalars: dict) -> Workbench:
    """Shallow view of ``bench`` with other scalar surrogates (same space and bounds)."""
    other = object.__new__(Workbench)
    other.__dict__.update(bench.__dict__)
    other.fits = replace(bench.fits, scalars=scalars)
    return other


def share_colour_limits(a: Workbench, b: Workbench) -> None:
    """Same colour scale for a quantity and its counterpart, so a regime flip does not rescale the picture."""
    for name, view in list(a.views.items()):
        other = counterpart(name, b.views)
        if other is None:
            continue
        lo, hi = min(view.lo, b.views[other].lo), max(view.hi, b.views[other].hi)
        a.views[name] = replace(view, lo=lo, hi=hi)
        b.views[other] = replace(b.views[other], lo=lo, hi=hi)


def share_all_colour_limits(benches: dict, keys: list[str]) -> None:
    """Common colour scales for the base regime (``keys[0]``) and every other one.

    Two passes: with three or more regimes the first partner only sees the union once the last one is merged.
    """
    for _ in range(2):
        for k in keys[1:]:
            share_colour_limits(benches[keys[0]], benches[k])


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

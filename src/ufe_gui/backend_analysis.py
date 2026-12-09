"""Qt-free backend for Tab 4 (Surrogates and sensitivity): GP/PCE, FieldSurrogate, CV, slices, sensitivity, JSON I/O."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import Delaunay
from uqkit.core import Dataset, DatasetStore, Normal, ParamSpace, config_hash
from uqkit.design import morris_effects
from uqkit.reduce import FieldPCA
from uqkit.sensitivity import field_sobol, hsic, morris, pce_sobol, sobol
from uqkit.surrogate import FieldSurrogate, GaussianProcess, PolynomialChaos
from uqkit.validation import CVResult, kfold, loo

from ufe_gui import backend_study as bs
from ufe_gui.backend import FieldView, ProcessJob

__all__ = [
    "ANALYSIS_FORMAT",
    "FieldFitResult",
    "FitFieldJob",
    "FitScalarJob",
    "ScalarFitResult",
    "SensitivityJob",
    "default_pce_basis",
    "field_cv_q2",
    "field_sobol_views",
    "field_views_from_prediction",
    "fit_field_surrogate",
    "fit_scalar_surrogate",
    "load_and_verify_analysis",
    "mesh_for_field_spec",
    "predict_field_at_point",
    "predict_point_and_slices",
    "q2_traffic_light",
    "run_field_sobol",
    "run_hsic",
    "run_morris",
    "run_pce_sobol",
    "run_sobol_gp",
    "save_analysis",
    "split_dataset_by_regime",
]

ANALYSIS_FORMAT = "ufe_gui.analysis/1"


def q2_traffic_light(q2_val: float) -> str:
    """Return theme colour key: ``ok`` (>= 0.95), ``warn`` (0.80..0.95), ``bad`` (< 0.80 or NaN)."""
    if not np.isfinite(q2_val):
        return "bad"
    if q2_val >= 0.95:
        return "ok"
    if q2_val >= 0.80:
        return "warn"
    return "bad"


def default_pce_basis(space: ParamSpace) -> list[str]:
    """Per-parameter polynomial basis matching each marginal (Hermite for Normal, Legendre otherwise)."""
    return ["hermite" if isinstance(p.dist, Normal) else "legendre" for p in space.params]


def split_dataset_by_regime(ds: Dataset, column: str, threshold: float = 0.0) -> dict[str, Dataset]:
    """Split ``ds`` into two sub-datasets by a boolean/sign scalar column (only valid rows considered)."""
    if column not in ds.scalar_names:
        raise ValueError(f"regime column {column!r} not in dataset scalars {ds.scalar_names}")
    col_idx = ds.scalar_names.index(column)
    vals = ds.scalars[:, col_idx]
    ok = ds.valid() & np.isfinite(vals)
    if column in ("stable", "is_shedding"):
        thr = 0.5
        mask_hi = ok & (vals >= thr)
        mask_lo = ok & (vals < thr)
        if column == "stable":
            return {"stable": ds.subset(mask_hi), "unstable": ds.subset(mask_lo)}
        return {"shedding": ds.subset(mask_hi), "non_shedding": ds.subset(mask_lo)}
    mask_lo = ok & (vals <= threshold)
    mask_hi = ok & (vals > threshold)
    return {
        f"{column} <= {threshold:g}": ds.subset(mask_lo),
        f"{column} > {threshold:g}": ds.subset(mask_hi),
    }


def _valid_scalar_matrix(ds: Dataset, outputs: list[str]) -> tuple[np.ndarray, np.ndarray, int, int, dict[str, int]]:
    idx = [ds.scalar_names.index(o) for o in outputs]
    ok = ds.valid()
    Y_all = np.asarray(ds.scalars[:, idx], dtype=float)
    ok = ok & np.all(np.isfinite(Y_all), axis=1)
    n_total = int(ds.n)
    n_used = int(ok.sum())
    if n_used < 4:
        raise ValueError(f"only {n_used} valid rows out of {n_total} (need at least 4)")
    return np.asarray(ds.U[ok], dtype=float), Y_all[ok], n_used, n_total, ds.failures()


class _ScalarFactory:
    """Picklable zero-argument surrogate factory (required for FieldSurrogate across spawned ProcessJobs)."""

    def __init__(self, cfg: dict[str, Any], space_cfg: dict[str, Any]) -> None:
        self.cfg = dict(cfg)
        self.space_cfg = dict(space_cfg)

    def __call__(self):
        cfg = self.cfg
        kind = str(cfg.get("kind", "gp")).lower()
        if kind == "gp":
            kernel = str(cfg.get("kernel", "matern52"))
            nv = cfg.get("noise_variance", 0.0)
            noise_var: float | str = "learn" if str(nv) == "learn" else float(nv)
            return GaussianProcess(
                kernel=kernel,
                noise_variance=noise_var,
                shared_kernel=bool(cfg.get("shared_kernel", False)),
                n_restarts=int(cfg.get("n_restarts", 3)),
                seed=int(cfg.get("seed", 0)),
            )
        if kind == "pce":
            space = ParamSpace.from_config(self.space_cfg)
            return PolynomialChaos(
                degree=int(cfg.get("degree", 4)),
                basis=cfg.get("basis") or default_pce_basis(space),
                q=float(cfg.get("q", 1.0)),
                method=str(cfg.get("method", "ls")),
            )
        raise ValueError(f"unknown scalar surrogate kind {kind!r}")


def _make_scalar_factory(cfg: dict[str, Any], space: ParamSpace) -> _ScalarFactory:
    kind = str(cfg.get("kind", "gp")).lower()
    if kind not in ("gp", "pce"):
        raise ValueError(f"unknown scalar surrogate kind {kind!r}")
    return _ScalarFactory(cfg, space.to_config())


# ---------------------------------------------------------------------------------------------------------------------
# Scalar surrogates
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class ScalarFitResult:
    surrogate: Any
    config: dict[str, Any]
    config_hash: str
    outputs: list[str]
    space_config: dict[str, Any]
    n_used: int
    n_total: int
    n_dropped: int
    failures: dict[str, int]
    cv_metrics: dict[str, dict[str, Any]]
    cv_parity: dict[str, dict[str, np.ndarray]]
    U_train: np.ndarray
    Y_train: np.ndarray
    wall: float
    regime_label: str = "all"
    warnings: list[str] = field(default_factory=list)

    @property
    def space(self) -> ParamSpace:
        return ParamSpace.from_config(self.space_config)


def fit_scalar_surrogate(ds: Dataset, cfg: dict[str, Any], regime_label: str = "all") -> ScalarFitResult:
    """Fit a GP or PCE scalar surrogate on valid rows of ``ds`` and run k-fold or LOO CV on the same model."""
    t0 = time.perf_counter()
    outputs = list(cfg.get("outputs") or ds.scalar_names)
    if not outputs:
        raise ValueError("no scalar outputs selected")
    U, Y, n_used, n_total, failures = _valid_scalar_matrix(ds, outputs)
    factory = _make_scalar_factory(cfg, ds.space)

    warn_msgs: list[str] = []
    if str(cfg.get("kind", "gp")).lower() == "gp" and bool(cfg.get("shared_kernel", False)) and len(outputs) > 1:
        stds = np.std(Y, axis=0)
        pos = stds[stds > 0]
        if len(pos) > 1:
            ratio = float(pos.max() / pos.min())
            if ratio > 10.0:
                warn_msgs.append(
                    f"shared_kernel=True pools one amplitude across outputs whose scales differ by {ratio:.1f}x; "
                    "smaller outputs will have inflated predictive std (use shared_kernel=False)"
                )

    cv_method = str(cfg.get("cv_method", "kfold")).lower()
    k = int(cfg.get("k", 5))
    cv_seed = int(cfg.get("cv_seed", 0))

    # Cross-validate the exact same multi-output model that is fitted below
    if cv_method == "loo":
        cv = loo(factory, U, Y)
    else:
        cv = kfold(factory, U, Y, k=min(k, n_used), seed=cv_seed)

    cv_metrics: dict[str, dict[str, Any]] = {}
    cv_parity: dict[str, dict[str, np.ndarray]] = {}
    for j, name in enumerate(outputs):
        sub_std = None if cv.y_std is None else cv.y_std[:, [j]]
        sub_cv = CVResult(cv.y_true[:, [j]], cv.y_pred[:, [j]], sub_std, cv.index, cv.fold)
        met = sub_cv.metrics()
        q2_v = float(met["q2"])
        nrmse_v = float(met["nrmse"])
        cov_v = float(met.get("coverage", float("nan")))
        cv_metrics[name] = {
            "q2": q2_v,
            "nrmse": nrmse_v,
            "coverage": cov_v,
            "light": q2_traffic_light(q2_v),
        }
        cv_parity[name] = {
            "y_true": np.asarray(cv.y_true[:, j], dtype=float),
            "y_pred": np.asarray(cv.y_pred[:, j], dtype=float),
            "y_std": (np.asarray(cv.y_std[:, j], dtype=float)
                      if cv.y_std is not None else np.full(n_used, np.nan)),
            "fold": np.asarray(cv.fold, dtype=int),
        }

    surr = factory()
    surr.fit(U, Y)
    chash = config_hash({"cfg": cfg, "space": ds.space.to_config(), "outputs": outputs, "regime": regime_label})[:16]
    return ScalarFitResult(
        surrogate=surr,
        config=dict(cfg),
        config_hash=chash,
        outputs=outputs,
        space_config=ds.space.to_config(),
        n_used=n_used,
        n_total=n_total,
        n_dropped=n_total - n_used,
        failures=failures,
        cv_metrics=cv_metrics,
        cv_parity=cv_parity,
        U_train=U,
        Y_train=Y,
        wall=float(time.perf_counter() - t0),
        regime_label=regime_label,
        warnings=warn_msgs,
    )


def _run_fit_scalar_job(payload: dict[str, Any], emit) -> ScalarFitResult:  # pragma: no cover - child process
    ds = payload["dataset"] if "dataset" in payload else DatasetStore(Path(payload["store_path"])).load(mmap=False)
    emit({"stage": "setup", "regime": payload.get("regime_label", "all")})
    res = fit_scalar_surrogate(ds, payload["config"], regime_label=payload.get("regime_label", "all"))
    emit({"stage": "done"})
    return res


class FitScalarJob(ProcessJob):
    """Fit a scalar surrogate + CV in a spawned child process."""

    def __init__(self, ds: Dataset, cfg: dict[str, Any], regime_label: str = "all") -> None:
        super().__init__(
            "ufe_gui.backend_analysis._run_fit_scalar_job",
            {"dataset": ds, "config": dict(cfg), "regime_label": regime_label},
        )


def predict_point_and_slices(
    fit: ScalarFitResult,
    theta_point: np.ndarray,
    *,
    output_index: int = 0,
    n_grid: int = 50,
    band: float = 0.25,
) -> dict[str, Any]:
    """Fast in-process prediction at ``theta_point`` plus 1-D cuts along every input dimension."""
    space = fit.space
    th = np.asarray(theta_point, dtype=float).ravel()
    u0 = np.clip(np.asarray(space.to_unit(th), dtype=float).ravel(), 0.0, 1.0)
    surr = fit.surrogate
    is_gp = isinstance(surr, GaussianProcess)

    if is_gp:
        pt_mu, pt_sd = surr.predict(u0[None, :], return_std=True)
        pt_mu = np.asarray(pt_mu, dtype=float).ravel()
        pt_sd = np.asarray(pt_sd, dtype=float).ravel()
    else:
        pt_mu = np.asarray(surr.predict(u0[None, :]), dtype=float).ravel()
        pt_sd = np.full_like(pt_mu, np.nan)

    d = space.d
    grid_u = np.linspace(0.0, 1.0, int(n_grid))
    slices: list[dict[str, Any]] = []
    U_tr = fit.U_train
    y_tr = fit.Y_train[:, output_index]
    th_tr = space.from_unit(U_tr)

    for j in range(d):
        U_cut = np.repeat(u0[None, :], len(grid_u), axis=0)
        U_cut[:, j] = grid_u
        th_cut = space.from_unit(U_cut)[:, j]
        if is_gp:
            mu, sd = surr.predict(U_cut, return_std=True)
            mu_j = np.asarray(mu, dtype=float)[:, output_index]
            sd_j = np.asarray(sd, dtype=float)[:, output_index]
        else:
            mu_j = np.asarray(surr.predict(U_cut), dtype=float)[:, output_index]
            sd_j = np.full(len(grid_u), np.nan)

        if d > 1:
            other = [k for k in range(d) if k != j]
            dist = np.max(np.abs(U_tr[:, other] - u0[other]), axis=1)
            near = dist <= band
        else:
            near = np.ones(len(U_tr), dtype=bool)
        slices.append({
            "name": space.names[j],
            "x": th_cut,
            "mean": mu_j,
            "std": sd_j,
            "x_current": float(th[j]),
            "x_train": th_tr[near, j],
            "y_train": y_tr[near],
        })

    return {
        "point_mean": {nm: float(pt_mu[i]) for i, nm in enumerate(fit.outputs)},
        "point_std": {nm: float(pt_sd[i]) for i, nm in enumerate(fit.outputs)},
        "slices": slices,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Field surrogates
# ---------------------------------------------------------------------------------------------------------------------
def field_cv_q2(
    U: np.ndarray,
    X: np.ndarray,
    spec,
    gp_factory,
    *,
    rank: int | None = None,
    energy: float | None = None,
    k: int = 5,
    seed: int = 0,
) -> dict[str, float]:
    """k-fold CV field Q^2 against the training-fold mean-field baseline in the spec's W-norm."""
    rng = np.random.default_rng(int(seed))
    n = len(U)
    k_eff = min(int(k), n)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k_eff)
    err2, base2 = 0.0, 0.0
    max_r = max(1, n - int(np.ceil(n / k_eff)) - 1)
    r_eff = None if rank is None else min(int(rank), max_r)
    for f in folds:
        tr = np.setdiff1d(idx, f)
        fs = FieldSurrogate(FieldPCA(center=True), gp_factory, rank=r_eff, energy=energy).fit(U[tr], X[tr], spec)
        pred = fs.predict_field(U[f])
        mean_f = X[tr].mean(axis=0, keepdims=True)
        err2 += float(np.sum(np.maximum(spec.inner(X[f] - pred, X[f] - pred), 0.0)))
        base2 += float(np.sum(np.maximum(spec.inner(X[f] - mean_f, X[f] - mean_f), 0.0)))
    pca = FieldPCA(center=True).fit(X, spec, rank=r_eff, energy=energy)
    rep = pca.reconstruction_error(X)
    raw_norm2 = float(np.sum(np.maximum(spec.inner(X, X), 0.0)))
    return {
        "cv_q2": float(1.0 - err2 / max(base2, 1e-300)),
        "cv_rel_w_err": float(np.sqrt(err2 / max(raw_norm2, 1e-300))),
        "pod_tail_rel": float(rep.tail_bound_relative),
        "rank": int(pca.rank),
    }


def mesh_for_field_spec(spec, model_cfg: dict[str, Any] | None = None) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return ``(points, cells)`` for plotting a field described by ``spec``."""
    if model_cfg and model_cfg.get("kind", "cylinder") == "cylinder":
        level = str(model_cfg.get("level", "level0"))
        pts, cells = bs.template_mesh_for_level(level)
        if len(pts) == spec.n_nodes:
            return pts, cells
    # Fallback: try level0 template mesh if node count matches, else Delaunay on spec.coords
    try:
        pts, cells = bs.template_mesh_for_level("level0")
        if len(pts) == spec.n_nodes:
            return pts, cells
    except Exception:  # noqa: BLE001
        pass
    if spec.coords is not None and spec.coords.ndim == 2 and spec.coords.shape[1] == 2:
        pts = np.asarray(spec.coords, dtype=float)
        tri = Delaunay(pts)
        return pts, np.asarray(tri.simplices, dtype=int)
    return None, None


@dataclass
class FieldFitResult:
    surrogate: FieldSurrogate
    config: dict[str, Any]
    config_hash: str
    field_name: str
    space_config: dict[str, Any]
    n_used: int
    n_total: int
    n_dropped: int
    failures: dict[str, int]
    rank: int
    energy_curve: np.ndarray
    cv_metrics: dict[str, float]
    error_budget: dict[str, float]
    wall: float
    points: np.ndarray | None = None
    cells: np.ndarray | None = None

    @property
    def space(self) -> ParamSpace:
        return ParamSpace.from_config(self.space_config)


def fit_field_surrogate(
    ds: Dataset,
    cfg: dict[str, Any],
    model_cfg: dict[str, Any] | None = None,
) -> FieldFitResult:
    """Fit a POD + GP :class:`FieldSurrogate` on valid rows of ``ds`` with W-norm k-fold CV."""
    t0 = time.perf_counter()
    fname = str(cfg["field_name"])
    if fname not in ds.field_specs:
        raise ValueError(f"field {fname!r} not in dataset fields {list(ds.field_specs)}")
    spec = ds.field_specs[fname]
    ok = ds.valid()
    X_all = np.asarray(ds.fields[fname], dtype=float)
    ok = ok & np.all(np.isfinite(X_all.reshape(len(X_all), -1)), axis=1)
    n_total = int(ds.n)
    n_used = int(ok.sum())
    if n_used < 6:
        raise ValueError(f"only {n_used} valid rows for field {fname!r} (need at least 6)")

    U = np.asarray(ds.U[ok], dtype=float)
    X = X_all[ok]
    rank = cfg.get("rank")
    energy = cfg.get("energy")
    if rank is None and energy is None:
        rank = min(6, n_used - 2)
    gp_cfg = {
        "kind": "gp",
        "kernel": cfg.get("kernel", "matern52"),
        "noise_variance": cfg.get("noise_variance", 0.0),
        "shared_kernel": bool(cfg.get("shared_kernel", False)),
        "n_restarts": int(cfg.get("n_restarts", 2)),
        "seed": int(cfg.get("seed", 0)),
    }
    gp_factory = _make_scalar_factory(gp_cfg, ds.space)

    cv = field_cv_q2(
        U, X, spec, gp_factory,
        rank=None if rank is None else int(rank),
        energy=None if energy is None else float(energy),
        k=int(cfg.get("k", 5)),
        seed=int(cfg.get("cv_seed", 0)),
    )
    fs = FieldSurrogate(
        FieldPCA(center=True),
        gp_factory,
        rank=None if rank is None else int(rank),
        energy=None if energy is None else float(energy),
    ).fit(U, X, spec)

    budget_full = fs.error_budget(U, X)
    budget = {
        k: float(budget_full[k])
        for k in ("truncation", "regression", "total", "relative_truncation", "relative_regression", "relative_total")
    }
    energy_curve = np.asarray(fs.reducer.cumulative_energy, dtype=float)
    pts, cells = mesh_for_field_spec(spec, model_cfg)
    chash = config_hash({"cfg": cfg, "space": ds.space.to_config(), "field": fname})[:16]
    return FieldFitResult(
        surrogate=fs,
        config=dict(cfg),
        config_hash=chash,
        field_name=fname,
        space_config=ds.space.to_config(),
        n_used=n_used,
        n_total=n_total,
        n_dropped=n_total - n_used,
        failures=ds.failures(),
        rank=int(fs.r_),
        energy_curve=energy_curve,
        cv_metrics=cv,
        error_budget=budget,
        wall=float(time.perf_counter() - t0),
        points=pts,
        cells=cells,
    )


def _run_fit_field_job(payload: dict[str, Any], emit) -> FieldFitResult:  # pragma: no cover - child process
    emit({"stage": "setup", "field": payload["config"]["field_name"]})
    res = fit_field_surrogate(payload["dataset"], payload["config"], payload.get("model_cfg"))
    emit({"stage": "done"})
    return res


class FitFieldJob(ProcessJob):
    """Fit a FieldSurrogate + W-norm CV in a spawned child process."""

    def __init__(self, ds: Dataset, cfg: dict[str, Any], model_cfg: dict[str, Any] | None = None) -> None:
        super().__init__(
            "ufe_gui.backend_analysis._run_fit_field_job",
            {"dataset": ds, "config": dict(cfg), "model_cfg": model_cfg},
        )


def predict_field_at_point(fit: FieldFitResult, theta_point: np.ndarray) -> dict[str, Any]:
    """Predict field mean and std at ``theta_point``."""
    u = np.clip(np.asarray(fit.space.to_unit(np.asarray(theta_point, dtype=float).ravel()), dtype=float), 0.0, 1.0)
    mean, std = fit.surrogate.predict_field(u[None, :], return_std=True)
    return {"mean": np.asarray(mean[0], dtype=float), "std": np.asarray(std[0], dtype=float)}


def field_views_from_prediction(field_name: str, mean: np.ndarray, std: np.ndarray, spec) -> dict[str, FieldView]:
    """Convert a predicted field ``mean, std`` (shape ``(n_nodes, n_comp)`` or ``(nt, n_nodes, n_comp)``)
    into plottable :class:`~ufe_gui.backend.FieldView` objects."""
    views: dict[str, FieldView] = {}
    is_sym = any(k in field_name for k in ("omega", "p"))
    cmap = "RdBu_r" if "omega" in field_name else ("coolwarm" if field_name.startswith("p") else "viridis")

    if mean.ndim == 3:  # time/cycle field: (nt, n_nodes, n_comp)
        nt = mean.shape[0]
        labs = (tuple(f"phase {t:.3f}" for t in spec.t) if spec.t is not None
                else tuple(f"frame {k}" for k in range(nt)))
        if mean.shape[2] == 2:
            val = np.hypot(mean[:, :, 0], mean[:, :, 1])
            sval = np.hypot(std[:, :, 0], std[:, :, 1])
            views[f"{field_name} |·| (pred)"] = FieldView(f"{field_name} |·| (pred)", val, "viridis", False, labs)
        else:
            val = mean[:, :, 0]
            sval = std[:, :, 0]
            views[f"{field_name} (pred)"] = FieldView(f"{field_name} (pred)", val, cmap, is_sym, labs)
        views[f"{field_name} std"] = FieldView(f"{field_name} std", sval, "magma", False, labs)
    else:  # static field: (n_nodes, n_comp)
        if mean.shape[1] == 2:
            val = np.hypot(mean[:, 0], mean[:, 1])
            sval = np.hypot(std[:, 0], std[:, 1])
            views[f"{field_name} |·| (pred)"] = FieldView(f"{field_name} |·| (pred)", val, "viridis", False,
                                                          vector=mean)
        else:
            val = mean[:, 0]
            sval = std[:, 0]
            views[f"{field_name} (pred)"] = FieldView(f"{field_name} (pred)", val, cmap, is_sym)
        views[f"{field_name} std"] = FieldView(f"{field_name} std", sval, "magma", False)
    return views


# ---------------------------------------------------------------------------------------------------------------------
# Sensitivity analysis (Sobol on GP, PCE Sobol, HSIC, Morris, Field Sobol)
# ---------------------------------------------------------------------------------------------------------------------
def run_sobol_gp(
    fit: ScalarFitResult,
    *,
    N: int = 4096,
    n_boot: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    names = list(fit.space.names)
    r = sobol(fit.surrogate, None, int(N), np.random.default_rng(int(seed)), n_boot=int(n_boot), names=names)
    S1 = np.atleast_2d(np.asarray(r.S1, dtype=float).T).T  # (d, m)
    ST = np.atleast_2d(np.asarray(r.ST, dtype=float).T).T
    if S1.ndim == 1:
        S1, ST = S1[:, None], ST[:, None]
    out: dict[str, Any] = {
        "method": "sobol_gp",
        "names": names,
        "outputs": list(fit.outputs),
        "N": int(N),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "S1": S1,
        "ST": ST,
        "S1_ci": np.asarray(r.S1_ci, dtype=float) if r.S1_ci is not None else None,
        "ST_ci": np.asarray(r.ST_ci, dtype=float) if r.ST_ci is not None else None,
        "n_used": fit.n_used,
        "n_total": fit.n_total,
        "n_dropped": fit.n_dropped,
        "failures": dict(fit.failures),
        "wall": float(time.perf_counter() - t0),
    }
    return out


def run_pce_sobol(
    ds: Dataset,
    outputs: list[str],
    *,
    degree: int = 5,
    basis: list[str] | str | None = None,
    q: float = 1.0,
    method: str = "ls",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    U, Y, n_used, n_total, failures = _valid_scalar_matrix(ds, outputs)
    names = list(ds.space.names)
    b = basis or default_pce_basis(ds.space)
    S1_cols, ST_cols = [], []
    for j in range(len(outputs)):
        r = pce_sobol(U, Y[:, j], degree=int(degree), basis=b, names=names, q=float(q), method=str(method))
        S1_cols.append(np.asarray(r.S1, dtype=float).ravel())
        ST_cols.append(np.asarray(r.ST, dtype=float).ravel())
    return {
        "method": "pce_sobol",
        "names": names,
        "outputs": list(outputs),
        "degree": int(degree),
        "S1": np.column_stack(S1_cols),
        "ST": np.column_stack(ST_cols),
        "S1_ci": None,
        "ST_ci": None,
        "n_used": n_used,
        "n_total": n_total,
        "n_dropped": n_total - n_used,
        "failures": failures,
        "wall": float(time.perf_counter() - t0),
    }


def run_hsic(ds: Dataset, outputs: list[str], *, n_perm: int = 200, seed: int = 0) -> dict[str, Any]:
    t0 = time.perf_counter()
    U, Y, n_used, n_total, failures = _valid_scalar_matrix(ds, outputs)
    names = list(ds.space.names)
    r = hsic(U, Y, n_perm=int(n_perm), rng=np.random.default_rng(int(seed)), names=names)
    norm = np.asarray(r.normalised, dtype=float)
    pval = np.asarray(r.p_value, dtype=float)
    if norm.ndim == 1:
        norm, pval = norm[:, None], pval[:, None]
    return {
        "method": "hsic",
        "names": names,
        "outputs": list(outputs),
        "normalised": norm,
        "p_value": pval,
        "n_perm": int(n_perm),
        "seed": int(seed),
        "n_used": n_used,
        "n_total": n_total,
        "n_dropped": n_total - n_used,
        "failures": failures,
        "wall": float(time.perf_counter() - t0),
    }


def run_morris(
    fit: ScalarFitResult | None,
    ds: Dataset | None,
    outputs: list[str],
    *,
    r: int = 12,
    levels: int = 4,
    seed: int = 0,
    from_dataset: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if from_dataset:
        if ds is None:
            raise ValueError("dataset required for given-data Morris effects")
        idx = [ds.scalar_names.index(o) for o in outputs]
        Y = np.asarray(ds.scalars[:, idx], dtype=float)
        Y[~ds.valid()] = np.nan
        ee = morris_effects(np.asarray(ds.U, dtype=float), Y)["ee"]
        nan = np.isnan(ee)
        cnt = np.maximum((~nan).sum(0), 1)
        mu = np.where(nan, 0.0, ee).sum(0) / cnt
        mu_star = np.where(nan, 0.0, np.abs(ee)).sum(0) / cnt
        dev = np.where(nan, 0.0, (ee - mu) ** 2).sum(0)
        sigma = np.sqrt(dev / np.maximum(cnt - 1, 1))
        if mu_star.ndim == 1:
            mu, mu_star, sigma = mu[:, None], mu_star[:, None], sigma[:, None]
        return {
            "method": "morris_dataset",
            "names": list(ds.space.names),
            "outputs": list(outputs),
            "mu": mu,
            "mu_star": mu_star,
            "sigma": sigma,
            "n_used": int(ds.valid().sum()),
            "n_total": int(ds.n),
            "n_dropped": int(ds.n - ds.valid().sum()),
            "failures": ds.failures(),
            "wall": float(time.perf_counter() - t0),
        }

    if fit is None:
        raise ValueError("fitted scalar surrogate required for surrogate Morris screening")
    names = list(fit.space.names)
    res = morris(fit.surrogate, fit.space.d, int(r), np.random.default_rng(int(seed)),
                 levels=int(levels), n_boot=0, names=names)
    mu = np.asarray(res.mu, dtype=float)
    mu_star = np.asarray(res.mu_star, dtype=float)
    sigma = np.asarray(res.sigma, dtype=float)
    if mu_star.ndim == 1:
        mu, mu_star, sigma = mu[:, None], mu_star[:, None], sigma[:, None]
    return {
        "method": "morris_surrogate",
        "names": names,
        "outputs": list(fit.outputs),
        "mu": mu,
        "mu_star": mu_star,
        "sigma": sigma,
        "r": int(r),
        "levels": int(levels),
        "n_used": fit.n_used,
        "n_total": fit.n_total,
        "n_dropped": fit.n_dropped,
        "failures": dict(fit.failures),
        "wall": float(time.perf_counter() - t0),
    }


def run_field_sobol(fit: FieldFitResult, *, N: int = 1024, seed: int = 0) -> dict[str, Any]:
    t0 = time.perf_counter()
    names = list(fit.space.names)
    spec = fit.surrogate.spec
    r = field_sobol(
        fit.surrogate.predict_field,
        int(N),
        np.random.default_rng(int(seed)),
        spec=spec,
        d=fit.space.d,
        names=names,
        n_boot=0,
    )
    return {
        "method": "field_sobol",
        "field_name": fit.field_name,
        "names": names,
        "S1_agg": np.asarray(r.S1_agg, dtype=float),
        "ST_agg": np.asarray(r.ST_agg, dtype=float),
        "S1": np.asarray(r.S1, dtype=float),
        "ST": np.asarray(r.ST, dtype=float),
        "n_nodes": int(spec.n_nodes),
        "n_comp": int(spec.n_comp),
        "nt": spec.nt,
        "n_used": fit.n_used,
        "n_total": fit.n_total,
        "n_dropped": fit.n_dropped,
        "failures": dict(fit.failures),
        "wall": float(time.perf_counter() - t0),
    }


def field_sobol_views(fsob: dict[str, Any], index_kind: str = "ST") -> dict[str, FieldView]:
    """Build per-parameter :class:`FieldView` maps from a :func:`run_field_sobol` result."""
    arr = np.asarray(fsob[index_kind], dtype=float)  # (d, *sample_shape)
    views: dict[str, FieldView] = {}
    for i, nm in enumerate(fsob["names"]):
        a = arr[i]
        # Reduce component/time axes if needed for a scalar map on vertices
        if a.ndim == 3:      # (nt, n_nodes, n_comp) -> mean over time & comp
            vals = np.nanmean(a, axis=(0, 2))
        elif a.ndim == 2:    # (n_nodes, n_comp) -> mean over components
            vals = np.nanmean(a, axis=1)
        else:
            vals = a.ravel()
        agg = float(fsob[f"{index_kind}_agg"][i])
        lab = f"{fsob['field_name']} {index_kind}[{nm}] (agg={agg:.3f})"
        views[lab] = FieldView(lab, np.clip(vals, 0.0, 1.0), "viridis", False)
    return views


def _run_sensitivity_job(payload: dict[str, Any], emit) -> dict[str, Any]:  # pragma: no cover - child process
    method = payload["method"]
    emit({"stage": "setup", "method": method})
    if method == "sobol_gp":
        res = run_sobol_gp(payload["fit"], N=payload.get("N", 4096), n_boot=payload.get("n_boot", 200),
                           seed=payload.get("seed", 0))
    elif method == "pce_sobol":
        res = run_pce_sobol(payload["dataset"], payload["outputs"], degree=payload.get("degree", 5),
                            q=payload.get("q", 1.0), method=payload.get("pce_method", "ls"))
    elif method == "hsic":
        res = run_hsic(payload["dataset"], payload["outputs"], n_perm=payload.get("n_perm", 200),
                       seed=payload.get("seed", 0))
    elif method == "morris":
        res = run_morris(payload.get("fit"), payload.get("dataset"), payload["outputs"],
                         r=payload.get("r", 12), levels=payload.get("levels", 4),
                         seed=payload.get("seed", 0), from_dataset=bool(payload.get("from_dataset", False)))
    elif method == "field_sobol":
        res = run_field_sobol(payload["field_fit"], N=payload.get("N", 1024), seed=payload.get("seed", 0))
    else:
        raise ValueError(f"unknown sensitivity method {method!r}")
    emit({"stage": "done", "method": method})
    return res


class SensitivityJob(ProcessJob):
    """Run any sensitivity method in a spawned child process."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__("ufe_gui.backend_analysis._run_sensitivity_job", payload)


# ---------------------------------------------------------------------------------------------------------------------
# Reproducible JSON persistence (no pickles; refits and verifies CV metrics on load)
# ---------------------------------------------------------------------------------------------------------------------
def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def save_analysis(
    path: str,
    *,
    store_path: str | None,
    dataset_hash: str,
    scalar_fits: dict[str, ScalarFitResult] | None = None,
    field_fits: dict[str, FieldFitResult] | None = None,
    sensitivity: dict[str, Any] | None = None,
) -> str:
    """Save reproducible analysis config, CV metrics, and sensitivity results as JSON (no pickles)."""
    if not path.endswith(".json"):
        path += ".json"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    doc: dict[str, Any] = {
        "format": ANALYSIS_FORMAT,
        "store_path": store_path,
        "dataset_hash": dataset_hash,
        "scalar_fits": {},
        "field_fits": {},
        "sensitivity": {},
    }
    for key, sf in (scalar_fits or {}).items():
        doc["scalar_fits"][key] = {
            "config": sf.config,
            "config_hash": sf.config_hash,
            "outputs": sf.outputs,
            "regime_label": sf.regime_label,
            "n_used": sf.n_used,
            "n_total": sf.n_total,
            "n_dropped": sf.n_dropped,
            "failures": sf.failures,
            "cv_metrics": sf.cv_metrics,
        }
    for key, ff in (field_fits or {}).items():
        doc["field_fits"][key] = {
            "config": ff.config,
            "config_hash": ff.config_hash,
            "field_name": ff.field_name,
            "rank": ff.rank,
            "n_used": ff.n_used,
            "n_total": ff.n_total,
            "n_dropped": ff.n_dropped,
            "failures": ff.failures,
            "cv_metrics": ff.cv_metrics,
            "error_budget": ff.error_budget,
        }
    for key, sres in (sensitivity or {}).items():
        # Store everything except huge per-node field_sobol maps if present (keep aggregated)
        skip = ("S1", "ST") if sres.get("method") == "field_sobol" else ()
        doc["sensitivity"][key] = {k: v for k, v in sres.items() if k not in skip}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_clean(doc), f, indent=2)
    return path


def load_and_verify_analysis(
    json_path: str,
    ds: Dataset | None = None,
    *,
    rtol: float = 1e-8,
) -> dict[str, Any]:
    """Load ``analysis.json``, refit surrogates from the dataset + config, and verify CV metrics match."""
    with open(json_path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("format") != ANALYSIS_FORMAT:
        raise ValueError(f"{json_path}: unsupported format {doc.get('format')!r}")

    store_path = doc.get("store_path")
    if ds is None:
        if not store_path:
            raise ValueError("analysis.json has no store_path and no dataset was provided")
        if store_path.endswith(".csv"):
            ds = bs.import_campaign_csv(store_path)
        else:
            ds, _ = bs.load_store(store_path)

    scalar_fits: dict[str, ScalarFitResult] = {}
    field_fits: dict[str, FieldFitResult] = {}
    mismatches: list[str] = []

    for key, entry in doc.get("scalar_fits", {}).items():
        sf = fit_scalar_surrogate(ds, entry["config"], regime_label=entry.get("regime_label", "all"))
        scalar_fits[key] = sf
        saved_cv = entry.get("cv_metrics", {})
        for out_name, m_saved in saved_cv.items():
            m_new = sf.cv_metrics.get(out_name, {})
            for mk in ("q2", "nrmse"):
                v0, v1 = m_saved.get(mk), m_new.get(mk)
                if v0 is not None and v1 is not None and not math.isclose(v0, v1, rel_tol=rtol, abs_tol=1e-12):
                    mismatches.append(f"scalar {key}/{out_name}.{mk}: saved={v0} vs refit={v1}")

    for key, entry in doc.get("field_fits", {}).items():
        ff = fit_field_surrogate(ds, entry["config"])
        field_fits[key] = ff
        v0 = entry.get("cv_metrics", {}).get("cv_q2")
        v1 = ff.cv_metrics.get("cv_q2")
        if v0 is not None and v1 is not None and not math.isclose(v0, v1, rel_tol=rtol, abs_tol=1e-12):
            mismatches.append(f"field {key}.cv_q2: saved={v0} vs refit={v1}")

    return {
        "doc": doc,
        "dataset": ds,
        "scalar_fits": scalar_fits,
        "field_fits": field_fits,
        "sensitivity": doc.get("sensitivity", {}),
        "mismatches": mismatches,
        "verified": len(mismatches) == 0,
    }

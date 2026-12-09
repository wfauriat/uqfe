"""Qt-free backend for Tab 5 (Calibration): ForwardMap, NoiseModel, synthetic data, engines, PPC, solver verify, I/O."""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from uqkit.calibrate import (
    ForwardMap,
    LogPosterior,
    NoiseModel,
    ObservationOperator,
    adaptive_metropolis,
    effective_sample_size,
    eki,
    ensemble_sampler,
    es_mda,
    is_inverse_crime,
    laplace,
    map_estimate,
    posterior_predictive,
    split_rhat,
    synthetic_data,
    tempered_smc,
)
from uqkit.core import ParamSpace, Role, config_hash

from ufe.cases import cylinder_channel
from ufe.qoi import point_matrix
from ufe_gui import backend_study as bs
from ufe_gui.backend import ProcessJob

__all__ = [
    "CALIB_ENGINES",
    "CALIB_FORMAT",
    "CalibResult",
    "CalibrationJob",
    "VerifySolverJob",
    "build_calibrate_space",
    "build_forward_map",
    "build_noise_model",
    "ess_traffic_light",
    "generate_synthetic_observations",
    "load_calibration",
    "load_observations_csv",
    "next_finer_level",
    "rhat_traffic_light",
    "run_calibration",
    "save_calibration",
    "verify_posterior_with_solver",
]

CALIB_ENGINES = (
    "tempered_smc",
    "adaptive_metropolis",
    "ensemble_sampler",
    "laplace",
    "map_estimate",
    "eki",
    "es_mda",
)
CALIB_FORMAT = "ufe_gui.calib/1"


def next_finer_level(level: str) -> str:
    """Return the next finer mesh level for non-inverse-crime synthetic truth."""
    return {"level0": "level1", "level1": "level2", "level2": "level2"}.get(level, "level1")


def rhat_traffic_light(rhat: float) -> str:
    if not np.isfinite(rhat):
        return "bad"
    if rhat < 1.01:
        return "ok"
    if rhat < 1.05:
        return "warn"
    return "bad"


def ess_traffic_light(ess: float) -> str:
    if not np.isfinite(ess):
        return "bad"
    if ess >= 400.0:
        return "ok"
    if ess >= 100.0:
        return "warn"
    return "bad"


def build_calibrate_space(
    space: ParamSpace,
    calibrate_names: list[str],
    fixed: dict[str, float] | None = None,
) -> tuple[ParamSpace, dict[str, float]]:
    """Mark ``calibrate_names`` as ``Role.CALIBRATE`` and collect fixed values for the rest."""
    cal_set = set(calibrate_names)
    if not cal_set:
        raise ValueError("select at least one parameter to calibrate")
    unknown = cal_set - set(space.names)
    if unknown:
        raise ValueError(f"unknown calibration parameter(s): {sorted(unknown)}")
    params = tuple(
        dataclasses.replace(p, role=Role.CALIBRATE if p.name in cal_set else Role.UNCERTAIN)
        for p in space.params
    )
    cal_space = ParamSpace(params, space.field_inputs)
    fixed_out: dict[str, float] = {}
    fixed_in = fixed or {}
    for p in cal_space.params:
        if p.name not in cal_set:
            if p.name in fixed_in:
                fixed_out[p.name] = float(fixed_in[p.name])
            elif p.nominal is not None:
                fixed_out[p.name] = float(p.nominal)
            else:
                fixed_out[p.name] = float(p.dist.ppf(0.5))
    return cal_space, fixed_out


def build_sensor_operator(level: str, points_xy: np.ndarray, n_comp: int = 1) -> ObservationOperator:
    """Build a P1 vertex interpolation :class:`ObservationOperator` at sensor coordinates ``(n_pts, 2)``."""
    cfg = bs.build_model({"kind": "cylinder", "mode": "steady", "level": level, "fields": []})[0].base_config
    setup = cylinder_channel.setup(cfg)
    H1 = point_matrix(setup.ops, np.asarray(points_xy, dtype=float))
    if n_comp == 1:
        return ObservationOperator(H1)
    # Interleave components (vx, vy) matching flattened (n_nodes, n_comp)
    n_pts, n_nodes = H1.shape
    H_full = np.zeros((n_pts * n_comp, n_nodes * n_comp), dtype=float)
    H1_d = H1.toarray() if hasattr(H1, "toarray") else np.asarray(H1, dtype=float)
    for c in range(n_comp):
        H_full[c::n_comp, c::n_comp] = H1_d
    return ObservationOperator(H_full)


def build_forward_map(
    source_kind: str,
    *,
    cal_space: ParamSpace,
    outputs: list[str] | None = None,
    fixed: dict[str, float] | None = None,
    surrogate_fit: Any = None,
    model_cfg: dict[str, Any] | None = None,
    sensor_points: np.ndarray | None = None,
) -> ForwardMap:
    """Construct a :class:`uqkit.calibrate.ForwardMap` from a fitted surrogate or a direct model."""
    fixed = dict(fixed or {})
    if source_kind == "surrogate":
        if surrogate_fit is None:
            raise ValueError("surrogate_fit is required when source_kind='surrogate'")
        all_outs = list(surrogate_fit.outputs)
        sel = list(outputs) if outputs else all_outs
        bad = [o for o in sel if o not in all_outs]
        if bad:
            raise ValueError(f"output(s) {bad} not in surrogate outputs {all_outs}")
        op = (ObservationOperator.select([all_outs.index(o) for o in sel], len(all_outs))
              if sel != all_outs else None)
        return ForwardMap(surrogate_fit.surrogate, cal_space, operator=op, fixed=fixed)

    if source_kind == "solver":
        if model_cfg is None:
            raise ValueError("model_cfg is required when source_kind='solver'")
        model, _, _ = bs.build_model(model_cfg, cal_space, fixed)
        # Ensure model.space carries Role.CALIBRATE
        if hasattr(model, "space") and model.space.names == cal_space.names:
            model.space = cal_space
        op = None
        if sensor_points is not None and len(sensor_points) > 0 and model_cfg.get("kind", "cylinder") == "cylinder":
            op = build_sensor_operator(str(model_cfg.get("level", "level0")), np.asarray(sensor_points, float))
        return ForwardMap(model, cal_space, output=outputs, operator=op, fixed=fixed)

    raise ValueError(f"unknown source_kind {source_kind!r} (expected 'surrogate' or 'solver')")


def build_noise_model(
    y_ref: np.ndarray,
    *,
    mode: str = "relative",
    value: float = 0.01,
    floor: float = 1e-3,
    sigma_vec: np.ndarray | None = None,
    estimate: bool = False,
) -> tuple[NoiseModel, np.ndarray]:
    """Build a diagonal :class:`NoiseModel` and return ``(noise, sigma_array)``."""
    y_ref = np.asarray(y_ref, dtype=float).ravel()
    if sigma_vec is not None:
        sig = np.asarray(sigma_vec, dtype=float).ravel()
    elif mode == "relative":
        sig = np.maximum(float(value) * np.abs(y_ref), float(floor))
    elif mode == "absolute":
        sig = np.full(y_ref.size, max(float(value), 1e-12), dtype=float)
    else:
        raise ValueError(f"unknown noise mode {mode!r}")
    if np.any(sig <= 0) or not np.all(np.isfinite(sig)):
        raise ValueError("noise sigma must be finite and strictly positive")
    return NoiseModel.diagonal(sig, estimate=bool(estimate)), sig


def generate_synthetic_observations(
    truth_fwd: ForwardMap,
    theta_true: np.ndarray,
    *,
    inversion_fwd: ForwardMap | None = None,
    noise_mode: str = "relative",
    noise_value: float = 0.01,
    noise_floor: float = 1e-3,
    noise_estimate: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Generate synthetic observations from ``truth_fwd`` and flag inverse crime against ``inversion_fwd``."""
    th = np.asarray(theta_true, dtype=float).ravel()
    inv_crime = is_inverse_crime(truth_fwd, inversion_fwd) if inversion_fwd is not None else False
    clean = np.asarray(truth_fwd(th), dtype=float).ravel()
    if not np.all(np.isfinite(clean)):
        raise ValueError("truth model failed at theta_true")
    noise, sig = build_noise_model(clean, mode=noise_mode, value=noise_value, floor=noise_floor,
                                   estimate=noise_estimate)
    rng = np.random.default_rng(int(seed))
    y_obs, y_clean = synthetic_data(truth_fwd, th, noise, rng)
    return {
        "y_obs": np.asarray(y_obs, dtype=float),
        "y_clean": np.asarray(y_clean, dtype=float),
        "sigma": sig,
        "noise": noise,
        "inverse_crime": bool(inv_crime),
    }


def load_observations_csv(path: str) -> dict[str, float]:
    """Load entered observations from a 2-column CSV (``name,value``)."""
    obs: dict[str, float] = {}
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or len(row) < 2:
                continue
            k, v = row[0].strip(), row[1].strip()
            if not k or k.lower() in ("name", "output", "obs"):
                continue
            obs[k] = float(v)
    if not obs:
        raise ValueError(f"no observations found in {path}")
    return obs


def _prior_bounds(cal_space: ParamSpace) -> list[tuple[float, float]]:
    out = []
    for p in cal_space.select(Role.CALIBRATE).params:
        lo, hi = float(p.dist.ppf(0.0)), float(p.dist.ppf(1.0))
        if not np.isfinite(lo):
            lo = float(p.dist.ppf(0.01))
        if not np.isfinite(hi):
            hi = float(p.dist.ppf(0.99))
        out.append((lo, hi))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Calibration result & execution
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class CalibResult:
    engine: str
    config: dict[str, Any]
    config_hash: str
    names: list[str]
    obs_names: list[str]
    y_obs: np.ndarray
    sigma: np.ndarray
    samples: np.ndarray
    weights: np.ndarray | None
    chains: np.ndarray | None
    log_evidence: float | None
    summary: dict[str, dict[str, Any]]
    diagnostics: dict[str, Any]
    prior_bounds: list[tuple[float, float]]
    ppc: dict[str, np.ndarray] | None
    inverse_crime: bool = False
    has_analytic_jacobian: bool = False
    theta_true: np.ndarray | None = None
    y_clean: np.ndarray | None = None
    wall: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def run_calibration(
    lp: LogPosterior,
    engine: str = "tempered_smc",
    engine_cfg: dict[str, Any] | None = None,
    *,
    obs_names: list[str] | None = None,
    y_clean: np.ndarray | None = None,
    theta_true: np.ndarray | None = None,
    inverse_crime: bool = False,
    ppc_n: int = 100,
    seed: int = 0,
    config_meta: dict[str, Any] | None = None,
) -> CalibResult:
    """Run a ``uqkit.calibrate`` engine on ``lp`` and build a uniform :class:`CalibResult`."""
    t0 = time.perf_counter()
    ec = dict(engine_cfg or {})
    eng = str(engine).lower()
    if eng not in CALIB_ENGINES:
        raise ValueError(f"unknown engine {engine!r} (expected one of {CALIB_ENGINES})")

    if eng == "tempered_smc":
        post = tempered_smc(
            lp,
            n_particles=int(ec.get("n_particles", 800)),
            ess_frac=float(ec.get("ess_frac", 0.5)),
            n_moves=int(ec.get("n_moves", 8)),
            seed=int(seed),
            max_stages=int(ec.get("max_stages", 200)),
        )
    elif eng == "adaptive_metropolis":
        post = adaptive_metropolis(
            lp,
            n_samples=int(ec.get("n_samples", 2500)),
            n_chains=max(4, int(ec.get("n_chains", 4))),
            x0=ec.get("x0", "map"),
            seed=int(seed),
        )
    elif eng == "ensemble_sampler":
        post = ensemble_sampler(
            lp,
            n_walkers=ec.get("n_walkers"),
            n_steps=int(ec.get("n_steps", 1000)),
            x0=ec.get("x0", "map"),
            seed=int(seed),
        )
    elif eng == "laplace":
        post = laplace(
            lp,
            n_samples=int(ec.get("n_samples", 1000)),
            seed=int(seed),
            n_starts=int(ec.get("n_starts", 4)),
        )
    elif eng == "map_estimate":
        post = map_estimate(
            lp,
            n_starts=int(ec.get("n_starts", 4)),
            seed=int(seed),
        )
    elif eng == "eki":
        post = eki(
            lp,
            n_ens=int(ec.get("n_ens", 400)),
            ess_frac=float(ec.get("ess_frac", 0.5)),
            seed=int(seed),
        )
    else:  # es_mda
        post = es_mda(
            lp,
            n_ens=int(ec.get("n_ens", 400)),
            n_iter=int(ec.get("n_iter", 4)),
            seed=int(seed),
        )

    # Uniform parameter summary + rank-normalised split R-hat / ESS
    base_sum = post.summary()
    rh_rank = ess_arr = None
    if post.chains is not None and post.chains.shape[1] >= 8:
        rh_rank = np.atleast_1d(split_rhat(post.chains, rank_normalised=True))
        ess_arr = np.atleast_1d(effective_sample_size(post.chains))
    elif "rhat" in post.diagnostics and post.diagnostics["rhat"] is not None:
        rh_rank = np.atleast_1d(post.diagnostics["rhat"])
        ess_arr = np.atleast_1d(post.diagnostics.get("ess", np.full(len(post.names), np.nan)))

    th_true = None if theta_true is None else np.asarray(theta_true, dtype=float).ravel()
    param_summary: dict[str, dict[str, Any]] = {}
    for j, name in enumerate(post.names):
        entry = dict(base_sum["params"][name])
        if rh_rank is not None and j < rh_rank.size:
            entry["rhat"] = float(rh_rank[j])
            entry["rhat_light"] = rhat_traffic_light(float(rh_rank[j]))
        if ess_arr is not None and j < ess_arr.size:
            entry["ess"] = float(ess_arr[j])
            entry["ess_light"] = ess_traffic_light(float(ess_arr[j]))
        if th_true is not None and j < th_true.size:
            entry["truth"] = float(th_true[j])
            entry["in_90"] = bool(entry["q05"] <= th_true[j] <= entry["q95"])
        param_summary[name] = entry

    # Diagnostics summary (plain scalars/lists)
    diag: dict[str, Any] = {}
    for k, v in post.diagnostics.items():
        if isinstance(v, (int, float, bool, str)):
            diag[k] = v
        elif k == "betas":
            diag["n_stages"] = int(len(v) - 1)
        elif k == "acceptance":
            diag["acceptance_mean"] = float(np.mean(v))
        elif k in ("theta_map", "cov_theta"):
            diag[k] = np.asarray(v, dtype=float)
    diag["ess_weights"] = float(post.ess)
    if post.log_evidence is not None:
        diag["log_evidence"] = float(post.log_evidence)

    # Posterior predictive check
    ppc_out: dict[str, np.ndarray] | None = None
    if ppc_n > 0 and post.samples.shape[0] >= 2:
        try:
            ppc_raw = posterior_predictive(lp, post, n=min(int(ppc_n), post.samples.shape[0]),
                                           rng=np.random.default_rng(int(seed) + 17))
            y_rep = np.asarray(ppc_raw["y_rep"], dtype=float)
            ppc_out = {
                "y_mean": np.nanmean(y_rep, axis=0),
                "y_q05": np.nanquantile(y_rep, 0.05, axis=0),
                "y_q95": np.nanquantile(y_rep, 0.95, axis=0),
                "y_rep": y_rep,
            }
        except Exception:  # noqa: BLE001
            ppc_out = None

    sig = np.sqrt(np.diag(lp.noise.covariance(lp.y.size)))
    o_names = list(obs_names) if obs_names else [f"y{i}" for i in range(lp.y.size)]
    cfg_all = {"engine": eng, "engine_cfg": ec, "seed": int(seed), **(config_meta or {})}
    chash = config_hash({"cfg": cfg_all, "y": lp.y.tolist(), "sig": sig.tolist(),
                         "space": lp.forward.space.to_config()})[:16]
    return CalibResult(
        engine=eng,
        config=cfg_all,
        config_hash=chash,
        names=list(post.names),
        obs_names=o_names,
        y_obs=np.asarray(lp.y, dtype=float).copy(),
        sigma=sig,
        samples=np.asarray(post.samples, dtype=float),
        weights=None if post.weights is None else np.asarray(post.weights, dtype=float),
        chains=None if post.chains is None else np.asarray(post.chains, dtype=float),
        log_evidence=None if post.log_evidence is None else float(post.log_evidence),
        summary=param_summary,
        diagnostics=diag,
        prior_bounds=_prior_bounds(lp.forward.space),
        ppc=ppc_out,
        inverse_crime=bool(inverse_crime),
        has_analytic_jacobian=bool(lp.forward.has_analytic_jacobian),
        theta_true=th_true,
        y_clean=None if y_clean is None else np.asarray(y_clean, dtype=float).copy(),
        wall=float(time.perf_counter() - t0),
    )


def _run_calibration_job(payload: dict[str, Any], emit) -> CalibResult:  # pragma: no cover - child process
    emit({"stage": "setup", "child_pid": os.getpid(), "engine": payload["engine"]})
    cal_space = ParamSpace.from_config(payload["cal_space"])
    fixed = payload.get("fixed") or {}
    outputs = payload.get("outputs")
    fwd = build_forward_map(
        payload["source_kind"],
        cal_space=cal_space,
        outputs=outputs,
        fixed=fixed,
        surrogate_fit=payload.get("surrogate_fit"),
        model_cfg=payload.get("model_cfg"),
        sensor_points=payload.get("sensor_points"),
    )

    y_clean = None
    inv_crime = False
    theta_true = payload.get("theta_true")
    if payload["obs_mode"] == "synthetic":
        truth_fwd = build_forward_map(
            payload["truth_kind"],
            cal_space=cal_space,
            outputs=outputs,
            fixed=fixed,
            surrogate_fit=payload.get("truth_surrogate_fit"),
            model_cfg=payload.get("truth_model_cfg"),
            sensor_points=payload.get("sensor_points"),
        )
        syn = generate_synthetic_observations(
            truth_fwd,
            np.asarray(theta_true, dtype=float),
            inversion_fwd=fwd,
            noise_mode=payload.get("noise_mode", "relative"),
            noise_value=float(payload.get("noise_value", 0.01)),
            noise_floor=float(payload.get("noise_floor", 1e-3)),
            noise_estimate=bool(payload.get("noise_estimate", False)),
            seed=int(payload.get("obs_seed", 123)),
        )
        y_obs, y_clean, noise, inv_crime = syn["y_obs"], syn["y_clean"], syn["noise"], syn["inverse_crime"]
    else:
        y_obs = np.asarray(payload["y_obs"], dtype=float)
        noise, _ = build_noise_model(
            y_obs,
            mode=payload.get("noise_mode", "relative"),
            value=float(payload.get("noise_value", 0.01)),
            floor=float(payload.get("noise_floor", 1e-3)),
            estimate=bool(payload.get("noise_estimate", False)),
        )

    surr_var = bool(payload.get("surrogate_variance", True)) and payload["source_kind"] == "surrogate"
    if payload["engine"] in ("eki", "es_mda"):
        surr_var = False
    lp = LogPosterior(fwd, y_obs, noise, surrogate_variance=surr_var)
    emit({"stage": "running", "engine": payload["engine"], "inverse_crime": inv_crime})
    res = run_calibration(
        lp,
        engine=payload["engine"],
        engine_cfg=payload.get("engine_cfg"),
        obs_names=outputs,
        y_clean=y_clean,
        theta_true=theta_true,
        inverse_crime=inv_crime,
        ppc_n=int(payload.get("ppc_n", 100 if payload["source_kind"] == "surrogate" else 0)),
        seed=int(payload.get("seed", 0)),
        config_meta={
            "source_kind": payload["source_kind"],
            "obs_mode": payload["obs_mode"],
            "surrogate_variance": surr_var,
            "noise_mode": payload.get("noise_mode", "relative"),
            "noise_value": float(payload.get("noise_value", 0.01)),
            "noise_estimate": bool(payload.get("noise_estimate", False)),
        },
    )
    emit({"stage": "done"})
    return res


class CalibrationJob(ProcessJob):
    """Run Bayesian calibration in a spawned child process with orphan-free cancel."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__("ufe_gui.backend_calib._run_calibration_job", payload)


# ---------------------------------------------------------------------------------------------------------------------
# Verify posterior with direct solver (posterior mean + k draws)
# ---------------------------------------------------------------------------------------------------------------------
def verify_posterior_with_solver(
    model_cfg: dict[str, Any],
    cal_space: ParamSpace,
    fixed: dict[str, float],
    outputs: list[str],
    samples: np.ndarray,
    *,
    k_draws: int = 8,
    seed: int = 0,
    surrogate_fit: Any = None,
) -> dict[str, Any]:
    """Evaluate the direct model at the posterior mean and ``k_draws`` posterior draws."""
    t0 = time.perf_counter()
    arr = np.atleast_2d(np.asarray(samples, dtype=float))
    d_cal = cal_space.select(Role.CALIBRATE).d
    arr = arr[:, :d_cal]
    mean_pt = arr.mean(axis=0)
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(len(arr), size=min(int(k_draws), len(arr)), replace=False)
    pts = np.vstack([mean_pt[None, :], arr[idx]])

    fwd_sol = build_forward_map("solver", cal_space=cal_space, outputs=outputs, fixed=fixed, model_cfg=model_cfg)
    solved = np.asarray(fwd_sol(pts), dtype=float)
    predicted = None
    if surrogate_fit is not None:
        fwd_surr = build_forward_map("surrogate", cal_space=cal_space, outputs=outputs, fixed=fixed,
                                     surrogate_fit=surrogate_fit)
        predicted = np.asarray(fwd_surr(pts), dtype=float)
    return {
        "outputs": list(outputs),
        "theta_points": pts,
        "solved_mean_pt": solved[0],
        "solved_draws": solved[1:],
        "predicted_mean_pt": None if predicted is None else predicted[0],
        "predicted_draws": None if predicted is None else predicted[1:],
        "wall": float(time.perf_counter() - t0),
    }


def _run_verify_solver_job(payload: dict[str, Any], emit) -> dict[str, Any]:  # pragma: no cover - child process
    emit({"stage": "setup"})
    cal_space = ParamSpace.from_config(payload["cal_space"])
    res = verify_posterior_with_solver(
        payload["model_cfg"],
        cal_space,
        payload.get("fixed") or {},
        payload["outputs"],
        np.asarray(payload["samples"], dtype=float),
        k_draws=int(payload.get("k_draws", 8)),
        seed=int(payload.get("seed", 0)),
        surrogate_fit=payload.get("surrogate_fit"),
    )
    emit({"stage": "done"})
    return res


class VerifySolverJob(ProcessJob):
    """Run direct solver verification at posterior mean + k draws in a child process."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__("ufe_gui.backend_calib._run_verify_solver_job", payload)


# ---------------------------------------------------------------------------------------------------------------------
# Persistence (.json + .npz, no pickles)
# ---------------------------------------------------------------------------------------------------------------------
def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def save_calibration(path_prefix: str, res: CalibResult) -> tuple[str, str]:
    """Save calibration config/summary as ``.json`` and posterior arrays as ``.npz`` (no pickles)."""
    base = path_prefix[:-5] if path_prefix.endswith(".json") else (
        path_prefix[:-4] if path_prefix.endswith(".npz") else path_prefix
    )
    json_path = base + ".json"
    npz_path = base + ".npz"
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    doc = {
        "format": CALIB_FORMAT,
        "engine": res.engine,
        "config": res.config,
        "config_hash": res.config_hash,
        "names": res.names,
        "obs_names": res.obs_names,
        "y_obs": res.y_obs,
        "sigma": res.sigma,
        "log_evidence": res.log_evidence,
        "summary": res.summary,
        "diagnostics": res.diagnostics,
        "prior_bounds": res.prior_bounds,
        "inverse_crime": res.inverse_crime,
        "has_analytic_jacobian": res.has_analytic_jacobian,
        "theta_true": res.theta_true,
        "y_clean": res.y_clean,
        "wall": res.wall,
        "npz_file": os.path.basename(npz_path),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(doc), f, indent=2)
    arrays: dict[str, np.ndarray] = {"samples": res.samples, "y_obs": res.y_obs, "sigma": res.sigma}
    if res.weights is not None:
        arrays["weights"] = res.weights
    if res.chains is not None:
        arrays["chains"] = res.chains
    if res.ppc is not None:
        for k in ("y_mean", "y_q05", "y_q95"):
            if k in res.ppc:
                arrays[f"ppc_{k}"] = res.ppc[k]
    np.savez_compressed(npz_path, **arrays)
    return json_path, npz_path


def load_calibration(json_path: str) -> dict[str, Any]:
    """Load saved calibration ``.json`` + companion ``.npz`` (no pickles)."""
    with open(json_path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("format") != CALIB_FORMAT:
        raise ValueError(f"{json_path}: unsupported format {doc.get('format')!r}")
    npz_path = os.path.join(os.path.dirname(os.path.abspath(json_path)), doc["npz_file"])
    arrays: dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        for k in z.files:
            arrays[k] = np.array(z[k])
    return {"doc": doc, "arrays": arrays}

#!/usr/bin/env python3
"""End-to-end periodic-regime UQ study on the DFG 2D-2 unsteady cylinder benchmark.

Executes:
1. Hopf bifurcation probe runs (Re in {35, 45, 55, 65}) + corner/stress robustness
   checks (MESH_ERROR and DIVERGED) on `campaign` mesh.
2. N=28 Sobol campaign on `campaign` mesh using `uqfe_adapter.UnsteadyCylinderModel`
   (phase-independent scalars & fields) + instantaneous snapshot `u_final`.
3. Owned GP and PCE scalar surrogates + WeightedPOD FieldSurrogates (using FE mass
   matrix from `get_fe_mass_matrix("campaign")`) on phase-independent fields vs
   raw instantaneous snapshot `u_final`, with 5-fold CV and learning curves
   (N in {10, 16, 22, 28}) against a LinearRegression baseline.
4. Sobol S1/ST (with 95% bootstrap CIs), Morris screening, dimensional-analysis
   Re-similarity check, and per-node field Sobol maps for `u_mean` and `tke_2d`.
5. No-inverse-crime Bayesian calibration on 4 `fine`-mesh synthetic truths using
   Laplace & Adaptive-MH MCMC (with surrogate predictive variance), mesh-bias
   diagnosis (excluding biased `cl_max`), R-hat/ESS, and 90%/95% empirical coverage.
6. Publication-quality figures in `docs/figures/unsteady_*.png` and JSON summary in
   `runs/unsteady_study/summary.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib.tri import Triangulation
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from ufe.geometry import DFGGeometry
from ufe.mesh import generate_dfg_mesh
from ufe.unsteady import DFGUnsteadyConfig, solve_dfg_unsteady
from uqfe_adapter import UnsteadyCylinderModel, get_fe_mass_matrix
from uqkit.calibration import (
    CalibrationProblem,
    GaussianLikelihood,
    check_empirical_coverage,
    laplace_posterior,
    mcmc_posterior,
    summarize_posterior,
)
from uqkit.dataset import EvalResult, RunStatus, StudyRunner
from uqkit.doe import sample_lhs, sample_sobol
from uqkit.sensitivity import field_sobol_maps, morris_analysis, sobol_indices
from uqkit.space import Parameter, ParameterSpace
from uqkit.surrogates import (
    FieldSurrogate,
    GaussianProcessSurrogate,
    PCESurrogate,
    cross_validate_surrogate,
    q2_score,
)

# DIAGNOSTIC COPY: outputs redirected under diagnostics/, nothing under docs/ or runs/ is touched.
ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "diagnostics" / "data" / "unsteady_study_corrected"
FIG_DIR = ROOT / "diagnostics" / "figs_corrected"

PARAM_NAMES = ("U_max", "nu", "cy")
SCALAR_QOIS = (
    "cd_mean",
    "cd_max",
    "cl_max",
    "cl_rms",
    "strouhal",
    "delta_p_mean",
    "delta_p_half_period",
)
PHASE_INDEP_FIELDS = ("u_mean", "v_mean", "tke_2d", "u_harm1_amp", "u_phase0")
CALIBRATION_QOIS = ("cd_mean", "cd_max", "strouhal", "delta_p_mean")

CAMPAIGN_DT = 0.00075
# CORRECTION UNDER TEST: only the campaign statistics window changes (was t_end=6.0, t_stats=4.0)
CAMPAIGN_T_END = 10.0
CAMPAIGN_T_STATS = 8.0
CAMPAIGN_T_RAMP = 0.2

FINE_DT = 0.000625
FINE_T_END = 5.5
FINE_T_STATS = 3.8
FINE_T_RAMP = 0.2


def make_parameter_space() -> ParameterSpace:
    """Define the 3D periodic-regime DFG parameter space (Re ~ 67..129)."""
    return ParameterSpace(
        [
            Parameter("U_max", "uniform", (1.25, 1.65), role="uncertain", default=1.50),
            Parameter("nu", "uniform", (8.5e-4, 1.25e-3), role="uncertain", default=1.0e-3),
            Parameter("cy", "uniform", (0.185, 0.215), role="uncertain", default=0.20),
        ]
    )


def evaluate_unsteady_campaign(params: dict[str, float]) -> EvalResult:
    """Picklable top-level evaluator using `UnsteadyCylinderModel` on `campaign`."""
    model = UnsteadyCylinderModel(
        level="campaign",
        dt=CAMPAIGN_DT,
        t_end=CAMPAIGN_T_END,
        t_stats_start=CAMPAIGN_T_STATS,
        t_ramp=CAMPAIGN_T_RAMP,
        quad_degree=5,
        include_fields=True,
    )
    return model(params)


def evaluate_snapshot_campaign(params: dict[str, float]) -> EvalResult:
    """Collect instantaneous final-time snapshot `u_final` at `t_end` on `campaign`."""
    t0 = time.perf_counter()
    cfg = DFGUnsteadyConfig(
        level="campaign",
        U_max=float(params["U_max"]),
        nu=float(params["nu"]),
        dt=CAMPAIGN_DT,
        t_end=CAMPAIGN_T_END,
        t_stats_start=CAMPAIGN_T_STATS,
        t_ramp=CAMPAIGN_T_RAMP,
        quad_degree=5,
        geometry={"cy": float(params["cy"])},
    )
    res = solve_dfg_unsteady(cfg)
    u_res = res.unsteady
    try:
        status = RunStatus(u_res.status)
    except ValueError:
        status = RunStatus.FAILED

    fields: dict[str, np.ndarray] = {}
    if status == RunStatus.OK:
        fields = {"u_final": u_res.u}

    return EvalResult(
        params={str(k): float(v) for k, v in params.items()},
        status=status,
        scalars={},
        fields=fields,
        runtime_s=time.perf_counter() - t0,
    )


def evaluate_unsteady_fine(params: dict[str, float]) -> EvalResult:
    """Picklable top-level evaluator using `UnsteadyCylinderModel` on `fine`."""
    model = UnsteadyCylinderModel(
        level="fine",
        dt=FINE_DT,
        t_end=FINE_T_END,
        t_stats_start=FINE_T_STATS,
        t_ramp=FINE_T_RAMP,
        quad_degree=5,
        include_fields=False,
    )
    return model(params)


class _MultiScalarSurrogate:
    """Adapter bundling independent GP surrogates for Bayesian calibration."""

    def __init__(self, surrogates: dict[str, GaussianProcessSurrogate], qoi_names: tuple[str, ...]) -> None:
        self.surrogates = surrogates
        self.qoi_names = qoi_names

    def predict(self, x: np.ndarray, return_std: bool = True) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        is_1d = x_arr.ndim == 1
        means = []
        stds = []
        for k in self.qoi_names:
            if return_std:
                m, s = self.surrogates[k].predict(x_arr, return_std=True)
                means.append(m)
                stds.append(s)
            else:
                m = self.surrogates[k].predict(x_arr, return_std=False)
                means.append(m)
        if is_1d:
            m_out = np.array(means, dtype=np.float64)
            return (m_out, np.array(stds, dtype=np.float64)) if return_std else m_out
        m_out = np.column_stack(means)
        return (m_out, np.column_stack(stds)) if return_std else m_out


def run_probes_and_corners(space: ParameterSpace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run Hopf bifurcation probes (Re ~ 35..65) and corner/stress robustness checks."""
    print("[1/6] Running Hopf bifurcation probes and corner/stress robustness checks...")
    probe_re = [35.0, 45.0, 55.0, 65.0]
    nu_nom = 1.0e-3
    d_cyl = 0.1
    probe_params = [
        {"U_max": re * nu_nom / ((2.0 / 3.0) * d_cyl), "nu": nu_nom, "cy": 0.20}
        for re in probe_re
    ]
    probe_runner = StudyRunner(
        evaluate_unsteady_campaign,
        checkpoint_path=RUNS_DIR / "hopf_probes",
        max_workers=2,
    )
    probe_ds = probe_runner.run(probe_params, space=space)
    hopf_results: list[dict[str, Any]] = []
    for i, re in enumerate(probe_re):
        hopf_results.append(
            {
                "Re": re,
                "U_max": probe_params[i]["U_max"],
                "status": probe_ds.statuses[i].value,
                "is_shedding": bool(probe_ds.scalars["is_shedding"][i] > 0.5),
                "cl_rms": float(probe_ds.scalars["cl_rms"][i]),
                "strouhal": float(probe_ds.scalars["strouhal"][i]),
                "cd_mean": float(probe_ds.scalars["cd_mean"][i]),
            }
        )

    corners_cache = RUNS_DIR / "corners_cache.json"
    if corners_cache.exists():
        corner_results = json.loads(corners_cache.read_text(encoding="utf-8"))
    else:
        # Corner / stress checks: max/min Re corners (OK), out-of-bounds geometry (MESH_ERROR), large-dt (DIVERGED)
        corner_cases = [
            ("max_Re_corner", {"U_max": 1.65, "nu": 8.5e-4, "cy": 0.215}, CAMPAIGN_DT),
            ("min_Re_corner", {"U_max": 1.25, "nu": 1.25e-3, "cy": 0.185}, CAMPAIGN_DT),
            ("wall_collision", {"U_max": 1.50, "nu": 1.0e-3, "cy": 0.040}, CAMPAIGN_DT),
            ("cfl_blowup_large_dt", {"U_max": 1.65, "nu": 8.5e-4, "cy": 0.215}, 0.02),
        ]
        corner_results = []
        for label, params, dt_val in corner_cases:
            model = UnsteadyCylinderModel(
                level="campaign",
                dt=dt_val,
                t_end=CAMPAIGN_T_END if dt_val == CAMPAIGN_DT else 2.0,
                t_stats_start=CAMPAIGN_T_STATS if dt_val == CAMPAIGN_DT else 1.0,
                t_ramp=CAMPAIGN_T_RAMP,
                quad_degree=5,
                include_fields=False,
            )
            res = model(params)
            corner_results.append(
                {
                    "label": label,
                    "params": params,
                    "dt": dt_val,
                    "status": res.status.value,
                    "runtime_s": float(res.runtime_s),
                    "error_message": res.error_message,
                }
            )
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        corners_cache.write_text(json.dumps(corner_results, indent=2), encoding="utf-8")
    return hopf_results, corner_results


def run_campaign(space: ParameterSpace, *, run_snapshots: bool = True) -> tuple[Any, Any]:
    """Run N=28 Sobol campaign with UnsteadyCylinderModel + instantaneous u_final."""
    print("[2/6] Running N=28 Sobol unsteady campaign on 'campaign' mesh (2 workers)...")
    x_sobol = sample_sobol(space, n=28, seed=42)
    runner = StudyRunner(
        evaluate_unsteady_campaign,
        checkpoint_path=RUNS_DIR / "campaign",
        max_workers=2,
    )
    ds = None
    for end_idx in (10, 20, len(x_sobol)):
        ds = runner.run(x_sobol[:end_idx], space=space)

    snap_ds = None
    if run_snapshots:
        snap_runner = StudyRunner(
            evaluate_snapshot_campaign,
            checkpoint_path=RUNS_DIR / "snapshots",
            max_workers=2,
        )
        for end_idx in (10, 20, len(x_sobol)):
            snap_ds = snap_runner.run(x_sobol[:end_idx], space=space)
    return ds, snap_ds


def _cv_linear_q2(x: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 42) -> float:
    """Compute 5-fold cross-validated Q^2 for LinearRegression baseline."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_pred = np.empty_like(y)
    for tr_idx, te_idx in kf.split(x):
        reg = LinearRegression().fit(x[tr_idx], y[tr_idx])
        y_pred[te_idx] = reg.predict(x[te_idx])
    return float(q2_score(y, y_pred))


def run_surrogates_and_cv(
    ds: Any,
    snap_ds: Any,
    space: ParameterSpace,
) -> tuple[dict[str, Any], dict[str, GaussianProcessSurrogate], dict[str, FieldSurrogate], Any]:
    """Fit GP, PCE, and WeightedPOD FieldSurrogates with 5-fold CV and learning curves."""
    print("[3/6] Fitting surrogates, 5-fold CV, learning curves, and phase-hazard check...")
    cv_results: dict[str, Any] = {"scalars": {}, "fields": {}, "learning_curves": {}}
    full_gps: dict[str, GaussianProcessSurrogate] = {}

    for qoi in SCALAR_QOIS:
        x_ok, y_ok = ds.get_valid_scalars(qoi)
        gp_cv = cross_validate_surrogate(
            lambda: GaussianProcessSurrogate(kernel="matern52", mean="constant", n_restarts=3, seed=42),
            x_ok,
            y_ok,
            n_splits=5,
            seed=42,
        )
        pce_cv = cross_validate_surrogate(
            lambda: PCESurrogate(degree=3, space=space, method="ridge", alpha=1e-6),
            x_ok,
            y_ok,
            n_splits=5,
            seed=42,
        )
        cv_results["scalars"][qoi] = {
            "gp": {
                "q2": gp_cv.q2,
                "rmse": gp_cv.rmse,
                "nrmse": gp_cv.nrmse,
                "cov90": gp_cv.coverage[0.90],
                "cov95": gp_cv.coverage[0.95],
                "y_true": y_ok,
                "y_pred": gp_cv.y_pred,
                "y_std": gp_cv.y_std,
            },
            "pce": {
                "q2": pce_cv.q2,
                "rmse": pce_cv.rmse,
                "nrmse": pce_cv.nrmse,
                "y_true": y_ok,
                "y_pred": pce_cv.y_pred,
            },
        }
        gp_full = GaussianProcessSurrogate(kernel="matern52", mean="constant", n_restarts=3, seed=42)
        gp_full.fit(x_ok, y_ok)
        full_gps[qoi] = gp_full

    # Learning curves via 5-fold CV for N in {10, 16, 22, 28}
    train_sizes = [10, 16, 22, len(ds)]
    for qoi in SCALAR_QOIS:
        x_ok, y_ok = ds.get_valid_scalars(qoi)
        lc_qoi: dict[str, list[float]] = {"N": train_sizes, "gp_q2": [], "pce_q2": [], "lin_q2": []}
        for n_sub in train_sizes:
            xs, ys = x_ok[:n_sub], y_ok[:n_sub]
            pce_deg = 2 if n_sub < 20 else 3
            gp_s = cross_validate_surrogate(
                lambda: GaussianProcessSurrogate(kernel="matern52", mean="constant", n_restarts=3, seed=42),
                xs,
                ys,
                n_splits=5,
                seed=42,
            )
            pce_s = cross_validate_surrogate(
                lambda d=pce_deg: PCESurrogate(degree=d, space=space, method="ridge", alpha=1e-5),
                xs,
                ys,
                n_splits=5,
                seed=42,
            )
            lc_qoi["gp_q2"].append(float(gp_s.q2))
            lc_qoi["pce_q2"].append(float(pce_s.q2))
            lc_qoi["lin_q2"].append(_cv_linear_q2(xs, ys, n_splits=5, seed=42))
        cv_results["learning_curves"][qoi] = lc_qoi

    # Field surrogates with FE P2 mass matrix from uqfe_adapter
    m_p2 = get_fe_mass_matrix("campaign")
    ref_mesh = generate_dfg_mesh("campaign", DFGGeometry())
    field_surrogates: dict[str, FieldSurrogate] = {}

    for fname in PHASE_INDEP_FIELDS:
        x_f, f_ok = ds.get_valid_fields(fname)
        f_cv = cross_validate_surrogate(
            lambda w=m_p2: FieldSurrogate(
                surrogate_type="gp",
                surrogate_kwargs={"kernel": "matern52", "mean": "constant", "n_restarts": 2, "seed": 42},
                energy_threshold=0.999,
                weight_matrix=w,
            ),
            x_f,
            f_ok,
            n_splits=5,
            seed=42,
        )
        cv_results["fields"][fname] = {
            "q2": f_cv.q2,
            "rmse": f_cv.rmse,
            "nrmse": f_cv.nrmse,
            "cov90": f_cv.coverage[0.90],
            "cov95": f_cv.coverage[0.95],
        }
        fs = FieldSurrogate(
            surrogate_type="gp",
            surrogate_kwargs={"kernel": "matern52", "mean": "constant", "n_restarts": 2, "seed": 42},
            energy_threshold=0.999,
            weight_matrix=m_p2,
        ).fit(x_f, f_ok)
        field_surrogates[fname] = fs

    # Instantaneous snapshot u_final: demonstrate phase hazard
    x_uf, uf_ok = snap_ds.get_valid_fields("u_final")
    uf_cv = cross_validate_surrogate(
        lambda w=m_p2: FieldSurrogate(
            surrogate_type="gp",
            surrogate_kwargs={"kernel": "matern52", "mean": "constant", "n_restarts": 2, "seed": 42},
            energy_threshold=0.999,
            weight_matrix=w,
        ),
        x_uf,
        uf_ok,
        n_splits=5,
        seed=42,
    )
    cv_results["fields"]["u_final"] = {
        "q2": uf_cv.q2,
        "rmse": uf_cv.rmse,
        "nrmse": uf_cv.nrmse,
        "cov90": uf_cv.coverage[0.90],
        "cov95": uf_cv.coverage[0.95],
    }

    return cv_results, full_gps, field_surrogates, ref_mesh


def run_sensitivity_and_dim_check(
    space: ParameterSpace,
    full_gps: dict[str, GaussianProcessSurrogate],
    field_surrogates: dict[str, FieldSurrogate],
) -> dict[str, Any]:
    """Compute Sobol indices, Morris screening, field Sobol maps, and Re-similarity check."""
    print("[4/6] Running Sobol, Morris, field Sobol maps (u_mean, tke_2d), and Re-similarity check...")
    sens: dict[str, Any] = {"sobol": {}, "morris": {}, "dim_check": {}}

    for qoi in SCALAR_QOIS:
        sob = sobol_indices(full_gps[qoi], space, n=2048, n_bootstrap=200, ci_level=0.95, seed=42)
        mor = morris_analysis(full_gps[qoi], space, n_trajectories=30, num_levels=4, seed=42)
        sens["sobol"][qoi] = sob.to_dict()
        sens["morris"][qoi] = {
            "names": mor.names,
            "mu": mor.mu.tolist(),
            "mu_star": mor.mu_star.tolist(),
            "sigma": mor.sigma.tolist(),
            "ranking": mor.ranking(),
        }

    sens["field_u_mean"] = field_sobol_maps(field_surrogates["u_mean"], space, n=512, seed=42)
    sens["field_tke_2d"] = field_sobol_maps(field_surrogates["tke_2d"], space, n=512, seed=42)

    # Direct Re-similarity check at Re = 100.0, cy = 0.20
    dim_cache = RUNS_DIR / "dim_check_cache.json"
    if dim_cache.exists():
        sens["dim_check"] = json.loads(dim_cache.read_text(encoding="utf-8"))
    else:
        p_a = {"U_max": 1.35, "nu": 9.0e-4, "cy": 0.20}
        p_b = {"U_max": 1.65, "nu": 1.1e-3, "cy": 0.20}
        res_a = evaluate_unsteady_campaign(p_a)
        res_b = evaluate_unsteady_campaign(p_b)
        sens["dim_check"] = {
            "Re_a": (2.0 / 3.0) * p_a["U_max"] * 0.1 / p_a["nu"],
            "Re_b": (2.0 / 3.0) * p_b["U_max"] * 0.1 / p_b["nu"],
            "cd_max_diff": abs(res_a.scalars["cd_max"] - res_b.scalars["cd_max"]),
            "cl_max_diff": abs(res_a.scalars["cl_max"] - res_b.scalars["cl_max"]),
            "strouhal_diff": abs(res_a.scalars["strouhal"] - res_b.scalars["strouhal"]),
            "delta_p_mean_ratio": res_b.scalars["delta_p_mean"] / res_a.scalars["delta_p_mean"],
            "expected_U_ratio_sq": (p_b["U_max"] / p_a["U_max"]) ** 2,
        }
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        dim_cache.write_text(json.dumps(sens["dim_check"], indent=2), encoding="utf-8")
    return sens


def run_calibration_study(
    space: ParameterSpace,
    full_gps: dict[str, GaussianProcessSurrogate],
) -> dict[str, Any]:
    """Run no-inverse-crime calibration on 4 fine-mesh synthetic truths + mesh-bias check."""
    print("[5/6] Running no-inverse-crime Bayesian calibration (4 fine-mesh truths)...")
    # Quantify campaign vs fine discretization bias at nominal point
    bias_cache = RUNS_DIR / "mesh_bias_cache.json"
    if bias_cache.exists():
        mesh_bias = json.loads(bias_cache.read_text(encoding="utf-8"))
    else:
        p_nom = {"U_max": 1.50, "nu": 1.0e-3, "cy": 0.20}
        nom_camp = evaluate_unsteady_campaign(p_nom)
        nom_fine = evaluate_unsteady_fine(p_nom)
        mesh_bias = {}
        for qoi in SCALAR_QOIS:
            vc = float(nom_camp.scalars[qoi])
            vf = float(nom_fine.scalars[qoi])
            mesh_bias[qoi] = {
                "campaign": vc,
                "fine": vf,
                "rel_diff_pct": 100.0 * (vc - vf) / max(abs(vf), 1e-12),
            }
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        bias_cache.write_text(json.dumps(mesh_bias, indent=2), encoding="utf-8")

    x_truths = sample_lhs(space, n=4, seed=77)
    truth_dicts = [
        {"U_max": float(r[0]), "nu": float(r[1]), "cy": float(r[2])}
        for r in x_truths
    ]

    fine_runner = StudyRunner(
        evaluate_unsteady_fine,
        checkpoint_path=RUNS_DIR / "fine_truths",
        max_workers=2,
    )
    fine_ds = fine_runner.run(truth_dicts, space=space)

    # Calibrate on trustworthy low-bias observables: (cd_mean, cd_max, strouhal, delta_p_mean)
    # Obs noise stds include realistic measurement + small discretization allowance
    obs_stds = np.array([0.08, 0.08, 0.008, 0.05], dtype=np.float64)
    obs_cov = obs_stds ** 2
    rng = np.random.default_rng(2026)

    forward = _MultiScalarSurrogate(full_gps, CALIBRATION_QOIS)

    lap_cov_90: list[np.ndarray] = []
    lap_cov_95: list[np.ndarray] = []
    mcmc_cov_90: list[np.ndarray] = []
    mcmc_cov_95: list[np.ndarray] = []
    r_hats: list[np.ndarray] = []
    ess_list: list[np.ndarray] = []
    acc_rates: list[float] = []
    cases: list[dict[str, Any]] = []

    for i in range(len(truth_dicts)):
        theta_true = x_truths[i]
        y_fine = np.array([fine_ds.scalars[k][i] for k in CALIBRATION_QOIS], dtype=np.float64)
        y_obs = y_fine + rng.normal(0.0, obs_stds)

        lik = GaussianLikelihood(y_obs=y_obs, obs_cov=obs_cov)
        prob = CalibrationProblem(
            space=space,
            forward_model=forward,
            likelihood=lik,
            include_surrogate_variance=True,
        )

        lap = laplace_posterior(prob, n_starts=5, seed=100 + i, n_samples=2000)
        mcmc = mcmc_posterior(
            prob,
            n_samples=1500,
            n_chains=4,
            burn_in=500,
            method="adaptive_mh",
            seed=200 + i,
        )

        lap_c90 = check_empirical_coverage(lap.samples, theta_true, level=0.90)
        lap_c95 = check_empirical_coverage(lap.samples, theta_true, level=0.95)
        mc_c90 = check_empirical_coverage(mcmc.samples, theta_true, level=0.90)
        mc_c95 = check_empirical_coverage(mcmc.samples, theta_true, level=0.95)

        lap_cov_90.append(lap_c90.covered)
        lap_cov_95.append(lap_c95.covered)
        mcmc_cov_90.append(mc_c90.covered)
        mcmc_cov_95.append(mc_c95.covered)
        r_hats.append(mcmc.diagnostics.r_hat)
        ess_list.append(mcmc.diagnostics.ess)
        acc_rates.append(mcmc.acceptance_rate)

        cases.append(
            {
                "theta_true": theta_true,
                "y_obs": y_obs,
                "lap_mean": lap.mean,
                "lap_std": lap.std,
                "lap_samples": lap.samples,
                "mcmc_mean": mcmc.mean,
                "mcmc_std": mcmc.std,
                "mcmc_samples": mcmc.samples,
                "mcmc_summary": summarize_posterior(mcmc.samples, names=space.names),
            }
        )

    # Check impact of including biased `cl_max` on Truth 0
    biased_qois = (*CALIBRATION_QOIS, "cl_max")
    y_fine_b = np.array([fine_ds.scalars[k][0] for k in biased_qois], dtype=np.float64)
    obs_stds_b = np.array([0.08, 0.08, 0.008, 0.05, 0.03], dtype=np.float64)
    prob_biased = CalibrationProblem(
        space=space,
        forward_model=_MultiScalarSurrogate(full_gps, biased_qois),
        likelihood=GaussianLikelihood(y_fine_b, obs_stds_b**2),
        include_surrogate_variance=True,
    )
    lap_biased = laplace_posterior(prob_biased, n_starts=5, seed=42, n_samples=1000)
    bias_check = {
        "theta_true_0": x_truths[0].tolist(),
        "clean_lap_mean": cases[0]["lap_mean"].tolist(),
        "with_cl_max_lap_mean": lap_biased.mean.tolist(),
        "with_cl_max_lap_std": lap_biased.std.tolist(),
    }

    return {
        "param_names": space.names,
        "calibration_qois": list(CALIBRATION_QOIS),
        "obs_stds": obs_stds.tolist(),
        "n_truths": len(truth_dicts),
        "mesh_bias": mesh_bias,
        "bias_check_cl_max": bias_check,
        "laplace_cov90_per_param": np.mean(lap_cov_90, axis=0).tolist(),
        "laplace_cov95_per_param": np.mean(lap_cov_95, axis=0).tolist(),
        "laplace_cov90_overall": float(np.mean(lap_cov_90)),
        "laplace_cov95_overall": float(np.mean(lap_cov_95)),
        "mcmc_cov90_per_param": np.mean(mcmc_cov_90, axis=0).tolist(),
        "mcmc_cov95_per_param": np.mean(mcmc_cov_95, axis=0).tolist(),
        "mcmc_cov90_overall": float(np.mean(mcmc_cov_90)),
        "mcmc_cov95_overall": float(np.mean(mcmc_cov_95)),
        "max_rhat": float(np.max(r_hats)),
        "min_ess": float(np.min(ess_list)),
        "mean_acceptance": float(np.mean(acc_rates)),
        "cases": cases,
    }


def make_figures(
    ds: Any,
    snap_ds: Any,
    cv_results: dict[str, Any],
    sens: dict[str, Any],
    cal: dict[str, Any],
    ref_mesh: Any,
) -> list[str]:
    """Generate all 6 publication-quality PNG figures in docs/figures/."""
    print("[6/6] Generating 6 publication-quality figures...")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
        }
    )
    generated: list[str] = []
    n_p1 = ref_mesh.n_p1_nodes
    tri_p1 = Triangulation(ref_mesh.nodes[:n_p1, 0], ref_mesh.nodes[:n_p1, 1], ref_mesh.triangles[:, :3])

    # 1. Phase comparison: spatial fields + CV Q^2 bar chart
    fig = plt.figure(figsize=(12, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])
    field_samples = [
        ("u_mean", ds.fields["u_mean"][0][:n_p1], r"Phase-independent $\bar{u}(x,y)$"),
        ("tke_2d", ds.fields["tke_2d"][0][:n_p1], r"Phase-independent $\mathrm{TKE}_{2D}(x,y)$"),
        ("u_harm1_amp", ds.fields["u_harm1_amp"][0][:n_p1], r"1st Harmonic Amp $|u_1|(x,y)$"),
    ]
    for idx, (_fname, fvals, title) in enumerate(field_samples[:2]):
        ax = fig.add_subplot(gs[0, idx])
        tcf = ax.tricontourf(tri_p1, fvals, levels=24, cmap="viridis")
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        fig.colorbar(tcf, ax=ax, shrink=0.8)

    ax3 = fig.add_subplot(gs[1, 0])
    tcf3 = ax3.tricontourf(tri_p1, field_samples[2][1], levels=24, cmap="magma")
    ax3.set_aspect("equal")
    ax3.set_title(field_samples[2][2])
    ax3.set_xlabel("x [m]")
    ax3.set_ylabel("y [m]")
    fig.colorbar(tcf3, ax=ax3, shrink=0.8)

    ax_bar = fig.add_subplot(gs[1, 1])
    f_names = [*PHASE_INDEP_FIELDS, "u_final"]
    f_q2s = [cv_results["fields"][k]["q2"] for k in f_names]
    colors = ["#2b7bba"] * len(PHASE_INDEP_FIELDS) + ["#d62728"]
    bars = ax_bar.bar(np.arange(len(f_names)), f_q2s, color=colors)
    ax_bar.axhline(0.0, color="k", lw=0.8)
    ax_bar.set_xticks(np.arange(len(f_names)))
    ax_bar.set_xticklabels(f_names, rotation=20, ha="right")
    ax_bar.set_ylabel(r"5-Fold CV $Q^2$")
    ax_bar.set_title("Phase-Independent Fields vs Instantaneous $u_{final}$")
    ax_bar.set_ylim(min(-0.2, min(f_q2s) - 0.1), 1.12)
    ax_bar.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars, f_q2s, strict=True):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            max(val, 0.02) + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.suptitle("Unsteady Wake Fields: Phase-Independent Representations vs Instantaneous Snapshot", fontweight="bold")
    fig.tight_layout()
    p1 = FIG_DIR / "unsteady_phase_comparison.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    generated.append(str(p1.relative_to(ROOT)))

    # 2. Learning curves (6 primary scalar QoIs)
    plot_qois = ("cd_mean", "cd_max", "cl_max", "cl_rms", "strouhal", "delta_p_mean")
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2), sharex=True)
    for ax, qoi in zip(axes.ravel(), plot_qois, strict=True):
        lc = cv_results["learning_curves"][qoi]
        n_vals = lc["N"]
        ax.plot(n_vals, lc["gp_q2"], "o-", lw=2, label="GP (Matérn 5/2)")
        ax.plot(n_vals, lc["pce_q2"], "s--", lw=1.8, label="PCE (ridge)")
        ax.plot(n_vals, lc["lin_q2"], "^:", lw=1.6, label="Linear Regression")
        ax.set_title(f"Learning Curve: {qoi}")
        ax.set_ylabel(r"5-Fold CV $Q^2$")
        ax.set_ylim(min(0.5, min(lc["lin_q2"]) - 0.05), 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
    for ax in axes[1, :]:
        ax.set_xlabel("Sample size N")
    fig.suptitle("Unsteady DFG Cylinder: Surrogate Learning Curves (5-Fold CV)", fontweight="bold")
    fig.tight_layout()
    p2 = FIG_DIR / "unsteady_learning_curves.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    generated.append(str(p2.relative_to(ROOT)))

    # 3. Parity plots
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.8))
    for ax, qoi in zip(axes.ravel(), plot_qois, strict=True):
        d_gp = cv_results["scalars"][qoi]["gp"]
        yt, yp, ys = d_gp["y_true"], d_gp["y_pred"], d_gp["y_std"]
        lo, hi = float(np.min(yt)), float(np.max(yt))
        pad = 0.05 * max(hi - lo, 1e-6)
        ax.errorbar(yt, yp, yerr=1.96 * ys, fmt="o", ms=4, alpha=0.8, elinewidth=1, capsize=2, label="GP CV ± 1.96σ")
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1.2, label="1:1 line")
        ax.set_title(f"{qoi}: Q²={d_gp['q2']:.4f}, 95% cov={d_gp['cov95']:.1%}")
        ax.set_xlabel(f"True {qoi}")
        ax.set_ylabel(f"CV Predicted {qoi}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")
    fig.suptitle("5-Fold Cross-Validation Parity Plots (GP Surrogate, N=28)", fontweight="bold")
    fig.tight_layout()
    p3 = FIG_DIR / "unsteady_parity_plots.png"
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    generated.append(str(p3.relative_to(ROOT)))

    # 4. Sobol indices
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.5))
    x_pos = np.arange(len(PARAM_NAMES))
    width = 0.36
    for ax, qoi in zip(axes.ravel(), plot_qois, strict=True):
        s = sens["sobol"][qoi]
        s1 = np.array(s["S1"])
        st = np.array(s["ST"])
        s1_err = [np.maximum(0.0, s1 - np.array(s["S1_ci_low"])), np.maximum(0.0, np.array(s["S1_ci_high"]) - s1)]
        st_err = [np.maximum(0.0, st - np.array(s["ST_ci_low"])), np.maximum(0.0, np.array(s["ST_ci_high"]) - st)]
        ax.bar(x_pos - width / 2, s1, width, yerr=s1_err, capsize=3, label="$S_1$")
        ax.bar(x_pos + width / 2, st, width, yerr=st_err, capsize=3, label="$S_T$")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(PARAM_NAMES)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Sobol Index")
        ax.set_title(f"Sobol Sensitivity: {qoi}")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper right")
    fig.suptitle("Unsteady Global Sensitivity Analysis: Sobol Indices with 95% Bootstrap CIs", fontweight="bold")
    fig.tight_layout()
    p4 = FIG_DIR / "unsteady_sobol_indices.png"
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    generated.append(str(p4.relative_to(ROOT)))

    # 5. Field Sobol maps for u_mean and tke_2d
    fig, axes = plt.subplots(3, 2, figsize=(13, 7.2), sharex=True, sharey=True)
    for col, (fkey, flabel) in enumerate((("field_u_mean", r"$\bar{u}$"), ("field_tke_2d", r"$\mathrm{TKE}_{2D}$"))):
        fsob = sens[fkey]
        for row, pname in enumerate(PARAM_NAMES):
            ax = axes[row, col]
            st_p1 = np.clip(fsob.ST[row, :n_p1], 0.0, 1.0)
            tcf = ax.tricontourf(tri_p1, st_p1, levels=np.linspace(0.0, 1.0, 21), cmap="viridis")
            ax.set_aspect("equal")
            if col == 0:
                ax.set_ylabel("y [m]")
            if row == 2:
                ax.set_xlabel("x [m]")
            ax.set_title(f"{flabel} Total Sobol $S_T$: {pname}")
    cbar = fig.colorbar(tcf, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
    cbar.set_label("$S_T$")
    fig.suptitle("Spatial Total-Effect Sobol Maps for Mean Velocity and TKE", fontweight="bold")
    p5 = FIG_DIR / "unsteady_field_sobol_map.png"
    fig.savefig(p5, dpi=200, bbox_inches="tight")
    plt.close(fig)
    generated.append(str(p5.relative_to(ROOT)))

    # 6. Calibration posteriors
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6))
    case0 = cal["cases"][0]
    for j, pname in enumerate(cal["param_names"]):
        ax = axes[j]
        ax.hist(case0["mcmc_samples"][:, j], bins=28, density=True, alpha=0.55, label="MCMC")
        ax.hist(case0["lap_samples"][:, j], bins=28, density=True, histtype="step", lw=1.8, label="Laplace")
        ax.axvline(case0["theta_true"][j], color="red", ls="--", lw=1.8, label="True (fine)")
        ax.set_title(f"Posterior: {pname}")
        ax.set_xlabel(pname)
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.set_ylabel("Density")
            ax.legend(loc="upper right")

    ax_cov = axes[3]
    x_c = np.arange(2)
    w_c = 0.35
    ax_cov.bar(x_c - w_c / 2, [cal["laplace_cov90_overall"], cal["laplace_cov95_overall"]], w_c, label="Laplace")
    ax_cov.bar(x_c + w_c / 2, [cal["mcmc_cov90_overall"], cal["mcmc_cov95_overall"]], w_c, label="MCMC")
    ax_cov.axhline(0.90, color="gray", ls=":", lw=1.2, label="Nominal 90%/95%")
    ax_cov.axhline(0.95, color="gray", ls="--", lw=1.2)
    ax_cov.set_xticks(x_c)
    ax_cov.set_xticklabels(["90% CI", "95% CI"])
    ax_cov.set_ylim(0, 1.08)
    ax_cov.set_title(f"Empirical Coverage (N={cal['n_truths']})")
    ax_cov.legend(loc="lower right")
    ax_cov.grid(True, axis="y", alpha=0.3)

    fig.suptitle("No-Inverse-Crime Unsteady Calibration (Fine-Mesh Truths, Surrogate Variance Included)", fontweight="bold")
    fig.tight_layout()
    p6 = FIG_DIR / "unsteady_calibration_posteriors.png"
    fig.savefig(p6, dpi=200)
    plt.close(fig)
    generated.append(str(p6.relative_to(ROOT)))

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsteady DFG cylinder UQ study")
    parser.add_argument(
        "--stage",
        choices=("all", "probes", "campaign", "snapshots", "fine"),
        default="all",
        help="Optional stage to populate checkpoints before running full end-to-end 'all'.",
    )
    parser.add_argument(
        "--campaign-end",
        type=int,
        default=28,
        help="Run up to this many Sobol samples when populating campaign/snapshots.",
    )
    args = parser.parse_args()

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    space = make_parameter_space()
    if args.stage == "probes":
        run_probes_and_corners(space)
        return
    if args.stage == "campaign":
        x_sobol = sample_sobol(space, n=28, seed=42)
        runner = StudyRunner(evaluate_unsteady_campaign, checkpoint_path=RUNS_DIR / "campaign", max_workers=2)
        runner.run(x_sobol[: args.campaign_end], space=space)
        return
    if args.stage == "snapshots":
        x_sobol = sample_sobol(space, n=28, seed=42)
        snap_runner = StudyRunner(evaluate_snapshot_campaign, checkpoint_path=RUNS_DIR / "snapshots", max_workers=2)
        snap_runner.run(x_sobol[: args.campaign_end], space=space)
        return
    if args.stage == "fine":
        x_truths = sample_lhs(space, n=4, seed=77)
        truth_dicts = [{"U_max": float(r[0]), "nu": float(r[1]), "cy": float(r[2])} for r in x_truths]
        fine_runner = StudyRunner(evaluate_unsteady_fine, checkpoint_path=RUNS_DIR / "fine_truths", max_workers=2)
        fine_runner.run(truth_dicts[: args.campaign_end], space=space)
        return

    hopf_results, corner_results = run_probes_and_corners(space)
    ds, snap_ds = run_campaign(space)
    cv_results, full_gps, field_surrogates, ref_mesh = run_surrogates_and_cv(ds, snap_ds, space)
    sens = run_sensitivity_and_dim_check(space, full_gps, field_surrogates)
    cal = run_calibration_study(space, full_gps)
    figures = make_figures(ds, snap_ds, cv_results, sens, cal, ref_mesh)

    wall_s = time.perf_counter() - t_wall0
    cpu_s = time.process_time() - t_cpu0

    summary = {
        "n_campaign": len(ds),
        "n_campaign_ok": int(np.sum(ds.ok_mask())),
        "campaign_mean_solve_s": float(np.mean(ds.runtimes_s)),
        "hopf_probes": hopf_results,
        "corners": corner_results,
        "cv_scalars": {
            qoi: {
                "gp": {k: v for k, v in cv_results["scalars"][qoi]["gp"].items() if k not in ("y_true", "y_pred", "y_std")},
                "pce": {k: v for k, v in cv_results["scalars"][qoi]["pce"].items() if k not in ("y_true", "y_pred")},
            }
            for qoi in SCALAR_QOIS
        },
        "cv_fields": cv_results["fields"],
        "learning_curves": cv_results["learning_curves"],
        "sobol": sens["sobol"],
        "morris": sens["morris"],
        "dim_check": sens["dim_check"],
        "calibration": {k: v for k, v in cal.items() if k != "cases"},
        "figures": figures,
        "wall_seconds": wall_s,
        "cpu_seconds": cpu_s,
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RUNS_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done in {wall_s:.2f}s wall ({cpu_s:.2f}s CPU). Summary -> {summary_path}")


if __name__ == "__main__":
    main()

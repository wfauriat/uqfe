"""S6 / M3 end-to-end UQ study on the new ``ufe`` + ``uqkit`` stack (steady Newton regime, Re <= 40).

Runs:
1. 64-sample Sobol campaign on ``CylinderModel(mode="steady", level="level0", mass="consistent")`` with warm workers
   via ``LocalPoolExecutor`` (resumable store in ``runs/s6_steady``).
2. 5-fold CV for scalar GPs (``cd``, ``cl``, ``dp``, ``La`` — checking Q^2 and 90% coverage on S3's exact P2 ``La``)
   and consistent-M1 weighted POD + GP field surrogates (``vel``, ``p``, ``omega``).
3. Sensitivity analysis: given-data ``pce_sobol``, GP ``sobol``, ``active_subspace`` comparing GP gradients vs exact
   S3 ``model.gradient``, and ``field_sobol`` on velocity.
4. Non-inverse-crime Bayesian calibration against a held-out **level-1** synthetic truth using:
   (a) level-0 GP surrogate + tempered SMC (with surrogate-variance inflation), and
   (b) direct level-0 ``CylinderModel`` + Laplace using exact S3 analytic Jacobians.

Writes ``docs/verification/s6_steady_study.json``, ``docs/verification/S6_STUDY.md``, and
``docs/verification/s6_steady_study.png``.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import dataclasses  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from uqkit.calibrate import (  # noqa: E402
    ForwardMap,
    LogPosterior,
    NoiseModel,
    laplace,
    tempered_smc,
)
from uqkit.core import ParamSpace, Role, Status  # noqa: E402
from uqkit.design import Sobol  # noqa: E402
from uqkit.exec import LocalPoolExecutor, Study  # noqa: E402
from uqkit.reduce import FieldPCA  # noqa: E402
from uqkit.sensitivity import active_subspace, field_sobol, pce_sobol, sobol  # noqa: E402
from uqkit.surrogate import FieldSurrogate, GaussianProcess  # noqa: E402
from uqkit.validation import kfold  # noqa: E402

from ufe.cases import cylinder_channel  # noqa: E402
from ufe.uq import CylinderModel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "verification"
STORE = ROOT / "runs" / "s6_steady"
NAMES = ["Ubar", "nu", "tilt"]
SCALARS = ["cd", "cl", "dp", "La"]
FIELDS = ["vel", "p", "omega"]


def _field_cv_q2(U: np.ndarray, X: np.ndarray, spec, rank: int = 6, k: int = 5) -> dict[str, float]:
    """5-fold CV field Q^2 against the training-fold mean-field baseline in the spec's W-norm."""
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(U))
    folds = np.array_split(idx, k)
    err2, base2 = 0.0, 0.0
    for f in folds:
        tr = np.setdiff1d(idx, f)
        fs = FieldSurrogate(FieldPCA(), lambda: GaussianProcess(kernel="matern52"), rank=rank).fit(
            U[tr], X[tr], spec
        )
        pred = fs.predict_field(U[f])
        mean_f = X[tr].mean(axis=0, keepdims=True)
        err2 += float(np.sum(np.maximum(spec.inner(X[f] - pred, X[f] - pred), 0.0)))
        base2 += float(np.sum(np.maximum(spec.inner(X[f] - mean_f, X[f] - mean_f), 0.0)))
    pca = FieldPCA().fit(X, spec, rank=rank)
    rep = pca.reconstruction_error(X)
    return {
        "cv_q2": float(1.0 - err2 / base2),
        "cv_rel_w_err": float(np.sqrt(err2 / np.sum(np.maximum(spec.inner(X, X), 0.0)))),
        "pod_tail_rel": float(rep.tail_bound_relative),
        "rank": int(rank),
    }


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    c = abs(float(a @ b)) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(min(c, 1.0))))


def main(n_samples: int = 64, workers: int = 6) -> None:
    t0 = time.perf_counter()
    model = CylinderModel(mode="steady", level="level0", mass="consistent", fields=tuple(FIELDS))
    study = Study(model, Sobol(), STORE, seed=101)
    with LocalPoolExecutor(workers=workers, blas_threads=1) as ex:
        ds = study.run(ex, n=n_samples)
    wall_campaign = time.perf_counter() - t0
    ok = ds.status == Status.OK
    n_ok = int(ok.sum())
    U = ds.U[ok]
    Y = ds.scalars[ok]
    print(f"Campaign: {n_ok}/{ds.n} OK in {wall_campaign:.1f}s (mean cost {ds.cost[ok].mean():.2f}s/sample)")

    # 1. Scalar surrogate CV (Q^2 and 90% interval coverage)
    scalar_cv = {}
    for j, name in enumerate(SCALARS):
        cv = kfold(lambda: GaussianProcess(kernel="matern52"), U, Y[:, [j]], k=5, seed=0)
        m = cv.metrics()
        scalar_cv[name] = {"q2": round(float(m["q2"]), 6), "nrmse": round(float(m["nrmse"]), 6),
                           "cov90": round(float(m["coverage"]), 4)}
    print("Scalar 5-fold CV:", scalar_cv)

    # 2. Field surrogate CV in consistent M1 L2 norm
    field_cv = {}
    for fk in FIELDS:
        field_cv[fk] = _field_cv_q2(U, np.asarray(ds.fields[fk])[ok], ds.field_specs[fk], rank=6, k=5)
    print("Field 5-fold CV:", {k: round(v["cv_q2"], 6) for k, v in field_cv.items()})

    # 3. Sensitivity analysis (PCE-Sobol, GP-Sobol, Active Subspace GP vs exact S3 gradients, field Sobol)
    rng = np.random.default_rng(7)
    gp_all = GaussianProcess(kernel="matern52", shared_kernel=False).fit(U, Y)
    r_sob = sobol(gp_all, None, 2048, rng, n_boot=50, names=NAMES)
    sens = {}
    for j, name in enumerate(SCALARS):
        rp = pce_sobol(U, Y[:, j], degree=4, names=NAMES)
        sens[name] = {
            "S1_gp": np.round(r_sob.S1[:, j], 4).tolist(),
            "ST_gp": np.round(r_sob.ST[:, j], 4).tolist(),
            "ST_pce": np.round(rp.ST, 4).tolist(),
        }

    # Active subspace of cd: GP gradient vs exact S3 model.gradient on 16 Sobol points
    u_grad = U[:16]
    th_grad = model.space.from_unit(u_grad)
    scales = np.array([p.dist.b - p.dist.a for p in model.space.params])
    G_exact = np.array([model.gradient(th)["cd"] * scales for th in th_grad])
    as_exact = active_subspace(G_exact, n_boot=0)
    as_gp = active_subspace(gp_all, U=u_grad, output=0, n_boot=0)
    as_angle = _angle_deg(as_exact.eigenvectors[:, 0], as_gp.eigenvectors[:, 0])
    print(f"Active subspace (cd): angle(exact S3 grad, GP grad) = {as_angle:.3f} deg")

    fs_vel = FieldSurrogate(FieldPCA(), lambda: GaussianProcess(kernel="matern52"), rank=6).fit(
        U, np.asarray(ds.fields["vel"])[ok], ds.field_specs["vel"]
    )
    r_fsob = field_sobol(fs_vel.predict_field, 1024, np.random.default_rng(3),
                         spec=ds.field_specs["vel"], d=3, names=NAMES, n_boot=0)

    # 4. Non-inverse-crime calibration against a level-1 truth
    theta_true = np.array([0.21, 1.05e-3, 0.08])
    m_l1 = CylinderModel(mode="steady", level="level1", mass="consistent", fields=("vel",))
    t_l1 = time.perf_counter()
    res_l1 = m_l1.evaluate(theta_true)
    assert res_l1.ok, res_l1.message
    y_clean_l1 = np.array([res_l1.scalars[k] for k in SCALARS])
    res_l0_true = model.evaluate(theta_true)
    y_clean_l0 = np.array([res_l0_true.scalars[k] for k in SCALARS])
    rel_disc = np.abs(y_clean_l1 - y_clean_l0) / np.maximum(np.abs(y_clean_l1), 1e-6)
    print(f"Level-1 truth computed in {time.perf_counter() - t_l1:.1f}s; L0 vs L1 rel diff: {np.round(rel_disc, 5)}")

    rel_noise = 0.01
    sig = rel_noise * np.maximum(np.abs(y_clean_l1), 0.02)
    y_obs = y_clean_l1 + sig * np.random.default_rng(123).standard_normal(len(SCALARS))
    cal_sp = ParamSpace(tuple(dataclasses.replace(p, role=Role.CALIBRATE) for p in model.space.params))
    noise = NoiseModel.diagonal(sig)

    # (a) level-0 GP surrogate + tempered SMC (with surrogate-variance inflation)
    fwd_gp = ForwardMap(gp_all, cal_sp)
    lp_gp = LogPosterior(fwd_gp, y_obs, noise, surrogate_variance=True)
    t_smc = time.perf_counter()
    post_smc = tempered_smc(lp_gp, n_particles=1200, seed=0)
    wall_smc = time.perf_counter() - t_smc

    # (b) direct level-0 CylinderModel + Laplace with exact S3 analytic Jacobians
    # Warm-start from the GP SMC posterior mean and keep n_samples small because uqkit.laplace evaluates logpdf_z on
    # every drawn sample; exact Laplace MAP and cov_theta come directly from the Gauss-Newton Hessian.
    m_cal = CylinderModel(mode="steady", level="level0", space=cal_sp, fields=())
    fwd_fe = ForwardMap(m_cal, output=tuple(SCALARS))
    assert fwd_fe.has_analytic_jacobian
    lp_fe = LogPosterior(fwd_fe, y_obs, noise)
    z0_fe = lp_fe.to_z(post_smc.mean()[None, :])[0]
    t_lap = time.perf_counter()
    post_lap = laplace(lp_fe, n_samples=10, n_starts=1, z0=z0_fe, seed=0)
    wall_lap = time.perf_counter() - t_lap
    lap_mean = np.asarray(post_lap.diagnostics["theta_map"], float)
    lap_std = np.sqrt(np.diag(np.asarray(post_lap.diagnostics["cov_theta"], float)))
    print(f"Calibration: SMC(GP) {wall_smc:.1f}s mean={np.round(post_smc.mean(), 5)}, "
          f"Laplace(FE+S3 grad) {wall_lap:.1f}s mean={np.round(lap_mean, 5)}, "
          f"truth={theta_true}")

    # Save JSON summary
    summary = {
        "n_samples": int(ds.n),
        "n_ok": n_ok,
        "workers": workers,
        "campaign_wall_s": round(wall_campaign, 2),
        "mean_sample_cost_s": round(float(ds.cost[ok].mean()), 3),
        "scalar_cv": scalar_cv,
        "field_cv": {k: {mk: round(mv, 6) if isinstance(mv, float) else mv for mk, mv in v.items()}
                     for k, v in field_cv.items()},
        "sensitivity": sens,
        "active_subspace_cd": {
            "exact_s3_w1": np.round(as_exact.eigenvectors[:, 0], 4).tolist(),
            "gp_w1": np.round(as_gp.eigenvectors[:, 0], 4).tolist(),
            "angle_deg": round(as_angle, 4),
            "exact_eigvals": [float(f"{v:.3e}") for v in as_exact.eigenvalues],
        },
        "field_sobol_vel": {
            "S1_agg": np.round(r_fsob.S1_agg, 4).tolist(),
            "ST_agg": np.round(r_fsob.ST_agg, 4).tolist(),
        },
        "calibration_level1_truth": {
            "theta_true": theta_true.tolist(),
            "y_clean_level1": np.round(y_clean_l1, 6).tolist(),
            "y_clean_level0": np.round(y_clean_l0, 6).tolist(),
            "l0_vs_l1_rel_diff": np.round(rel_disc, 5).tolist(),
            "noise_sd": np.round(sig, 6).tolist(),
            "smc_gp": {
                "wall_s": round(wall_smc, 2),
                "mean": [float(f"{v:.6g}") for v in post_smc.mean()],
                "std": [float(f"{v:.4g}") for v in post_smc.std()],
                "z_err": np.round((post_smc.mean() - theta_true) / post_smc.std(), 2).tolist(),
            },
            "laplace_fe_analytic": {
                "wall_s": round(wall_lap, 2),
                "mean": [float(f"{v:.6g}") for v in lap_mean],
                "std": [float(f"{v:.4g}") for v in lap_std],
                "z_err": np.round((lap_mean - theta_true) / lap_std, 2).tolist(),
            },
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "s6_steady_study.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Summary figure
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.9), layout="constrained")
    # Panel 1: Sobol ST comparison across scalars
    x = np.arange(len(NAMES))
    w = 0.18
    for j, name in enumerate(SCALARS):
        axs[0].bar(x + (j - 1.5) * w, sens[name]["ST_gp"], w, label=name)
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(NAMES)
    axs[0].set_ylim(0, 1.05)
    axs[0].set_ylabel("Total Sobol index $S_T$")
    axs[0].set_title("Steady QoIs: global sensitivity")
    axs[0].legend(frameon=False, fontsize=8)

    # Panel 2: Field Sobol map of u-velocity wrt Ubar
    setup = cylinder_channel.setup(model.base_config)
    tri = mtri.Triangulation(setup.mesh.points[:, 0], setup.mesh.points[:, 1], setup.mesh.cells)
    z = np.asarray(r_fsob.ST)[0].reshape(ds.field_specs["vel"].n_nodes, 2)[:, 0]
    tc = axs[1].tricontourf(tri, np.clip(z, 0, 1), levels=np.linspace(0, 1, 11), cmap="viridis")
    g = cylinder_channel.DFG
    axs[1].add_patch(plt.Circle((g["cx"], g["cy"]), g["R"], color="white", zorder=5))
    axs[1].set_xlim(0, 1.6)
    axs[1].set_aspect("equal")
    axs[1].set_title(f"Velocity $S_T$[Ubar] (agg {r_fsob.ST_agg[0]:.3f})")
    fig.colorbar(tc, ax=axs[1], shrink=0.8)

    # Panel 3: Calibration posterior comparison (normalised to prior width)
    lo = np.array([p.dist.a for p in model.space.params])
    hi = np.array([p.dist.b for p in model.space.params])
    u_true = (theta_true - lo) / (hi - lo)
    u_smc = (post_smc.mean() - lo) / (hi - lo)
    s_smc = post_smc.std() / (hi - lo)
    u_lap = (lap_mean - lo) / (hi - lo)
    s_lap = lap_std / (hi - lo)
    y_pos = np.arange(len(NAMES))
    axs[2].errorbar(u_smc, y_pos - 0.12, xerr=1.96 * s_smc, fmt="o", capsize=3, label="SMC (L0 GP)")
    axs[2].errorbar(u_lap, y_pos + 0.12, xerr=1.96 * s_lap, fmt="s", capsize=3, label="Laplace (L0 FE + S3 grad)")
    axs[2].scatter(u_true, y_pos, marker="*", s=110, c="black", zorder=5, label="L1 truth")
    axs[2].set_yticks(y_pos)
    axs[2].set_yticklabels(NAMES)
    axs[2].set_xlim(0, 1)
    axs[2].set_xlabel("Normalised parameter (prior [0, 1])")
    axs[2].set_title("Level-1 truth calibration (95% CI)")
    axs[2].legend(frameon=False, fontsize=7.5, loc="upper left")

    fig.suptitle(f"S6 / M3 end-to-end steady study ({n_ok} level-0 Newton runs, "
                 f"mean {ds.cost[ok].mean():.2f} s/run)", fontsize=11)
    fig.savefig(OUT_DIR / "s6_steady_study.png", dpi=150)
    plt.close(fig)

    # Markdown report
    md = [
        "# S6 / M3 end-to-end study — `ufe` (Newton + S3 sensitivities) wrapped in `uqkit`",
        "",
        f"Generated by `benchmarks/s6_steady_study.py`: **{n_ok}/{ds.n} OK** steady Newton runs on `level0` "
        f"(Re ≈ 6.7–40, consistent P1 mass matrix `M1`), wall time **{wall_campaign:.1f} s** on {workers} warm workers "
        f"(mean **{ds.cost[ok].mean():.2f} s/run**).",
        "",
        "## 1. Surrogate cross-validation (5-fold)",
        "",
        "| Output | 5-fold $Q^2$ | NRMSE / rel $W$-err | 90% cov / POD tail |",
        "|---|---|---|---|",
    ]
    for k in SCALARS:
        v = scalar_cv[k]
        md.append(f"| `{k}` | {v['q2']:.6f} | {v['nrmse']:.5f} | cov90 = {v['cov90']:.3f} |")
    for k in FIELDS:
        v = field_cv[k]
        md.append(f"| `{k}` (field, rank {v['rank']}) | {v['cv_q2']:.6f} | {v['cv_rel_w_err']:.5f} | "
                  f"POD tail = {v['pod_tail_rel']:.5f} |")
    md += [
        "",
        "## 2. Sensitivity & active subspace",
        "",
        f"- Active subspace of $C_D$: leading eigenvector from GP gradients agrees with exact S3 `model.gradient` "
        f"to **{as_angle:.3f}°**.",
        f"- Velocity field aggregated total Sobol indices (`Ubar`, `nu`, `tilt`): "
        f"`{summary['field_sobol_vel']['ST_agg']}`.",
        "",
        "## 3. Non-inverse-crime calibration (truth from `level1`, inverted on `level0`)",
        "",
        f"- Truth: `Ubar={theta_true[0]}`, `nu={theta_true[1]}`, `tilt={theta_true[2]}` "
        f"(L0 vs L1 relative discrepancy on `cd, cl, dp, La`: `{np.round(rel_disc, 5).tolist()}`).",
        f"- **SMC (level-0 GP + variance inflation, {wall_smc:.1f} s)**: "
        f"mean `{summary['calibration_level1_truth']['smc_gp']['mean']}`, "
        f"z-errors `{summary['calibration_level1_truth']['smc_gp']['z_err']}`.",
        f"- **Laplace (direct level-0 FE + exact S3 analytic Jacobians, {wall_lap:.1f} s)**: mean "
        f"`{summary['calibration_level1_truth']['laplace_fe_analytic']['mean']}`, "
        f"z-errors `{summary['calibration_level1_truth']['laplace_fe_analytic']['z_err']}`.",
        "",
        "![S6 steady study](s6_steady_study.png)",
        "",
    ]
    (OUT_DIR / "S6_STUDY.md").write_text("\n".join(md))
    print(f"Wrote {OUT_DIR / 'S6_STUDY.md'} and {OUT_DIR / 's6_steady_study.png'}")


if __name__ == "__main__":
    main()

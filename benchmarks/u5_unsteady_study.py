"""U5 calibration study on the 80 clean unsteady level0 runs from the joint campaign.

Tests:
  A. O1 validation: FieldSurrogate wake-sensor z-scores & 90% coverage with
     ``include_truncation=True`` vs ``False`` (held-out unsteady runs).
  B. Scalar-only vs scalar + wake-sensor calibration in 7-D, plus an
     all-engines check (Laplace, SMC, AM, ensemble, HMC) on a 4-D subset
     (testing O2 x0="map", O3 ensemble rhat/ess, O4 laplace eval_logp=False).
  C. Optional ``--level1`` non-inverse-crime check against fresh level-1
     unsteady truth runs (cached under ``campaign/u5_level1/``).

Usage:
  unset PYTHONPATH
  .venv/bin/python benchmarks/u5_unsteady_study.py
  .venv/bin/python benchmarks/u5_unsteady_study.py --level1 --workers 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

import campaign_analysis as ca  # noqa: E402
from uqkit.calibrate import (  # noqa: E402
    ForwardMap,
    LogPosterior,
    NoiseModel,
    ObservationOperator,
    adaptive_metropolis,
    ensemble_sampler,
    hmc,
    laplace,
    tempered_smc,
)
from uqkit.core import Param, ParamSpace, Role, Uniform  # noqa: E402
from uqkit.reduce import FieldPCA  # noqa: E402
from uqkit.surrogate import FieldSurrogate, GaussianProcess  # noqa: E402

SCALARS = ("St", "cd_mean", "cl_rms", "dp_mean")


def build_space(role: Role = Role.CALIBRATE) -> ParamSpace:
    params = []
    for k in ca.NAMES:
        lo, hi = ca.BOX[k]
        params.append(Param(k, Uniform(lo, hi), role=role, nominal=0.5 * (lo + hi)))
    return ParamSpace(params)


def load_clean_unsteady(campaign_dir: str):
    design = ca.read_design(os.path.join(campaign_dir, "design_stability.csv"))
    runs, _ = ca.load_runs(os.path.join(campaign_dir, "runs"), design)
    susp = ca.suspects(runs)
    clean_ids = sorted(
        i for i, r in runs.items()
        if r["regime"] == "unsteady" and r["status"] == "OK" and i not in susp
    )
    specs, _ = ca.template_specs(runs[clean_ids[0]]["path"], unsteady_K=16)
    thetas = np.array([design[i]["theta"] for i in clean_ids])
    U = ca.to_unit(thetas)
    Y_scal = {
        s: np.array([runs[i]["summary"][s] for i in clean_ids], float)
        for s in SCALARS
    }
    X_vel = np.stack([ca.load_field(runs[i]["path"], "vel_mean") for i in clean_ids])
    return clean_ids, design, runs, specs, thetas, U, Y_scal, X_vel


def wake_probe_nodes(coords: np.ndarray, n_probes: int = 8) -> np.ndarray:
    """Pick ``n_probes`` well-spaced wake nodes in [0.30, 1.20] x [0.10, 0.32]."""
    mask = (
        (coords[:, 0] >= 0.30) & (coords[:, 0] <= 1.20)
        & (coords[:, 1] >= 0.10) & (coords[:, 1] <= 0.32)
    )
    cand = np.where(mask)[0]
    targets = np.array([
        [0.35, 0.20], [0.50, 0.16], [0.50, 0.25], [0.70, 0.20],
        [0.85, 0.15], [0.85, 0.26], [1.05, 0.20], [1.18, 0.22],
    ])[:n_probes]
    chosen = []
    for pt in targets:
        d2 = np.sum((coords[cand] - pt) ** 2, axis=1)
        for idx in cand[np.argsort(d2)]:
            if int(idx) not in chosen:
                chosen.append(int(idx))
                break
    return np.array(chosen, dtype=int)


def run_o1_cv(U: np.ndarray, X_vel: np.ndarray, spec, probe_nodes: np.ndarray,
              n_folds: int = 5, rank: int = 10, seed: int = 0) -> dict:
    """K-fold CV of FieldSurrogate wake-sensor z-scores with/without truncation variance."""
    n = len(U)
    perm = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(perm, n_folds)
    # velocity has 2 components per node -> flattened indices in (n_nodes * 2,)
    comp_idx = np.sort(np.concatenate([2 * probe_nodes, 2 * probe_nodes + 1]))

    z_with, z_without = [], []
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        fs = FieldSurrogate(
            FieldPCA(),
            lambda: GaussianProcess("matern52", n_restarts=2, seed=seed),
            rank=rank,
        ).fit(U[tr], X_vel[tr], spec)
        mu, sd_with = fs.predict_field(U[te], return_std=True, include_truncation=True)
        _, sd_no = fs.predict_field(U[te], return_std=True, include_truncation=False)
        y_te = X_vel[te].reshape(len(te), -1)[:, comp_idx]
        m_te = mu.reshape(len(te), -1)[:, comp_idx]
        s_with = np.maximum(sd_with.reshape(len(te), -1)[:, comp_idx], 1e-12)
        s_no = np.maximum(sd_no.reshape(len(te), -1)[:, comp_idx], 1e-12)
        z_with.append((y_te - m_te) / s_with)
        z_without.append((y_te - m_te) / s_no)

    zw = np.concatenate(z_with, axis=0)
    zn = np.concatenate(z_without, axis=0)
    return {
        "n_runs": int(n),
        "n_probes": int(len(probe_nodes)),
        "rank": int(rank),
        "with_truncation": {
            "rms_z": float(np.sqrt(np.mean(zw ** 2))),
            "max_abs_z": float(np.max(np.abs(zw))),
            "cov90": float(np.mean(np.abs(zw) <= 1.6448536269514722)),
        },
        "without_truncation": {
            "rms_z": float(np.sqrt(np.mean(zn ** 2))),
            "max_abs_z": float(np.max(np.abs(zn))),
            "cov90": float(np.mean(np.abs(zn) <= 1.6448536269514722)),
        },
        "z_with": zw.ravel(),
        "z_without": zn.ravel(),
    }


def _fit_scalar_gp(U_tr: np.ndarray, Y_scal: dict[str, np.ndarray], tr: np.ndarray,
                   seed: int = 0) -> GaussianProcess:
    Y = np.column_stack([Y_scal[s][tr] for s in SCALARS])
    return GaussianProcess("matern52", n_restarts=2, seed=seed).fit(U_tr, Y)


def _coverage_summary(post, theta_true: np.ndarray, names: list[str]) -> dict:
    q = post.quantile([0.05, 0.5, 0.95])
    m, sd = post.mean(), post.std()
    return {
        n: {
            "true": float(theta_true[j]),
            "mean": float(m[j]),
            "sd": float(sd[j]),
            "q05": float(q[0, j]),
            "q95": float(q[2, j]),
            "in90": bool(q[0, j] <= theta_true[j] <= q[2, j]),
            "z_err": float((m[j] - theta_true[j]) / max(sd[j], 1e-12)),
        }
        for j, n in enumerate(names)
    }


# Chain-convergence thresholds used to flag MCMC engines in the report.
RHAT_OK = 1.05
ESS_OK = 100.0


def _engine_entry(post, theta_true: np.ndarray, names: list[str]) -> dict:
    """Coverage summary plus chain diagnostics; ``None`` where the engine has no chains.

    R-hat / chain ESS are only meaningful for chain-based engines: for Laplace and SMC they
    are reported as ``None`` (n/a) rather than defaulted, and the Kish weight ESS is given
    separately as ``ess_weights``.
    """
    params = post.summary()["params"].values()
    rh = [v["rhat"] for v in params if "rhat" in v]
    es = [v["ess"] for v in params if "ess" in v]
    rhat_max = float(max(rh)) if rh else None
    ess_min = float(min(es)) if es else None
    converged = None if rhat_max is None or ess_min is None \
        else bool(rhat_max <= RHAT_OK and ess_min >= ESS_OK)
    return {
        "summary": _coverage_summary(post, theta_true, names),
        "rhat_max": rhat_max,
        "ess_min": ess_min,
        "ess_weights": float(post.ess),
        "chains_converged": converged,
    }


class CombinedTarget:
    """Sum of two LogPosteriors' likelihoods over a shared prior (``lp_a``'s); SMC-compatible."""

    def __init__(self, lp_a: LogPosterior, lp_b: LogPosterior):
        self.lp_a, self.lp_b = lp_a, lp_b
        self.dim = lp_a.dim
        self.names = lp_a.names

    def sample_prior_z(self, n, rng):
        return self.lp_a.sample_prior_z(n, rng)

    def to_physical(self, Z):
        return self.lp_a.to_physical(Z)

    def logprior_z(self, Z):
        return self.lp_a.logprior_z(Z)

    def loglik_z(self, Z):
        return self.lp_a.loglik_z(Z) + self.lp_b.loglik_z(Z)

    def logpdf_z(self, Z):
        return self.logprior_z(Z) + self.loglik_z(Z)


CAL4 = ("Ubar", "R", "cy", "aspect")


def default_holdout(U: np.ndarray) -> int:
    """Interior held-out point: the run closest to the centre of the unit box."""
    return int(np.argmin(np.sum((U - 0.5) ** 2, axis=1)))


def build_heldout_targets(U: np.ndarray, thetas: np.ndarray, Y_scal: dict[str, np.ndarray],
                          X_vel: np.ndarray, spec, probe_nodes: np.ndarray, hold: int,
                          seed: int = 0, rel_noise: float = 0.01) -> dict:
    """Surrogates fitted without run ``hold`` and the 7-D / 4-D calibration targets for it.

    Data are the (noiseless) level-0 outputs of run ``hold``; ``rel_noise`` sets the assumed
    measurement noise (relative for scalars, relative to the probe spread for wake probes).
    """
    tr = np.setdiff1d(np.arange(len(U)), [hold])
    theta_true = thetas[hold]

    gps = _fit_scalar_gp(U[tr], Y_scal, tr, seed=seed)
    fs_vel = FieldSurrogate(
        FieldPCA(), lambda: GaussianProcess("matern52", n_restarts=2, seed=seed), rank=10
    ).fit(U[tr], X_vel[tr], spec)

    space7 = build_space(Role.CALIBRATE)
    y_scal_true = np.array([Y_scal[s][hold] for s in SCALARS], float)
    sig_scal = np.maximum(rel_noise * np.abs(y_scal_true), 1e-4)
    lp_scal7 = LogPosterior(
        ForwardMap(gps, space7), y_scal_true, NoiseModel.diagonal(sig_scal), surrogate_variance=True
    )

    # 8 wake velocity probes -> 2*8 = 16 sensor values
    comp_idx = np.sort(np.concatenate([2 * probe_nodes, 2 * probe_nodes + 1]))
    H_vel = ObservationOperator.select(comp_idx, int(np.prod(spec.sample_shape)))
    y_vel_true = X_vel[hold].reshape(-1)[comp_idx]
    sig_vel = np.full(len(comp_idx), rel_noise * max(float(np.std(y_vel_true)), 1e-2))
    lp_vel7 = LogPosterior(
        ForwardMap(fs_vel, space7, operator=H_vel), y_vel_true, NoiseModel.diagonal(sig_vel),
        surrogate_variance=True,
    )

    # 4-D subset: calibrate CAL4, fix (nu, tilt, angle) at truth
    fixed4 = {k: float(theta_true[ca.NAMES.index(k)]) for k in ca.NAMES if k not in CAL4}
    space4 = ParamSpace([
        Param(k, Uniform(*ca.BOX[k]), role=Role.CALIBRATE if k in CAL4 else Role.NUISANCE,
              nominal=float(theta_true[j]))
        for j, k in enumerate(ca.NAMES)
    ])
    lp_scal4 = LogPosterior(
        ForwardMap(gps, space4, fixed=fixed4), y_scal_true, NoiseModel.diagonal(sig_scal),
        surrogate_variance=True,
    )
    return {
        "hold": hold, "theta_true": theta_true,
        "theta4_true": np.array([theta_true[ca.NAMES.index(k)] for k in CAL4]),
        "gps": gps, "fs_vel": fs_vel, "comp_idx": comp_idx,
        "y_scal": y_scal_true, "sig_scal": sig_scal, "y_vel": y_vel_true, "sig_vel": sig_vel,
        "lp_scal7": lp_scal7, "lp_vel7": lp_vel7, "comb7": CombinedTarget(lp_scal7, lp_vel7),
        "lp_scal4": lp_scal4,
    }


def run_engines_4d(lp_scal4: LogPosterior, seed: int = 0) -> dict:
    return {
        "laplace": laplace(lp_scal4, n_samples=1000, seed=seed),
        "tempered_smc": tempered_smc(lp_scal4, n_particles=1000, seed=seed),
        "adaptive_metropolis": adaptive_metropolis(lp_scal4, n_samples=2000, n_chains=4, seed=seed),
        "ensemble_sampler": ensemble_sampler(lp_scal4, n_walkers=16, n_steps=1500, seed=seed),
        "hmc": hmc(lp_scal4, n_samples=400, n_warmup=300, n_chains=3, n_leapfrog=5, seed=seed),
    }


def run_heldout_calibration(U: np.ndarray, thetas: np.ndarray, Y_scal: dict[str, np.ndarray],
                            X_vel: np.ndarray, spec, probe_nodes: np.ndarray,
                            seed: int = 0) -> dict:
    """Compare 7-D scalar-only vs scalar+sensor calibration, and 4-D all-engines check."""
    hold = default_holdout(U)
    t = build_heldout_targets(U, thetas, Y_scal, X_vel, spec, probe_nodes, hold, seed=seed)
    theta_true = t["theta_true"]
    smc_scal7 = tempered_smc(t["lp_scal7"], n_particles=1200, seed=seed)
    smc_comb7 = tempered_smc(t["comb7"], n_particles=1200, seed=seed)
    engines4 = run_engines_4d(t["lp_scal4"], seed=seed)

    return {
        "heldout_index": hold,
        "theta_true": {k: float(theta_true[j]) for j, k in enumerate(ca.NAMES)},
        "scalar_only_7d": _coverage_summary(smc_scal7, theta_true, list(ca.NAMES)),
        "scalar_plus_wake_7d": _coverage_summary(smc_comb7, theta_true, list(ca.NAMES)),
        "engines_4d": {name: _engine_entry(p, t["theta4_true"], list(CAL4))
                       for name, p in engines4.items()},
        "_posts": {"smc_scal7": smc_scal7, "smc_comb7": smc_comb7, "theta_true": theta_true,
                   "engines4": engines4, "targets": t},
    }


def run_level1_check(U: np.ndarray, Y_scal: dict[str, np.ndarray], thetas: np.ndarray,
                     out_dir: str, n_truth: int = 2, workers: int = 2, seed: int = 0) -> list[dict]:
    """Optional non-inverse-crime check: run ``n_truth`` level-1 unsteady simulations."""
    from ufe.cases import PRESETS
    from ufe.runner import run as run_ufe

    # Pick interior unsteady points from the 80 clean runs
    order = np.argsort(np.sum((U - 0.5) ** 2, axis=1))[:n_truth]
    gps = _fit_scalar_gp(U, Y_scal, np.arange(len(U)), seed=seed)
    results = []
    base_cfg = PRESETS["dfg-2d2"]

    for idx in order:
        th = {k: float(thetas[idx, j]) for j, k in enumerate(ca.NAMES)}
        cfg = base_cfg.replace(
            mesh={"level": "level1", "morph": True,
                  "geometry": {k: th[k] for k in ca.GEOM}},
            physics={k: th[k] for k in ca.PHYS},
            numerics={"T": 14.0, "dt": 3.5e-4},
            outputs={"t_avg": 8.0, "save_fields": False},
        )
        t0 = time.perf_counter()
        r = run_ufe(cfg, out_dir=os.path.join(out_dir, "runs"))
        wall = time.perf_counter() - t0
        y_l1 = np.array([float(r.summary[s]) for s in SCALARS])
        sig = np.maximum(0.01 * np.abs(y_l1), 1e-4)

        cal4 = CAL4
        fixed4 = {k: th[k] for k in ca.NAMES if k not in cal4}
        space4 = ParamSpace([
            Param(k, Uniform(*ca.BOX[k]), role=Role.CALIBRATE if k in cal4 else Role.NUISANCE,
                  nominal=th[k])
            for k in ca.NAMES
        ])
        theta4_true = np.array([th[k] for k in cal4])
        fwd = ForwardMap(gps, space4, fixed=fixed4)
        lp = LogPosterior(fwd, y_l1, NoiseModel.diagonal(sig), surrogate_variance=True)
        post = tempered_smc(lp, n_particles=1200, seed=seed)
        results.append({
            "design_index": int(idx),
            "level1_status": str(r.status.name),
            "level1_wall_s": round(wall, 1),
            "y_level1": {s: float(y_l1[j]) for j, s in enumerate(SCALARS)},
            "y_level0": {s: float(Y_scal[s][idx]) for s in SCALARS},
            "posterior_4d": _coverage_summary(post, theta4_true, list(cal4)),
        })
    return results


def plot_summary(o1: dict, cal: dict, out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), constrained_layout=True)

    # Panel 1: O1 wake-sensor z-score histogram
    ax = axes[0]
    bins = np.linspace(-5, 5, 41)
    ax.hist(np.clip(o1["z_without"], -5, 5), bins=bins, density=True, alpha=0.45,
            label=f"reg only (cov90={o1['without_truncation']['cov90']:.2f})")
    ax.hist(np.clip(o1["z_with"], -5, 5), bins=bins, density=True, alpha=0.55,
            label=f"+trunc (cov90={o1['with_truncation']['cov90']:.2f})")
    xs = np.linspace(-4, 4, 200)
    ax.plot(xs, np.exp(-0.5 * xs ** 2) / np.sqrt(2 * np.pi), "k--", lw=1.2, label="N(0,1)")
    ax.set_title("O1: Wake-sensor standardized error (5-fold CV)")
    ax.set_xlabel("z = (y_true - mu) / sd")
    ax.legend(fontsize=8)

    # Panel 2 & 3: 7-D posterior sd reduction (scalar-only vs scalar + wake sensors)
    smc_s = cal["_posts"]["smc_scal7"]
    smc_c = cal["_posts"]["smc_comb7"]
    th_true = cal["_posts"]["theta_true"]
    span = ca.HI - ca.LO
    sd_s = smc_s.std() / span
    sd_c = smc_c.std() / span
    x = np.arange(len(ca.NAMES))
    ax = axes[1]
    ax.bar(x - 0.18, sd_s, width=0.35, label="scalar only (4 QoIs)")
    ax.bar(x + 0.18, sd_c, width=0.35, label="scalar + 8 wake probes")
    ax.set_xticks(x, ca.NAMES, rotation=30, ha="right")
    ax.set_ylabel("posterior sd / box width")
    ax.set_title("7-D parameter identifiability")
    ax.legend(fontsize=8)

    ax = axes[2]
    z_s = (smc_s.mean() - th_true) / np.maximum(smc_s.std(), 1e-12)
    z_c = (smc_c.mean() - th_true) / np.maximum(smc_c.std(), 1e-12)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhspan(-1.645, 1.645, color="0.9", label="90% band")
    ax.plot(x - 0.1, z_s, "o", label="scalar only")
    ax.plot(x + 0.1, z_c, "s", label="scalar + wake")
    ax.set_xticks(x, ca.NAMES, rotation=30, ha="right")
    ax.set_ylabel("(post mean - true) / post sd")
    ax.set_title(f"Held-out run i={cal['heldout_index']} recovery")
    ax.legend(fontsize=8)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="campaign")
    ap.add_argument("--out", default="campaign/u5_unsteady")
    ap.add_argument("--level1", action="store_true", help="also run level-1 truth check")
    ap.add_argument("--n-level1", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    clean_ids, _, _, specs, thetas, U, Y_scal, X_vel = load_clean_unsteady(args.campaign)
    probes = wake_probe_nodes(specs["vel"].coords, n_probes=8)

    o1 = run_o1_cv(U, X_vel, specs["vel"], probes, seed=args.seed)
    cal = run_heldout_calibration(U, thetas, Y_scal, X_vel, specs["vel"], probes, seed=args.seed)
    l1 = run_level1_check(
        U, Y_scal, thetas, os.path.join(args.campaign, "u5_level1"),
        n_truth=args.n_level1, workers=args.workers, seed=args.seed,
    ) if args.level1 else None

    fig_path = os.path.join(args.out, "fig_u5_unsteady.png")
    plot_summary(o1, cal, fig_path)

    payload = {
        "n_unsteady_clean": len(clean_ids),
        "o1_cv": {k: v for k, v in o1.items() if not k.startswith("z_")},
        "heldout_calibration": {k: v for k, v in cal.items() if k != "_posts"},
        "level1_check": l1,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(payload, f, indent=2)

    lines = [
        "# Unsteady U5 calibration study (80 clean level0 runs)",
        "",
        f"Wall time: {payload['wall_s']} s",
        "",
        "## A. O1 wake-sensor 5-fold CV (8 probes, vel_mean, rank 10)",
        f"- without truncation var: rms_z = {o1['without_truncation']['rms_z']:.3f}, "
        f"max|z| = {o1['without_truncation']['max_abs_z']:.2f}, "
        f"cov90 = {o1['without_truncation']['cov90']:.3f}",
        f"- with truncation var:    rms_z = {o1['with_truncation']['rms_z']:.3f}, "
        f"max|z| = {o1['with_truncation']['max_abs_z']:.2f}, "
        f"cov90 = {o1['with_truncation']['cov90']:.3f}",
        "",
        f"## B. Held-out calibration (run i={cal['heldout_index']})",
        "| param | 7-D scalar sd | 7-D scalar+wake sd | 7-D scalar+wake in90 |",
        "|---|---|---|---|",
    ]
    for k in ca.NAMES:
        s7 = cal["scalar_only_7d"][k]
        c7 = cal["scalar_plus_wake_7d"][k]
        lines.append(f"| `{k}` | {s7['sd']:.4g} | {c7['sd']:.4g} | {c7['in90']} |")
    lines += [
        "",
        "### 4-D subset `(Ubar, R, cy, aspect)` across engines (O2/O3/O4 check)",
        f"Chain diagnostics are n/a for non-chain engines; converged = "
        f"max R-hat <= {RHAT_OK} and min chain ESS >= {ESS_OK:.0f}.",
        "",
        "| engine | max R-hat | min chain ESS | weight ESS | converged | outside 90% CI |",
        "|---|---|---|---|---|---|",
    ]

    def _fmt(x, f):
        return "n/a" if x is None else format(x, f)

    for eng, d in cal["engines_4d"].items():
        miss = [f"{k} (z={v['z_err']:+.2f})" for k, v in d["summary"].items() if not v["in90"]]
        conv = "n/a" if d["chains_converged"] is None else ("yes" if d["chains_converged"] else "**no**")
        lines.append(f"| `{eng}` | {_fmt(d['rhat_max'], '.3f')} | {_fmt(d['ess_min'], '.0f')} | "
                     f"{d['ess_weights']:.0f} | {conv} | {', '.join(miss) or 'none'} |")
    lines += [
        "",
        "**Caveat:** all coverage statements in section B come from a single held-out run, "
        "so they are an anecdote, not a coverage test; a calibrated claim needs repeated "
        "held-out runs (e.g. leave-one-out over the 80 runs) and a coverage rate. "
        "Coverage from engines whose chains are not converged is not reliable.",
    ]
    if l1 is not None:
        lines += ["", "## C. Level-1 non-inverse-crime check"]
        for row in l1:
            lines.append(f"- design i={row['design_index']} ({row['level1_status']}, {row['level1_wall_s']} s): "
                         f"in90 = {[k for k, v in row['posterior_4d'].items() if v['in90']]}")
    lines += ["", "![fig_u5_unsteady.png](fig_u5_unsteady.png)"]
    with open(os.path.join(args.out, "REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

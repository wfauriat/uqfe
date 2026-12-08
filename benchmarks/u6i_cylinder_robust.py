"""U6-I: robust shape design of the channel obstacle under operating and manufacturing uncertainty.

Problem (level0 mesh, steady Newton + S3 linear stability per run):
  design x   = (aspect, angle)             aspect in [0.8, 1.25], angle in [-0.3, 0.3] rad
  uncertain  = (Ubar, nu, tilt, R, cy)     operating law below (R and cy: manufacturing/mounting)
  maximise   CVaR_0.9 lower tail of cd     (the drag "guaranteed" in the worst 10 % of conditions)
  subject to Quantile_0.95[Re lambda_1] <= 0   i.e. P(vortex shedding) <= 5 %

Engineering reading: a drag element (target flow meter / flow conditioner) wants as much drag as
possible but must not shed vortices (vortex-induced vibration).  Bluffer shapes (low aspect) give
more drag and a lower critical Reynolds number, so the optimum sits on the shedding-risk boundary.
In the stable regime the steady Newton solution is the physical flow, so steady cd is the real drag
wherever the constraint holds.

The GP coordinates are the campaign box (A.16, all Uniform), so all 128 campaign points
(campaign/design_stability.csv) seed the surrogates at zero cost.  The probability law of the
uncertain inputs is narrower than that box and is passed as a fixed (common-random-number) sample
in box coordinates via UncertainSample.given.

Outputs (docs/verification/):
  u6i_design_map.png     guaranteed-drag and P(shedding) maps over the design plane with the robust
                         and nominal optima and the optimiser path
  u6i_verification.png   true-solver distributions of cd and Re(lambda_1) at the robust and nominal
                         designs (independent 64-point sample)
  u6i_convergence.png    risk estimate and band, design iterate and P(feasible) per iteration
  u6i_cylinder_robust.json  numbers;  u6i_training.csv  every solver run (campaign + infill)
Run from the repo root (about 10 min on 4 cores):
    .venv/bin/python benchmarks/u6i_cylinder_robust.py
"""

from __future__ import annotations

import csv
import json
import pickle
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm, qmc  # noqa: E402
from uqkit.core import Param, ParamSpace, Role, Uniform  # noqa: E402
from uqkit.exec import LocalPoolExecutor  # noqa: E402
from uqkit.robust import (  # noqa: E402
    Constraint,
    CVaR,
    Objective,
    Quantile,
    RobustProblem,
    UncertainSample,
    saa_solve,
    surrogate_saa,
)

from ufe.uq import CylinderModel  # noqa: E402

warnings.simplefilter("ignore")
OUT = Path("docs/verification")
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight"})

BOX = {"aspect": (0.8, 1.25), "angle": (-0.3, 0.3), "Ubar": (0.2, 1.1), "nu": (0.9e-3, 1.1e-3),
       "tilt": (-0.3, 0.3), "R": (0.040, 0.060), "cy": (0.16, 0.25)}
DESIGN = ("aspect", "angle")
# operating law: (mean, sd) -> Normal clipped to the box; None -> Uniform on the given interval
LAW = {"Ubar": ("normal", 0.42, 0.025), "nu": ("uniform", 0.95e-3, 1.05e-3),
       "tilt": ("normal", 0.0, 0.05), "R": ("normal", 0.050, 0.0015),
       "cy": ("normal", 0.205, 0.005)}
NOMINAL = {"Ubar": 0.42, "nu": 1.0e-3, "tilt": 0.0, "R": 0.050, "cy": 0.205}
UNC = tuple(LAW)


def space() -> ParamSpace:
    return ParamSpace(tuple(Param(k, Uniform(*v), Role.DESIGN if k in DESIGN else Role.UNCERTAIN)
                            for k, v in BOX.items()))


def to_box(P: np.ndarray) -> np.ndarray:
    lo = np.array([BOX[k][0] for k in UNC])
    hi = np.array([BOX[k][1] for k in UNC])
    return np.clip((P - lo) / (hi - lo), 0.0, 1.0)


def law_sample(n: int, seed: int) -> tuple[UncertainSample, np.ndarray]:
    """Scrambled-Sobol sample of the operating law, returned in box coordinates and physical units."""
    S = qmc.Sobol(len(UNC), scramble=True, seed=seed).random(n)
    P = np.empty_like(S)
    for j, k in enumerate(UNC):
        kind, a, b = LAW[k]
        P[:, j] = a + S[:, j] * (b - a) if kind == "uniform" else norm.ppf(S[:, j], a, b)
        P[:, j] = np.clip(P[:, j], *BOX[k])
    return replace(UncertainSample.given(to_box(P)), method="sobol-law", seed=seed), P


def campaign(sp: ParamSpace, order: list[str]) -> tuple[np.ndarray, np.ndarray]:
    rows = [r for r in csv.DictReader(open("campaign/design_stability.csv")) if r["status"] == "OK"]
    T = np.array([[float(r[k]) for k in sp.names] for r in rows])
    U = sp.to_unit(T)
    names = list(sp.names)
    perm = [names.index(k) for k in order]
    col = {"cd": "cd", "lambda1_re": "lam_re"}
    return U[:, perm], np.array([[float(r[col[k]]) for k in ("cd", "lambda1_re")] for r in rows])


def problem(model, sp, executor=None) -> RobustProblem:
    return RobustProblem(model, Objective("cd", CVaR(0.9), sense="max"),
                         [Constraint("lambda1_re", Quantile(0.95), "<=", 0.0)],
                         space=sp, executor=executor, failure="penalize")


CACHE = Path("campaign/u6i_results.pkl")


def compute(sp, xi, xv):
    model = CylinderModel("steady", "level0", sp, scalars=["cd", "lambda1_re"], fields=(), stability=4)
    with LocalPoolExecutor(4) as ex:
        prob = problem(model, sp, ex)
        order = list(prob.joint_space.names)
        assert list(prob.output_names) == ["cd", "lambda1_re"]
        U0, Y0 = campaign(sp, order)
        res = surrogate_saa(prob, xi, initial=(U0, Y0), n_iter=6, batch=8, n_explore=1,
                            min_iter=2, verify=xv, seed=0, solve_kw={"n_starts": 6})
        print(res, flush=True)
        # nominal (deterministic) design on the final surrogates: xi = the nominal point only
        sprob = problem(res.surrogates, sp)
        xnom_s = UncertainSample.given(to_box(np.array([[NOMINAL[k] for k in UNC]])))
        nom = saa_solve(sprob, xnom_s, n_starts=6, seed=0)
        # true-solver samples at both designs on the independent verification sample
        L_rob = prob.samples(res.u_x[None], xv)[0]
        L_nom = prob.samples(nom.u_x[None], xv)[0]
        n_runs = prob.n_model_evals
    out = {"res": res, "nom": nom, "L_rob": L_rob, "L_nom": L_nom, "n_runs": n_runs, "U0": U0,
           "order": order}
    CACHE.write_bytes(pickle.dumps(out))
    return out


def main():
    t0 = time.time()
    sp = space()
    xi, P = law_sample(256, seed=0)
    xv, Pv = law_sample(64, seed=7)
    Re = P[:, 0] * 2 * P[:, 3] / P[:, 1]
    d = pickle.loads(CACHE.read_bytes()) if CACHE.exists() and "--rerun" not in sys.argv \
        else compute(sp, xi, xv)
    res, nom, L_rob, L_nom, n_runs, U0, order = (d[k] for k in ("res", "nom", "L_rob", "L_nom",
                                                                 "n_runs", "U0", "order"))
    sprob = problem(res.surrogates, sp)
    cd_rob, lam_rob = -L_rob[:, 0], L_rob[:, 1]
    cd_nom, lam_nom = -L_nom[:, 0], L_nom[:, 1]
    rk = Quantile(0.95)
    cv = CVaR(0.9)
    w = xv.w
    summary = {
        "robust_x": res.x_dict, "nominal_x": dict(zip(DESIGN, map(float, nom.x), strict=True)),
        "status": res.status, "iterations": res.n_iter, "infill_runs": res.n_model_evals,
        "verify_runs": res.n_verify_runs, "campaign_rows": len(U0), "total_new_runs": n_runs,
        "z": res.z, "surrogate_risk": res.risk, "band": list(res.band),
        "p_feasible_surrogate": res.p_feasible,
        "robust_true": {"cvar90_low_cd": -float(cv.value(-cd_rob, w)),
                        "q95_lam": float(rk.value(lam_rob, w)),
                        "p_shed": float(np.mean(lam_rob > 0)), "mean_cd": float(cd_rob.mean())},
        "nominal_true": {"cvar90_low_cd": -float(cv.value(-cd_nom, w)),
                         "q95_lam": float(rk.value(lam_nom, w)),
                         "p_shed": float(np.mean(lam_nom > 0)), "mean_cd": float(cd_nom.mean())},
        "Re_quantiles_5_50_95": np.quantile(Re, [0.05, 0.5, 0.95]).tolist(),
        "law": {k: list(v) for k, v in LAW.items()}, "wall_s": time.time() - t0,
    }
    print(json.dumps(summary, indent=1), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "u6i_cylinder_robust.json").write_text(json.dumps(summary, indent=1))
    Th = sprob.joint_space.from_unit(res.train_U)
    with open(OUT / "u6i_training.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(order + ["cd", "lambda1_re", "source"])
        for i, (t, y) in enumerate(zip(Th, res.train_Y, strict=True)):
            wr.writerow([f"{v:.6g}" for v in (*t, *y)] + ["campaign" if i < len(U0) else "infill"])
    figures(res, sprob, nom, xi, xv, Pv, cd_rob, lam_rob, cd_nom, lam_nom, len(U0), summary)
    print(f"done in {time.time() - t0:.0f} s")


def figures(res, sprob, nom, xi, xv, Pv, cd_rob, lam_rob, cd_nom, lam_nom, n0, summary):
    # ------------------------------------------------------------------ design maps
    na, nt = 41, 31
    a = np.linspace(*BOX["aspect"], na)
    t = np.linspace(*BOX["angle"], nt)
    A, Tg = np.meshgrid(a, t)
    X = np.c_[A.ravel(), Tg.ravel()]
    L = sprob.samples(sprob.to_unit_x(X), xi)
    r0, rk, _ = sprob.risks(sprob.to_unit_x(X), xi)
    drag = -r0.reshape(nt, na)
    q95 = rk[:, 0].reshape(nt, na)
    pshed = (L[:, :, 1] > 0).mean(1).reshape(nt, na)
    path = sprob.from_unit_x(res.history["u_x"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, Z, lab, cmap in ((axes[0], drag, "guaranteed drag  CVaR$_{0.9}$ lower tail of $c_D$",
                              "Blues"),
                             (axes[1], pshed, "P(vortex shedding)", "Oranges")):
        cs = ax.contourf(A, Tg, Z, 14, cmap=cmap)
        fig.colorbar(cs, ax=ax, label=lab, shrink=0.9)
        ax.contour(A, Tg, q95, [0.0], colors=INK, linewidths=1.6)
        ax.contourf(A, Tg, q95, [0.0, 1e9], colors="none", hatches=["///"])
        ax.plot(path[:, 0], path[:, 1], "-", color=INK2, lw=1, marker="o", ms=3.5, mfc="white")
        ax.plot(*res.x, marker="*", ms=16, color=AQUA, mec=INK, ls="none",
                label=f"robust optimum ({res.x[0]:.3f}, {res.x[1]:+.2f})")
        ax.plot(*nom.x, marker="D", ms=8, color=VIOLET, mec=INK, ls="none",
                label=f"nominal optimum ({nom.x[0]:.3f}, {nom.x[1]:+.2f})")
        ax.set_xlabel("aspect  (streamwise / cross-stream semi-axis)")
        ax.grid(False)
    axes[0].set_ylabel("angle  (rad)")
    axes[0].set_title("objective (surrogate, 256-point CRN sample)", fontsize=10)
    axes[1].set_title("constraint: hatched = P(shed) > 5 % (black line)", fontsize=10)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.11))
    fig.suptitle("U6-I  robust drag element: maximise guaranteed drag s.t. P(shedding) $\\leq$ 5 %",
                 y=1.01)
    fig.savefig(OUT / "u6i_design_map.png")
    plt.close(fig)

    # ------------------------------------------------------------------ verification
    Re_v = Pv[:, 0] * 2 * Pv[:, 3] / Pv[:, 1]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    ax = axes[0]
    for lam, c, m, lab in ((lam_rob, AQUA, "o", "robust"), (lam_nom, VIOLET, "D", "nominal")):
        ax.scatter(Re_v, lam, s=18, color=c, marker=m, edgecolor=INK, lw=0.4,
                   label=f"{lab}: P(shed) = {np.mean(lam > 0):.0%}")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel("Re = $\\bar U\\,2R/\\nu$")
    ax.set_ylabel("Re $\\lambda_1$  (> 0: sheds)")
    ax.set_title("leading eigenvalue, true solver", fontsize=10)
    ax.legend(loc="upper left")
    ax = axes[1]
    bins = np.linspace(min(cd_rob.min(), cd_nom.min()), max(cd_rob.max(), cd_nom.max()), 22)
    for cd, c, lab in ((cd_rob, AQUA, "robust"), (cd_nom, VIOLET, "nominal")):
        ax.hist(cd, bins, color=c, alpha=0.55, edgecolor="white", label=lab)
        v = -CVaR(0.9).value(-cd, xv.w)
        ax.axvline(v, color=c, lw=2, ls="--")
    ax.set_xlabel("$c_D$ (steady branch)")
    ax.set_ylabel("count (64 runs)")
    ax.set_title("drag; dashed = CVaR$_{0.9}$ lower tail", fontsize=10)
    ax.legend()
    ax = axes[2]
    lo, hi = res.verification.ci if res.verification is not None else (np.nan, np.nan)
    tv = -res.verification.value
    ax.errorbar([0], [-res.risk], yerr=[[res.band[1] - res.risk], [res.risk - res.band[0]]],
                fmt="o", color=BLUE, capsize=5, label="surrogate (training sample, band)")
    ax.errorbar([1], [tv], yerr=[[tv - (-hi)], [(-lo) - tv]], fmt="s", color=ORANGE,
                capsize=5, label="true solver (independent 64, CI)")
    ax.set_xticks([0, 1], ["surrogate", "true"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("guaranteed drag at robust optimum")
    ax.set_title(f"verification  z = {res.z:+.2f}", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylim(None, ax.get_ylim()[1] + 0.03)
    fig.tight_layout()
    fig.savefig(OUT / "u6i_verification.png")
    plt.close(fig)

    # ------------------------------------------------------------------ convergence
    H = res.history
    runs = H["n_runs"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    ax = axes[0]
    ax.fill_between(runs, -H["hi"], -H["lo"], color=BLUE, alpha=0.2, lw=0, label="90 % band")
    ax.plot(runs, -H["risk"], "o-", color=BLUE, label="surrogate estimate")
    ax.set_xlabel("new solver runs (after 128 campaign points)")
    ax.set_ylabel("guaranteed drag")
    ax.legend()
    ax = axes[1]
    xs = sprob.from_unit_x(H["u_x"])
    ax.plot(runs, xs[:, 0], "o-", color=BLUE, label="aspect")
    ax2 = ax.twinx()
    ax2.plot(runs, xs[:, 1], "s--", color=ORANGE, label="angle")
    ax2.set_ylim(*BOX["angle"])
    ax2.set_ylabel("angle (rad)", color=ORANGE)
    ax2.grid(False)
    ax.set_ylabel("aspect", color=BLUE)
    ax.set_xlabel("new solver runs")
    ax.set_title("design iterate", fontsize=10)
    ax = axes[2]
    ax.plot(runs, H["p_feasible"], "o-", color=AQUA)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("new solver runs")
    ax.set_ylabel("P(constraint met | GP)")
    ax.set_title("feasibility confidence of the iterate", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "u6i_convergence.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

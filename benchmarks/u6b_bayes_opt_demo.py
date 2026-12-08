"""U6b piece 4 demo: Bayesian optimisation of a risk (synthetic).

Figures (docs/verification/):
  u6b_bo_branin.png  deterministic BO on Branin: evaluated points of one run on the contour map
                     (left), best-so-far gap vs evaluations for 5 seeds against Sobol random
                     search (right)
  u6b_bo_noisy.png   1-D linear problem, CVaR_0.9 with N = 64 per design: "crn" (one fixed sample,
                     the GP interpolates the SAA risk) vs "fresh" (a new sample per design, GP with
                     bootstrap noise) (left); chance-constrained problem, optimum error of both
                     modes vs direct SAA over 8 seeds (middle); tail problem, model runs vs true
                     regret for direct SAA, surrogate_saa and bayes_opt (right)
Numbers: docs/verification/u6b_bayes_opt.json.  Run from the repo root (about 2 min):
    .venv/bin/python benchmarks/u6b_bayes_opt_demo.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.stats import qmc  # noqa: E402
from uqkit.core import Param, ParamSpace, Role, Uniform  # noqa: E402
from uqkit.robust import (  # noqa: E402
    Constraint,
    CVaR,
    Mean,
    Objective,
    Quantile,
    RobustProblem,
    UncertainSample,
    bayes_opt,
    saa_solve,
    surrogate_saa,
)
from uqkit.testing.functions_u3 import branin  # noqa: E402
from uqkit.testing.functions_u6 import (  # noqa: E402
    chance_problem,
    linear_optimum,
    linear_problem,
    linear_risk_constant,
    tail_problem,
)

warnings.simplefilter("ignore")
OUT = Path("docs/verification")
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight"})
SQ = ParamSpace((Param("x1", Uniform(-5, 10), Role.DESIGN), Param("x2", Uniform(0, 15), Role.DESIGN)))
BRANIN_MIN = 0.397887


def branin_phys(T):
    return {"J": branin(np.column_stack([(T[:, 0] + 5) / 15, T[:, 1] / 15]))}


def fig_branin(summary):
    n = 40
    gaps, rs_gaps, runs = [], [], []
    for s in range(5):
        r = bayes_opt(RobustProblem(branin_phys, Objective("J", Mean()), space=SQ), max_evals=n,
                      seed=s)
        gaps.append(np.minimum.accumulate(r.history["risk"]) - BRANIN_MIN)
        Ur = qmc.Sobol(2, scramble=True, seed=s).random(n)
        rs_gaps.append(np.minimum.accumulate(branin(Ur)) - BRANIN_MIN)
        runs.append(r)
    summary["branin"] = {"best": [float(r.risk) for r in runs],
                         "evals_to_0.41": [int(np.argmax(g <= 0.41 - BRANIN_MIN) + 1)
                                           if (g <= 0.41 - BRANIN_MIN).any() else None
                                           for g in gaps],
                         "random_search_best": [float(g[-1] + BRANIN_MIN) for g in rs_gaps]}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    g1, g2 = np.linspace(-5, 10, 151), np.linspace(0, 15, 151)
    G1, G2 = np.meshgrid(g1, g2)
    Z = branin(np.column_stack([(G1.ravel() + 5) / 15, G2.ravel() / 15])).reshape(G1.shape)
    cs = ax.contourf(G1, G2, np.log10(Z), 16, cmap="Blues_r")
    fig.colorbar(cs, ax=ax, label="log$_{10}$ Branin")
    X = SQ.from_unit(runs[0].history["u_x"])
    n0 = int(np.isnan(runs[0].history["acq"]).sum())
    ax.scatter(X[:n0, 0], X[:n0, 1], s=30, marker="s", color="white", edgecolor=INK,
               label=f"initial Sobol ({n0})", zorder=3, clip_on=False)
    ax.scatter(X[n0:, 0], X[n0:, 1], s=30, c=np.arange(n0, n), cmap="Oranges",
                    edgecolor=INK, lw=0.5, label="EI iterates (colour = order)", zorder=3,
               clip_on=False, vmin=n0 - 12)
    ax.plot([-np.pi, np.pi, 9.42478], [12.275, 2.275, 2.475], "*", ms=14, color=AQUA, mec=INK,
            ls="none", label="global minima", zorder=4)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.grid(False)
    ax.set_title("seed 0: 40 evaluations", fontsize=10)
    ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.85)
    ax = axes[1]
    it = np.arange(1, n + 1)
    for k, (g, gr) in enumerate(zip(gaps, rs_gaps, strict=True)):
        ax.semilogy(it, np.maximum(g, 1e-7), color=BLUE, lw=1.6, alpha=0.9,
                    label="bayes_opt (5 seeds)" if k == 0 else None)
        ax.semilogy(it, np.maximum(gr, 1e-7), color=INK2, lw=1.2, ls="--", alpha=0.8,
                    label="Sobol random search" if k == 0 else None)
    ax.axhline(0.41 - BRANIN_MIN, color=ORANGE, lw=1.4, ls=":", label="T7 threshold (0.41)")
    ax.set_xlabel("function evaluations")
    ax.set_ylabel("best so far − global minimum")
    ax.set_title("convergence", fontsize=10)
    ax.legend()
    fig.suptitle("U6b bayes_opt: deterministic black box (T7)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "u6b_bo_branin.png")
    plt.close(fig)


def fig_noisy(summary):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    # --------------------------------------------------------- (a) 1-D linear, crn vs fresh
    space, f = linear_problem()
    c = linear_risk_constant("cvar", 0.9)
    xs_true = linear_optimum(c)
    xi = UncertainSample.sobol(1, 64, seed=2)
    xg = np.linspace(-1, 2, 301)
    ax = axes[0]
    ax.plot(xg, (xg - 1) ** 2 + c * np.abs(xg), color=INK, lw=1.4, label="true CVaR$_{0.9}$")
    p = RobustProblem(f, Objective("J", CVaR(0.9)), space=space)
    ax.plot(xg, p.risks(p.to_unit_x(xg[:, None]), xi)[0], color=INK2, lw=1.2, ls="--",
            label="SAA risk, fixed N = 64")
    res = {}
    for mode, col, mk in (("crn", BLUE, "o"), ("fresh", ORANGE, "s")):
        r = bayes_opt(RobustProblem(f, Objective("J", CVaR(0.9)), space=space), xi,
                      max_evals=25, seed=2, sampling=mode)
        res[mode] = r
        X = space.select(Role.DESIGN).from_unit(r.history["u_x"])[:, 0]
        sd = np.sqrt(r.history["noise_var"][:, 0])
        ax.errorbar(X, r.history["risk"], yerr=2 * sd if mode == "fresh" else None, fmt=mk,
                    ms=4.5, color=col, mec=INK, mew=0.4, lw=0.8, capsize=0,
                    label=f"{mode}: evaluations" + (" (±2 sd bootstrap)" if mode == "fresh" else ""))
        mu = r.surrogates["risk"].predict(np.atleast_2d(p.to_unit_x(xg[:, None])).reshape(-1, 1))
        ax.plot(xg, mu, color=col, lw=1.6, alpha=0.9, label=f"{mode}: GP mean")
        ax.axvline(r.x[0], color=col, lw=1.4, ls=":")
    ax.axvline(xs_true, color=INK, lw=1.0, ls=":")
    ax.set_ylim(0.5, 3.0)
    ax.set_xlabel("x  (dotted: optima)")
    ax.set_ylabel("CVaR$_{0.9}$ of J")
    ax.set_title("linear problem, 25 designs × 64 runs", fontsize=10)
    ax.set_xlim(-0.7, 1.8)
    ax.legend(fontsize=7.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.16))
    summary["linear"] = {"x_true": xs_true, **{m: float(r.x[0]) for m, r in res.items()}}

    # --------------------------------------------------------- (b) chance constraint, 8 seeds
    space, f = chance_problem()
    xq = float(stats.norm.ppf(0.95))

    def mk_prob():
        return RobustProblem(f, Objective("x", Mean()),
                             [Constraint("g", Quantile(0.95), "<=", 0.0)], space=space)
    err = {"direct SAA": [], "bayes_opt crn": [], "bayes_opt fresh": []}
    for s in range(8):
        xi = UncertainSample.sobol(1, 64, seed=s)
        err["direct SAA"].append(saa_solve(mk_prob(), xi).x[0] - xq)
        err["bayes_opt crn"].append(bayes_opt(mk_prob(), xi, max_evals=20, seed=s).x[0] - xq)
        err["bayes_opt fresh"].append(bayes_opt(mk_prob(), xi, max_evals=20, seed=s,
                                                sampling="fresh").x[0] - xq)
    summary["chance"] = {k: [float(v) for v in vals] for k, vals in err.items()}
    ax = axes[1]
    for k, vals in enumerate(err.values()):
        col = (INK2, BLUE, ORANGE)[k]
        ax.scatter(np.full(8, k) + np.linspace(-0.15, 0.15, 8), vals, s=26, color=col,
                   edgecolor=INK, lw=0.4, zorder=3)
        ax.plot([k - 0.25, k + 0.25], [np.mean(vals)] * 2, color=col, lw=2.2)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(range(3), [f"{k}\nRMS {np.sqrt(np.mean(np.square(v))):.3f}"
                             for k, v in err.items()], fontsize=9)
    ax.set_ylabel("x$^*$ − 1.6449")
    ax.set_title("min x s.t. P(ξ > x) ≤ 5 %, N = 64, 8 seeds\n(bar: mean error)", fontsize=10)

    # --------------------------------------------------------- (c) tail problem cost vs regret
    space, f = tail_problem()
    xi2 = UncertainSample.sobol(2, 256, seed=0)
    tp = RobustProblem(f, Objective("J", CVaR(0.9)), space=space)
    ref = saa_solve(tp, xi2)
    out = {"direct SAA": ([ref.n_model_evals], [0.0])}
    for name, fn in (("surrogate_saa", lambda s: surrogate_saa(
                         RobustProblem(f, Objective("J", CVaR(0.9)), space=space), xi2,
                         initial=20, seed=s)),
                     ("bayes_opt", lambda s: bayes_opt(
                         RobustProblem(f, Objective("J", CVaR(0.9)), space=space), xi2,
                         max_evals=30, seed=s))):
        runs, regs = [], []
        for s in range(5):
            r = fn(s)
            runs.append(r.n_model_evals)
            regs.append(float(tp.risks(r.u_x[None], xi2)[0][0] - ref.risk))
        out[name] = (runs, regs)
    summary["tail"] = {k: {"runs": v[0], "regret": v[1]} for k, v in out.items()}
    ax = axes[2]
    for (name, (runs, regs)), col, m in zip(out.items(), (INK2, AQUA, BLUE), ("D", "o", "s"),
                                            strict=True):
        ax.scatter(runs, np.maximum(regs, 1e-9), s=40, color=col, marker=m, edgecolor=INK,
                   lw=0.5, label=f"{name} (median {int(np.median(runs)):,} runs)", zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("true-model runs")
    ax.set_ylabel("regret vs direct SAA (same N = 256)")
    ax.set_title("2-D tail problem, CVaR$_{0.9}$, 5 seeds\n(direct SAA is the reference: plotted at 1e-9)",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("U6b bayes_opt on risks (T8): fixed vs fresh samples, and cost against the "
                 "other routes", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT / "u6b_bo_noisy.png")
    plt.close(fig)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    fig_branin(summary)
    fig_noisy(summary)
    summary["wall_s"] = time.time() - t0
    (OUT / "u6b_bayes_opt.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

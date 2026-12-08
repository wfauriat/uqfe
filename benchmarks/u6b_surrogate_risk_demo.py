"""U6b part 1 demo: risk uncertainty from joint GP posterior paths (synthetic, no solver runs).

Problem: J(x, xi) = (x - 1)^2 + x xi, design x in [-1, 2], 90 % CVaR of J over xi, SAA sample of
N = 128 Sobol points.  A GP on the joint unit cube [u_x, u_xi] stands in for the expensive model.

Figures (docs/verification/):
  u6b_paths.png      GP along xi at x = 0.5: joint posterior paths vs independent per-point draws
  u6b_risk_hist.png  distribution of the CVaR over 2,000 paths: joint vs independent, truth, plug-in
  u6b_risk_curve.png risk-vs-design curve with 90 % surrogate band for 10 / 20 / 40 training runs
  u6b_coverage.png   coverage of the 90 % interval vs training size (30 seeds per point)
Numbers: docs/verification/u6b_surrogate_risk.json.  Run from the repo root:
    .venv/bin/python benchmarks/u6b_surrogate_risk_demo.py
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
from scipy.stats import norm  # noqa: E402
from uqkit.core import Normal, Param, ParamSpace, Role, Uniform  # noqa: E402
from uqkit.robust import CVaR, Objective, RobustProblem, UncertainSample, surrogate_risk  # noqa: E402
from uqkit.surrogate import GaussianProcess  # noqa: E402

warnings.simplefilter("ignore")
OUT = Path("docs/verification")
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})
RISK = CVaR(0.9)
X0 = 0.5


def space_for(kind: str) -> ParamSpace:
    xi = Normal(0, 1) if kind == "normal" else Uniform(-3**0.5, 3**0.5)  # both: mean 0, var 1
    return ParamSpace((Param("x", Uniform(-1, 2), Role.DESIGN), Param("xi", xi, Role.UNCERTAIN)))


def f(T):
    return {"J": (T[:, 0] - 1) ** 2 + T[:, 0] * T[:, 1]}


class GaussCoords:
    """GP fitted on [u_x, Phi^-1(u_xi)/8 + 1/2] (Gaussian coordinates for an unbounded input)."""

    def __init__(self, gp):
        self.gp = gp

    @staticmethod
    def t(U):
        V = np.array(U, dtype=float)
        V[:, 1] = norm.ppf(np.clip(V[:, 1], 1e-12, 1 - 1e-12)) / 8 + 0.5
        return V

    def predict(self, U, **kw):
        return self.gp.predict(self.t(U), **kw)


def fit(space, n, seed, gauss=False):
    U = np.random.default_rng(seed).random((n, 2))
    Y = f(space.from_unit(U))["J"]
    if gauss:
        return GaussCoords(GaussianProcess(kernel="matern52", seed=seed).fit(GaussCoords.t(U), Y)), U
    return GaussianProcess(kernel="matern52", seed=seed).fit(U, Y), U


def true_risk(space, xs, xi):
    tp = RobustProblem(f, Objective("J", RISK), space=space)
    return tp.risks(tp.to_unit_x(np.asarray(xs)[:, None]), xi)[0]


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    xi = UncertainSample.sobol(1, 128, seed=0)
    sp = space_for("uniform")
    summary: dict = {"problem": "J=(x-1)^2+x*xi, CVaR_0.9, N=128 Sobol", "x0": X0}

    # ---------------------------------------------------------------- 1. paths along xi
    gp, U = fit(sp, 12, 3)
    prob = RobustProblem({"J": gp}, Objective("J", RISK), space=sp)
    u0 = prob.to_unit_x([X0])
    grid = UncertainSample.given(np.linspace(0.001, 0.999, 200)[:, None])
    Uj = prob.joint_points(u0[None], grid)
    xi_phys = sp.select(Role.UNCERTAIN).from_unit(grid.U)[:, 0]
    mu, cov = gp.predict(Uj, return_cov=True)
    sd = np.sqrt(np.diag(cov))
    joint = gp.sample_paths(Uj, 12, seed=1)
    indep = mu + np.random.default_rng(1).standard_normal((12, len(mu))) * sd
    truth_line = f(np.column_stack([np.full(200, X0), xi_phys]))["J"]
    var_xi = np.quantile(sp.select(Role.UNCERTAIN).from_unit(xi.U)[:, 0], 0.9)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, draws, title in ((axes[0], joint, "Joint posterior paths (full covariance)"),
                             (axes[1], indep, "Independent per-point draws (diagonal only)")):
        ax.axvspan(var_xi, xi_phys.max(), color=ORANGE, alpha=0.08, lw=0)
        ax.fill_between(xi_phys, mu - 1.645 * sd, mu + 1.645 * sd, color=BLUE, alpha=0.12, lw=0)
        for d in draws:
            ax.plot(xi_phys, d, color=BLUE, lw=0.8, alpha=0.55)
        ax.plot(xi_phys, truth_line, color=INK, lw=2, label="true J(0.5, ξ)")
        ax.plot(xi_phys, mu, color=BLUE, lw=2, ls="--", label="GP mean ± 90 %")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("uncertain input ξ")
        ax.text(var_xi - 0.04, 0.03, "CVaR tail →\n(top 10 % of ξ)", ha="right",
                transform=ax.get_xaxis_transform(), color=ORANGE, fontsize=8, va="bottom")
    axes[0].set_ylabel("J at x = 0.5")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("GP surrogate from 12 runs: the same uncertainty band, very different paths",
                 x=0.01, y=1.04, ha="left", fontsize=11, color=INK)
    fig.savefig(OUT / "u6b_paths.png")
    plt.close(fig)

    # ---------------------------------------------------------------- 2. risk histogram
    tr = float(true_risk(sp, [X0], xi)[0])
    ej = surrogate_risk(prob, [X0], xi, n_paths=2000, seed=0)
    ei = surrogate_risk(prob, [X0], xi, n_paths=2000, seed=0, independent=True)
    summary["hist"] = {"truth": tr, "plugin": ej.plugin,
                       "joint": {"mean": ej.mean, "ci": ej.ci, "std": ej.std},
                       "independent": {"mean": ei.mean, "ci": ei.ci, "std": ei.std}}
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    lo = min(ej.paths.min(), ei.paths.min(), tr)
    hi = max(ej.paths.max(), ei.paths.max(), tr)
    bins = np.linspace(lo, hi, 60)
    ax.hist(ej.paths[:, 0], bins=bins, color=BLUE, alpha=0.55, label="joint paths",
            edgecolor="white", linewidth=0.5)
    ax.hist(ei.paths[:, 0], bins=bins, color=ORANGE, alpha=0.55, label="independent draws",
            edgecolor="white", linewidth=0.5)
    ax.axvline(tr, color=INK, lw=2)
    ax.axvline(ej.plugin, color=INK2, lw=1.5, ls=":")
    ax.text(tr, 1.0, " truth", transform=ax.get_xaxis_transform(), color=INK, va="top", fontsize=9)
    ax.text(ej.plugin, 0.9, " plug-in ρ(μ)", transform=ax.get_xaxis_transform(), color=INK2,
            va="top", fontsize=9)
    for e, c, y in ((ej, BLUE, -0.07), (ei, ORANGE, -0.12)):
        ax.plot(e.ci, [y, y], color=c, lw=3, transform=ax.get_xaxis_transform(), clip_on=False,
                solid_capstyle="round")
    ax.set_xlabel("CVaR₀.₉ of J at x = 0.5 (bars below the axis: 90 % intervals)")
    ax.set_ylabel("paths")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Risk under surrogate uncertainty, 2,000 posterior paths", loc="left",
                 fontsize=11, color=INK)
    fig.savefig(OUT / "u6b_risk_hist.png")
    plt.close(fig)

    # ---------------------------------------------------------------- 3. risk-vs-design curves
    xs = np.linspace(-1, 2, 61)
    tr_curve = true_risk(sp, xs, xi)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    summary["curves"] = {}
    for ax, n in zip(axes, (10, 20, 40), strict=True):
        g, Ut = fit(sp, n, 0)
        p = RobustProblem({"J": g}, Objective("J", RISK), space=sp)
        est = [surrogate_risk(p, [x], xi, n_paths=300, seed=0) for x in xs]
        plug = np.array([e.plugin for e in est])
        ci = np.array([e.ci for e in est])
        inside = float(np.mean((ci[:, 0] <= tr_curve) & (tr_curve <= ci[:, 1])))
        summary["curves"][n] = {"fraction_of_x_covered": inside,
                                "argmin_true": float(xs[np.argmin(tr_curve)]),
                                "argmin_plugin": float(xs[np.argmin(plug)]),
                                "median_width": float(np.median(ci[:, 1] - ci[:, 0]))}
        ax.fill_between(xs, ci[:, 0], ci[:, 1], color=BLUE, alpha=0.18, lw=0,
                        label="90 % surrogate band")
        ax.plot(xs, tr_curve, color=INK, label="true SAA risk")
        ax.plot(xs, plug, color=BLUE, ls="--", label="plug-in (GP mean)")
        xt = sp.select(Role.DESIGN).from_unit(Ut[:, :1])[:, 0]
        ax.plot(xt, np.full_like(xt, 0.0), "|", color=VIOLET, ms=10, mew=1.5,
                transform=ax.get_xaxis_transform(), clip_on=False)
        ax.set_title(f"{n} training runs · truth inside band at {inside:.0%} of x", loc="left",
                     fontsize=10, color=INK)
        ax.set_xlabel("design x  (ticks: x of the training runs)")
    axes[0].set_ylabel("CVaR₀.₉[J]")
    axes[0].legend(loc="upper center", fontsize=8)
    fig.suptitle("Risk vs design from a joint GP: the band narrows and the minimiser settles "
                 "as runs are added", x=0.01, y=1.04, ha="left", fontsize=11, color=INK)
    fig.savefig(OUT / "u6b_risk_curve.png")
    plt.close(fig)

    # ---------------------------------------------------------------- 4. coverage vs n
    ns = (8, 12, 20, 40)
    cases = [("uniform ξ, joint paths", "uniform", False, False, BLUE, "o", "-", 4),
             ("uniform ξ, independent draws", "uniform", False, True, ORANGE, "s", "-", 2),
             ("normal ξ, joint paths (unit-cube GP)", "normal", False, False, VIOLET, "^", "-", 2),
             ("normal ξ, joint paths (Gaussian-coordinate GP)", "normal", True, False, AQUA, "D",
              "--", 2)]
    seeds = range(30)
    summary["coverage"] = {}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for label, kind, gauss, ind, col, mk, ls, lw in cases:
        spc = space_for(kind)
        tr0 = float(true_risk(spc, [X0], xi)[0])
        cov_n = []
        for n in ns:
            hits = 0
            for s in seeds:
                g, _ = fit(spc, n, s, gauss)
                p = RobustProblem({"J": g}, Objective("J", RISK), space=spc)
                e = surrogate_risk(p, [X0], xi, n_paths=200, seed=s, independent=ind)
                hits += e.ci[0] <= tr0 <= e.ci[1]
            cov_n.append(hits / len(seeds))
        summary["coverage"][label] = dict(zip(map(str, ns), cov_n, strict=True))
        ax.plot(ns, cov_n, color=col, marker=mk, ms=8 if mk == "o" else 6, mec="white", mew=1.5,
                ls=ls, lw=lw, label=label)
    ax.axhline(0.9, color=INK2, lw=1, ls=":")
    ax.text(30, 0.885, "nominal 90 %", color=INK2, fontsize=8, va="top", ha="center")
    ax.set_xticks(ns)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("training runs")
    ax.set_ylabel("coverage of the true CVaR")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Is the 90 % interval honest? 30 random training designs per point "
                 "(lines at 1.0 overlap)", loc="left",
                 fontsize=11, color=INK)
    fig.savefig(OUT / "u6b_coverage.png")
    plt.close(fig)

    summary["wall_s"] = round(time.time() - t0, 1)
    (OUT / "u6b_surrogate_risk.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

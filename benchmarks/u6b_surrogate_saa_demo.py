"""U6b piece 3 demo: surrogate-based SAA with risk-aware infill and input warping (synthetic).

Figures (docs/verification/):
  u6b_ssaa_iterations.png  1-D design: surrogate risk curve and band per iteration (top), training
                           runs in the (x, xi) plane with the infill of each round (bottom)
  u6b_ssaa_tail.png        2-D design "tail" problem: true CVaR map with the direct-SAA optimum and
                           the surrogate iterates (left); optimum error with / without warping over
                           8 seeds (right)
Numbers: docs/verification/u6b_surrogate_saa.json.  Run from the repo root:
    .venv/bin/python benchmarks/u6b_surrogate_saa_demo.py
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
from uqkit.core import Normal, Param, ParamSpace, Role, Uniform  # noqa: E402
from uqkit.robust import (  # noqa: E402
    CVaR,
    Mean,
    Objective,
    RobustProblem,
    UncertainSample,
    saa_solve,
    surrogate_risk,
    surrogate_saa,
)
from uqkit.testing.functions_u6 import tail_problem  # noqa: E402

warnings.simplefilter("ignore")
OUT = Path("docs/verification")
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight"})


def one_d():
    space = ParamSpace((Param("x", Uniform(-0.5, 1.5), Role.DESIGN),
                        Param("xi", Normal(0, 1), Role.UNCERTAIN)))

    def f(T):
        x, a = T.T
        return {"J": (x - 1) ** 2 + 0.3 * x * a + 0.6 * x**2 * np.logaddexp(0, 3 * (a - 1.0))}
    return space, f


def main():
    t0 = time.time()
    summary: dict = {}
    # ------------------------------------------------------------------ figure 1: 1-D design
    space, f = one_d()
    xi = UncertainSample.sobol(1, 256, seed=0)
    truth = RobustProblem(f, Objective("J", CVaR(0.9)), space=space)
    direct = saa_solve(truth, xi)
    prob = RobustProblem(f, Objective("J", CVaR(0.9)), space=space)
    res = surrogate_saa(prob, xi, initial=8, batch=6, n_iter=8, seed=1,
                        verify=UncertainSample.sobol(1, 256, seed=7))
    summary["one_d"] = {"direct_x": float(direct.x[0]), "direct_runs": direct.n_model_evals,
                        "surrogate_x": float(res.x[0]), "runs": res.n_model_evals,
                        "status": res.status, "z": res.z, "iterations": res.n_iter}
    xs = np.linspace(-0.5, 1.5, 81)
    true_curve = truth.risks(truth.to_unit_x(xs[:, None]), xi)[0]
    n_tr = res.history["n_train"].astype(int)
    show = sorted({0, 1, res.n_iter - 1})
    fig, axes = plt.subplots(2, len(show), figsize=(4.2 * len(show), 7), sharex=True,
                             gridspec_kw={"height_ratios": [1.1, 1]})
    U, Y = res.train_U, res.train_Y
    xs_tr = space.select(Role.DESIGN).from_unit(U[:, :1])[:, 0]
    xi_tr = space.select(Role.UNCERTAIN).from_unit(U[:, 1:])[:, 0]
    for col, it in enumerate(show):
        n = n_tr[it]
        # refit the iteration's surrogate from its training rows (deterministic, same factory)
        sub = surrogate_saa(RobustProblem(f, Objective("J", CVaR(0.9)), space=space), xi,
                            initial=(U[:n], Y[:n]), n_iter=0, seed=1)
        sp_ = RobustProblem(sub.surrogates, Objective("J", CVaR(0.9)), space=space)
        est = [surrogate_risk(sp_, [x], xi, n_paths=150, seed=0) for x in xs]
        ax = axes[0, col]
        ax.fill_between(xs, [e.ci[0] for e in est], [e.ci[1] for e in est], color=BLUE,
                        alpha=0.18, lw=0, label="90 % surrogate band")
        ax.plot(xs, true_curve, color=INK, label="true SAA risk")
        ax.plot(xs, [e.plugin for e in est], color=BLUE, ls="--", label="surrogate (plug-in)")
        xt = res.history["u_x"][it][0] * 2 - 0.5
        ax.axvline(xt, color=ORANGE, lw=1.5)
        ax.text(xt, 0.97, f" x* = {xt:.3f}", color=ORANGE, transform=ax.get_xaxis_transform(),
                va="top", fontsize=9)
        ax.set_ylim(true_curve.min() - 0.3, true_curve.min() + 2.5)
        ax.set_title(f"iteration {it}: {n} runs", loc="left", fontsize=10, color=INK)
        ax2 = axes[1, col]
        prev = n_tr[it - 1] if it > 0 else 0
        ax2.scatter(xs_tr[:prev], xi_tr[:prev], s=18, color=INK2, alpha=0.5, lw=0,
                    label="earlier runs")
        ax2.scatter(xs_tr[prev:n], xi_tr[prev:n], s=40, color=VIOLET, ec="white", lw=1,
                    label="runs added this round" if it else "initial design")
        ax2.axvline(xt, color=ORANGE, lw=1.5)
        ax2.axhline(np.quantile(space.select(Role.UNCERTAIN).from_unit(xi.U)[:, 0], 0.9),
                    color=ORANGE, lw=1, ls=":")
        ax2.set_xlabel("design x")
        ax2.set_ylim(-3.4, 3.4)
    axes[1, -1].text(1.5, np.quantile(space.select(Role.UNCERTAIN).from_unit(xi.U)[:, 0], 0.9),
                     "ξ 90 % quantile ", color=ORANGE, fontsize=8, ha="right", va="bottom")
    axes[0, 0].set_ylabel("CVaR₀.₉[J]")
    axes[1, 0].set_ylabel("uncertain input ξ")
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 1].get_legend_handles_labels()
    h0, l0 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h1 + h2 + h0[-1:], l1 + l2 + l0[-1:], loc="upper left", ncol=6, fontsize=8,
               bbox_to_anchor=(0.01, 0.985), frameon=False)
    fig.suptitle(f"Surrogate SAA, 1-D design: {res.n_model_evals} model runs vs "
                 f"{direct.n_model_evals:,} for direct SAA (x* {res.x[0]:.3f} vs "
                 f"{direct.x[0]:.3f}); infill goes to the optimum's ξ-tail",
                 x=0.01, y=1.03, ha="left", fontsize=11, color=INK)
    fig.savefig(OUT / "u6b_ssaa_iterations.png")
    plt.close(fig)

    # ------------------------------------------------------------------ figure 2: tail problem
    space, f = tail_problem()
    xi2 = UncertainSample.sobol(2, 256, seed=0)
    tp = RobustProblem(f, Objective("J", CVaR(0.9)), space=space)
    ref = saa_solve(tp, xi2)
    ref_mean = saa_solve(RobustProblem(f, Objective("J", Mean()), space=space), xi2)
    g = np.linspace(0, 1, 41)
    G1, G2 = np.meshgrid(g, g)
    Z = tp.risks(np.column_stack([G1.ravel(), G2.ravel()]), xi2)[0].reshape(G1.shape)
    runs = {"auto": [], False: []}
    errs = {"auto": [], False: []}
    regs = {"auto": [], False: []}
    paths = []
    for s in range(8):
        for warp in ("auto", False):
            r = surrogate_saa(RobustProblem(f, Objective("J", CVaR(0.9)), space=space), xi2,
                              initial=20, warp=warp, seed=s)
            runs[warp].append(r.n_model_evals)
            errs[warp].append(float(np.abs(r.x - ref.x).max()))
            regs[warp].append(float(tp.risks(r.u_x[None], xi2)[0][0] - ref.risk))
            if warp == "auto" and s < 3:
                paths.append(r.history["u_x"])
    summary["tail"] = {"direct_cvar_x": ref.x.tolist(), "direct_runs": ref.n_model_evals,
                       "mean_optimum_x": ref_mean.x.tolist(),
                       **{f"{'warped' if w == 'auto' else 'unwarped'}": {
                           "runs": runs[w], "max_abs_x_error": errs[w], "regret": regs[w]}
                          for w in runs}}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    cs = ax.contourf(G1, G2, Z, levels=18, cmap="Blues_r")
    ax.contour(G1, G2, Z, levels=18, colors="white", linewidths=0.4)
    fig.colorbar(cs, ax=ax, label="true CVaR₀.₉[J] (SAA, N = 256)")
    for k, P in enumerate(paths):
        ax.plot(P[:, 0], P[:, 1], color=ORANGE, lw=1.5, marker="o", ms=4, mec="white", mew=0.8,
                label="surrogate iterates (3 seeds)" if k == 0 else None)
    ax.plot(*ref.x, marker="*", ms=16, color=INK, mec="white", ls="none",
            label=f"direct-SAA CVaR optimum ({ref.n_model_evals:,} runs)")
    ax.plot(*ref_mean.x, marker="X", ms=11, color=AQUA, mec="white", ls="none",
            label="mean-optimal design (for contrast)")
    ax.set_xlabel("design x₁")
    ax.set_ylabel("design x₂")
    ax.grid(False)
    ax.legend(loc="lower left", fontsize=8, frameon=True, framealpha=0.85)
    ax.set_title("Tail problem: CVaR map and surrogate SAA paths", loc="left", fontsize=10,
                 color=INK)
    rng = np.random.default_rng(0)
    for i, (w, col, lab) in enumerate((("auto", BLUE, "warped (Gaussian coords)"),
                                       (False, ORANGE, "unit-cube GP"))):
        jit = i + rng.uniform(-0.12, 0.12, len(errs[w]))
        bx.scatter(jit, errs[w], s=50, color=col, ec="white", lw=1, zorder=3)
        bx.plot([i - 0.25, i + 0.25], [np.median(errs[w])] * 2, color=INK, lw=2)
        bx.text(i, max(errs["auto"] + errs[False]) * 1.08,
                f"{lab}\nruns {int(np.median(runs[w]))} (median)\nregret ≤ {max(regs[w]):.4f}",
                ha="center", va="bottom", fontsize=8, color=INK)
    bx.set_xticks([0, 1], ["warped", "unit cube"])
    bx.set_xlim(-0.6, 1.6)
    bx.set_ylim(0, max(errs["auto"] + errs[False]) * 1.45)
    bx.set_ylabel("max |x − x_direct| over x₁, x₂")
    bx.set_title("Optimum error over 8 seeds (bar = median; regret = true risk gap)", loc="left",
                 fontsize=10, color=INK)
    fig.savefig(OUT / "u6b_ssaa_tail.png")
    plt.close(fig)

    summary["wall_s"] = round(time.time() - t0, 1)
    (OUT / "u6b_surrogate_saa.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

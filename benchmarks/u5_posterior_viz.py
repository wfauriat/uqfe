"""Posterior and calibration-validity figures for the unsteady U5 study.

Builds on ``u5_unsteady_study.py`` (same data, surrogates, targets and engines) and writes:

  fig_corner_7d.png     7-D SMC posteriors, scalar-only vs scalar + 8 wake probes, with truth.
  fig_engines_4d.png    4-D marginals and 90% intervals for the five engines, with truth.
  fig_traces_4d.png     chain traces for the MCMC engines (AM, ensemble, HMC), with R-hat.
  fig_ppc.png           posterior predictive checks on the 4 scalars and the 16 wake-probe values.
  fig_loo.png           leave-one-out validity: coverage vs nominal level, PIT histogram,
                        per-parameter 90% coverage, error vs posterior sd.
  fig_contraction.png   posterior contraction and error as the assumed noise level shrinks.
  VIZ.md / viz_summary.json   the numbers behind the figures.

The data are the noiseless level-0 outputs of the held-out run; the "noise" is the assumed
measurement noise in the likelihood. All coverage results therefore test whether the posterior
(prior + surrogate variance + assumed noise) is honest about the surrogate's error.

Usage:
  unset PYTHONPATH
  .venv/bin/python benchmarks/u5_posterior_viz.py                 # LOO over all 80 runs
  .venv/bin/python benchmarks/u5_posterior_viz.py --n-loo 20      # faster, evenly spaced subset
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
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.stats import binom, gaussian_kde  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "benchmarks"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import campaign_analysis as ca  # noqa: E402
import u5_unsteady_study as st  # noqa: E402
from uqkit.calibrate import tempered_smc  # noqa: E402

# ---------------------------------------------------------------------------------------------
# style (reference categorical palette, fixed order; validated light-mode)
# ---------------------------------------------------------------------------------------------
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MODE_COL = {"scalar only": C[0], "scalar + wake": C[1]}
ENG_COL = dict(zip(("laplace", "tempered_smc", "adaptive_metropolis", "ensemble_sampler", "hmc"), C, strict=False))
ENG_LBL = {"laplace": "Laplace", "tempered_smc": "SMC", "adaptive_metropolis": "AM",
           "ensemble_sampler": "Ensemble", "hmc": "HMC"}
Z90 = 1.6448536269514722

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2.0, "savefig.dpi": 150,
})


def truth_line(ax, x, vertical=True):
    (ax.axvline if vertical else ax.axhline)(x, color=INK, ls="--", lw=1.2, zorder=5)


# ---------------------------------------------------------------------------------------------
# weighted-posterior helpers
# ---------------------------------------------------------------------------------------------
def wts(post) -> np.ndarray:
    n = post.samples.shape[0]
    return np.full(n, 1.0 / n) if post.weights is None else post.weights / post.weights.sum()


def pit(post, theta_true: np.ndarray) -> np.ndarray:
    """Posterior CDF at the truth, per parameter (uniform on [0,1] if the posterior is calibrated)."""
    w = wts(post)
    return np.array([np.sum(w * (post.samples[:, j] <= theta_true[j]))
                     for j in range(post.samples.shape[1])])


def draws(post, n: int, seed: int = 0) -> np.ndarray:
    return post.resample(n, np.random.default_rng(seed))


# ---------------------------------------------------------------------------------------------
# figure 1: 7-D corner plot
# ---------------------------------------------------------------------------------------------
def _hdr_levels(H: np.ndarray, probs=(0.95, 0.68)) -> list[float]:
    h = np.sort(H.ravel())[::-1]
    c = np.cumsum(h) / h.sum()
    lv = [h[min(np.searchsorted(c, p), h.size - 1)] for p in probs]
    lv = sorted(set(lv))
    return lv if len(lv) == len(probs) else [lv[0] * 0.5, lv[0]]


def fig_corner(posts: dict, theta_true: np.ndarray, names: list[str], out: str) -> None:
    d = len(names)
    S = {k: (p.samples, wts(p)) for k, p in posts.items()}
    lims = []
    for j in range(d):
        x = np.concatenate([s[:, j] for s, _ in S.values()])
        lo, hi = np.quantile(x, [0.002, 0.998])
        lo, hi = min(lo, theta_true[j]), max(hi, theta_true[j])
        pad = 0.08 * (hi - lo)
        lims.append((lo - pad, hi + pad))

    fig, axes = plt.subplots(d, d, figsize=(13, 12.5))
    for i in range(d):
        for j in range(d):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            ax.grid(False)
            if i == j:
                bins = np.linspace(*lims[j], 40)
                for k, (s, w) in S.items():
                    ax.hist(s[:, j], bins=bins, weights=w, density=True, histtype="step",
                            color=MODE_COL[k], lw=1.6, label=k)
                truth_line(ax, theta_true[j])
                ax.set_yticks([])
                ax.set_xlim(lims[j])
            else:
                for k, (s, w) in S.items():
                    H, xe, ye = np.histogram2d(s[:, j], s[:, i], bins=40, weights=w,
                                               range=[lims[j], lims[i]])
                    H = gaussian_filter(H, 1.0)
                    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
                    ax.contour(xc, yc, H.T, levels=_hdr_levels(H), colors=MODE_COL[k],
                               linewidths=[1.0, 1.8])
                ax.axvline(theta_true[j], color=INK, ls="--", lw=0.9)
                ax.axhline(theta_true[i], color=INK, ls="--", lw=0.9)
                ax.plot(theta_true[j], theta_true[i], "o", ms=5, mfc=INK, mec="white", zorder=6)
                ax.set_xlim(lims[j])
                ax.set_ylim(lims[i])
            if i == d - 1:
                ax.set_xlabel(names[j])
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(names[i])
            elif j > 0:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=7)
            for lab in ax.get_xticklabels():
                lab.set_rotation(40)
    handles = [plt.Line2D([], [], color=c, lw=2, label=k) for k, c in MODE_COL.items()]
    handles.append(plt.Line2D([], [], color=INK, ls="--", lw=1.2, label="truth"))
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.92, 0.88), fontsize=10)
    fig.suptitle("7-D posterior (tempered SMC), held-out run: contours are 68% / 95% regions",
                 x=0.62, y=0.93, fontsize=12)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# figure 2: 4-D engine marginals + 90% intervals
# ---------------------------------------------------------------------------------------------
def fig_engines(engines: dict, theta4: np.ndarray, out: str) -> None:
    names = list(st.CAL4)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.8), gridspec_kw={"height_ratios": [1.3, 1]})
    for j, n in enumerate(names):
        ax = axes[0, j]
        xs_all = np.concatenate([p.samples[:, j] for p in engines.values()])
        lo, hi = np.quantile(xs_all, [0.002, 0.998])
        lo, hi = min(lo, theta4[j]), max(hi, theta4[j])
        xs = np.linspace(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo), 300)
        for e, p in engines.items():
            kde = gaussian_kde(p.samples[:, j], weights=wts(p))
            ax.plot(xs, kde(xs), color=ENG_COL[e], lw=1.8, label=ENG_LBL[e])
        truth_line(ax, theta4[j])
        ax.set_title(n)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)

        ax = axes[1, j]
        for k, (e, p) in enumerate(engines.items()):
            q05, q50, q95 = p.quantile([0.05, 0.5, 0.95])[:, j]
            inside = q05 <= theta4[j] <= q95
            y = len(engines) - 1 - k
            ax.plot([q05, q95], [y, y], color=ENG_COL[e], lw=3, solid_capstyle="round")
            ax.plot(q50, y, "o", ms=8, color=ENG_COL[e], mec="white", mew=1.5, zorder=4)
            if not inside:
                ax.annotate("misses truth", (q95, y), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK)
        truth_line(ax, theta4[j])
        ax.set_yticks(range(len(engines)), [ENG_LBL[e] for e in reversed(list(engines))])
        ax.set_ylim(-0.6, len(engines) - 0.4)
        ax.set_xlabel(n)
        if j:
            ax.set_yticklabels([])
        ax.grid(axis="y", visible=False)
    axes[0, 0].legend(fontsize=8, loc="upper left")
    axes[1, 0].set_title("90% interval and median", loc="left")
    fig.suptitle("4-D calibration of (Ubar, R, cy, aspect) on the 4 scalars; dashed = truth", fontsize=12)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# figure 3: traces
# ---------------------------------------------------------------------------------------------
def fig_traces(engines: dict, lp4, theta4: np.ndarray, out: str) -> None:
    names = list(st.CAL4)
    chains = {
        "adaptive_metropolis": engines["adaptive_metropolis"].chains,
        "ensemble_sampler": None,
        "hmc": engines["hmc"].chains,
    }
    Zw = engines["ensemble_sampler"].diagnostics["walkers"]          # (W, n, d) in z
    W, n, d = Zw.shape
    chains["ensemble_sampler"] = lp4.to_physical(Zw.reshape(-1, d)).reshape(W, n, -1)

    fig, axes = plt.subplots(3, 4, figsize=(15, 8), sharex="row")
    for r, (e, ch) in enumerate(chains.items()):
        summ = engines[e].summary()["params"]
        for j, nme in enumerate(names):
            ax = axes[r, j]
            alpha = 0.35 if ch.shape[0] > 6 else 0.8
            for c in range(ch.shape[0]):
                ax.plot(ch[c, :, j], color=ENG_COL[e], lw=0.6, alpha=alpha)
            truth_line(ax, theta4[j], vertical=False)
            rh = summ[nme].get("rhat", np.nan)
            es = summ[nme].get("ess", np.nan)
            flag = "  NOT converged" if rh > st.RHAT_OK or es < st.ESS_OK else ""
            ax.set_title(f"{ENG_LBL[e]} · {nme}  R-hat {rh:.3f} · ESS {es:.0f}{flag}",
                         fontsize=8, loc="left")
            if r == 2:
                ax.set_xlabel("iteration (post burn-in / warm-up)")
    fig.suptitle(f"Chain traces, 4-D calibration (each line = one chain / walker; dashed = truth). "
                 f"Converged = R-hat <= {st.RHAT_OK}, ESS >= {st.ESS_OK:.0f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# figure 4: posterior predictive
# ---------------------------------------------------------------------------------------------
def predictive(fwd, sig: np.ndarray, theta: np.ndarray, rng) -> np.ndarray:
    """Draws of y | theta: surrogate mean + surrogate sd noise + measurement noise."""
    m, v = fwd.predict(theta)
    v = np.zeros_like(m) if v is None else v
    return m + np.sqrt(v + sig ** 2) * rng.standard_normal(m.shape)


def fig_ppc(posts: dict, t: dict, out: str, n_draw: int = 600, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    fwd_s, fwd_v = t["lp_scal7"].forward, t["lp_vel7"].forward
    pred = {}
    for k, p in posts.items():
        th = draws(p, n_draw, seed)
        pred[k] = (predictive(fwd_s, t["sig_scal"], th, rng), predictive(fwd_v, t["sig_vel"], th, rng))

    fig = plt.figure(figsize=(15, 7.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1])
    out_stats = {}
    for j, s in enumerate(st.SCALARS):
        ax = fig.add_subplot(gs[0, j])
        y = t["y_scal"][j]
        allv = np.concatenate([pred[k][0][:, j] for k in pred])
        bins = np.linspace(*np.quantile(np.append(allv, y), [0.002, 0.998]), 40)
        for k in pred:
            ax.hist(pred[k][0][:, j], bins=bins, density=True, histtype="step", lw=1.6,
                    color=MODE_COL[k], label=k)
        truth_line(ax, y)
        ax.set_title(f"{s}  (observed = dashed)")
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        out_stats[s] = {k: float(np.mean(pred[k][0][:, j] <= y)) for k in pred}
    fig.axes[0].legend(fontsize=8)

    ax = fig.add_subplot(gs[1, :])
    nv = len(t["y_vel"])
    x = np.arange(nv)
    for o, k in zip((-0.15, 0.15), pred, strict=True):
        q05, q50, q95 = np.quantile(pred[k][1], [0.05, 0.5, 0.95], axis=0)
        ax.vlines(x + o, q05, q95, color=MODE_COL[k], lw=3, label=f"{k}: 90% predictive")
        ax.plot(x + o, q50, "o", ms=6, color=MODE_COL[k], mec="white", mew=1.2)
        out_stats[f"wake_cov90_{k}"] = float(np.mean((t["y_vel"] >= q05) & (t["y_vel"] <= q95)))
    ax.plot(x, t["y_vel"], "D", ms=6, color=INK, label="observed", zorder=5)
    probe = [f"p{i // 2 + 1}.{'u' if i % 2 == 0 else 'v'}" for i in range(nv)]
    ax.set_xticks(x, probe)
    ax.set_ylabel("mean velocity component")
    ax.set_title("Wake probes: posterior predictive 90% intervals vs observed "
                 "(scalar-only posterior does not use these data)", loc="left")
    ax.legend(fontsize=8, ncol=3, loc="upper right")
    fig.suptitle("Posterior predictive checks, held-out run", fontsize=12)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out_stats


# ---------------------------------------------------------------------------------------------
# LOO validity study
# ---------------------------------------------------------------------------------------------
def run_loo(U, thetas, Y_scal, X_vel, spec, probes, holds, seed=0, n_particles=800) -> dict:
    span = ca.HI - ca.LO
    res = {k: {"pit": [], "err": [], "sd": [], "z": []} for k in MODE_COL}
    for c, h in enumerate(holds):
        t = st.build_heldout_targets(U, thetas, Y_scal, X_vel, spec, probes, int(h), seed=seed)
        for k, tgt in (("scalar only", t["lp_scal7"]), ("scalar + wake", t["comb7"])):
            p = tempered_smc(tgt, n_particles=n_particles, seed=seed)
            m, sd = p.mean(), p.std()
            res[k]["pit"].append(pit(p, t["theta_true"]))
            res[k]["err"].append((m - t["theta_true"]) / span)
            res[k]["sd"].append(sd / span)
            res[k]["z"].append((m - t["theta_true"]) / np.maximum(sd, 1e-300))
        print(f"  LOO {c + 1}/{len(holds)} done", flush=True)
    return {k: {q: np.array(v) for q, v in d.items()} for k, d in res.items()}


def _binom_band(n: int, p: np.ndarray, a=0.05):
    return binom.ppf(a / 2, n, p) / n, binom.ppf(1 - a / 2, n, p) / n


def fig_loo(loo: dict, out: str) -> dict:
    names = list(ca.NAMES)
    n = next(iter(loo.values()))["pit"].shape[0]
    levels = np.linspace(0.05, 0.95, 19)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    stats = {}

    ax = axes[0, 0]
    lo, hi = _binom_band(n, levels)
    ax.fill_between(levels, lo, hi, color=GRID, label=f"95% band, n={n} (per parameter)")
    ax.plot([0, 1], [0, 1], color=INK2, lw=1)
    for k, d in loo.items():
        cov = np.array([np.mean(np.abs(d["pit"] - 0.5) <= a / 2) for a in levels])
        ax.plot(levels, cov, "-o", ms=5, color=MODE_COL[k], label=k)
        stats[k] = {"cov_by_level": dict(zip(np.round(levels, 2).tolist(), cov.round(3).tolist(), strict=True))}
    ax.set_xlabel("nominal central interval level")
    ax.set_ylabel("fraction of truths inside (pooled over 7 params)")
    ax.set_title("Coverage vs nominal (on the diagonal = calibrated)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[0, 1]
    bins = np.linspace(0, 1, 11)
    for o, (k, d) in zip((-0.02, 0.02), loo.items(), strict=True):
        h, _ = np.histogram(d["pit"].ravel(), bins=bins)
        ax.bar(0.5 * (bins[1:] + bins[:-1]) + o, h / h.sum() * 10, width=0.04, color=MODE_COL[k],
               label=k)
    ax.axhline(1.0, color=INK2, lw=1)
    ax.set_xlabel("PIT = posterior CDF at the truth")
    ax.set_ylabel("density")
    ax.set_title("PIT histogram (flat at 1 = calibrated; U-shape = overconfident)")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    x = np.arange(len(names))
    lo, hi = _binom_band(n, np.array([0.9]))
    ax.axhspan(lo[0], hi[0], color=GRID, label=f"95% band around 0.90 (n={n})")
    ax.axhline(0.9, color=INK2, lw=1)
    for o, (k, d) in zip((-0.18, 0.18), loo.items(), strict=True):
        cov = np.mean(np.abs(d["pit"] - 0.5) <= 0.45, axis=0)
        ax.bar(x + o, cov, width=0.34, color=MODE_COL[k], label=k)
        stats[k]["cov90_per_param"] = dict(zip(names, cov.round(3).tolist(), strict=True))
        stats[k]["cov90_pooled"] = float(cov.mean())
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("90%-interval coverage")
    ax.set_title("Per-parameter 90% coverage over held-out runs", pad=24)
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)

    ax = axes[1, 1]
    for k, d in loo.items():
        ax.scatter(d["sd"].ravel(), np.abs(d["err"]).ravel(), s=14, alpha=0.55,
                   color=MODE_COL[k], edgecolors="none", label=k)
        med_err = np.median(np.abs(d["err"]), 0).round(4).tolist()
        stats[k]["median_abs_err_over_box"] = dict(zip(names, med_err, strict=True))
        stats[k]["median_sd_over_box"] = dict(zip(names, np.median(d["sd"], 0).round(4).tolist(), strict=True))
    xs = np.logspace(-4, 0, 50)
    ax.plot(xs, xs, color=INK2, lw=1, label="|error| = 1 sd")
    ax.plot(xs, Z90 * xs, color=INK2, lw=1, ls=":", label="|error| = 1.645 sd")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 1)
    ax.set_ylim(1e-5, 1)
    ax.set_xlabel("posterior sd / prior box width")
    ax.set_ylabel("|posterior mean - truth| / box width")
    ax.set_title("Accuracy vs stated uncertainty (one dot = one param, one run)")
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(f"Calibration validity: leave-one-out over {n} held-out runs, 7-D tempered SMC",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return stats


# ---------------------------------------------------------------------------------------------
# contraction vs assumed noise level
# ---------------------------------------------------------------------------------------------
def run_contraction(U, thetas, Y_scal, X_vel, spec, probes, hold, levels, seed=0) -> dict:
    span = ca.HI - ca.LO
    out = {"levels": list(levels), "sd": [], "z": [], "sd_scal": [], "z_scal": []}
    for r in levels:
        t = st.build_heldout_targets(U, thetas, Y_scal, X_vel, spec, probes, hold, seed=seed,
                                     rel_noise=r)
        for key, tgt in (("", t["comb7"]), ("_scal", t["lp_scal7"])):
            p = tempered_smc(tgt, n_particles=1000, seed=seed)
            out["sd" + key].append(p.std() / span)
            out["z" + key].append((p.mean() - t["theta_true"]) / np.maximum(p.std(), 1e-300))
    return {k: np.array(v) for k, v in out.items()}


def fig_contraction(con: dict, out: str) -> None:
    names = list(ca.NAMES)
    lv = 100 * con["levels"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    for j, n in enumerate(names):
        ax.plot(lv, con["sd"][:, j], "-o", ms=5, color=C[j], label=n)
        ax.plot(lv, con["sd_scal"][:, j], ":", lw=1.2, color=C[j])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("assumed measurement noise (% relative), more informative ->")
    ax.set_ylabel("posterior sd / prior box width")
    ax.set_title("Contraction (solid: scalar + wake, dotted: scalar only)")
    ax.axhline(1 / np.sqrt(12), color=INK2, lw=1, ls="--")
    ax.annotate("prior sd (uniform)", (lv[0], 1 / np.sqrt(12)), xytext=(0, 4),
                textcoords="offset points", fontsize=8, color=INK2)

    ax = axes[1]
    ax.axhspan(-Z90, Z90, color=GRID, label="|z| <= 1.645 (90%)")
    for j, n in enumerate(names):
        ax.plot(lv, con["z"][:, j], "-o", ms=5, color=C[j], label=n)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("assumed measurement noise (% relative), more informative ->")
    ax.set_ylabel("(posterior mean - truth) / posterior sd")
    ax.set_title("Does the posterior stay centred on the truth? (scalar + wake)")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle("Held-out run: posterior vs assumed noise level. Data are noiseless, so the "
                 "floor is set by surrogate variance", fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="campaign")
    ap.add_argument("--out", default="campaign/u5_unsteady")
    ap.add_argument("--n-loo", type=int, default=0, help="held-out runs for LOO (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()

    clean_ids, _, _, specs, thetas, U, Y_scal, X_vel = st.load_clean_unsteady(args.campaign)
    spec = specs["vel"]
    probes = st.wake_probe_nodes(spec.coords, n_probes=8)
    names = list(ca.NAMES)

    print("held-out calibration (7-D + 4-D engines) ...", flush=True)
    cal = st.run_heldout_calibration(U, thetas, Y_scal, X_vel, spec, probes, seed=args.seed)
    P = cal["_posts"]
    t, eng = P["targets"], P["engines4"]
    posts7 = {"scalar only": P["smc_scal7"], "scalar + wake": P["smc_comb7"]}

    fig_corner(posts7, P["theta_true"], names, os.path.join(args.out, "fig_corner_7d.png"))
    fig_engines(eng, t["theta4_true"], os.path.join(args.out, "fig_engines_4d.png"))
    fig_traces(eng, t["lp_scal4"], t["theta4_true"], os.path.join(args.out, "fig_traces_4d.png"))
    ppc = fig_ppc(posts7, t, os.path.join(args.out, "fig_ppc.png"), seed=args.seed)

    print("contraction sweep ...", flush=True)
    con = run_contraction(U, thetas, Y_scal, X_vel, spec, probes, t["hold"],
                          np.array([0.1, 0.03, 0.01, 0.003, 0.001]), seed=args.seed)
    fig_contraction(con, os.path.join(args.out, "fig_contraction.png"))

    n = len(U)
    holds = np.arange(n) if args.n_loo <= 0 or args.n_loo >= n \
        else np.unique(np.linspace(0, n - 1, args.n_loo).round().astype(int))
    print(f"LOO over {len(holds)} held-out runs ...", flush=True)
    loo = run_loo(U, thetas, Y_scal, X_vel, spec, probes, holds, seed=args.seed)
    loo_stats = fig_loo(loo, os.path.join(args.out, "fig_loo.png"))

    summary = {
        "heldout_design_id": int(clean_ids[t["hold"]]),
        "heldout_position": int(t["hold"]),
        "ppc_quantile_of_observed": ppc,
        "contraction": {"levels": con["levels"].tolist(),
                        "sd_over_box": {n_: con["sd"][:, j].round(5).tolist() for j, n_ in enumerate(names)},
                        "z": {n_: con["z"][:, j].round(3).tolist() for j, n_ in enumerate(names)}},
        "loo": {"n_holdouts": int(len(holds)), **loo_stats},
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    with open(os.path.join(args.out, "viz_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    lines = [f"# U5 posterior and calibration-validity figures ({summary['wall_s']} s)", "",
             f"Held-out run: position {t['hold']} in the clean list = design id {summary['heldout_design_id']}.",
             "", f"## LOO over {len(holds)} held-out runs (7-D tempered SMC)", "",
             "| param | 90% cov, scalar | 90% cov, scalar+wake | median abs err/box, scalar | "
             "median abs err/box, scalar+wake |", "|---|---|---|---|---|"]
    a, b = loo_stats["scalar only"], loo_stats["scalar + wake"]
    for n_ in names:
        lines.append(f"| `{n_}` | {a['cov90_per_param'][n_]:.2f} | {b['cov90_per_param'][n_]:.2f} | "
                     f"{a['median_abs_err_over_box'][n_]:.4f} | {b['median_abs_err_over_box'][n_]:.4f} |")
    lines.append(f"| **pooled** | {a['cov90_pooled']:.3f} | {b['cov90_pooled']:.3f} | | |")
    lines += ["", "Figures: " + ", ".join(f"`{f}`" for f in (
        "fig_corner_7d.png", "fig_engines_4d.png", "fig_traces_4d.png", "fig_ppc.png",
        "fig_contraction.png", "fig_loo.png"))]
    with open(os.path.join(args.out, "VIZ.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

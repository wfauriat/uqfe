"""Integration probe analysis: run the uqkit stack (U0-U3) on real solver data and draw the figures.

    python analyze_probe.py            # analyses whatever campaigns exist in integration/runs/
Outputs: integration/results/*.png and integration/results/summary.json
"""
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

import cylinder_model as cm  # noqa: E402
from uqkit.core import Dataset  # noqa: E402
from uqkit.reduce import FieldPCA  # noqa: E402
from uqkit.surrogate import FieldSurrogate, GaussianProcess  # noqa: E402
from uqkit.validation import kfold  # noqa: E402

RUNS = os.path.join(HERE, "runs")
GP_OLD = os.environ.get("GP_OLD")          # path to a pre-U3.1 gp.py: reproduces the analysis with the old GP for a before/after comparison
OUT = os.path.join(HERE, "results_oldgp" if GP_OLD else "results")
os.makedirs(OUT, exist_ok=True)
B, O, A, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f2f7fd", "#9cc4f0", "#257de0", "#0b2a52"])
DIV = LinearSegmentedColormap.from_list("div", ["#0b4a99", "#257de0", "#e9ecef", "#f47230", "#a83d0a"])
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 140, "lines.linewidth": 1.8})
G = cm.DFG
SUMMARY = {}
warnings.filterwarnings("ignore")


def load(name):
    p = os.path.join(RUNS, name)
    return Dataset.load(p, mmap=False) if os.path.exists(os.path.join(p, "manifest.json")) else None


def tri_of(level="level0"):
    fe = cm._fe(level)
    return fe, mtri.Triangulation(fe.P[:, 0], fe.P[:, 1], fe.tri)


def cyl(ax):
    ax.add_patch(Circle((G["cx"], G["cy"]), G["R"], fc="#d8d8d8", ec="#777777", lw=0.6, zorder=5))
    ax.set_aspect("equal"); ax.set_xlim(0, G["L"]); ax.set_ylim(0, G["H"]); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


if GP_OLD:
    import importlib.util
    _spec = importlib.util.spec_from_file_location("uqkit.surrogate._old_gp", GP_OLD)
    _mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
    GaussianProcess = _mod.GaussianProcess


def gp_factory():
    return GaussianProcess(kernel="matern52")


def scalar_cv(ds, names, k=5):
    """k-fold GP cross-validation of each scalar QoI on valid rows."""
    ok = ds.valid(); U = ds.U[ok]; out = {}
    for nm in names:
        j = ds.scalar_names.index(nm); y = ds.scalars[ok, j]
        good = np.isfinite(y)
        res = kfold(gp_factory, U[good], y[good][:, None], k=k, seed=0)
        out[nm] = dict(res=res, metrics=res.metrics(), idx=np.where(good)[0])
    return out


def field_cv(ds, name, rank, k=5, seed=0):
    """k-fold FieldSurrogate (W-weighted PCA + GP on coefficients): field Q2 vs the 'predict the mean field' baseline."""
    ok = ds.valid(); U = ds.U[ok]; X = np.asarray(ds.fields[name])[ok]; spec = ds.field_specs[name]
    rng = np.random.default_rng(seed); perm = rng.permutation(len(U)); folds = np.array_split(perm, k)
    P = np.empty_like(X); base = np.empty_like(X)
    for f in folds:
        tr = np.setdiff1d(perm, f)
        fs = FieldSurrogate(FieldPCA(), gp_factory, rank=rank).fit(U[tr], X[tr], spec)
        P[f] = fs.predict_field(U[f]); base[f] = X[tr].mean(0)
    E, E0 = P - X, base - X
    sse, sse0 = spec.inner(E, E).sum(), spec.inner(E0, E0).sum()
    return dict(q2=float(1 - sse / sse0), rel_to_baseline=float(np.sqrt(sse / sse0)), pred=P, X=X, U=U, spec=spec)


def scree(ds, name, weighted=True):
    ok = ds.valid(); X = np.asarray(ds.fields[name])[ok]; spec = ds.field_specs[name]
    if not weighted:                      # Euclidean inner product: what a mesh-agnostic PCA would do
        from uqkit.core import FieldSpec
        spec = FieldSpec(name, spec.n_nodes, np.ones(spec.n_nodes), spec.mesh_id, n_comp=spec.n_comp)
    n = min(len(X) - 1, 40)
    p = FieldPCA().fit(X, spec, rank=n)
    ce = np.asarray(p.cumulative_energy); return 1 - ce      # residual energy fraction after r modes


def parity(ax, cvr, title, unit=""):
    r = cvr["res"]; y, p, s = r.y_true[:, 0], r.y_pred[:, 0], (r.y_std[:, 0] if r.y_std is not None else None)
    ax.errorbar(y, p, yerr=2 * s if s is not None else None, fmt="o", ms=3.5, color=B, ecolor="#9cc4f0", elinewidth=0.8, alpha=0.9)
    lo, hi = min(y.min(), p.min()), max(y.max(), p.max()); ax.plot([lo, hi], [lo, hi], "--", color="#999999", lw=1)
    m = cvr["metrics"]; ax.set_title(f"{title}   Q² = {m['q2']:.4f}")
    ax.set_xlabel(f"solver {unit}"); ax.set_ylabel("GP, 5-fold out-of-sample")


def run_steady():
    ds = load("steady")
    if ds is None:
        return
    n, ok = len(ds), ds.valid()
    st = ds.failures() if hasattr(ds, "failures") else {}
    SUMMARY["steady"] = dict(n=int(n), n_ok=int(ok.sum()), failures=st)
    names = ["cd", "cl", "dp", "Lr"]; cv = scalar_cv(ds, names)
    SUMMARY["steady"]["scalar_q2"] = {k: round(v["metrics"]["q2"], 5) for k, v in cv.items()}
    SUMMARY["steady"]["scalar_cov90"] = {k: round(v["metrics"].get("coverage", float("nan")), 3) for k, v in cv.items()}
    fig, ax = plt.subplots(2, 2, figsize=(9.5, 8))
    for a, nm in zip(ax.ravel(), names):
        parity(a, cv[nm], nm)
    fig.suptitle(f"Steady regime (Re 7–40), {int(ok.sum())} solver runs: GP surrogates of the QoIs (5-fold out-of-sample; bars are ±2 predictive sd)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(OUT, "p1_steady_scalars.png")); plt.close(fig)

    fe, T = tri_of()
    # --- fields: spectra, weighted vs unweighted, FieldSurrogate skill
    sp = {nm: scree(ds, nm) for nm in ("vel", "p", "omega")}
    sp_unw = scree(ds, "vel", weighted=False)
    SUMMARY["steady"]["modes_for_1e-4_residual"] = {nm: int(np.argmax(v < 1e-4) + 1) if (v < 1e-4).any() else None for nm, v in sp.items()}
    rank = 6
    fcv = {nm: field_cv(ds, nm, rank) for nm in ("vel", "p", "omega")}
    SUMMARY["steady"]["field_q2_rank6"] = {nm: round(v["q2"], 5) for nm, v in fcv.items()}
    fig = plt.figure(figsize=(12.5, 6.4)); gs = fig.add_gridspec(3, 2, width_ratios=[1, 2.1], hspace=0.28, wspace=0.12)
    ax0 = fig.add_subplot(gs[:, 0])
    for nm, c in (("vel", B), ("p", O), ("omega", A)):
        ax0.semilogy(np.arange(1, len(sp[nm]) + 1), np.maximum(sp[nm], 1e-16), "-o", ms=2.5, color=c, label=nm + " (W-weighted)")
    ax0.semilogy(np.arange(1, len(sp_unw) + 1), np.maximum(sp_unw, 1e-16), "--", color=B, lw=1, label="vel, Euclidean (unweighted)")
    ax0.set_ylim(1e-10, 1); ax0.legend(frameon=False, fontsize=8); ax0.set_xlabel("number of POD modes"); ax0.set_ylabel("residual energy fraction")
    ax0.set_title("Steady fields are very low-rank"); ax0.grid(color="#ececec")
    p = FieldPCA().fit(np.asarray(ds.fields["omega"])[ok], ds.field_specs["omega"], rank=3)
    modes, en = np.asarray(p.modes), np.asarray(p.energy)
    for i in range(3):
        ax = fig.add_subplot(gs[i, 1]); z = modes[i].reshape(-1); lim = np.abs(z).max()
        ax.tricontourf(T, z, levels=np.linspace(-lim, lim, 21), cmap=DIV); cyl(ax)
        ax.set_title(f"vorticity POD mode {i+1}  ({100*en[i]/en.sum():.0f}% of the retained energy)", fontsize=9)
    fig.suptitle("Steady regime: weighted POD of real solver fields on the fixed template mesh", x=0.01, ha="left", fontsize=11)
    fig.savefig(os.path.join(OUT, "p2_steady_fields.png")); plt.close(fig)
    heldout(fcv["vel"], T, "u", "p2b_steady_heldout.png", "Steady regime, held-out sample (5-fold, rank 6): FieldSurrogate prediction of the velocity field")


def heldout(r, T, comp, fname, title, cmap=SEQ):
    err = np.sqrt(r["spec"].inner(r["pred"] - r["X"], r["pred"] - r["X"])); i = int(np.argsort(err)[len(err) // 2])
    Xt, Xp = r["X"][i][:, 0], r["pred"][i][:, 0]
    fig, axs = plt.subplots(3, 1, figsize=(10, 5.6))
    for ax, z, ttl, cm_ in zip(axs, (Xt, Xp, Xp - Xt), ("solver", "surrogate", "error"), (cmap, cmap, DIV)):
        if ttl == "error":
            lim = max(abs(z).max(), 1e-12); ax.tricontourf(T, z, levels=np.linspace(-lim, lim, 21), cmap=cm_)
            ax.set_title(f"error   (max |err| = {abs(z).max():.2e}  vs  field range {np.ptp(Xt):.2f})", fontsize=9)
        else:
            ax.tricontourf(T, z, levels=np.linspace(Xt.min(), Xt.max(), 21), cmap=cm_); ax.set_title(f"{ttl}: {comp}", fontsize=9)
        cyl(ax)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10.5); fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(OUT, fname)); plt.close(fig)


def run_unsteady():
    ds = load("unsteady")
    if ds is None:
        return
    ok = ds.valid(); n = len(ds)
    SUMMARY["unsteady"] = dict(n=int(n), n_ok=int(ok.sum()), failures=ds.failures())
    names = ["St", "cd_mean", "cl_rms", "dp_mean"]; cv = scalar_cv(ds, names)
    SUMMARY["unsteady"]["scalar_q2"] = {k: round(v["metrics"]["q2"], 5) for k, v in cv.items()}
    fig, ax = plt.subplots(2, 2, figsize=(9.5, 8))
    for a, nm in zip(ax.ravel(), names):
        parity(a, cv[nm], nm)
    fig.suptitle(f"Unsteady regime (Re 68–139), {int(ok.sum())} solver runs: phase-invariant QoIs are learnable", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(OUT, "p3_unsteady_scalars.png")); plt.close(fig)

    fe, T = tri_of()
    fields = ["vel_mean", "vel_rms", "om_mean", "vel_inst", "om_inst"]
    rank = 10
    fcv = {nm: field_cv(ds, nm, rank) for nm in fields}
    sp = {nm: scree(ds, nm) for nm in fields}
    SUMMARY["unsteady"]["field_q2_rank10"] = {nm: round(v["q2"], 4) for nm, v in fcv.items()}
    SUMMARY["unsteady"]["modes_for_1e-3_residual"] = {nm: (int(np.argmax(v < 1e-3) + 1) if (v < 1e-3).any() else f">{len(v)}") for nm, v in sp.items()}
    SUMMARY["unsteady"]["residual_after_10_modes"] = {nm: float(v[9]) for nm, v in sp.items()}
    fig = plt.figure(figsize=(12.5, 7.4)); gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.7], hspace=0.30, wspace=0.14)
    col = dict(vel_mean=B, vel_rms=A, om_mean="#7aa6dd", vel_inst=O, om_inst="#d9895a")
    ax0 = fig.add_subplot(gs[0:2, 0])
    for nm in fields:
        ax0.semilogy(np.arange(1, len(sp[nm]) + 1), np.maximum(sp[nm], 1e-16), "-o", ms=2.2, color=col[nm], label=nm)
    ax0.set_ylim(1e-8, 1); ax0.legend(frameon=False, fontsize=8); ax0.set_xlabel("number of POD modes"); ax0.set_ylabel("residual energy fraction")
    ax0.set_title("POD spectra: phase-invariant vs instantaneous"); ax0.grid(color="#ececec")
    ax1 = fig.add_subplot(gs[2, 0]); vals = [fcv[nm]["q2"] for nm in fields]
    ax1.bar(range(len(fields)), vals, color=[col[nm] for nm in fields]); ax1.axhline(0, color="#999999", lw=0.8)
    ax1.set_xticks(range(len(fields))); ax1.set_xticklabels(fields, rotation=25, ha="right", fontsize=8.5)
    ax1.set_ylabel("field Q² (5-fold)"); ax1.set_title("Surrogate skill by representation"); ax1.set_ylim(min(-0.1, min(vals) - 0.15), 1.1)
    for k, v in enumerate(vals):
        ax1.text(k, v + 0.03 if v >= 0 else v - 0.1, f"{v:.2f}", ha="center", fontsize=8.5)
    iS = ds.scalar_names.index("St"); Su = ds.scalars[ok, iS]; X = np.asarray(ds.fields["om_inst"])[ok]; order = np.argsort(Su)
    for k, j in enumerate((order[0], order[len(order) // 2], order[-1])):
        ax = fig.add_subplot(gs[k, 1]); z = X[j][:, 0]
        ax.tricontourf(T, z, levels=np.linspace(-45, 45, 25), cmap=DIV, extend="both"); cyl(ax)
        ax.set_title(f"instantaneous vorticity at t = 10:  St = {Su[j]:.3f}, Re = {Re_of(ds, ok, j):.0f}", fontsize=9)
    fig.suptitle("Real solver data: instantaneous fields are not learnable, phase-invariant fields are (surrogate = weighted POD + GP)", x=0.01, ha="left", fontsize=11)
    fig.savefig(os.path.join(OUT, "p4_phase_pathology.png")); plt.close(fig)
    heldout(fcv["vel_rms"], T, "u rms", "p4b_heldout_vel_rms.png", "Unsteady, held-out sample: RMS velocity fluctuation field (phase-invariant)")
    heldout(fcv["vel_inst"], T, "u", "p4c_heldout_vel_inst.png", "Unsteady, held-out sample: INSTANTANEOUS velocity at t = 10 (phase-dependent)", cmap=DIV)


def Re_of(ds, ok, j):
    Th = ds.space.from_unit(ds.U[ok]); return Th[j, 0] * cm.D / Th[j, 1]


def run_stress():
    ds = load("stress")
    if ds is None:
        return
    ok = ds.valid(); Th = ds.space.from_unit(ds.U); st = ds.status
    SUMMARY["stress"] = dict(n=int(len(ds)), n_ok=int(ok.sum()), failures=ds.failures())
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for code, lab, c, mk in ((0, "OK", B, "o"), (1, "CFL_BLOWUP", O, "X"), (3, "NO_CONVERGENCE", A, "s"), (9, "OTHER", "#888888", "^")):
        m = st == code
        if m.any():
            ax.scatter(Th[m, 0], Th[m, 1] * 1e3, c=c, marker=mk, s=40, label=f"{lab} ({int(m.sum())})")
    ax.set_xlabel("Ubar"); ax.set_ylabel("nu × 1e3"); ax.legend(frameon=False)
    ax.set_title("Stress campaign (dt = 7e-4): failures are data, and they map the stability boundary")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "p5_stress_status.png")); plt.close(fig)


if __name__ == "__main__":
    for f in (run_steady, run_unsteady, run_stress):
        f()
    json.dump(SUMMARY, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps(SUMMARY, indent=1, default=str))

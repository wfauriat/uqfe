"""Integration probe for U4 (sensitivity) and U5 (calibration) on the unsteady campaign: no new solver runs.

    python integration/probe_u4u5.py [--quick] [--cov-rows K]

Everything runs on what ``run_probe.py unsteady`` stored (any number of finished rows).  Two kinds of check:

* routes that use the stored data directly (given-data methods): PCE-Sobol and HSIC on the Sobol design;
* routes that need their own design (MC Sobol / Morris / active subspace / field Sobol / posterior sampling) run on GP
  surrogates fitted to the campaign, which are cheap to evaluate thousands of times.

Known answers come from the physics: Re = Ubar*D/nu. A dimensionless QoI that depends on Re only (St, C_D, C_L rms) has
(i) a rank-1 active subspace along grad_u ln Re, (ii) Sobol indices close to those of ln Re, (iii) no tilt effect if the
tilt is irrelevant, and (iv) gives a calibration posterior that is a ridge along Re = const (Ubar and nu not separately
identifiable).  Adding dimensional QoIs (period = D/(St Ubar), dp ~ Ubar^2) or velocity sensors should remove the ridge.
Calibration truth is a solver run held out of the surrogate's training set (leave-one-out), so the inversion is not an
inverse crime, but it shares the mesh: a finer-mesh truth (level1) is the next step.

Outputs: integration/results/u4_*.png, u5_*.png, u4u5_summary.json.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # do not compete with running campaigns
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_probe as ap  # noqa: E402  (style, mesh helpers, dataset loader)
import matplotlib.pyplot as plt  # noqa: E402

import cylinder_model as cm  # noqa: E402
from uqkit.calibrate import (ForwardMap, LogPosterior, NoiseModel, ObservationOperator, adaptive_metropolis,  # noqa: E402
                             ensemble_sampler, es_mda, hmc, is_inverse_crime, laplace, posterior_predictive,
                             tempered_smc)
from uqkit.core import ParamSpace, Role  # noqa: E402
from uqkit.reduce import FieldPCA  # noqa: E402
from uqkit.sensitivity import active_subspace, field_sobol, hsic, morris, pce_sobol, sobol  # noqa: E402
from uqkit.surrogate import FieldSurrogate, GaussianProcess  # noqa: E402
from uqkit.validation import kfold  # noqa: E402

OUT = os.path.join(HERE, "results")
NAMES = ["Ubar", "nu", "tilt"]
SCAL = ["St", "cd_mean", "cl_rms", "cd_amp", "period", "dp_mean"]     # first three: dimensionless functions of (Re, tilt)
OBS = {"C1 dimensionless (St, C_D, C_L rms)": ["St", "cd_mean", "cl_rms"],
       "C2 + dimensional (period, dp)": ["St", "cd_mean", "cl_rms", "period", "dp_mean"]}
SENSORS = [(x, y) for x in (0.35, 0.55, 0.85, 1.25) for y in (0.15, 0.26)]   # u of the time-mean velocity, wake probes
S = {}


def gp_multi():
    return GaussianProcess(kernel="matern52", shared_kernel=False)


def Re_of_theta(Th):
    return Th[..., 0] * cm.D / Th[..., 1]


def grad_lnRe_unit(space, U):
    """d ln Re / d u in unit-cube coordinates (uniform marginals): (dUbar/Ubar, -dnu/nu, 0)."""
    Th = space.from_unit(U); (a0, b0), (a1, b1) = [(p.dist.a, p.dist.b) for p in space.params[:2]]
    return np.c_[(b0 - a0) / Th[:, 0], -(b1 - a1) / Th[:, 1], np.zeros(len(U))]


def angle(a, b):
    c = abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b); return float(np.degrees(np.arccos(min(c, 1.0))))


# --------------------------------------------------------------------------------------------------- U4 sensitivity
def u4_scalars(ds, ok, quick):
    U, Y = ds.U[ok], ds.scalars[ok][:, [ds.scalar_names.index(s) for s in SCAL]]
    n = len(U); rng = np.random.default_rng(0)
    res = {}
    # surrogate quality first: indices of a bad surrogate are meaningless
    cvq = {s: kfold(lambda: GaussianProcess(kernel="matern52"), U, Y[:, [j]], k=5, seed=0).metrics()["q2"] for j, s in enumerate(SCAL)}
    gp = gp_multi().fit(U, Y)
    N = 1024 if quick else 4096
    t = time.time(); r_gp = sobol(gp, None, N, rng, n_boot=100, names=NAMES); t_gp = time.time() - t
    r_ref = sobol(lambda V: np.log(Re_of_theta(ds.space.from_unit(V))), 3, N, rng, n_boot=0, names=NAMES)   # exact function
    r_pce = {s: pce_sobol(U, Y[:, j], degree=3 if n < 50 else 4, names=NAMES) for j, s in enumerate(SCAL)}
    r_hs = hsic(U, Y, n_perm=200, rng=rng, names=NAMES)
    r_mo = morris(gp, None, 40 if quick else 100, rng, names=NAMES)
    r_as = {s: active_subspace(gp, n=512, rng=np.random.default_rng(1), output=j, n_boot=100) for j, s in enumerate(SCAL)}
    Uc = np.random.default_rng(2).random((4096, 3)); G = grad_lnRe_unit(ds.space, Uc)
    lam_ref, W_ref = np.linalg.eigh(G.T @ G / len(G)); w_re = W_ref[:, -1]
    for j, s in enumerate(SCAL):
        a = r_as[s]
        res[s] = dict(cv_q2=round(cvq[s], 5),
                      ST_gp=np.round(r_gp.ST[:, j], 4).tolist(), ST_gp_ci=np.round(r_gp.ST_ci[:, :, j], 4).tolist(),
                      S1_gp=np.round(r_gp.S1[:, j], 4).tolist(), ST_pce=np.round(r_pce[s].ST, 4).tolist(),
                      S1_pce=np.round(r_pce[s].S1, 4).tolist(), hsic_norm=np.round(r_hs.normalised[:, j], 4).tolist(),
                      hsic_p=np.round(r_hs.p_value[:, j], 4).tolist(), morris_mu_star=np.round(r_mo.mu_star[:, j], 5).tolist(),
                      morris_sigma=np.round(r_mo.sigma[:, j], 5).tolist(),
                      as_eigvals=[float(f"{v:.3e}") for v in a.eigenvalues], as_lam2_over_lam1=float(a.eigenvalues[1] / a.eigenvalues[0]),
                      as_w1=np.round(a.eigenvectors[:, 0], 4).tolist(), as_angle_to_gradlnRe_deg=round(angle(a.eigenvectors[:, 0], w_re), 2))
    S["u4_scalars"] = dict(n_train=int(n), N_saltelli=N, sobol_gp_seconds=round(t_gp, 2),
                           reference_lnRe=dict(S1=np.round(r_ref.S1, 4).tolist(), ST=np.round(r_ref.ST, 4).tolist(),
                                               as_dir=np.round(w_re, 4).tolist(), as_lam2_over_lam1=float(lam_ref[-2] / lam_ref[-1])),
                           per_qoi=res)

    fig, axs = plt.subplots(2, 3, figsize=(12.5, 6.8), sharey=True)
    x = np.arange(3); w = 0.2
    for ax, (j, s) in zip(axs.ravel(), enumerate(SCAL)):
        ci = r_gp.ST_ci[:, :, j]
        ax.bar(x - 1.5 * w, r_gp.S1[:, j], w, color="#9cc4f0", label="S1, MC on GP")
        ax.bar(x - 0.5 * w, r_gp.ST[:, j], w, color=ap.B, yerr=[r_gp.ST[:, j] - ci[0], ci[1] - r_gp.ST[:, j]], capsize=2, label="ST, MC on GP (95% CI)")
        ax.bar(x + 0.5 * w, r_pce[s].ST, w, color=ap.O, label="ST, PCE on the data")
        ax.bar(x + 1.5 * w, r_hs.normalised[:, j], w, color=ap.A, label="HSIC (normalised), data")
        if j < 3:
            ax.plot(x - 0.5 * w, r_ref.ST, "k_", ms=14, mew=2, label="ST of ln Re (exact)")
        ax.set_xticks(x); ax.set_xticklabels(NAMES); ax.set_ylim(0, 1.05)
        ax.set_title(f"{s}   (GP Q² {cvq[s]:.4f}, AS λ2/λ1 {res[s]['as_lam2_over_lam1']:.1e})", fontsize=9.5)
    axs[0, 0].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.suptitle(f"U4 on real solver data ({n} unsteady runs): Sobol on the GP surrogate vs given-data PCE and HSIC; "
                 "top row should track ln Re", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(OUT, "u4_scalars.png")); plt.close(fig)


def u4_fields(ds, ok, quick):
    U = ds.U[ok]; fe, T = ap.tri_of(); rng = np.random.default_rng(3)
    fields = [("vel_mean", 0, "time-mean u"), ("vel_rms", 0, "RMS u'"), ("om_mean", 0, "time-mean vorticity")]
    out = {}
    fig, axs = plt.subplots(3, 3, figsize=(13, 4.6), layout="constrained")
    for c, (nm, comp, lab) in enumerate(fields):
        spec = ds.field_specs[nm]
        fs = FieldSurrogate(FieldPCA(), lambda: GaussianProcess(kernel="matern52"), rank=10).fit(U, np.asarray(ds.fields[nm])[ok], spec)
        t = time.time()
        r = field_sobol(fs.predict_field, 512 if quick else 2048, rng, spec=spec, d=3, names=NAMES, n_boot=50)
        out[nm] = dict(ST_agg=np.round(r.ST_agg, 4).tolist(), S1_agg=np.round(r.S1_agg, 4).tolist(),
                       ST_agg_ci=np.round(r.ST_agg_ci, 4).tolist(), dead_nodes=int(np.sum(r.dead)), seconds=round(time.time() - t, 1))
        for i in range(3):
            ax = axs[i, c]; z = np.asarray(r.ST)[i].reshape(spec.n_nodes, -1)[:, comp]
            tc = ax.tricontourf(T, np.clip(z, 0, 1), levels=np.linspace(0, 1, 11), cmap=ap.SEQ); ap.cyl(ax)
            ax.set_xlim(0, 1.6)
            ax.set_title(f"{lab}: ST[{NAMES[i]}]   aggregated {r.ST_agg[i]:.3f}", fontsize=8.5)
    fig.colorbar(tc, ax=axs, shrink=0.8, fraction=0.025, pad=0.01, label="total Sobol index (per node)")
    fig.suptitle("U4 field Sobol maps (field surrogate = weighted POD rank 10 + GP; x ≤ 1.6 shown)", x=0.01, ha="left", fontsize=11)
    fig.savefig(os.path.join(OUT, "u4_field_sobol_maps.png")); plt.close(fig)
    S["u4_fields"] = out


# --------------------------------------------------------------------------------------------------- U5 calibration
def cal_space(space):
    return ParamSpace(tuple(dataclasses.replace(p, role=Role.CALIBRATE) for p in space.params))


def sensor_nodes(spec):
    xy = spec.coords; return [int(np.argmin(np.sum((xy - np.array(p)) ** 2, 1))) for p in SENSORS]


def problem(ds, ok, train, i_true, kind, rel, rng, cache=None):
    """LogPosterior for observations ``kind`` of the held-out run ``i_true`` (row index into the valid set)."""
    space = cal_space(ds.space); U = ds.U[ok]
    if kind == "C3 time-mean u at 8 wake sensors":
        spec = ds.field_specs["vel_mean"]; X = np.asarray(ds.fields["vel_mean"])[ok]; nodes = sensor_nodes(spec)
        src = FieldSurrogate(FieldPCA(), lambda: GaussianProcess(kernel="matern52"), rank=10).fit(U[train], X[train], spec)
        H = ObservationOperator.select([2 * k for k in nodes], spec.n_nodes * spec.n_comp)
        fwd = ForwardMap(src, space, operator=H); clean = X[i_true][nodes, 0]
        sig = np.full(len(nodes), rel * max(np.abs(clean).max(), 1e-3))
    else:
        cols = [ds.scalar_names.index(s) for s in OBS[kind]]; Y = ds.scalars[ok][:, cols]
        src = gp_multi().fit(U[train], Y[train]); fwd = ForwardMap(src, space); clean = Y[i_true]
        sig = rel * np.abs(clean)
    noise = NoiseModel.diagonal(sig)
    y = clean + sig * rng.standard_normal(len(sig))
    return fwd, y, noise, clean


def wq(post, truth):
    """Posterior CDF at the truth for each parameter (PIT value)."""
    w = post._w(); return np.array([np.sum(w * (post.samples[:, j] < truth[j])) for j in range(len(truth))])


def u5_single(ds, ok, quick):
    U = ds.U[ok]; n = len(U); Th = ds.space.from_unit(U)
    i_true = int(np.argmin(np.sum((U - np.array([0.62, 0.38, 0.65])) ** 2, 1)))
    train = np.setdiff1d(np.arange(n), [i_true]); truth = Th[i_true]
    kinds = list(OBS) + ["C3 time-mean u at 8 wake sensors"]
    rel = 0.003
    out = dict(truth=dict(zip(NAMES, map(float, truth)), Re=float(Re_of_theta(truth))), rel_noise=rel, cases={})
    posts = {}
    for kind in kinds:
        fwd, y, noise, clean = problem(ds, ok, train, i_true, kind, rel, np.random.default_rng(10))
        lp = LogPosterior(fwd, y, noise, surrogate_variance=True)
        t = time.time(); p = tempered_smc(lp, n_particles=800 if quick else 2000, seed=0); dt = time.time() - t
        Re = Re_of_theta(p.samples[:, :2]); w = p._w()
        mRe = float(w @ Re); sRe = float(np.sqrt(w @ (Re - mRe) ** 2))
        C = np.cov(p.samples[:, :2].T, aweights=w); rho = float(C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]))
        out["cases"][kind] = dict(smc=p.summary(), seconds=round(dt, 1), Re_mean=mRe, Re_sd=sRe,
                                  corr_Ubar_nu=rho, pit_truth=np.round(wq(p, truth), 3).tolist(),
                                  sd_over_prior_sd=np.round(p.std() / Th.std(0), 3).tolist())
        # is the surrogate's own error at the truth consistent with its predictive std? (|z| >> 1: overconfident surrogate)
        m, v = fwd.predict(truth); m, v = m[0], v[0]
        sig2 = np.diag(noise.covariance(len(y)))
        out["cases"][kind]["surrogate_err_over_noise_sd"] = np.round((m - clean) / np.sqrt(sig2), 2).tolist()
        out["cases"][kind]["surrogate_z_at_truth"] = np.round((m - clean) / np.sqrt(v), 2).tolist()
        posts[kind] = p
        if kind.startswith("C2"):
            lp2 = lp
    # engine comparison on C2 (unimodal, well identified). MCMC engines start from the prior by default (x0=None);
    # the posterior is ~70x narrower than the prior in z, so each MCMC engine is also run from a ball of Laplace draws.
    lap = laplace(lp2, seed=0); z0 = lap.samples_z[:4]
    lp2_fixed = LogPosterior(lp2.forward, lp2.y, lp2.noise)          # EKI/ES-MDA reject surrogate-variance inflation
    nAM, nE, nH, nW = (2000, 1000, 300, 200) if quick else (6000, 3000, 1000, 500)
    eng = {"laplace": lambda: lap, "smc": lambda: posts[kinds[1]],
           "ensemble (prior start)": lambda: ensemble_sampler(lp2, n_steps=nE, seed=0),
           "ensemble (Laplace ball)": lambda: ensemble_sampler(lp2, n_steps=nE, seed=0, x0=lap.samples_z[:16]),
           "adaptive_MH (prior start)": lambda: adaptive_metropolis(lp2, n_samples=nAM, seed=0),
           "adaptive_MH (Laplace ball)": lambda: adaptive_metropolis(lp2, n_samples=nAM, seed=0, x0=z0),
           "hmc (prior start)": lambda: hmc(lp2, n_samples=nH, n_warmup=nW, seed=0),
           "hmc (Laplace ball)": lambda: hmc(lp2, n_samples=nH, n_warmup=nW, seed=0, x0=z0),
           "smc (no surrogate variance)": lambda: tempered_smc(lp2_fixed, n_particles=800 if quick else 2000, seed=0),
           "es_mda (no surrogate variance)": lambda: es_mda(lp2_fixed, n_ens=500, seed=0)}
    ec = {}
    for nm, f in eng.items():
        t = time.time()
        try:
            p = f(); s = p.summary()
            ec[nm] = dict(seconds=round(time.time() - t, 1), mean=[float(f"{v:.5g}") for v in p.mean()],
                          sd=[float(f"{v:.3g}") for v in p.std()],
                          rhat_max=float(np.max(p.diagnostics.get("rhat", [s["params"][k].get("rhat") or np.nan for k in NAMES]))),
                          ess_min=float(np.min(p.diagnostics.get("ess", [s["params"][k].get("ess") or np.nan for k in NAMES]))),
                          pit_truth=np.round(wq(p, truth), 3).tolist())
        except Exception as e:  # noqa: BLE001 - report, do not hide
            ec[nm] = dict(error=f"{type(e).__name__}: {e}")
    out["C2_engines"] = ec
    ppc = posterior_predictive(lp2, posts[kinds[1]], n=300, rng=np.random.default_rng(0))
    out["C2_posterior_predictive"] = ppc["tail_probabilities"]
    out["inverse_crime_guard"] = dict(same_forward_flagged=bool(is_inverse_crime(lp2.forward, lp2.forward)))
    S["u5_single"] = out

    fig, axs = plt.subplots(1, 4, figsize=(15, 4.1))
    ub = np.linspace(0.75, 1.25, 50)
    for ax, kind in zip(axs, kinds):
        p = posts[kind]; X = p.resample(1500, np.random.default_rng(0))
        ax.scatter(X[:, 0], X[:, 1] * 1e3, s=3, alpha=0.25, color=ap.B, rasterized=True)
        ax.plot(ub, ub * cm.D / out["truth"]["Re"] * 1e3, "--", color="#999999", lw=1, label="Re = Re*")
        ax.plot(truth[0], truth[1] * 1e3, "*", color=ap.O, ms=13, mec="k", label="truth (held-out solver run)")
        ax.set_xlim(0.75, 1.25); ax.set_ylim(0.9, 1.1); ax.set_xlabel("Ubar"); ax.set_ylabel("nu × 1e3")
        ax.set_title(kind, fontsize=9)
    axs[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    ax = axs[3]
    for kind, c in zip(kinds, (ap.A, ap.B, "#7a5cc4")):
        X = posts[kind].resample(4000, np.random.default_rng(1)); ax.hist(X[:, 2], bins=40, range=(-0.3, 0.3), histtype="step", lw=1.5, color=c, density=True, label=kind[:2])
    ax.axvline(truth[2], color=ap.O, lw=2); ax.set_xlabel("tilt"); ax.set_title("tilt marginals (orange: truth)", fontsize=9); ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"U5 tempered SMC on GP surrogates, truth = held-out solver run (Re* = {out['truth']['Re']:.1f}), noise {100 * rel:.1f}% "
                 "(+ surrogate variance)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(os.path.join(OUT, "u5_posteriors.png")); plt.close(fig)


def u5_coverage(ds, ok, quick, k_rows):
    """Leave-one-out calibration over many held-out solver runs: are the 90% credible intervals calibrated?"""
    U = ds.U[ok]; n = len(U); Th = ds.space.from_unit(U)
    rows = np.arange(n) if k_rows is None else np.random.default_rng(0).choice(n, min(k_rows, n), replace=False)
    kind = list(OBS)[1]
    configs = [(0.003, True), (0.003, False), (0.0003, True), (0.0003, False)]
    pit = {c: [] for c in configs}
    t = time.time()
    for i in rows:
        train = np.setdiff1d(np.arange(n), [i])
        for rel, infl in configs:
            fwd, y, noise, _ = problem(ds, ok, train, i, kind, rel, np.random.default_rng(100 + int(i)))
            p = tempered_smc(LogPosterior(fwd, y, noise, surrogate_variance=infl), n_particles=400 if quick else 800, n_moves=6, seed=int(i))
            pit[(rel, infl)].append(wq(p, Th[i]))
    out = {}
    fig, axs = plt.subplots(1, len(configs), figsize=(14, 3.4), sharey=True)
    for ax, c in zip(axs, configs):
        P = np.array(pit[c]); cov = np.mean((P > 0.05) & (P < 0.95), 0)
        out[f"rel_noise={c[0]}, surrogate_variance={c[1]}"] = dict(coverage90=np.round(cov, 3).tolist(), n=len(P))
        for j, col in enumerate((ap.B, ap.O, ap.A)):
            ax.hist(P[:, j], bins=10, range=(0, 1), histtype="step", lw=1.6, color=col, label=f"{NAMES[j]} (cov90 {cov[j]:.2f})")
        ax.set_title(f"noise {100 * c[0]:.2g}%, surrogate var {'on' if c[1] else 'off'}", fontsize=9); ax.set_xlabel("posterior CDF at truth (PIT)")
        ax.legend(frameon=False, fontsize=7.5)
    fig.suptitle(f"U5 calibration check over {len(rows)} held-out solver runs (C2 observations, tempered SMC): PIT should be uniform, cov90 ≈ 0.90",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(os.path.join(OUT, "u5_coverage.png")); plt.close(fig)
    S["u5_coverage"] = dict(rows=len(rows), seconds=round(time.time() - t, 1), configs=out)


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser(); ap_.add_argument("--quick", action="store_true")
    ap_.add_argument("--cov-rows", type=int, default=None, help="held-out runs in the coverage check (default: all)")
    ap_.add_argument("--skip", default="", help="comma list among u4s,u4f,u5s,u5c")
    a = ap_.parse_args(); skip = set(a.skip.split(","))
    ds = ap.load("unsteady"); ok = ds.valid()
    S["dataset"] = dict(n=int(len(ds)), n_ok=int(ok.sum()))
    print(f"unsteady dataset: {len(ds)} rows, {int(ok.sum())} OK", flush=True)
    for key, f, args in (("u4s", u4_scalars, ()), ("u4f", u4_fields, ()), ("u5s", u5_single, ()), ("u5c", u5_coverage, (a.cov_rows,))):
        if key in skip:
            continue
        t = time.time(); f(ds, ok, a.quick, *args); print(f"{key} done in {time.time() - t:.0f}s", flush=True)
    json.dump(S, open(os.path.join(OUT, "u4u5_summary.json"), "w"), indent=1, default=str)
    print(json.dumps(S, indent=1, default=str))

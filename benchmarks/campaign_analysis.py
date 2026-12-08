"""Analysis of the joint steady/unsteady campaign (``campaign_design.py`` + ``run_campaign.py``).

Reads the design (``campaign/design_stability.csv``) and every run directory under ``campaign/runs/`` (the runs are
scanned directly: ``results.csv`` only holds the rows of the last runner invocation).  Works on a partial campaign:
sections with too few runs are skipped and say so.

Sections (all inputs in unit-cube coordinates of ``campaign_design.BOX``):
  0. Inventory: statuses, duplicates (smoke-test runs of the same point), suspect unsteady runs
     (``t_avg_ok = False``, lift amplitude not stationary, too few periods).
  1. Regime map from the design alone (128 linear-stability labels): GP of Re(lambda_1) over the 7-D box,
     classifier accuracy (sign of the CV prediction), the neutral surface Re_c(nu, tilt, R, cy, aspect, angle) by root
     finding in Ubar, its Sobol indices (nu must come out ~0: Re_c depends on the geometry and the inflow only).
  2. Linear vs nonlinear (unsteady runs): measured growth rate of the lift envelope vs Re(lambda_1); saturated St vs
     linear St_lin; Landau scaling cl_amp^2 ~ Re(lambda_1) near onset.
  3. Steady regime: GP CV (Q2, 90 % coverage) of cd, cl, dp, La; weighted-POD + GP field CV (vel, p, omega); Sobol.
  4. Unsteady regime: same for St, cd_mean, cl_rms, cl_amp, dp_mean and the phase-invariant fields (vel_mean,
     vel_rms, omega_mean, omega_rms, 16-phase cycle vel_cycle); suspects are left out of training and predicted
     by the surrogate fitted on the rest (tells whether they are actually off).
  5. Crossing the bifurcation: one GP of the time-mean drag over both regimes vs regime-split GPs.

Outputs (``--out``, default ``campaign/analysis``): ``summary.json``, ``REPORT.md``, ``fig_*.png``.

    uv run python benchmarks/campaign_analysis.py                       # full analysis
    uv run python benchmarks/campaign_analysis.py --quick               # fewer Sobol samples / no field CV
    uv run python benchmarks/campaign_analysis.py --campaign DIR --out DIR2 --rank-steady 8 --rank-unsteady 10
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import qmc  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_design import BOX, NAMES  # noqa: E402

PHYS = ("Ubar", "nu", "tilt")
GEOM = ("R", "cy", "aspect", "angle")
LO = np.array([BOX[k][0] for k in NAMES])
HI = np.array([BOX[k][1] for k in NAMES])
STEADY_SCALARS = ("cd", "cl", "dp", "La")
UNSTEADY_SCALARS = ("St", "cd_mean", "cl_rms", "cl_amp", "dp_mean")
STEADY_FIELDS = ("vel", "p", "omega")
UNSTEADY_FIELDS = ("vel_mean", "vel_rms", "omega_mean", "omega_rms", "vel_cycle")
RAMP = 0.5                       # inflow ramp of the dfg-2d2 preset (unsteady runs)
MIN_FIT = 8                      # fewest training points for any surrogate section


def to_unit(theta: np.ndarray) -> np.ndarray:
    return (np.asarray(theta, float) - LO) / (HI - LO)


def _f(x):
    return float("nan") if x in (None, "", "None") else float(x)


# ---------------------------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------------------------
def read_design(path: str) -> list[dict]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["i"] = int(r["i"])
        for k in (*NAMES, "Re", "lam_re", "lam_im", "St_lin", "cd", "cl"):
            r[k] = _f(r.get(k))
        r["theta"] = np.array([r[k] for k in NAMES])
    return rows


def _theta_of(cfg: dict) -> np.ndarray:
    ph, geo = cfg["physics"], cfg["mesh"]["geometry"]
    return np.array([ph[k] for k in PHYS] + [geo.get(k, np.nan) for k in GEOM], float)


def load_runs(run_root: str, design: list[dict]) -> tuple[dict[int, dict], dict]:
    """Map design index -> best run (OK first, then longest T); report unmatched dirs and duplicates."""
    thetas = np.array([d["theta"] for d in design])
    cand: dict[int, list[dict]] = {}
    unmatched = []
    for rj in sorted(glob.glob(os.path.join(run_root, "*", "result.json"))):
        d = os.path.dirname(rj)
        try:
            res = json.load(open(rj))
            cfg = json.load(open(os.path.join(d, "config.json")))
        except (OSError, json.JSONDecodeError):
            unmatched.append(d)
            continue
        th = _theta_of(cfg)
        hit = np.where(np.all(np.isclose(thetas, th, rtol=1e-10, atol=0.0), axis=1))[0]
        if len(hit) != 1:
            unmatched.append(d)
            continue
        steady = cfg["numerics"]["solver"] == "steady"
        cand.setdefault(int(hit[0]), []).append(dict(
            path=d, status=res["status_name"], msg=res.get("message", ""), wall=res.get("wall", np.nan),
            regime="steady" if steady else "unsteady", T=cfg["numerics"]["T"], dt=cfg["numerics"]["dt"],
            t_avg=cfg["outputs"].get("t_avg"), level=cfg["mesh"]["level"],
            summary={k: (np.nan if v is None else v) for k, v in res["summary"].items()}))
    runs, dups = {}, {}
    for i, lst in cand.items():
        lst.sort(key=lambda r: (r["status"] == "OK", r["T"]), reverse=True)
        runs[i] = lst[0]
        if len(lst) > 1:
            dups[i] = [(os.path.basename(r["path"]), r["status"], r["T"]) for r in lst]
    return runs, dict(unmatched=unmatched, duplicates=dups)


def template_specs(run_path: str, unsteady_K: int | None):
    """Template-mesh FieldSpecs (consistent P1 mass) and a triangulation for plots."""
    from uqkit.core import FieldSpec

    from ufe.cases import cylinder_channel
    from ufe.config import RunConfig
    from ufe.qoi import field_grid

    cfg = RunConfig.from_json(open(os.path.join(run_path, "config.json")).read())
    st = cylinder_channel.setup(cfg.replace(mesh={"geometry": {}, "morph": True}))
    g = field_grid(st.ops, space="p1", mass="consistent")
    nc = {"vel": 2, "p": 1, "omega": 1}
    specs = {}
    for base, c in nc.items():
        specs[base] = FieldSpec(base, g.n_nodes, g.weights, g.mesh_id, n_comp=c, coords=g.coords)
        if unsteady_K:
            specs[f"{base}_cycle"] = FieldSpec(f"{base}_cycle", g.n_nodes, g.weights, g.mesh_id, n_comp=c,
                                               coords=g.coords, t=np.arange(unsteady_K) / unsteady_K)
    tri = mtri.Triangulation(st.mesh.points[:, 0], st.mesh.points[:, 1], st.mesh.cells[:, :3])
    return specs, tri


def spec_for(specs, name):
    if name.endswith("_cycle"):
        return specs[name]
    return specs[name.split("_")[0]]


def load_field(path: str, name: str) -> np.ndarray | None:
    fp = os.path.join(path, "fields.npz")
    if not os.path.exists(fp):
        return None
    with np.load(fp) as z:
        return np.asarray(z[name], float) if name in z else None


# ---------------------------------------------------------------------------------------------------------------
# surrogate helpers
# ---------------------------------------------------------------------------------------------------------------
def gp_factory(noise=False):
    from uqkit.surrogate import GaussianProcess

    return lambda: GaussianProcess(kernel="matern52", noise_variance="learn" if noise else 0.0)


def scalar_cv(U, Y, names, k=5):
    from uqkit.validation import kfold

    out = {}
    for j, n in enumerate(names):
        y = Y[:, j]
        m = np.isfinite(y)
        if m.sum() < MIN_FIT:
            continue
        cv = kfold(gp_factory(), U[m], y[m, None], k=min(k, int(m.sum())), seed=0)
        met = cv.metrics()
        out[n] = dict(q2=float(met["q2"]), nrmse=float(met["nrmse"]), cov90=float(met.get("coverage", np.nan)),
                      n=int(m.sum()))
    return out


def field_cv(U, X, spec, rank, k=5):
    from uqkit.reduce import FieldPCA
    from uqkit.surrogate import FieldSurrogate

    rank = int(min(rank, len(U) - len(U) // k - 1))
    idx = np.random.default_rng(0).permutation(len(U))
    err2 = base2 = 0.0
    per = np.zeros(len(U))
    for f in np.array_split(idx, k):
        tr = np.setdiff1d(idx, f)
        fs = FieldSurrogate(FieldPCA(), gp_factory(), rank=rank).fit(U[tr], X[tr], spec)
        pred = fs.predict_field(U[f])
        e = np.maximum(spec.inner(X[f] - pred, X[f] - pred), 0.0)
        mu = X[tr].mean(0, keepdims=True)
        err2 += e.sum()
        base2 += np.maximum(spec.inner(X[f] - mu, X[f] - mu), 0.0).sum()
        per[f] = np.sqrt(e / np.maximum(spec.inner(X[f], X[f]), 1e-300))
    rep = FieldPCA().fit(X, spec, rank=rank).reconstruction_error(X)
    return dict(q2=float(1 - err2 / base2), rank=rank, pod_tail_rel=float(rep.tail_bound_relative),
                rel_err_median=float(np.median(per)), rel_err_max=float(per.max()), worst=int(np.argmax(per)))


def gp_sobol(U, Y, names, N, n_boot):
    from uqkit.sensitivity import sobol

    ok = np.all(np.isfinite(Y), axis=1)
    gp = gp_factory()()
    gp.fit(U[ok], Y[ok])
    r = sobol(gp, U.shape[1], N, np.random.default_rng(7), n_boot=n_boot, names=list(NAMES))
    S1, ST = np.atleast_2d(np.asarray(r.S1).T).T, np.atleast_2d(np.asarray(r.ST).T).T
    return {n: dict(S1=np.round(S1[:, j], 4).tolist(), ST=np.round(ST[:, j], 4).tolist())
            for j, n in enumerate(names)}


# ---------------------------------------------------------------------------------------------------------------
# section 1: regime map from the design
# ---------------------------------------------------------------------------------------------------------------
def neutral_re(gp, V: np.ndarray, iters: int = 40) -> np.ndarray:
    """Re_c at each row of ``V`` (unit coords of nu, tilt, R, cy, aspect, angle): vectorised bisection in Ubar on
    the GP mean of Re(lambda_1); NaN where the sign does not change over the Ubar range of the box."""
    V = np.atleast_2d(V)
    n = len(V)

    def lam(x):
        return np.asarray(gp.predict(np.column_stack([x, V]))).ravel()

    a, b = np.zeros(n), np.ones(n)
    fa, fb = lam(a), lam(b)
    ok = (fa < 0) & (fb > 0)
    for _ in range(iters):
        m = 0.5 * (a + b)
        fm = lam(m)
        left = fm > 0
        b = np.where(left, m, b)
        a = np.where(left, a, m)
    th = LO + np.column_stack([0.5 * (a + b), V]) * (HI - LO)
    rc = th[:, 0] * 2 * th[:, 3] / th[:, 1]
    return np.where(ok, rc, np.nan)


def regime_map(design, n_rc: int, n_boot: int):
    from uqkit.sensitivity import sobol
    from uqkit.validation import kfold

    ok = [d for d in design if np.isfinite(d["lam_re"])]
    U = to_unit(np.array([d["theta"] for d in ok]))
    lam = np.array([d["lam_re"] for d in ok])
    cv = kfold(gp_factory(), U, lam[:, None], k=5, seed=0)
    pred = np.empty(len(lam))
    pred[cv.index] = cv.y_pred[:, 0]
    acc = float(np.mean(np.sign(pred) == np.sign(lam)))
    wrong = [ok[i]["i"] for i in np.where(np.sign(pred) != np.sign(lam))[0]]
    gp = gp_factory()().fit(U, lam[:, None])

    # neutral surface Re_c(nu, tilt, R, cy, aspect, angle) on a Sobol sample, and its Sobol indices (Saltelli on the
    # cheap GP-root function; rows without a root in the Ubar range are dropped and counted by uqkit)
    others = [n for n in NAMES if n != "Ubar"]
    V = qmc.Sobol(d=6, seed=11).random(n_rc)
    rc_all = neutral_re(gp, V)
    m = np.isfinite(rc_all)
    rc, Vok = rc_all[m], V[m]
    sob = sobol(lambda W: neutral_re(gp, W)[:, None], 6, n_rc, np.random.default_rng(5), n_boot=n_boot,
                names=others)
    # check point: the DFG circle (R = 0.05, cy = 0.2, aspect 1, angle 0, tilt 0, nu 1e-3) -> Re_c = 48.68 (S3)
    v_c = to_unit(np.array([LO[0], 1e-3, 0.0, 0.05, 0.2, 1.0, 0.0]))[1:]
    rc_circle = float(neutral_re(gp, v_c[None])[0])
    out = dict(n=len(lam), n_unstable=int((lam > 0).sum()), lam_cv_q2=float(cv.metrics()["q2"]),
               sign_accuracy=acc, misclassified=wrong, rc_n=int(m.sum()), rc_of=int(n_rc),
               rc_min=float(rc.min()) if len(rc) else None, rc_max=float(rc.max()) if len(rc) else None,
               rc_circle_gp=rc_circle, rc_circle_s3=48.68,
               rc_sobol=dict(names=others, S1=np.round(np.ravel(sob.S1), 4).tolist(),
                             ST=np.round(np.ravel(sob.ST), 4).tolist()))
    return out, dict(U=U, lam=lam, Re=np.array([d["Re"] for d in ok]), V=Vok, rc=rc, others=others)


# ---------------------------------------------------------------------------------------------------------------
# section 2: linear vs nonlinear
# ---------------------------------------------------------------------------------------------------------------
def envelope_growth(path: str, cl_ref: float) -> tuple[float, float]:
    """Exponential growth rate of the lift oscillation envelope in its linear phase, and the fit's R^2."""
    with np.load(os.path.join(path, "history.npz")) as z:
        t, cl = z["t"], z["cl"]
    m = t > RAMP + 0.5
    t, y = t[m], cl[m] - cl_ref
    a = np.abs(y)
    pk = np.where((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:]))[0] + 1      # |cl'| peaks = envelope samples
    if len(pk) < 6:
        return np.nan, np.nan
    tp, ap = t[pk], a[pk]
    sat = np.median(ap[-max(3, len(ap) // 10):])
    t_half = tp[np.argmax(ap > 0.5 * sat)]                              # first time the envelope reaches sat / 2
    w = (ap > 1e-3 * sat) & (ap < 0.2 * sat) & (tp < t_half)           # linear phase only
    if w.sum() < 4:
        return np.nan, np.nan
    A = np.column_stack([tp[w], np.ones(w.sum())])
    coef, res, *_ = np.linalg.lstsq(A, np.log(ap[w]), rcond=None)
    ly = np.log(ap[w])
    r2 = 1 - (float(res[0]) if len(res) else 0.0) / max(float(((ly - ly.mean()) ** 2).sum()), 1e-300)
    return float(coef[0]), float(r2)


def linear_vs_nonlinear(design, runs):
    rows = []
    for i, r in runs.items():
        if r["regime"] != "unsteady" or r["status"] != "OK":
            continue
        d, s = design[i], r["summary"]
        # perturbation measured from the steady base-flow lift of the same point (non-zero for asymmetric geometry)
        sig, r2 = envelope_growth(r["path"], d["cl"] if np.isfinite(d["cl"]) else s.get("cl_mean", 0.0))
        rows.append(dict(i=i, Re=d["Re"], lam_re=d["lam_re"], St_lin=d["St_lin"], St=s.get("St", np.nan),
                         cl_amp=s.get("cl_amp", np.nan), sigma=sig, sigma_r2=r2))
    if not rows:
        return {}, rows
    a = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    gm = np.isfinite(a["sigma"]) & (a["sigma_r2"] > 0.95)
    # strongly unstable points saturate during the inflow ramp: no linear phase to fit (sigma = NaN), not an error
    out = dict(n=len(rows), n_growth_fit=int(gm.sum()), n_no_linear_phase=int((~np.isfinite(a["sigma"])).sum()))
    if gm.any():
        rel = a["sigma"][gm] / a["lam_re"][gm] - 1
        out.update(growth_rel_err_median=float(np.median(np.abs(rel))), growth_rel_err_max=float(np.abs(rel).max()))
    sm = np.isfinite(a["St"]) & np.isfinite(a["St_lin"])
    if sm.any():
        out["St_over_St_lin"] = dict(min=float((a["St"] / a["St_lin"])[sm].min()),
                                     max=float((a["St"] / a["St_lin"])[sm].max()))
    near = np.isfinite(a["cl_amp"]) & (a["lam_re"] < np.nanquantile(a["lam_re"], 0.4))
    if near.sum() >= 4:                       # Landau: cl_amp^2 = c * lam_re near onset (line through 0)
        x, y = a["lam_re"][near], a["cl_amp"][near] ** 2
        c = float(x @ y / (x @ x))
        r2 = 1 - np.sum((y - c * x) ** 2) / np.sum((y - y.mean()) ** 2)
        out["landau"] = dict(n=int(near.sum()), slope=c, r2=float(r2))
    return out, rows


def suspects(runs):
    bad = {}
    for i, r in runs.items():
        if r["regime"] != "unsteady" or r["status"] != "OK":
            continue
        s, why = r["summary"], []
        if r["t_avg"] is not None and s.get("n_periods", 0) < 3:
            why.append(f"n_periods={s.get('n_periods')}")
        g = s.get("cl_growth", np.nan)
        if np.isfinite(g) and abs(g - 1) > 0.05:
            why.append(f"cl_growth={g:.3f}")
        if why:
            bad[i] = why
    return bad


# ---------------------------------------------------------------------------------------------------------------
# sections 3-5
# ---------------------------------------------------------------------------------------------------------------
def regime_study(design, runs, regime, scalars, fields, specs, rank, a, suspect):
    ids = sorted(i for i, r in runs.items() if r["regime"] == regime and r["status"] == "OK")
    train = [i for i in ids if i not in suspect]
    out = dict(n_ok=len(ids), n_train=len(train), n_suspect=len(ids) - len(train))
    if len(train) < MIN_FIT:
        out["skipped"] = f"only {len(train)} usable runs"
        return out, {}
    U = to_unit(np.array([design[i]["theta"] for i in train]))
    Y = np.array([[runs[i]["summary"].get(k, np.nan) for k in scalars] for i in train], float)
    out["scalar_cv"] = scalar_cv(U, Y, scalars)
    out["sobol"] = gp_sobol(U, Y, scalars, a.sobol_n, a.n_boot)
    sus = [i for i in ids if i in suspect]
    if sus:                                   # how far off are the suspects from the surrogate of the rest?
        Us = to_unit(np.array([design[i]["theta"] for i in sus]))
        Ys = np.array([[runs[i]["summary"].get(k, np.nan) for k in scalars] for i in sus], float)
        z = {}
        for j, k in enumerate(scalars):
            m = np.isfinite(Y[:, j])
            if m.sum() < MIN_FIT:
                continue
            mu, sd = gp_factory()().fit(U[m], Y[m, j:j + 1]).predict(Us, return_std=True)
            z[k] = np.round((Ys[:, j] - np.ravel(mu)) / np.maximum(np.ravel(sd), 1e-12), 2).tolist()
        out["suspect_zscores"] = dict(ids=sus, z=z)
    extra = dict(U=U, ids=train)
    if not a.quick and specs is not None:
        out["field_cv"] = {}
        for fn in fields:
            arrs = [load_field(runs[i]["path"], fn) for i in train]
            if any(x is None for x in arrs):
                continue
            X = np.array(arrs)
            spec = spec_for(specs, fn)
            if X.shape[1:] != tuple(spec.sample_shape):
                continue
            out["field_cv"][fn] = fc = field_cv(U, X, spec, rank)
            fc["worst_i"] = train[fc.pop("worst")]
    return out, extra


def cross_regime(design, runs):
    """Time-mean drag over both regimes: one GP vs a regime-split GP pair (classified by the design label)."""
    from uqkit.validation import kfold

    ids = sorted(i for i, r in runs.items() if r["status"] == "OK")
    n_reg = [sum(runs[i]["regime"] == g for i in ids) for g in ("steady", "unsteady")]
    if min(n_reg) < MIN_FIT:
        return {"skipped": f"needs >= {MIN_FIT} OK runs in each regime (have steady/unsteady {n_reg})"}
    U = to_unit(np.array([design[i]["theta"] for i in ids]))
    y = np.array([runs[i]["summary"].get("cd" if runs[i]["regime"] == "steady" else "cd_mean", np.nan) for i in ids])
    uns = np.array([runs[i]["regime"] == "unsteady" for i in ids])
    m = np.isfinite(y)
    U, y, uns = U[m], y[m], uns[m]
    cvj = kfold(gp_factory(), U, y[:, None], k=5, seed=0)
    pj = np.empty(len(y))
    pj[cvj.index] = cvj.y_pred[:, 0]
    ps = np.full(len(y), np.nan)
    for flag in (False, True):
        sel = np.where(uns == flag)[0]
        if len(sel) < MIN_FIT:
            continue
        cvs = kfold(gp_factory(), U[sel], y[sel, None], k=5, seed=0)
        ps[sel[cvs.index]] = cvs.y_pred[:, 0]

    def q2(p, mm):
        return float(1 - np.sum((y[mm] - p[mm]) ** 2) / np.sum((y[mm] - y[mm].mean()) ** 2))

    ok = np.isfinite(ps)
    return dict(n=int(len(y)), q2_joint=q2(pj, ok), q2_split=q2(ps, ok),
                rmse_joint_near_onset=float(np.sqrt(np.mean((y - pj)[ok & (np.abs(
                    np.array([design[i]["lam_re"] for i in np.array(ids)[m]])) < 0.5)] ** 2))) if ok.any() else None)


# ---------------------------------------------------------------------------------------------------------------
# figures and report
# ---------------------------------------------------------------------------------------------------------------
def figures(out_dir, rmap, rm_data, lin_rows, steady, unsteady, design, runs, specs, tri, a):
    paths = []
    # Fig 1: regime map
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    asp = np.array([d["aspect"] for d in design if np.isfinite(d["lam_re"])])
    sc = ax[0].scatter(rm_data["Re"], rm_data["lam"], c=asp, cmap="coolwarm", s=18)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set(xlabel="Re", ylabel=r"Re $\lambda_1$", title="Linear stability of the 128 design points")
    fig.colorbar(sc, ax=ax[0], label="aspect")
    if len(rm_data["rc"]):
        j = rm_data["others"].index("aspect")
        asp_v = LO[NAMES.index("aspect")] + rm_data["V"][:, j] * (HI - LO)[NAMES.index("aspect")]
        ax[1].scatter(asp_v, rm_data["rc"], s=6, alpha=0.6)
        ax[1].axhline(48.68, color="k", ls="--", lw=0.8, label="circle, S3 (48.68)")
        ax[1].set(xlabel="aspect", ylabel=r"Re$_c$ (GP neutral surface)", title="Critical Re over the box")
        ax[1].legend(frameon=False, fontsize=8)
    if "rc_sobol" in rmap:
        s = rmap["rc_sobol"]
        x = np.arange(len(s["names"]))
        ax[2].bar(x - 0.2, s["S1"], 0.4, label="S1")
        ax[2].bar(x + 0.2, s["ST"], 0.4, label="ST")
        ax[2].set_xticks(x)
        ax[2].set_xticklabels(s["names"])
        ax[2].set(title=r"Sobol indices of Re$_c$ (GP neutral surface)", ylim=(0, 1.05))
        ax[2].legend(frameon=False)
    p = os.path.join(out_dir, "fig_regime_map.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths.append(p)

    # Fig 2: linear vs nonlinear
    if lin_rows:
        A = {k: np.array([r[k] for r in lin_rows], float) for k in lin_rows[0]}
        fig, ax = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
        g = np.isfinite(A["sigma"]) & (A["sigma_r2"] > 0.95)
        ax[0].scatter(A["lam_re"][g], A["sigma"][g], s=14)
        lim = [0, np.nanmax(A["lam_re"]) * 1.05]
        ax[0].plot(lim, lim, "k--", lw=0.8)
        ax[0].set(xlabel=r"Re $\lambda_1$ (linear stability)", ylabel="measured envelope growth rate",
                  title=f"Growth rate ({int(g.sum())} fits)")
        ax[1].scatter(A["Re"], A["St"] / A["St_lin"], s=14)
        ax[1].set(xlabel="Re", ylabel=r"St / St$_{lin}$", title="Saturated vs linear frequency")
        ax[2].scatter(A["lam_re"], A["cl_amp"] ** 2, s=14)
        ax[2].set(xlabel=r"Re $\lambda_1$", ylabel=r"$C_{L,amp}^2$", title="Landau scaling near onset")
        p = os.path.join(out_dir, "fig_linear_nonlinear.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(p)

    # Fig 3: CV and Sobol summary
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
    labs, vals, cols = [], [], []
    for tag, st, c in (("S", steady, "C0"), ("U", unsteady, "C1")):
        for k, v in st.get("scalar_cv", {}).items():
            labs.append(f"{tag}:{k}")
            vals.append(v["q2"])
            cols.append(c)
        for k, v in st.get("field_cv", {}).items():
            labs.append(f"{tag}:{k}")
            vals.append(v["q2"])
            cols.append(c)
    if labs:
        ax[0].barh(labs, np.clip(1 - np.array(vals), 1e-6, 1), color=cols)
        ax[0].set_xscale("log")
        ax[0].invert_yaxis()
        ax[0].set(xlabel=r"$1 - Q^2$ (5-fold CV, log)", title="Surrogate accuracy (S = steady, U = unsteady)")
    for axk, st, ttl in ((ax[1], steady, "steady"), (ax[2], unsteady, "unsteady")):
        sob = st.get("sobol")
        if not sob:
            axk.set_axis_off()
            continue
        M = np.array([sob[k]["ST"] for k in sob])
        im = axk.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        axk.set_xticks(range(len(NAMES)))
        axk.set_xticklabels(NAMES, rotation=30)
        axk.set_yticks(range(len(sob)))
        axk.set_yticklabels(list(sob))
        for (r_, c_), v in np.ndenumerate(M):
            axk.text(c_, r_, f"{v:.2f}", ha="center", va="center", fontsize=7, color="w" if v < 0.6 else "k")
        axk.set_title(f"Total Sobol indices, {ttl} regime (GP)")
    fig.colorbar(im, ax=ax[2], shrink=0.8)
    p = os.path.join(out_dir, "fig_surrogates_sobol.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths.append(p)

    # Fig 4: worst CV sample of the unsteady RMS-velocity surrogate (truth vs held-out-free refit prediction)
    fc = unsteady.get("field_cv", {}).get("vel_rms")
    if fc and tri is not None:
        from uqkit.reduce import FieldPCA
        from uqkit.surrogate import FieldSurrogate

        ids = [i for i in unsteady["_ids"] if i != fc["worst_i"]]
        U = to_unit(np.array([design[i]["theta"] for i in ids]))
        X = np.array([load_field(runs[i]["path"], "vel_rms") for i in ids])
        fs = FieldSurrogate(FieldPCA(), gp_factory(), rank=fc["rank"]).fit(U, X, specs["vel"])
        iw = fc["worst_i"]
        xt = load_field(runs[iw]["path"], "vel_rms")
        xp = fs.predict_field(to_unit(design[iw]["theta"])[None])[0]
        fig, ax = plt.subplots(3, 1, figsize=(10, 7.5), layout="constrained")
        vt, vp = np.hypot(*xt.T), np.hypot(*xp.T)
        lev = np.linspace(0, max(vt.max(), vp.max()), 30)
        for axk, f, ttl in ((ax[0], vt, "solver"), (ax[1], vp, "surrogate (point left out)"),
                            (ax[2], vp - vt, "surrogate - solver")):
            if axk is ax[2]:
                e = max(float(np.abs(f).max()), 1e-12)
                cs = axk.tricontourf(tri, f, np.linspace(-e, e, 31), cmap="RdBu_r")
            else:
                cs = axk.tricontourf(tri, f, lev, cmap="magma")
            fig.colorbar(cs, ax=axk, fraction=0.025)
            axk.set_aspect("equal")
            axk.set_xlim(0, 1.2)
            axk.set_title(f"|rms u|, {ttl} — worst CV point i={iw} (Re {design[iw]['Re']:.1f}); "
                          "template coordinates", fontsize=9)
        p = os.path.join(out_dir, "fig_worst_rms_field.png")
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


def report(out_dir, S, figs):
    L = ["# Joint steady/unsteady campaign — analysis", "",
         f"Generated by `benchmarks/campaign_analysis.py` on {time.strftime('%Y-%m-%d %H:%M')} "
         f"(campaign `{S['campaign']}`, {S['wall_s']:.0f} s).", "", "## 0. Inventory", ""]
    inv = S["inventory"]
    L += [f"- design points: {inv['design']} ({inv['design_unstable']} labelled unstable); runs found: {inv['runs']} "
          f"(steady {inv['steady']}, unsteady {inv['unsteady']}); statuses: `{inv['status']}`",
          f"- duplicates (smoke tests of the same point; best kept): {len(inv['duplicates'])}; unmatched dirs: "
          f"{len(inv['unmatched'])}",
          f"- suspect unsteady runs (left out of training): {inv['suspects'] or 'none'}",
          f"- failures: {inv['failures'] or 'none'}", "", "## 1. Regime map (design only)", ""]
    r = S["regime_map"]
    L += [f"- GP of Re λ₁ over the 7-D box: CV Q² = {r['lam_cv_q2']:.4f}; sign (stable/unstable) predicted correctly "
          f"for {100 * r['sign_accuracy']:.1f} % of points (misclassified: {r['misclassified']}).",
          f"- Neutral surface found for {r['rc_n']}/{r['rc_of']} (ν, tilt, geometry) points: Re_c ∈ "
          f"[{r['rc_min']:.1f}, {r['rc_max']:.1f}]; DFG circle via the GP: {r['rc_circle_gp']:.2f} (S3 direct: 48.68)."]
    if "rc_sobol" in r:
        s = r["rc_sobol"]
        L.append("- Sobol indices of Re_c (Saltelli on the GP neutral surface): "
                 + ", ".join(f"{n} ST={v:.3f}" for n, v in zip(s["names"], s["ST"], strict=True))
                 + " — ν should be ≈ 0 (Re_c is a property of the geometry and inflow).")
    L += ["", "## 2. Linear vs nonlinear", "", f"```\n{json.dumps(S['linear_nonlinear'], indent=1)}\n```", ""]
    for title, key in (("3. Steady regime", "steady"), ("4. Unsteady regime", "unsteady")):
        st = S[key]
        L += [f"## {title}", "", f"runs OK {st['n_ok']}, used for training {st['n_train']}, suspects {st['n_suspect']}"]
        if "skipped" in st:
            L += [f"(skipped: {st['skipped']})", ""]
            continue
        L += ["", "| output | Q² (5-fold) | NRMSE | cov90 / POD tail | rank |", "|---|---|---|---|---|"]
        for k, v in st.get("scalar_cv", {}).items():
            L.append(f"| `{k}` | {v['q2']:.5f} | {v['nrmse']:.4f} | {v['cov90']:.2f} | |")
        for k, v in st.get("field_cv", {}).items():
            L.append(f"| `{k}` (field) | {v['q2']:.5f} | median rel. {v['rel_err_median']:.4f} (max "
                     f"{v['rel_err_max']:.3f}, i={v['worst_i']}) | {v['pod_tail_rel']:.2e} | {v['rank']} |")
        if "suspect_zscores" in st:
            L += ["", f"Suspect runs vs the surrogate of the others (z-scores): `{st['suspect_zscores']}`"]
        L += ["", "Total Sobol indices (" + ", ".join(NAMES) + "):", ""]
        for k, v in st.get("sobol", {}).items():
            L.append(f"- `{k}`: {v['ST']}")
        L.append("")
    L += ["## 5. Crossing the bifurcation (time-mean drag)", "", f"`{S['cross_regime']}`", ""]
    L += [f"![{os.path.basename(p)}]({os.path.basename(p)})" for p in figs]
    Path(out_dir, "REPORT.md").write_text("\n".join(L) + "\n")


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", default="campaign", help="campaign directory (design csv + runs/)")
    ap.add_argument("--design", help="design csv (default CAMPAIGN/design_stability.csv)")
    ap.add_argument("--out", help="output directory (default CAMPAIGN/analysis)")
    ap.add_argument("--rank-steady", type=int, default=8)
    ap.add_argument("--rank-unsteady", type=int, default=10)
    ap.add_argument("--sobol-n", type=int, default=2048)
    ap.add_argument("--n-boot", type=int, default=50)
    ap.add_argument("--n-rc", type=int, default=512, help="points on the neutral surface")
    ap.add_argument("--quick", action="store_true", help="no field CV, smaller Sobol / neutral-surface samples")
    ap.add_argument("--min-fit", type=int, default=MIN_FIT, help="fewest training runs for a surrogate section")
    ap.add_argument("--keep-suspects", action="store_true", help="train on suspect unsteady runs too")
    a = ap.parse_args(argv)
    globals()["MIN_FIT"] = a.min_fit
    if a.quick:
        a.sobol_n, a.n_boot, a.n_rc = 512, 0, 128
    t0 = time.time()
    design = read_design(a.design or os.path.join(a.campaign, "design_stability.csv"))
    out_dir = a.out or os.path.join(a.campaign, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    runs, meta = load_runs(os.path.join(a.campaign, "runs"), design)
    print(f"{len(runs)} runs matched to {len(design)} design points "
          f"({len(meta['duplicates'])} with duplicates, {len(meta['unmatched'])} unmatched dirs)")

    sus = suspects(runs)
    status: dict[str, int] = {}
    for r in runs.values():
        status[r["status"]] = status.get(r["status"], 0) + 1
    inv = dict(design=len(design), design_unstable=sum(d["lam_re"] > 0 for d in design), runs=len(runs),
               steady=sum(r["regime"] == "steady" for r in runs.values()),
               unsteady=sum(r["regime"] == "unsteady" for r in runs.values()), status=status,
               duplicates=meta["duplicates"], unmatched=meta["unmatched"], suspects=sus,
               failures={i: (r["status"], r["msg"][:80]) for i, r in runs.items() if r["status"] != "OK"},
               label_mismatch=[i for i, r in runs.items()
                               if (r["regime"] == "unsteady") != (design[i]["lam_re"] > 0)])

    print("1. regime map ...", flush=True)
    rmap, rm_data = regime_map(design, a.n_rc, a.n_boot)
    print("2. linear vs nonlinear ...", flush=True)
    lin, lin_rows = linear_vs_nonlinear(design, runs)

    specs = tri = None
    ok_any = [r for r in runs.values() if r["status"] == "OK"]
    if ok_any:
        K = None
        for r in ok_any:
            if r["regime"] == "unsteady":
                ph = load_field(r["path"], "cycle_phases")
                K = None if ph is None else len(ph)
                break
        specs, tri = template_specs(ok_any[0]["path"], K)
    print("3. steady regime ...", flush=True)
    steady, _ = regime_study(design, runs, "steady", STEADY_SCALARS, STEADY_FIELDS, specs, a.rank_steady, a, {})
    print("4. unsteady regime ...", flush=True)
    unsteady, ux = regime_study(design, runs, "unsteady", UNSTEADY_SCALARS, UNSTEADY_FIELDS, specs,
                                a.rank_unsteady, a, {} if a.keep_suspects else sus)
    unsteady["_ids"] = ux.get("ids", [])
    print("5. cross-regime ...", flush=True)
    cross = cross_regime(design, runs)

    figs = figures(out_dir, rmap, rm_data, lin_rows, steady, unsteady, design, runs, specs, tri, a)
    S = dict(campaign=a.campaign, wall_s=time.time() - t0, inventory=inv, regime_map=rmap, linear_nonlinear=lin,
             linear_nonlinear_rows=lin_rows, steady=steady, unsteady=unsteady, cross_regime=cross)
    S = _clean(S)
    Path(out_dir, "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    report(out_dir, S, figs)
    print(f"done in {time.time() - t0:.0f} s -> {out_dir}/REPORT.md, summary.json, {len(figs)} figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

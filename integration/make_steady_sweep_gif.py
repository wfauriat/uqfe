"""Verification animation, steady regime: a parameter sweep (Re ~ 12 -> 37) with the TRUE solver field next to the surrogate prediction.

A steady flow has no time evolution, so the animated axis is the sweep itself. The surrogate (weighted POD + GP) is trained on the
128-run steady campaign; the sweep points are NEW solver runs (not in the design). Truth runs are cached in runs/steady_sweep.npz.

    python make_steady_sweep_gif.py [n_points] [workers]
"""
import multiprocessing as mp
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

import cylinder_model as cm  # noqa: E402
from uqkit.core import Dataset  # noqa: E402
from uqkit.reduce import FieldPCA  # noqa: E402
from uqkit.surrogate import FieldSurrogate, GaussianProcess  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
SEQ = LinearSegmentedColormap.from_list("seq", ["#f2f7fd", "#9cc4f0", "#257de0", "#0b2a52"])
DIV = LinearSegmentedColormap.from_list("div", ["#0b4a99", "#257de0", "#e9ecef", "#f47230", "#a83d0a"])
B, O = "#257de0", "#f47230"
G = cm.DFG
NU, TILT = 0.8e-3, 0.10


def gp():
    return GaussianProcess(kernel="matern52")


def _solve(theta):
    r = cm._model_cache("steady").evaluate(np.array(theta))
    return r.status.name, r.scalars, {k: v for k, v in r.fields.items()}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 26
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    ds = Dataset.load(os.path.join(HERE, "runs", "steady"), mmap=False); ok = ds.valid()
    U = ds.U[ok]; Xv = np.asarray(ds.fields["vel"])[ok]; Xo = np.asarray(ds.fields["omega"])[ok]
    sv, so = ds.field_specs["vel"], ds.field_specs["omega"]
    fv = FieldSurrogate(FieldPCA(), gp, rank=8).fit(U, Xv, sv)
    fo = FieldSurrogate(FieldPCA(), gp, rank=8).fit(U, Xo, so)
    gcd = gp().fit(U, ds.scalars[ok, ds.scalar_names.index("cd")]); glr = gp().fit(U, ds.scalars[ok, ds.scalar_names.index("Lr")])
    ubars = np.linspace(0.105, 0.295, n)
    thetas = [(u, NU, TILT) for u in ubars]
    cache = os.path.join(HERE, "runs", "steady_sweep_%d.npz" % n)
    if os.path.exists(cache):
        z = np.load(cache); Vt, Ot, cdt, lrt = z["vel"], z["om"], z["cd"], z["lr"]
    else:
        print(f"running {n} true solver points on {workers} workers", flush=True)
        with mp.get_context("spawn").Pool(workers) as pool:
            res = pool.map(_solve, thetas)
        bad = [t for t, r in zip(thetas, res) if r[0] != "OK"]
        assert not bad, f"solver failures at {bad}"
        Vt = np.array([r[2]["vel"] for r in res]); Ot = np.array([r[2]["omega"] for r in res])
        cdt = np.array([r[1]["cd"] for r in res]); lrt = np.array([r[1]["Lr"] for r in res])
        np.savez_compressed(cache, vel=Vt, om=Ot, cd=cdt, lr=lrt)
    Un = np.asarray(ds.space.to_unit(np.array(thetas)))
    Vs, Os = fv.predict_field(Un), fo.predict_field(Un); cds = gcd.predict(Un).ravel(); lrs = glr.predict(Un).ravel()
    fe = cm._fe("level0"); W = fe.m1
    nrm = lambda a: np.sqrt((W[None, :, None] * a ** 2).sum(axis=(1, 2)))  # noqa: E731
    e_v, e_o = nrm(Vs - Vt) / nrm(Vt), nrm(Os - Ot) / nrm(Ot)
    Re = ubars * cm.D / NU
    print(f"Re {Re[0]:.1f}..{Re[-1]:.1f}: relative field error (W-norm) velocity mean {e_v.mean():.2e} max {e_v.max():.2e} | "
          f"vorticity mean {e_o.mean():.2e} max {e_o.max():.2e} | cd rel err max {np.abs(cds/cdt-1).max():.2e} | Lr abs err max {np.abs(lrs-lrt).max():.1e}")
    import json
    json.dump(dict(n=n, nu=NU, tilt=TILT, Re_min=float(Re[0]), Re_max=float(Re[-1]), n_train=int(ok.sum()), err_velocity_mean=float(e_v.mean()),
                   err_velocity_max=float(e_v.max()), err_vorticity_mean=float(e_o.mean()), err_vorticity_max=float(e_o.max()),
                   cd_rel_err_max=float(np.abs(cds / cdt - 1).max()), Lr_abs_err_max=float(np.abs(lrs - lrt).max())),
              open(os.path.join(OUT, "steady_sweep_summary.json"), "w"), indent=1)
    T = mtri.Triangulation(fe.P[:, 0], fe.P[:, 1], fe.tri)
    spt, sps = np.hypot(Vt[..., 0], Vt[..., 1]), np.hypot(Vs[..., 0], Vs[..., 1])
    om_lim = float(np.percentile(np.abs(Ot), 99.0)); sp_max = float(spt.max())
    fig = plt.figure(figsize=(13, 6.6)); gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.7], hspace=0.30, wspace=0.05, left=0.07, right=0.99, top=0.86, bottom=0.09)
    axs = [[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(2)]
    gb = gs[2, :].subgridspec(1, 2, wspace=0.22); ax_e, ax_c = fig.add_subplot(gb[0]), fig.add_subplot(gb[1])
    ax_e.semilogy(Re, e_o, color=O, label="vorticity"); ax_e.semilogy(Re, e_v, color=B, label="velocity")
    ax_e.set_xlabel("Re"); ax_e.set_ylabel("relative field error"); ax_e.legend(frameon=False, loc="upper left", ncol=2); ax_e.set_ylim(1e-5, 1e-1)
    ax_c.plot(Re, cdt, color=B, label="solver"); ax_c.plot(Re, cds, "--", color=O, label="surrogate"); ax_c.set_xlabel("Re"); ax_c.set_ylabel("C_D")
    ax_c.legend(frameon=False, loc="upper right")
    for a in (ax_e, ax_c):
        a.spines[["top", "right"]].set_visible(False)
    m1, m2 = ax_e.axvline(Re[0], color="#999999", lw=1), ax_c.axvline(Re[0], color="#999999", lw=1)
    sup = fig.suptitle("", x=0.04, ha="left", fontsize=11)

    def panel(ax, z, cmap, lo, hi, title):
        ax.clear(); ax.tricontourf(T, z, levels=np.linspace(lo, hi, 25), cmap=cmap, extend="both")
        ax.add_patch(Circle((G["cx"], G["cy"]), G["R"], fc="#d8d8d8", ec="#777777", lw=0.6, zorder=5))
        ax.set_aspect("equal"); ax.set_xlim(0, G["L"]); ax.set_ylim(0, G["H"]); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9.5, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)

    order = list(range(n)) + list(range(n - 2, 0, -1))     # ping-pong

    def draw(k):
        j = order[k]
        panel(axs[0][0], Ot[j][:, 0], DIV, -om_lim, om_lim, "solver (true field): vorticity"); panel(axs[0][1], Os[j][:, 0], DIV, -om_lim, om_lim, "surrogate (weighted POD + GP): vorticity")
        panel(axs[1][0], spt[j], SEQ, 0, sp_max, "solver: speed |u|"); panel(axs[1][1], sps[j], SEQ, 0, sp_max, "surrogate: speed |u|")
        m1.set_xdata([Re[j]] * 2); m2.set_xdata([Re[j]] * 2)
        sup.set_text(f"Steady regime, parameter sweep over held-out solver runs (tilt = {TILT:+.2f}, nu = {NU*1e3:.2f}e-3):   Re = {Re[j]:.1f}\n"
                     f"recirculation length: solver {lrt[j]:.3f} / surrogate {lrs[j]:.3f}      relative field error:  velocity {e_v[j]:.1e},  vorticity {e_o[j]:.1e}")

    path = os.path.join(OUT, "p7_steady_sweep_verification.gif")
    FuncAnimation(fig, draw, frames=len(order)).save(path, writer=PillowWriter(fps=8), dpi=80)
    print("wrote", path, f"{os.path.getsize(path)/1e6:.1f} MB,", len(order), "frames")


if __name__ == "__main__":
    main()

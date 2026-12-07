"""Verification animation: true solver time evolution vs the surrogate's prediction, side by side, at one held-out parameter point.

The surrogate predicts the *limit cycle* (K = 16 phase-locked fields u, v, omega; phase 0 = upward zero-crossing of the lift) and the
shedding period, both as functions of theta = (Ubar, nu, tilt). The only thing taken from the solver run is the unpredictable phase offset
(the instant of the first lift crossing in the animation window); the surrogate then runs at ITS OWN predicted frequency.

    python make_cycle_gif.py [Ubar nu tilt]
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
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

import cylinder_model as cm  # noqa: E402
from uqkit.core import Dataset  # noqa: E402
from uqkit.reduce import SpaceTimePOD  # noqa: E402
from uqkit.surrogate import FieldSurrogate, GaussianProcess  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
SEQ = LinearSegmentedColormap.from_list("seq", ["#f2f7fd", "#9cc4f0", "#257de0", "#0b2a52"])
DIV = LinearSegmentedColormap.from_list("div", ["#0b4a99", "#257de0", "#e9ecef", "#f47230", "#a83d0a"])
B, O, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
G = cm.DFG
OM_LIM = 45.0


def gp():
    return GaussianProcess(kernel="matern52")


def fourier_eval(cycle, phi, H=cm.H_CYCLE):
    """Trigonometric interpolation of a periodic sequence cycle[(K, ...)] at phases phi (any real numbers)."""
    K = cycle.shape[0]; F = np.fft.rfft(cycle, axis=0) / K
    out = np.zeros(cycle.shape[1:]) + F[0].real
    for h in range(1, H + 1):
        out = out + 2 * (F[h].real * np.cos(2 * np.pi * h * phi) - F[h].imag * np.sin(2 * np.pi * h * phi))
    return out


def cycle_q2(U, X, spec, rank, k=5, seed=0):
    """k-fold Q2 of the cycle FieldSurrogate against the 'predict the mean cycle' baseline."""
    perm = np.random.default_rng(seed).permutation(len(U)); folds = np.array_split(perm, k)
    P = np.empty_like(X); base = np.empty_like(X)
    for f in folds:
        tr = np.setdiff1d(perm, f)
        P[f] = FieldSurrogate(SpaceTimePOD("joint"), gp, rank=rank).fit(U[tr], X[tr], spec).predict_field(U[f]); base[f] = X[tr].mean(0)
    sse = spec.inner(P - X, P - X).sum(); sse0 = spec.inner(base - X, base - X).sum()
    return float(1 - sse / sse0)


def main():
    theta = np.array([float(x) for x in sys.argv[1:4]]) if len(sys.argv) >= 4 else np.array([0.93, 1.02e-3, 0.12])
    ds = Dataset.load(os.path.join(HERE, "runs", "unsteady"), mmap=False); ok = ds.valid()
    U, X, spec = ds.U[ok], np.asarray(ds.fields["cycle"])[ok], ds.field_specs["cycle"]
    iP = ds.scalar_names.index("period"); period_y = ds.scalars[ok, iP]
    print(f"training set: {ok.sum()} of {len(ds)} runs; cycle field shape {X.shape[1:]}")
    # --- rank selection by cross-validation, then fit on everything
    ranks = [4, 6, 8, 12, 16]; q2 = {r: cycle_q2(U, X, spec, r) for r in ranks}
    rank = max(q2, key=q2.get); print("cycle Q2 by rank:", {r: round(v, 5) for r, v in q2.items()}, "-> rank", rank)
    fs = FieldSurrogate(SpaceTimePOD("joint"), gp, rank=rank).fit(U, X, spec)
    gpp = GaussianProcess(kernel="matern52").fit(U, period_y)
    # --- held-out theta: surrogate prediction + one true solver run
    u_new = np.asarray(ds.space.to_unit(theta))[None, :]
    cyc_s = fs.predict_field(u_new)[0]; T_s = float(np.ravel(gpp.predict(u_new))[0])
    model = cm.CylinderModel("unsteady", T=10.0); fe = cm._fe("level0"); nv = fe.nv
    print("running the solver at the held-out theta", theta, "Re = %.1f" % (theta[0] * cm.D / theta[1]), flush=True)
    cache = os.path.join(HERE, "runs", "traj_%.3f_%.5f_%.3f.npz" % tuple(theta))
    if os.path.exists(cache):
        z = np.load(cache); tr = {k: z[k] for k in z.files}; tr["St"] = float(tr["St"]); tr["Re"] = float(tr["Re"])
    else:
        tr = model.trajectory(theta, stride=20); np.savez_compressed(cache, **tr)
    tz = tr["tz"]; T_true = float(np.diff(tz).mean())
    print(f"period: solver {T_true:.5f}  surrogate {T_s:.5f}  (error {100*(T_s/T_true-1):+.2f}%)")
    # --- frames: from the first lift crossing, 3 true periods, every 2nd stored snapshot
    sel = np.where((tr["t"] >= tz[0]) & (tr["t"] <= tz[0] + 3 * T_true))[0][::2]
    t = tr["t"][sel]; Ut = tr["U"][sel].astype(float); Ot = tr["om"][sel].astype(float)
    phi = (t - tz[0]) / T_s
    Fs = np.array([fourier_eval(cyc_s, p) for p in phi])                  # (n, nv, 3) surrogate
    Us, Os = Fs[..., :2], Fs[..., 2]
    W = fe.m1
    nrm = lambda a: np.sqrt((W[None, :, None] * a ** 2).sum(axis=(1, 2)))  # noqa: E731
    e_u = nrm(Us - Ut) / nrm(Ut); e_o = nrm((Os - Ot)[..., None]) / nrm(Ot[..., None])
    print(f"frame errors (relative, W-norm): velocity mean {e_u.mean():.3f} max {e_u.max():.3f} | vorticity mean {e_o.mean():.3f} max {e_o.max():.3f}")
    json.dump(dict(theta=theta.tolist(), Re=float(theta[0] * cm.D / theta[1]), rank=rank, cycle_q2_cv={str(k): v for k, v in q2.items()},
                   period_true=T_true, period_surrogate=T_s, St_true=tr["St"], err_velocity_mean=float(e_u.mean()), err_velocity_max=float(e_u.max()),
                   err_vorticity_mean=float(e_o.mean()), err_vorticity_max=float(e_o.max()), n_train=int(ok.sum())),
              open(os.path.join(OUT, "cycle_gif_summary.json"), "w"), indent=1)
    # --- render
    T = mtri.Triangulation(fe.P[:, 0], fe.P[:, 1], fe.tri)
    sp_t, sp_s = np.hypot(Ut[..., 0], Ut[..., 1]), np.hypot(Us[..., 0], Us[..., 1])
    vmax = float(sp_t.max())
    fig = plt.figure(figsize=(13, 6.1)); gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.62], hspace=0.28, wspace=0.05, left=0.03, right=0.99, top=0.9, bottom=0.08)
    axs = [[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(2)]; axe = fig.add_subplot(gs[2, :])
    axe.plot(t - t[0], e_o, color=O, label="vorticity"); axe.plot(t - t[0], e_u, color=B, label="velocity")
    axe.set_ylabel("relative error"); axe.set_xlabel("time since the first lift crossing"); axe.legend(frameon=False, loc="upper left", ncol=2)
    axe.spines[["top", "right"]].set_visible(False); axe.set_ylim(0, max(0.05, 1.15 * max(e_o.max(), e_u.max())))
    marker = axe.axvline(0, color="#999999", lw=1)
    sup = fig.suptitle("", x=0.03, ha="left", fontsize=11)

    def panel(ax, z, cmap, lo, hi):
        ax.clear(); ax.tricontourf(T, z, levels=np.linspace(lo, hi, 25), cmap=cmap, extend="both")
        ax.add_patch(Circle((G["cx"], G["cy"]), G["R"], fc="#d8d8d8", ec="#777777", lw=0.6, zorder=5))
        ax.set_aspect("equal"); ax.set_xlim(0, G["L"]); ax.set_ylim(0, G["H"]); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    def draw(j):
        panel(axs[0][0], Ot[j], DIV, -OM_LIM, OM_LIM); panel(axs[0][1], Os[j], DIV, -OM_LIM, OM_LIM)
        panel(axs[1][0], sp_t[j], SEQ, 0, vmax); panel(axs[1][1], sp_s[j], SEQ, 0, vmax)
        axs[0][0].set_title("solver (true time evolution): vorticity", fontsize=9.5, loc="left")
        axs[0][1].set_title("surrogate (GP + space–phase POD): vorticity", fontsize=9.5, loc="left")
        axs[1][0].set_title("solver: speed |u|", fontsize=9.5, loc="left"); axs[1][1].set_title("surrogate: speed |u|", fontsize=9.5, loc="left")
        marker.set_xdata([t[j] - t[0]] * 2)
        sup.set_text(f"Held-out point  Ubar={theta[0]:.2f}, nu={theta[1]*1e3:.3f}e-3, tilt={theta[2]:+.2f}  (Re = {theta[0]*cm.D/theta[1]:.0f});  "
                     f"t = {t[j]:.3f}   surrogate phase = {phi[j] % 1:.2f}   period error {100*(T_s/T_true-1):+.2f}%")

    path = os.path.join(OUT, "p6_cycle_verification.gif")
    FuncAnimation(fig, draw, frames=len(t)).save(path, writer=PillowWriter(fps=16), dpi=65)
    print("wrote", path, f"{os.path.getsize(path)/1e6:.1f} MB,", len(t), "frames")
    # static summary: 4 phases, solver vs surrogate
    sel4 = np.linspace(0, len(t) // 3 - 1, 4).astype(int)
    fig2, ax2 = plt.subplots(4, 2, figsize=(11, 6.4))
    for r, j in enumerate(sel4):
        for c, (z, nm) in enumerate(((Ot[j], "solver"), (Os[j], "surrogate"))):
            a = ax2[r, c]; a.tricontourf(T, z, levels=np.linspace(-OM_LIM, OM_LIM, 25), cmap=DIV, extend="both")
            a.add_patch(Circle((G["cx"], G["cy"]), G["R"], fc="#d8d8d8", ec="#777777", lw=0.6, zorder=5)); a.set_aspect("equal")
            a.set_xlim(0, G["L"]); a.set_ylim(0, G["H"]); a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
            a.set_title(f"{nm}: vorticity at phase {phi[j] % 1:.2f}", fontsize=9, loc="left")
    fig2.suptitle("Solver vs surrogate at a held-out parameter point (4 phases of the cycle)", x=0.02, ha="left", fontsize=11)
    fig2.tight_layout(rect=(0, 0, 1, 0.95)); fig2.savefig(os.path.join(OUT, "p6b_cycle_phases.png")); plt.close(fig2)


if __name__ == "__main__":
    main()

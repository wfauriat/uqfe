"""Figures from the microbenchmark + P2 mesh/MMS demo."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
serial = json.load(open(os.path.join(R, "serial.json")))
bench = json.load(open(os.path.join(R, "bench.json")))
B, O, A, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
                     "grid.linewidth": 0.8, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "figure.dpi": 140, "lines.linewidth": 2})

n = np.array([r["ndof_p2"] for r in serial])
g = lambda k: np.array([r[k] for r in serial])


def lab(ax, x, y, text, color, dx=1.08, dy=1.0, ha="left"):
    ax.text(x * dx, y * dy, text, color=INK, fontsize=9, va="center", ha=ha)
    # coloured marker beside text identity is carried by the line; text stays in ink


# ----------------------------------------------------------- Fig 1: cost anatomy
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
a = ax[0, 0]
a.loglog(n, g("fac_COLAMD"), "-o", color=B, ms=5, label="LU factorisation (once)")
a.loglog(n, g("t_asm"), "-o", color=A, ms=5, label="assembly K, M (once)")
a.loglog(n, g("step_lu"), "-o", color=O, ms=5, label="one time step (proxy)")
a.loglog(n, g("spmv"), "-o", color="#888888", ms=5, label="one mat-vec")
a.legend(frameon=False, loc="upper left", fontsize=9)
a.set_xlabel("P2 scalar dofs (velocity = 2 x this)"); a.set_ylabel("seconds")
a.set_title("A  Factorise once, then every step is cheap")

a = ax[0, 1]
mem_c = g("nnzlu_COLAMD") * 12 / 1e9; mem_m = g("nnzlu_MMD_AT_PLUS_A") * 12 / 1e9
a.loglog(n, mem_c, "-o", color=B, ms=5, label="COLAMD ordering (fast)")
a.loglog(n, mem_m, "-o", color=O, ms=5, label="MMD(A+A') ordering (half the memory, slower)")
a.axhline(16 / 14, color="#999999", ls="--", lw=1.2)
a.text(n[-1], 16 / 14 * 1.15, "1.1 GB = 16 GB / 14 workers", fontsize=8.5, color=INK, ha="right")
a.set_ylim(top=3)
a.legend(frameon=False, loc="center left", fontsize=9, bbox_to_anchor=(0.0, 0.62))
a.set_xlabel("P2 scalar dofs"); a.set_ylabel("LU factor memory (GB)")
a.set_title("B  Memory caps the per-worker mesh size")

a = ax[1, 0]
a.loglog(n, g("sol_p"), "-o", color=B, ms=5, label="direct: LU back-solve")
a.loglog(n, g("amg_solve"), "-o", color=O, ms=5, label="AMG-preconditioned CG, tol 1e-8")
a.legend(frameon=False, loc="upper left", fontsize=9)
a.set_xlabel("P2 scalar dofs (P1 pressure has ~1/4 of this)"); a.set_ylabel("seconds per pressure solve")
a.set_title("C  Pressure solve: direct beats AMG in 2D")

a = ax[1, 1]
for key, col, name in [("par20k", B, "20k triangles (0.2 GB/worker)"), ("par80k", O, "80k triangles (0.6 GB/worker)")]:
    d = bench[key]; p = np.array([r["p"] for r in d]); t = np.array([r["per_step"] for r in d])
    a.plot(p, 100 * t[0] / t, "-o", color=col, ms=6, label=name)
a.axhline(100, color="#999999", ls="--", lw=1)
a.set_ylim(60, 110); a.set_xticks([1, 2, 3, 4]); a.legend(frameon=False, loc="lower left", fontsize=9)
a.set_xlabel("independent worker processes (this container: 4 cores)"); a.set_ylabel("parallel efficiency (%)")
a.set_title("D  Independent samples scale well")
fig.suptitle("Micro-benchmark: IPCS-type step on P2/P1 triangle meshes, scipy SuperLU, single thread per worker", x=0.01, ha="left", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(os.path.join(R, "fig1_cost_anatomy.png")); plt.close(fig)

# ----------------------------------------------------------- Fig 2: budget heatmaps
nsteps = np.array([5e3, 1e4, 2e4, 4e4])
rows = [r for r in serial]
t_step = np.array([r["step_lu"] for r in rows])
fudge = 1.75    # real solver does more than the proxy (convection assembly, M-solve, forces, I/O)
minutes = fudge * t_step[:, None] * nsteps[None, :] / 60
runs24 = 14 * 0.9 * 24 * 60 / minutes
cm = LinearSegmentedColormap.from_list("seq", ["#eaf2fc", "#257de0", "#0b2a52"])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
for a, Z, ttl, fmt in [(ax[0], minutes, "Minutes per run (1 core)", "{:.1f}"),
                       (ax[1], runs24, "Runs in 24 h on 14 cores (90% eff.)", "{:,.0f}")]:
    a.grid(False)
    im = a.imshow(np.log10(Z), cmap=cm, aspect="auto", origin="lower")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = np.log10(Z[i, j]); a.text(j, i, fmt.format(Z[i, j]), ha="center", va="center", fontsize=9,
                                          color="white" if im.norm(v) > 0.55 else INK)
    a.set_xticks(range(len(nsteps))); a.set_xticklabels([f"{int(s/1000)}k" for s in nsteps])
    a.set_yticks(range(len(rows))); a.set_yticklabels([f"{r['nt']//1000 if r['nt']>=1000 else r['nt']}k tri  ({r['ndof_p2']*2//1000}k vel dofs)" for r in rows], fontsize=8.5)
    a.set_xlabel("time steps per run (T=10 needs ~12k at h_min = D/40)")
    a.set_title(ttl)
    for s in a.spines.values(): s.set_visible(False)
fig.suptitle(f"Projected cost of one unsteady cylinder run (proxy step x {fudge} for a realistic code; measured on 4 cores of this container, extrapolated)", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(R, "fig2_budget.png")); plt.close(fig)

# ----------------------------------------------------------- Fig 3: mesh + MMS convergence (brick-0 check)
from fe_mini import rect_mesh, P2Space
from mms_poisson import run
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1.5, 1]))
P, tri = rect_mesh(600)
a = ax[0]; a.grid(False)
a.triplot(P[:, 0], P[:, 1], tri, color=B, lw=0.7)
S = P2Space(P, tri)
a.plot(S.dof_xy[S.nv:, 0], S.dof_xy[S.nv:, 1], ".", color=O, ms=3)
a.set_aspect("equal"); a.set_title("P2 triangle mesh (vertices + orange edge-midpoint dofs)"); a.set_xticks([]); a.set_yticks([])
for s in a.spines.values(): s.set_visible(False)
a = ax[1]
res = [run(nt) for nt in [200, 800, 3200, 12800, 51200]]
h = np.array([r[0] for r in res]); e = np.array([r[1] for r in res])
a.loglog(h, e, "-o", color=B, ms=5)
a.loglog(h, e[0] * (h / h[0]) ** 3, "--", color="#999999", lw=1.2)
a.text(h[2], e[0] * (h[2] / h[0]) ** 3 * 2.2, "slope 3 (theory)", fontsize=9, color=INK)
a.text(h[2], e[2] * 0.25, "measured L2 error", fontsize=9, color=INK)
a.set_xlabel("h"); a.set_ylabel("L2 error"); a.set_title("P2 Poisson MMS: 3rd-order convergence")
fig.tight_layout(); fig.savefig(os.path.join(R, "fig3_mesh_mms.png")); plt.close(fig)
print("figures written to", R)

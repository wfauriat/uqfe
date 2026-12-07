"""Contour / history figures for the toy cylinder cases."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
B, O, GR, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f2f7fd", "#9cc4f0", "#257de0", "#0b2a52"])
DIV = LinearSegmentedColormap.from_list("div", ["#0b4a99", "#257de0", "#e9ecef", "#f47230", "#a83d0a"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "figure.dpi": 140, "lines.linewidth": 1.8})
G = dict(L=2.2, H=0.41, cx=0.2, cy=0.2, R=0.05)


def load(case, level="level0"):
    d = np.load(os.path.join(R, f"{case}_{level}.npz"))
    return {k: d[k] for k in d.files}


def field(ax, T, z, levels, cmap, title, cbar_label, extend="neither"):
    cf = ax.tricontourf(T, z, levels=levels, cmap=cmap, extend=extend)
    ax.tricontour(T, z, levels=levels[::2], colors="white", linewidths=0.25, alpha=0.5)
    ax.add_patch(Circle((G["cx"], G["cy"]), G["R"], fc="#d8d8d8", ec="#777777", lw=0.8, zorder=5))
    ax.set_aspect("equal"); ax.set_xlim(0, G["L"]); ax.set_ylim(0, G["H"])
    ax.set_title(title); ax.set_yticks([0, 0.2, 0.41]); ax.tick_params(length=2)
    for s in ax.spines.values(): s.set_visible(False)
    cb = plt.colorbar(cf, ax=ax, pad=0.012, fraction=0.03, aspect=10)
    cb.set_label(cbar_label, color=MUTED); cb.outline.set_visible(False)
    return cf


def streams(ax, T, u, v, density=1.8):
    xs = np.linspace(0.005, G["L"] - 0.005, 330); ys = np.linspace(0.003, G["H"] - 0.003, 62)
    X, Y = np.meshgrid(xs, ys)
    iu = mtri.LinearTriInterpolator(T, u)(X, Y); iv = mtri.LinearTriInterpolator(T, v)(X, Y)
    ax.streamplot(xs, ys, np.ma.filled(iu, 0), np.ma.filled(iv, 0), color="#ffffff", linewidth=0.55,
                  density=density, arrowsize=0.01, arrowstyle="-")


# ---------------------------------------------------------------- Fig: mesh
d = load("steady")
P, tri = d["P"], d["tri"]
T = mtri.Triangulation(P[:, 0], P[:, 1], tri)
fig = plt.figure(figsize=(11, 5.6))
ax1 = fig.add_axes([0.03, 0.62, 0.94, 0.33]); ax2 = fig.add_axes([0.03, 0.03, 0.46, 0.55]); ax3 = fig.add_axes([0.52, 0.03, 0.46, 0.55])
for ax in (ax1, ax2, ax3):
    ax.triplot(T, color=B, lw=0.35); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Circle((G["cx"], G["cy"]), G["R"], fc="#d8d8d8", ec="#777777", lw=0.8, zorder=5))
ax1.set_title(f"Channel mesh: {len(tri):,} triangles, {len(P):,} vertices", loc="left")
ax2.set_xlim(0.1, 0.5); ax2.set_ylim(0.08, 0.33); ax2.set_title("Zoom: cylinder and near wake")
ax3.set_xlim(0.12, 0.28); ax3.set_ylim(0.12, 0.28); ax3.set_title("Zoom: wall resolution (straight-chord cylinder)")
fig.savefig(os.path.join(R, "toy1_mesh.png")); plt.close(fig)

# ---------------------------------------------------------------- Fig: steady Re=20
snap = d["snaps"][-1]; u, v, p, om = snap
speed = np.hypot(u, v)
fig, axs = plt.subplots(3, 1, figsize=(11, 7.6))
field(axs[0], T, speed, np.linspace(0, 0.34, 18), SEQ, "Velocity magnitude with streamlines (Re = 20, steady)", "|u|", "max")
streams(axs[0], T, u, v)
lim = 6.0
field(axs[1], T, om, np.linspace(-lim, lim, 25), DIV, "Vorticity  dv/dx - du/dy  (clipped at +-6)", "omega", "both")
field(axs[2], T, p, np.linspace(-0.02, 0.14, 17), SEQ, "Pressure (zero at outflow)", "p", "both")
fig.tight_layout(); fig.savefig(os.path.join(R, "toy2_steady_re20.png")); plt.close(fig)

# ---------------------------------------------------------------- Fig: Re=100 snapshot
d2 = load("re100")
snaps, tsn = d2["snaps"], d2["tsn"]
k = len(tsn) - 1
u, v, p, om = snaps[k]
fig, axs = plt.subplots(3, 1, figsize=(11, 7.6))
field(axs[0], T, np.hypot(u, v), np.linspace(0, 2.0, 21), SEQ, f"Velocity magnitude, t = {tsn[k]:.2f}  (Re = 100)", "|u|", "max")
lim = 45
field(axs[1], T, om, np.linspace(-lim, lim, 25), DIV, "Vorticity: alternating vortex street (clipped at +-45)", "omega", "both")
field(axs[2], T, p, np.linspace(-1.2, 3.0, 22), SEQ, "Pressure", "p", "both")
fig.tight_layout(); fig.savefig(os.path.join(R, "toy3_vonkarman_re100.png")); plt.close(fig)

# ---------------------------------------------------------------- Fig: histories + validation
h = d2["hist"]; t, cd, cl, dp = h.T
m = t > 4.0
c = cl[m] - cl[m].mean(); tt = t[m]
idx = np.where((c[:-1] < 0) & (c[1:] >= 0))[0]
tz = tt[idx] - c[idx] * (tt[idx + 1] - tt[idx]) / (c[idx + 1] - c[idx])
Tper = np.diff(tz).mean(); St = 0.1 / Tper
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
a = axs[0]
a.plot(t, cd, color=B); a.axhspan(3.22, 3.24, color=O, alpha=0.25, lw=0)
a.text(0.2, 3.32, "DFG reference C_D,max 3.22-3.24 (from memory)", fontsize=8.5, color=INK)
a.set_ylim(2.3, 3.6); a.set_xlabel("t"); a.set_ylabel("C_D"); a.set_title("Drag coefficient")
a = axs[1]
a.plot(t, cl, color=B); a.axhspan(0.99, 1.01, color=O, alpha=0.25, lw=0); a.axhspan(-1.01, -0.99, color=O, alpha=0.25, lw=0)
a.text(0.2, 1.17, f"C_L,max {cl[m].max():.3f}  (ref 0.99-1.01)", fontsize=8.5, color=INK)
a.set_ylim(-1.35, 1.35); a.set_xlabel("t"); a.set_ylabel("C_L"); a.set_title("Lift: shedding starts at t ~ 2")
a = axs[2]
a.plot(t, dp, color=B); a.axhline(2.46, color=O, lw=1.2, ls="--")
a.text(0.2, 2.62, "ref  p(0.15,0.2) - p(0.25,0.2) = 2.46 (from memory)", fontsize=8.5, color=INK)
a.set_ylim(0, 3.0); a.set_xlabel("t"); a.set_ylabel("dp"); a.set_title("Pressure drop over the cylinder")
fig.suptitle(f"Re = 100 on {len(tri):,} triangles:  St = {St:.4f} (ref 0.295-0.305),  C_D in [{cd[m].min():.3f}, {cd[m].max():.3f}],  "
             f"C_L in [{cl[m].min():.3f}, {cl[m].max():.3f}]", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(R, "toy4_histories.png")); plt.close(fig)

# ---------------------------------------------------------------- GIF of vorticity
if "--gif" in sys.argv:
    from matplotlib.animation import FuncAnimation, PillowWriter
    sel = np.arange(len(tsn))[tsn >= 4.0][::2]
    fig, ax = plt.subplots(figsize=(10, 2.3)); fig.subplots_adjust(left=0.03, right=0.99, top=0.88, bottom=0.04)
    def draw(i):
        ax.clear(); ax.axis("off")
        ax.tricontourf(T, snaps[sel[i]][3], levels=np.linspace(-45, 45, 25), cmap=DIV, extend="both")
        ax.add_patch(Circle((G["cx"], G["cy"]), G["R"], fc="#d8d8d8", ec="#777777", lw=0.8, zorder=5))
        ax.set_aspect("equal"); ax.set_xlim(0, G["L"]); ax.set_ylim(0, G["H"])
        ax.set_title(f"vorticity, Re = 100, t = {tsn[sel[i]]:.2f}", fontsize=10, loc="left")
    FuncAnimation(fig, draw, frames=len(sel)).save(os.path.join(R, "toy5_vorticity.gif"), writer=PillowWriter(fps=15), dpi=70)
print(f"St={St:.4f}  cd[{cd[m].min():.4f},{cd[m].max():.4f}]  cl[{cl[m].min():.4f},{cl[m].max():.4f}]")

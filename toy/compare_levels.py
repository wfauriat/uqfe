"""Mesh-refinement check on the Re=100 case + contour of the fine run."""
import os, sys
import numpy as np
sys.argv = [sys.argv[0]]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.tri as mtri
import plot_cases as pc   # re-runs the level0 figures too (cheap)

def stats(level):
    d = pc.load("re100", level); h = d["hist"]; t, cd, cl, dp = h.T
    m = t > 4.5; c = cl[m] - cl[m].mean(); tt = t[m]
    idx = np.where((c[:-1] < 0) & (c[1:] >= 0))[0]
    tz = tt[idx] - c[idx] * (tt[idx+1] - tt[idx]) / (c[idx+1] - c[idx])
    St = 0.1 / np.diff(tz).mean()
    return dict(level=level, ntri=len(d["tri"]), nvel=2*(len(d["P"]) + 0), St=St, cd_max=cd[m].max(), cd_mean=cd[m].mean(),
                cl_max=cl[m].max(), cl_rms=np.sqrt(np.mean(cl[m]**2)), dp_mean=dp[m].mean(), wall=float(d["wall"]))
rows = [stats("level0"), stats("level1")]
for r in rows: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

d = pc.load("re100", "level1"); P, tri = d["P"], d["tri"]; T = mtri.Triangulation(P[:,0], P[:,1], tri)
u, v, p, om = d["snaps"][-1]; tsn = d["tsn"][-1]
fig, axs = plt.subplots(2, 1, figsize=(11, 5.2))
pc.field(axs[0], T, np.hypot(u, v), np.linspace(0, 2.0, 21), pc.SEQ, f"Level 1 ({len(tri):,} triangles): velocity magnitude, t = {tsn:.2f}", "|u|", "max")
pc.field(axs[1], T, om, np.linspace(-45, 45, 25), pc.DIV, "Level 1: vorticity (clipped at +-45) - the street survives to the outflow", "omega", "both")
fig.tight_layout(); fig.savefig(os.path.join(pc.R, "toy6_level1_re100.png")); plt.close(fig)

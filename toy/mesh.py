"""2D triangle mesher: force-equilibrium (DistMesh-style, Persson & Strang 2004) re-coded from scratch.

Domain: channel [0,L]x[0,H] minus a disc (cylinder). A size function h(x) drives the point density.
Prototype: topology changes with geometry parameters -> for UQ we will need a fixed-topology
template/morphing variant (see PLAN.md).
"""
import numpy as np
from scipy.spatial import Delaunay

DFG = dict(L=2.2, H=0.41, cx=0.2, cy=0.2, R=0.05)


def drect(p, L, H):
    dx = np.maximum(-p[:, 0], p[:, 0] - L)
    dy = np.maximum(-p[:, 1], p[:, 1] - H)
    return np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)


def sdf_channel(p, g):
    dcyl = np.hypot(p[:, 0] - g["cx"], p[:, 1] - g["cy"]) - g["R"]
    return np.maximum(drect(p, g["L"], g["H"]), -dcyl)


def size_fun(p, g, h_cyl=0.004, grow=0.25, h_wake=0.014, wake_grow=0.22, h_max=0.045, wake_len=1.7):
    dcyl = np.hypot(p[:, 0] - g["cx"], p[:, 1] - g["cy"]) - g["R"]
    h1 = h_cyl + grow * np.maximum(dcyl, 0)
    # distance to the wake segment (cylinder centre -> downstream)
    xs = np.clip(p[:, 0], g["cx"], g["cx"] + wake_len)
    dw = np.hypot(p[:, 0] - xs, p[:, 1] - g["cy"])
    h2 = h_wake + wake_grow * dw
    return np.minimum(np.minimum(h1, h2), h_max)


def distmesh(g=DFG, hfun=None, maxit=600, seed=1, verbose=True, **hkw):
    L, H = g["L"], g["H"]
    hf = (lambda p: size_fun(p, g, **hkw)) if hfun is None else hfun
    sdf = lambda p: sdf_channel(p, g)
    rng = np.random.default_rng(seed)
    h0 = hf(np.array([[g["cx"] + g["R"], g["cy"]]]))[0]
    geps, deps = 1e-3 * h0, np.sqrt(np.finfo(float).eps) * h0
    # initial hexagonal lattice, thinned with probability ~ 1/h^2
    h_lat = h0
    xs = np.arange(0, L + h_lat, h_lat)
    ys = np.arange(0, H + h_lat * np.sqrt(3) / 2, h_lat * np.sqrt(3) / 2)
    X, Y = np.meshgrid(xs, ys)
    X[1::2] += h_lat / 2
    p = np.column_stack([X.ravel(), Y.ravel()])
    p = p[sdf(p) < geps]
    r0 = 1.0 / hf(p) ** 2
    p = p[rng.uniform(size=len(p)) < r0 / r0.max()]
    pfix = np.array([[0, 0], [L, 0], [0, H], [L, H]], float)
    p = np.vstack([pfix, p]); nfix = len(pfix)
    pold = np.full_like(p, np.inf)
    for it in range(maxit):
        if np.max(np.hypot(*(p - pold).T)) > 0.1 * h0:
            pold = p.copy()
            tri = Delaunay(p).simplices
            pm = p[tri].mean(axis=1)
            tri = tri[sdf(pm) < -geps]
            bars = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
            bars = np.unique(bars, axis=0)
        bv = p[bars[:, 0]] - p[bars[:, 1]]
        Lb = np.hypot(bv[:, 0], bv[:, 1])
        hb = hf(0.5 * (p[bars[:, 0]] + p[bars[:, 1]]))
        L0 = 1.2 * hb * np.sqrt((Lb ** 2).sum() / (hb ** 2).sum())
        F = np.maximum(L0 - Lb, 0)
        Fv = (F / Lb)[:, None] * bv
        Ft = np.zeros_like(p)
        for c in range(2):
            Ft[:, c] = (np.bincount(bars[:, 0], Fv[:, c], len(p)) - np.bincount(bars[:, 1], Fv[:, c], len(p)))
        Ft[:nfix] = 0
        p = p + 0.2 * Ft
        d = sdf(p); out = d > 0
        if out.any():
            q = p[out]
            gx = (sdf(q + [deps, 0]) - d[out]) / deps
            gy = (sdf(q + [0, deps]) - d[out]) / deps
            p[out] -= d[out, None] * np.column_stack([gx, gy]) / (gx ** 2 + gy ** 2)[:, None]
        mv = np.max(np.hypot(*(0.2 * Ft[d < -geps]).T) / h0) if (d < -geps).any() else 0
        if verbose and it % 100 == 0:
            print(f"  distmesh it={it:4d} npts={len(p)} max move/h0={mv:.4f}", flush=True)
        if mv < 2e-3:
            break
    # final: exact snapping onto boundaries, final triangulation
    hp = hf(p)
    for c, val in ((0, 0.0), (0, L), (1, 0.0), (1, H)):
        m = np.abs(p[:, c] - val) < 0.3 * hp
        p[m, c] = val
    r = np.hypot(p[:, 0] - g["cx"], p[:, 1] - g["cy"])
    m = np.abs(r - g["R"]) < 0.3 * hp
    p[m] = np.array([g["cx"], g["cy"]]) + (p[m] - [g["cx"], g["cy"]]) * (g["R"] / r[m])[:, None]
    tri = Delaunay(p).simplices
    pm = p[tri].mean(axis=1)
    tri = tri[sdf(pm) < -geps]
    a, b, c = (p[tri[:, i]] for i in range(3))
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tri = np.where((area2 < 0)[:, None], tri[:, [0, 2, 1]], tri)
    # drop unused points
    used = np.unique(tri)
    remap = -np.ones(len(p), int); remap[used] = np.arange(len(used))
    return p[used], remap[tri]


def quality(P, tri):
    a, b, c = (P[tri[:, i]] for i in range(3))
    def ang(u, v, w):
        e1, e2 = v - u, w - u
        return np.degrees(np.arccos(np.clip((e1 * e2).sum(1) / np.linalg.norm(e1, axis=1) / np.linalg.norm(e2, axis=1), -1, 1)))
    A = np.column_stack([ang(a, b, c), ang(b, c, a), ang(c, a, b)])
    return A.min(axis=1)


if __name__ == "__main__":
    import time
    t0 = time.time()
    P, tri = distmesh()
    mq = quality(P, tri)
    print(f"{len(P)} vertices, {len(tri)} triangles, {time.time()-t0:.1f}s; min angle {mq.min():.1f} deg, "
          f"5th pct {np.percentile(mq,5):.1f}, median {np.median(mq):.1f}")

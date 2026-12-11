"""Force-equilibrium triangle mesher (DistMesh-style, Persson & Strang 2004), re-coded from scratch.

Re-packaged from ``toy/mesh.py``: with ``extra_fixed=None`` the generated mesh is identical to the toy's.
``extra_fixed`` adds boundary points that must be mesh vertices (e.g. pressure probes on the cylinder).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay

from ufe.mesh.core import MeshError

__all__ = ["distmesh", "distmesh_channel", "drect", "sdf_channel", "size_channel", "min_angles"]


def drect(p: np.ndarray, L: float, H: float, x0: float = 0.0, y0: float = 0.0) -> np.ndarray:
    """Signed distance to the axis-aligned rectangle ``[x0, x0 + L] x [y0, y0 + H]`` (negative inside)."""
    dx = np.maximum(x0 - p[:, 0], p[:, 0] - (x0 + L))
    dy = np.maximum(y0 - p[:, 1], p[:, 1] - (y0 + H))
    return np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)


_drect = drect


def sdf_channel(p, g):
    """Signed distance to the channel ``[0, L] x [0, H]`` minus the disc ``(cx, cy, R)``."""
    dcyl = np.hypot(p[:, 0] - g["cx"], p[:, 1] - g["cy"]) - g["R"]
    return np.maximum(_drect(p, g["L"], g["H"]), -dcyl)


def size_channel(p, g, h_cyl=0.004, grow=0.25, h_wake=0.014, wake_grow=0.22, h_max=0.045, wake_len=1.7):
    """Target edge length: fine at the cylinder, growing away from it, refined wake corridor, capped."""
    dcyl = np.hypot(p[:, 0] - g["cx"], p[:, 1] - g["cy"]) - g["R"]
    h1 = h_cyl + grow * np.maximum(dcyl, 0)
    xs = np.clip(p[:, 0], g["cx"], g["cx"] + wake_len)
    dw = np.hypot(p[:, 0] - xs, p[:, 1] - g["cy"])
    h2 = h_wake + wake_grow * dw
    return np.minimum(np.minimum(h1, h2), h_max)


def min_angles(P, tri):
    """Smallest interior angle of each triangle, in degrees."""
    a, b, c = (P[tri[:, i]] for i in range(3))

    def ang(u, v, w):
        e1, e2 = v - u, w - u
        cs = (e1 * e2).sum(1) / np.linalg.norm(e1, axis=1) / np.linalg.norm(e2, axis=1)
        return np.degrees(np.arccos(np.clip(cs, -1, 1)))

    return np.column_stack([ang(a, b, c), ang(b, c, a), ang(c, a, b)]).min(axis=1)


def distmesh(
    sdf,
    hf,
    bbox: tuple[float, float, float, float],
    pfix: np.ndarray,
    *,
    h0: float,
    snap_fn=None,
    extra_fixed=None,
    maxit: int = 600,
    seed: int = 1,
    min_angle: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generic 2D DistMesh triangulation for any signed distance ``sdf(p)`` and size function ``hf(p)``.

    ``bbox = (xmin, ymin, xmax, ymax)``; ``pfix (k, 2)`` are mandatory fixed boundary vertices (e.g. corners, LE/TE).
    ``snap_fn(p, hp) -> p`` optionally snaps near-boundary vertices onto exact analytic curves after convergence.
    Returns counter-clockwise ``(points, cells)``.
    """
    xmin, ymin, xmax, ymax = (float(v) for v in bbox)
    rng = np.random.default_rng(seed)
    geps, deps = 1e-3 * h0, np.sqrt(np.finfo(float).eps) * h0
    xs = np.arange(xmin, xmax + h0, h0)
    ys = np.arange(ymin, ymax + h0 * np.sqrt(3) / 2, h0 * np.sqrt(3) / 2)
    X, Y = np.meshgrid(xs, ys)
    X[1::2] += h0 / 2
    p = np.column_stack([X.ravel(), Y.ravel()])
    p = p[sdf(p) < geps]
    r0 = 1.0 / hf(p) ** 2
    p = p[rng.uniform(size=len(p)) < r0 / r0.max()]
    pfix = np.asarray(pfix, float).reshape(-1, 2)
    if extra_fixed is not None and len(extra_fixed):
        ef = np.asarray(extra_fixed, float).reshape(-1, 2)
        if np.any(np.abs(sdf(ef)) > 1e-12):
            raise MeshError("extra fixed points must lie on the boundary")
        hfx = hf(ef)
        keep = np.ones(len(p), bool)
        for q, hq in zip(ef, hfx, strict=True):          # drop lattice points too close to a fixed point
            keep &= np.hypot(*(p - q).T) > 0.5 * hq
        p = p[keep]
        pfix = np.vstack([pfix, ef])
    elif len(pfix):
        hfx = hf(pfix)
        keep = np.ones(len(p), bool)
        for q, hq in zip(pfix, hfx, strict=True):
            keep &= np.hypot(*(p - q).T) > 0.5 * hq
        p = p[keep]
    p = np.vstack([pfix, p])
    nfix = len(pfix)
    pold = np.full_like(p, np.inf)
    for _ in range(maxit):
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
            Ft[:, c] = np.bincount(bars[:, 0], Fv[:, c], len(p)) - np.bincount(bars[:, 1], Fv[:, c], len(p))
        Ft[:nfix] = 0
        p = p + 0.2 * Ft
        d = sdf(p)
        out = d > 0
        if out.any():
            q = p[out]
            gx = (sdf(q + [deps, 0]) - d[out]) / deps
            gy = (sdf(q + [0, deps]) - d[out]) / deps
            g2 = gx ** 2 + gy ** 2
            safe = g2 > 1e-30
            step = d[out, None] * np.column_stack([gx, gy]) / np.where(safe, g2, 1.0)[:, None]
            p[out] -= np.where(safe[:, None], step, 0.0)
        inner = d < -geps
        mv = np.max(np.hypot(*(0.2 * Ft[inner]).T) / h0) if inner.any() else 0
        if mv < 2e-3:
            break
    if snap_fn is not None:
        p = snap_fn(p, hf(p))
    tri = Delaunay(p).simplices
    pm = p[tri].mean(axis=1)
    tri = tri[sdf(pm) < -geps]
    a, b, c = (p[tri[:, i]] for i in range(3))
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tri = np.where((area2 < 0)[:, None], tri[:, [0, 2, 1]], tri)
    used = np.unique(tri)
    remap = -np.ones(len(p), int)
    remap[used] = np.arange(len(used))
    P, T = p[used], remap[tri]
    if min_angle and min_angles(P, T).min() < min_angle:
        raise MeshError(f"mesh quality: min angle {min_angles(P, T).min():.1f} deg < {min_angle}")
    return P, T


def distmesh_channel(g, maxit=600, seed=1, extra_fixed=None, min_angle=10.0, **hkw):
    """Mesh of the cylinder channel ``g = dict(L, H, cx, cy, R)``; returns ``(points, cells)`` (CCW)."""
    L, H = g["L"], g["H"]

    def hf(p):
        return size_channel(p, g, **hkw)

    def sdf(p):
        return sdf_channel(p, g)

    rng = np.random.default_rng(seed)
    h0 = hf(np.array([[g["cx"] + g["R"], g["cy"]]]))[0]
    geps, deps = 1e-3 * h0, np.sqrt(np.finfo(float).eps) * h0
    xs = np.arange(0, L + h0, h0)
    ys = np.arange(0, H + h0 * np.sqrt(3) / 2, h0 * np.sqrt(3) / 2)
    X, Y = np.meshgrid(xs, ys)
    X[1::2] += h0 / 2
    p = np.column_stack([X.ravel(), Y.ravel()])
    p = p[sdf(p) < geps]
    r0 = 1.0 / hf(p) ** 2
    p = p[rng.uniform(size=len(p)) < r0 / r0.max()]
    pfix = np.array([[0, 0], [L, 0], [0, H], [L, H]], float)
    if extra_fixed is not None and len(extra_fixed):
        ef = np.asarray(extra_fixed, float).reshape(-1, 2)
        if np.any(np.abs(sdf(ef)) > 1e-12):
            raise MeshError("extra fixed points must lie on the boundary")
        hfx = hf(ef)
        keep = np.ones(len(p), bool)
        for q, hq in zip(ef, hfx, strict=True):          # drop lattice points too close to a fixed point
            keep &= np.hypot(*(p - q).T) > 0.5 * hq
        p = p[keep]
        pfix = np.vstack([pfix, ef])
    p = np.vstack([pfix, p])
    nfix = len(pfix)
    pold = np.full_like(p, np.inf)
    for _ in range(maxit):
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
            Ft[:, c] = np.bincount(bars[:, 0], Fv[:, c], len(p)) - np.bincount(bars[:, 1], Fv[:, c], len(p))
        Ft[:nfix] = 0
        p = p + 0.2 * Ft
        d = sdf(p)
        out = d > 0
        if out.any():
            q = p[out]
            gx = (sdf(q + [deps, 0]) - d[out]) / deps
            gy = (sdf(q + [0, deps]) - d[out]) / deps
            p[out] -= d[out, None] * np.column_stack([gx, gy]) / (gx ** 2 + gy ** 2)[:, None]
        inner = d < -geps
        mv = np.max(np.hypot(*(0.2 * Ft[inner]).T) / h0) if inner.any() else 0
        if mv < 2e-3:
            break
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
    used = np.unique(tri)
    remap = -np.ones(len(p), int)
    remap[used] = np.arange(len(used))
    P, T = p[used], remap[tri]
    if min_angle and min_angles(P, T).min() < min_angle:
        raise MeshError(f"mesh quality: min angle {min_angles(P, T).min():.1f} deg < {min_angle}")
    return P, T

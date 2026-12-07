"""Small structured meshes for verification: rectangles (optionally jittered) and disks / annuli."""

from __future__ import annotations

import numpy as np

from ufe.mesh.core import Circle, Mesh

__all__ = ["rectangle", "annulus"]


def rectangle(nx, ny, x0=0.0, x1=1.0, y0=0.0, y1=1.0, jitter=0.0, seed=0, diagonal="alternate") -> Mesh:
    """``nx x ny`` cells split in two triangles; tags ``left, right, bottom, top``; interior vertices jittered by
    ``jitter`` cell sizes (uniform), which keeps the mesh valid for ``jitter < 0.25``."""
    x, y = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    P = np.column_stack([X.ravel(), Y.ravel()])
    if jitter:
        rng = np.random.default_rng(seed)
        inner = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)
        h = np.array([(x1 - x0) / nx, (y1 - y0) / ny])
        P[inner] += jitter * h * rng.uniform(-1, 1, (int(inner.sum()), 2))
    idx = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    cells = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            if diagonal == "alternate" and (i + j) % 2:
                cells += [(a, b, d), (b, c, d)]
            else:
                cells += [(a, b, c), (a, c, d)]
    tol = 1e-12 * max(x1 - x0, y1 - y0)

    def tagger(a, b):
        m = 0.5 * (a + b)
        t = np.full(len(m), "", dtype=object)
        t[np.abs(m[:, 0] - x0) < tol] = "left"
        t[np.abs(m[:, 0] - x1) < tol] = "right"
        t[np.abs(m[:, 1] - y0) < tol] = "bottom"
        t[np.abs(m[:, 1] - y1) < tol] = "top"
        return t.astype(str)

    return Mesh.from_triangulation(P, np.array(cells), tagger)


def annulus(n_r, n_theta, r0=0.5, r1=1.0, cx=0.0, cy=0.0, perturb=0.0, seed=0) -> Mesh:
    """Structured annulus ``r0 <= r <= r1`` (``n_r`` radial layers, ``n_theta`` sectors); tags ``inner, outer`` with
    exact circle curves; boundary vertices lie exactly on the circles (straight chords between them)."""
    r = np.linspace(r0, r1, n_r + 1)
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    R, TH = np.meshgrid(r, th, indexing="ij")
    if perturb:
        rng = np.random.default_rng(seed)
        dr, dth = (r1 - r0) / n_r, 2 * np.pi / n_theta
        R[1:-1] += perturb * dr * rng.uniform(-1, 1, R[1:-1].shape)
        TH += perturb * dth * rng.uniform(-1, 1, TH.shape)
    P = np.column_stack([cx + (R * np.cos(TH)).ravel(), cy + (R * np.sin(TH)).ravel()])
    idx = np.arange((n_r + 1) * n_theta).reshape(n_r + 1, n_theta)
    cells = []
    for i in range(n_r):
        for j in range(n_theta):
            a, b = idx[i, j], idx[i + 1, j]
            c, d = idx[i + 1, (j + 1) % n_theta], idx[i, (j + 1) % n_theta]
            cells += [(a, b, c), (a, c, d)] if (i + j) % 2 else [(a, b, d), (b, c, d)]
    inner, outer = Circle(cx, cy, r0), Circle(cx, cy, r1)

    def tagger(a, b):
        rr = np.hypot(0.5 * (a + b)[:, 0] - cx, 0.5 * (a + b)[:, 1] - cy)
        return np.where(rr < 0.5 * (r0 + r1), "inner", "outer")

    return Mesh.from_triangulation(P, np.array(cells), tagger, {"inner": inner, "outer": outer})

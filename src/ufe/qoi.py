"""Quantities of interest: point evaluation (inverse isoparametric map), Strouhal number, force coefficients."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ufe.fem.elements import lagrange
from ufe.fem.space import Space

__all__ = ["point_matrix", "locate", "strouhal", "force_coefficients", "periodic_qois"]


def _cell_nodes(space: Space, c: int) -> np.ndarray:
    m, g = space.mesh, space.geometry
    V = m.points[m.cells[c]]
    if c in set(g.curved_cells.tolist()):
        return np.vstack([V, g.edge_nodes[m.cell_edges[c]]])
    return V


def _inverse_map(X: np.ndarray, x: np.ndarray, tol: float = 1e-13, maxit: int = 30) -> np.ndarray:
    """Reference coordinates ``xi`` with ``F(xi) = x`` for a cell with geometry nodes ``X`` (3 or 6 nodes)."""
    a, b, c = X[0], X[1], X[2]
    J = np.column_stack([b - a, c - a])
    xi = np.linalg.solve(J, x - a)
    if len(X) == 3:
        return xi
    for _ in range(maxit):
        L = np.array([[1 - xi[0] - xi[1], xi[0], xi[1]]])
        phi, d = lagrange(2, L)
        r = phi[0] @ X - x
        J = X.T @ d[0]
        dxi = np.linalg.solve(J, r)
        xi = xi - dxi
        if np.max(np.abs(dxi)) < tol:
            break
    return xi


def locate(space: Space, x: np.ndarray, tol: float = 1e-9) -> tuple[int, np.ndarray]:
    """``(cell, barycentric L (3,))`` of the physical point ``x`` (curved cells handled by Newton)."""
    m = space.mesh
    x = np.asarray(x, float)
    V = m.points[m.cells]
    h = m.h_cells()
    lo, hi = V.min(axis=1) - 0.3 * h[:, None], V.max(axis=1) + 0.3 * h[:, None]
    cand = np.where(np.all((x >= lo) & (x <= hi), axis=1))[0]
    best = None
    for c in cand:
        xi = _inverse_map(_cell_nodes(space, c), x)
        L = np.array([1 - xi[0] - xi[1], xi[0], xi[1]])
        if L.min() >= -tol:
            return int(c), L
        if best is None or L.min() > best[2]:
            best = (int(c), L, L.min())
    raise ValueError(f"point {x.tolist()} is outside the mesh (closest candidate min(L) = "
                     f"{best[2] if best else float('nan'):.2e})")


def point_matrix(space: Space, points) -> sp.csr_matrix:
    """Sparse ``(npts, ndof)`` matrix ``E`` with ``E @ u_h = u_h(points)``."""
    rows, cols, vals = [], [], []
    for i, x in enumerate(np.atleast_2d(points)):
        c, L = locate(space, x)
        phi, _ = lagrange(space.k, L[None, :])
        rows += [i] * space.nloc
        cols += space.cell_dofs[c].tolist()
        vals += phi[0].tolist()
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(np.atleast_2d(points)), space.ndof))


def strouhal(t: np.ndarray, cl: np.ndarray, D: float, Ubar: float, t_min: float = 0.0) -> float:
    """``St = D / (Ubar * mean period)`` from the upward zero crossings of the mean-removed lift (NaN if < 3)."""
    m = t >= t_min
    t, c = t[m], cl[m] - cl[m].mean()
    i = np.where((c[:-1] < 0) & (c[1:] >= 0))[0]
    if len(i) < 3:
        return float("nan")
    tz = t[i] - c[i] * (t[i + 1] - t[i]) / (c[i + 1] - c[i])
    return float(D / (Ubar * np.diff(tz).mean()))


def force_coefficients(F: np.ndarray, Ubar: float, D: float) -> np.ndarray:
    """``(C_D, C_L) = 2 F / (Ubar^2 D)`` (density 1)."""
    return 2.0 * np.asarray(F) / (Ubar ** 2 * D)


def _peaks(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Local maxima of a sampled signal, refined by a parabola through the three samples around each."""
    i = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]))[0] + 1
    a, b, c = y[i - 1], y[i], y[i + 1]
    den = a - 2 * b + c
    s = np.where(den != 0, 0.5 * (a - c) / np.where(den != 0, den, 1), 0.0)
    dt = t[i + 1] - t[i]
    return t[i] + s * dt, b - 0.25 * (a - c) * s


def periodic_qois(t, cd, cl, dp, D: float, Ubar: float, t_min: float) -> dict[str, float]:
    """DFG 2D-2 quantities over ``t >= t_min``: St (lift zero crossings), max/min of C_D and C_L (parabolic
    refinement), and Δp at ``t0 + 1/(2f)`` where ``t0`` is the last lift maximum with that time inside the record
    (Schäfer & Turek 1996 definition); also the window means."""
    t, cd, cl, dp = (np.asarray(a, float) for a in (t, cd, cl, dp))
    m = t >= t_min
    t, cd, cl, dp = t[m], cd[m], cl[m], dp[m]
    St = strouhal(t, cl, D, Ubar)
    out = dict(St=St, cd_mean=float(cd.mean()), cl_mean=float(cl.mean()), dp_mean=float(dp.mean()))
    tc, vc = _peaks(t, cl)
    td, vd = _peaks(t, cd)
    if len(vc) == 0 or len(vd) == 0 or not np.isfinite(St):
        return out
    f = St * Ubar / D
    out.update(cl_max=float(vc.max()), cd_max=float(vd.max()), cl_min=float(-_peaks(t, -cl)[1].max()),
               cd_min=float(-_peaks(t, -cd)[1].max()))
    ok = tc + 0.5 / f <= t[-1]
    if ok.any():
        t0 = tc[ok][-1]
        out.update(t0=float(t0), dp_half=float(np.interp(t0 + 0.5 / f, t, dp)))
    return out

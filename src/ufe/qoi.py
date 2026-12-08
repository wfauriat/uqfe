"""Quantities of interest: point evaluation (inverse isoparametric map), Strouhal number, force coefficients,
phase-invariant unsteady statistics, phase-locked Fourier limit-cycle extraction, and field-grid metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from ufe.fem.elements import lagrange
from ufe.fem.space import Space

__all__ = [
    "FieldGrid", "field_grid", "point_matrix", "locate", "lift_crossings", "strouhal",
    "force_coefficients", "periodic_qois", "unsteady_qois", "PhaseCycleFit",
    "fit_phase_cycle", "evaluate_phase_cycle", "OnlineFieldStats",
]


@dataclass(frozen=True)
class FieldGrid:
    """Solver-side descriptor of a field's template node set and L2 inner product (no ``uqkit`` dependency).

    ``weights`` is either a symmetric sparse SPD mass matrix (``consistent``) or a positive 1D vector of lumped
    weights (``lumped``).
    """

    n_nodes: int
    coords: np.ndarray
    weights: Any
    mesh_id: str
    space: str = "p1"
    mass: str = "consistent"


def field_grid(ops, space: str = "p1", mass: str = "consistent") -> FieldGrid:
    """Build a :class:`FieldGrid` from :class:`~ufe.physics.ns.TaylorHoodOperators`."""
    if space not in ("p1", "p2"):
        raise ValueError(f"unknown space {space!r} (expected 'p1' or 'p2')")
    if mass not in ("consistent", "lumped"):
        raise ValueError(f"unknown mass {mass!r} (expected 'consistent' or 'lumped')")
    if space == "p1":
        n_nodes, coords = ops.nv, ops.mesh.points.copy()
        weights = ops.M1 if mass == "consistent" else ops.m1.copy()
    else:
        n_nodes, coords = ops.nd, ops.V.dof_coords.copy()
        weights = ops.M2 if mass == "consistent" else ops.hrz_lumped_mass()
    return FieldGrid(n_nodes=n_nodes, coords=coords, weights=weights, mesh_id=ops.mesh.mesh_id,
                     space=space, mass=mass)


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
    dxi = np.zeros(2)
    for _ in range(maxit):
        L = np.array([[1 - xi[0] - xi[1], xi[0], xi[1]]])
        phi, d = lagrange(2, L)
        r = phi[0] @ X - x
        J = X.T @ d[0]
        try:
            dxi = np.linalg.solve(J, r)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(f"inverse isoparametric map singular Jacobian at xi={xi.tolist()}") from exc
        xi = xi - dxi
        if not np.all(np.isfinite(xi)):
            raise RuntimeError("inverse isoparametric map diverged to non-finite coordinates")
        if np.max(np.abs(dxi)) < tol:
            return xi
    raise RuntimeError(
        f"inverse isoparametric map did not converge in {maxit} iterations "
        f"(max|dxi|={float(np.max(np.abs(dxi))):.2e})"
    )


def locate(space: Space, x: np.ndarray, tol: float = 1e-9) -> tuple[int, np.ndarray]:
    """``(cell, barycentric L (3,))`` of the physical point ``x`` (curved cells handled by Newton)."""
    m = space.mesh
    x = np.asarray(x, float)
    V = m.points[m.cells]
    h = m.h_cells()
    lo, hi = V.min(axis=1) - 0.3 * h[:, None], V.max(axis=1) + 0.3 * h[:, None]
    cand = np.where(np.all((x >= lo) & (x <= hi), axis=1))[0]
    best = None
    n_failed = 0
    for c in cand:
        try:
            xi = _inverse_map(_cell_nodes(space, c), x)
        except RuntimeError:
            n_failed += 1
            continue
        L = np.array([1 - xi[0] - xi[1], xi[0], xi[1]])
        if L.min() >= -tol:
            return int(c), L
        if best is None or L.min() > best[2]:
            best = (int(c), L, L.min())
    if best is None and n_failed > 0:
        raise RuntimeError(
            f"inverse isoparametric map failed to converge on all {n_failed} candidate cells for {x.tolist()}"
        )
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


def _interp_at(t: np.ndarray, y: np.ndarray, t_val: float) -> np.ndarray:
    """Linear interpolation of ``y`` (shape ``(n, ...)``) along sorted 1-D axis ``t`` at scalar ``t_val``."""
    k = int(np.searchsorted(t, t_val, side="right")) - 1
    k = max(0, min(k, len(t) - 2))
    dt = t[k + 1] - t[k]
    alpha = (t_val - t[k]) / dt if dt > 0 else 0.0
    return (1.0 - alpha) * y[k] + alpha * y[k + 1]


def _window_stats(t: np.ndarray, y: np.ndarray, t0: float | None = None,
                  t1: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Trapezoidal time-average and fluctuation RMS of ``y`` (shape ``(n, ...)``) on ``[t0, t1]``."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if len(t) == 0:
        raise ValueError("empty time series")
    if len(t) == 1:
        return y[0].copy(), np.zeros_like(y[0])
    a = float(t[0]) if t0 is None else max(float(t0), float(t[0]))
    b = float(t[-1]) if t1 is None else min(float(t1), float(t[-1]))
    if b <= a:
        v = _interp_at(t, y, a)
        return v, np.zeros_like(v)
    interior = (t > a) & (t < b)
    ts = np.concatenate([[a], t[interior], [b]])
    ys = np.concatenate([_interp_at(t, y, a)[None], y[interior], _interp_at(t, y, b)[None]], axis=0)
    dt = np.diff(ts)
    span = b - a
    w_shape = (-1,) + (1,) * (ys.ndim - 1)
    dt_w = dt.reshape(w_shape)
    mean = np.sum(0.5 * (ys[:-1] + ys[1:]) * dt_w, axis=0) / span
    dy = ys - mean[None]
    var = np.sum(0.5 * (dy[:-1] ** 2 + dy[1:] ** 2) * dt_w, axis=0) / span
    return mean, np.sqrt(np.maximum(var, 0.0))


def _upward_crossings(t: np.ndarray, c: np.ndarray) -> np.ndarray:
    i = np.where((c[:-1] < 0) & (c[1:] >= 0))[0]
    if len(i) == 0:
        return np.zeros(0, dtype=float)
    return t[i] - c[i] * (t[i + 1] - t[i]) / (c[i + 1] - c[i])


def lift_crossings(t: np.ndarray, cl: np.ndarray, t_min: float = 0.0, refine: bool = True) -> np.ndarray:
    """Upward zero-crossing times of the mean-removed lift over ``t >= t_min`` (phase-0 convention).

    With ``refine=True`` (default), a second pass replaces the raw window mean by the trapezoidal mean over the
    complete integer cycles ``[tz[0], tz[-1]]`` from pass 1, eliminating fractional-period bias in the phase anchor.
    """
    t, cl = np.asarray(t, float), np.asarray(cl, float)
    m = t >= t_min
    t, cl = t[m], cl[m]
    if len(t) < 2:
        return np.zeros(0, dtype=float)
    tz = _upward_crossings(t, cl - cl.mean())
    if refine and len(tz) >= 2:
        mu, _ = _window_stats(t, cl, tz[0], tz[-1])
        tz = _upward_crossings(t, cl - float(mu))
    return tz


def strouhal(t: np.ndarray, cl: np.ndarray, D: float, Ubar: float, t_min: float = 0.0) -> float:
    """``St = D / (Ubar * mean period)`` from the upward zero crossings of the mean-removed lift (NaN if < 3)."""
    tz = lift_crossings(t, cl, t_min=t_min, refine=True)
    if len(tz) < 3:
        return float("nan")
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


def unsteady_qois(t, cd, cl, dp, D: float, Ubar: float, t_min: float = 0.0) -> dict[str, float]:
    """Phase-invariant scalar QoIs over ``t >= t_min``.

    When at least 3 upward lift zero-crossings exist, means and fluctuation RMS values are integrated over the
    complete integer cycles ``[tz[0], tz[-1]]`` (eliminating fractional-period leakage).  Also reports ``period``,
    ``period_std``, ``n_periods``, ``St``, parabolic peak ``max``/``min``/``amp``, ``dp_half``, and the stationarity
    ratio ``cl_growth = amp(last quarter) / amp(first quarter)``.
    """
    t, cd, cl, dp = (np.asarray(a, float) for a in (t, cd, cl, dp))
    m = t >= t_min
    t, cd, cl, dp = t[m], cd[m], cl[m], dp[m]
    if len(t) < 2:
        return {}
    tz = lift_crossings(t, cl, refine=True)
    n_periods = max(0, len(tz) - 1)
    if len(tz) >= 3:
        dtz = np.diff(tz)
        period = float(dtz.mean())
        period_std = float(dtz.std())
        St = float(D / (Ubar * period))
        t0, t1 = float(tz[0]), float(tz[-1])
    else:
        period = float("nan")
        period_std = float("nan")
        St = float("nan")
        t0, t1 = float(t[0]), float(t[-1])

    out: dict[str, float] = dict(St=St, period=period, period_std=period_std, n_periods=float(n_periods))
    for name, arr in (("cd", cd), ("cl", cl), ("dp", dp)):
        mu, rms = _window_stats(t, arr, t0, t1)
        # restrict peak search to complete periods when shedding is present
        seg_m = (t >= t0) & (t <= t1)
        ts, ys = t[seg_m], arr[seg_m]
        _, vmax = _peaks(ts, ys)
        _, vmin_neg = _peaks(ts, -ys)
        hi = float(vmax.max()) if len(vmax) else float(ys.max())
        lo = float(-vmin_neg.max()) if len(vmin_neg) else float(ys.min())
        out[f"{name}_mean"] = float(mu)
        out[f"{name}_rms"] = float(rms)
        out[f"{name}_max"] = hi
        out[f"{name}_min"] = lo
        out[f"{name}_amp"] = 0.5 * (hi - lo)

    # stationarity diagnostic: ratio of lift amplitude in the last quarter vs first quarter of the window
    q = max(2, len(cl) // 4)
    amp_first = 0.5 * float(cl[:q].max() - cl[:q].min())
    amp_last = 0.5 * float(cl[-q:].max() - cl[-q:].min())
    out["cl_growth"] = float(amp_last / amp_first) if amp_first > 1e-12 else float("nan")

    if np.isfinite(St):
        tc, _ = _peaks(t, cl)
        f = St * Ubar / D
        ok = tc + 0.5 / f <= t[-1]
        if ok.any():
            tp = float(tc[ok][-1])
            out["t0"] = tp
            out["dp_half"] = float(np.interp(tp + 0.5 / f, t, dp))
    return out


def _phase_basis(phi: np.ndarray, H: int) -> np.ndarray:
    phi = np.asarray(phi, float).ravel()
    cols = [np.ones_like(phi)]
    for h in range(1, H + 1):
        ang = 2.0 * np.pi * h * phi
        cols.append(np.cos(ang))
        cols.append(np.sin(ang))
    return np.column_stack(cols)


@dataclass
class PhaseCycleFit:
    """Result of fitting a phase-locked Fourier limit cycle to field snapshots."""

    mean: np.ndarray                # (n_nodes, n_comp): c_0 DC component (period-averaged mean)
    rms: np.ndarray                 # (n_nodes, n_comp): period-averaged fluctuation RMS over [tz[0], tz[-1]]
    harmonics: np.ndarray           # complex (H, n_nodes, n_comp): a_h - 1j * b_h for h = 1..H
    cycle: np.ndarray               # (K, n_nodes, n_comp): reconstructed field at phases k / K
    phases: np.ndarray              # (K,): [0, 1/K, ..., (K-1)/K]
    period: float
    period_std: float
    n_periods: int
    crossings: np.ndarray
    residual_rms: float             # relative RMS residual ||S - S_hat|| / ||S - mean||


def evaluate_phase_cycle(mean: np.ndarray, harmonics: np.ndarray, phi: float | np.ndarray) -> np.ndarray:
    """Evaluate ``mean + sum_{h=1}^H Re(harmonics[h-1] * exp(2j pi h phi))`` at phase(s) ``phi`` in ``[0, 1)``.

    Scalar ``phi`` returns ``mean.shape``; 1-D ``phi`` of length ``m`` returns ``(m, *mean.shape)``.
    """
    mean = np.asarray(mean, float)
    harm = np.asarray(harmonics, complex)
    scalar = np.ndim(phi) == 0
    ph = np.atleast_1d(np.asarray(phi, float))
    out = np.broadcast_to(mean, (len(ph), *mean.shape)).copy()
    for h in range(1, harm.shape[0] + 1):
        ang = (2.0 * np.pi * h * ph).reshape((-1,) + (1,) * mean.ndim)
        out += harm[h - 1].real * np.cos(ang) - harm[h - 1].imag * np.sin(ang)
    return out[0] if scalar else out


def fit_phase_cycle(t_fine: np.ndarray, cl: np.ndarray, snap_t: np.ndarray, snap_data: np.ndarray,
                    K: int = 16, H: int = 4, t_min: float = 0.0) -> PhaseCycleFit | None:
    """Fit an ``H``-harmonic phase-locked Fourier cycle to field snapshots ``snap_data`` of shape
    ``(n_snap, n_nodes, n_comp)`` (or ``(n_snap, n_nodes)``).

    Phase 0 is the upward zero crossing of the period-mean-removed lift ``cl``.  Returns ``None`` if fewer than 3
    crossings occur or fewer than ``2 * H + 1`` snapshots fall inside ``[tz[0], tz[-1]]``.
    """
    tz = lift_crossings(t_fine, cl, t_min=t_min, refine=True)
    if len(tz) < 3:
        return None
    snap_t = np.asarray(snap_t, float)
    data = np.asarray(snap_data, float)
    squeeze = data.ndim == 2
    if squeeze:
        data = data[:, :, None]
    if data.ndim != 3 or len(data) != len(snap_t):
        raise ValueError(f"snap_data must have shape (len(snap_t), n_nodes[, n_comp]), got {snap_data.shape}")
    _, n_nodes, n_comp = data.shape

    k = np.searchsorted(tz, snap_t, side="right") - 1
    ok = (k >= 0) & (k < len(tz) - 1)
    if int(ok.sum()) < 2 * H + 1:
        return None
    phi = (snap_t[ok] - tz[k[ok]]) / (tz[k[ok] + 1] - tz[k[ok]])
    S = data[ok].reshape(int(ok.sum()), n_nodes * n_comp)
    Bm = _phase_basis(phi, H)
    C, _, _, _ = np.linalg.lstsq(Bm, S, rcond=None)                  # (2H + 1, n_nodes * n_comp)
    mean = C[0].reshape(n_nodes, n_comp)
    harm = np.empty((H, n_nodes, n_comp), dtype=complex)
    for h in range(1, H + 1):
        a_h = C[2 * h - 1].reshape(n_nodes, n_comp)
        b_h = C[2 * h].reshape(n_nodes, n_comp)
        harm[h - 1] = a_h - 1j * b_h

    S_hat = Bm @ C
    fluc = S - C[0:1]
    denom = float(np.linalg.norm(fluc))
    res_rms = float(np.linalg.norm(S - S_hat) / denom) if denom > 0 else 0.0

    phases = np.arange(K, dtype=float) / K if K > 0 else np.zeros(0, dtype=float)
    cycle = (_phase_basis(phases, H) @ C).reshape(K, n_nodes, n_comp) if K > 0 else np.zeros((0, n_nodes, n_comp))

    if len(snap_t) >= 2 and snap_t[0] <= tz[0] and snap_t[-1] >= tz[-1]:
        _, rms = _window_stats(snap_t, data, float(tz[0]), float(tz[-1]))
    else:
        rms = np.sqrt(np.maximum(np.mean((data[ok] - mean[None]) ** 2, axis=0), 0.0))

    if squeeze:
        mean, rms, harm, cycle = mean[:, 0], rms[:, 0], harm[:, :, 0], cycle[:, :, 0]
    dtz = np.diff(tz)
    return PhaseCycleFit(mean=mean, rms=rms, harmonics=harm, cycle=cycle, phases=phases,
                         period=float(dtz.mean()), period_std=float(dtz.std()),
                         n_periods=len(tz) - 1, crossings=tz, residual_rms=res_rms)


class OnlineFieldStats:
    """Streaming Welford mean and fluctuation RMS accumulator (``O(n_nodes)`` memory, no snapshot buffer)."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.n = 0
        self._mean = np.zeros(shape, dtype=float)
        self._m2 = np.zeros(shape, dtype=float)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, float)
        self.n += 1
        delta = x - self._mean
        self._mean += delta / self.n
        self._m2 += delta * (x - self._mean)

    @property
    def mean(self) -> np.ndarray:
        if self.n == 0:
            raise ValueError("no samples accumulated")
        return self._mean.copy()

    @property
    def rms(self) -> np.ndarray:
        if self.n == 0:
            raise ValueError("no samples accumulated")
        return np.sqrt(np.maximum(self._m2 / self.n, 0.0))

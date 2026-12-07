"""Morris elementary-effects designs (Morris 1991; Campolongo et al. 2007)."""

from __future__ import annotations

from typing import Any

import numpy as np

from uqkit.core.params import ParamSpace

__all__ = ["MorrisTrajectories", "morris_effects"]


class MorrisTrajectories:
    """``r`` OAT trajectories of ``d + 1`` points on a ``p``-level grid, step ``delta``.

    Levels are ``{0, 1/(p-1), ..., 1}``; ``delta`` is a multiple of ``1/(p-1)`` (default
    ``p / (2 (p - 1))``, ``p`` even, Morris' recommendation).  Each trajectory starts from a
    random grid point, then moves the coordinates one at a time in random order, each by
    ``+delta`` or ``-delta`` (random among the feasible directions), staying in ``[0,1]``.
    With ``radial=True`` each step is taken from the base point instead (radial design,
    Campolongo 2011): point ``k`` differs from the base in coordinate ``i_k`` only.

    ``generate(space, n, ...)`` needs ``n = r (d + 1)``; ``existing`` is only used to check that
    its length is such a multiple (new trajectories are independent).  Rows are ordered
    trajectory by trajectory (``r`` blocks of ``d + 1`` rows); use ``morris_effects``.
    """

    def __init__(self, levels: int = 4, delta: float | None = None, radial: bool = False) -> None:
        if levels < 2:
            raise ValueError("levels must be >= 2")
        self.levels, self.radial = int(levels), radial
        p = self.levels
        self.delta = p / (2.0 * (p - 1)) if delta is None else float(delta)
        k = self.delta * (p - 1)
        if not (0 < self.delta <= 1) or abs(k - round(k)) > 1e-9:
            raise ValueError("delta must be in (0, 1] and a multiple of 1/(levels-1)")

    def config(self) -> dict[str, Any]:
        return {"levels": self.levels, "delta": self.delta, "radial": self.radial}

    @staticmethod
    def n_points(r: int, d: int) -> int:
        """Number of design points for ``r`` trajectories in ``d`` dimensions."""
        return r * (d + 1)

    def trajectory(self, d: int, rng: np.random.Generator) -> np.ndarray:
        """One trajectory ``(d + 1, d)``."""
        p, dl = self.levels, self.delta
        grid = np.arange(p) / (p - 1)
        x0 = grid[rng.integers(p, size=d)]
        # a step of +/-delta must stay in [0,1]; feasible for at least one sign since delta<=1
        # requires max(x, 1-x) >= delta, which can fail for delta > 1/2 at central levels
        ok_up, ok_dn = x0 + dl <= 1 + 1e-12, x0 - dl >= -1e-12
        for i in np.where(~(ok_up | ok_dn))[0]:  # redraw from feasible levels
            feas = grid[(grid + dl <= 1 + 1e-12) | (grid - dl >= -1e-12)]
            x0[i] = rng.choice(feas)
        ok_up, ok_dn = x0 + dl <= 1 + 1e-12, x0 - dl >= -1e-12
        up = np.where(ok_up & ok_dn, rng.random(d) < 0.5, ok_up)
        steps = np.where(up, dl, -dl)
        pts = np.empty((d + 1, d))
        pts[0] = x0
        cur = x0.copy()
        for k, i in enumerate(rng.permutation(d)):
            if self.radial:
                cur = x0.copy()
            cur[i] = x0[i] + steps[i]
            pts[k + 1] = cur
            cur = cur.copy()
        return np.clip(pts, 0.0, 1.0)

    def generate(self, space: ParamSpace, n: int, rng: np.random.Generator,
                 existing: np.ndarray | None = None) -> np.ndarray:
        d = space.d
        m = 0 if existing is None else len(existing)
        if n % (d + 1) or m % (d + 1):
            raise ValueError(f"Morris needs multiples of d+1={d + 1} points (got n={n}, "
                             f"existing={m})")
        return np.concatenate([self.trajectory(d, rng) for _ in range(n // (d + 1))])


def morris_effects(U: np.ndarray, Y: np.ndarray, radial: bool = False) -> dict[str, np.ndarray]:
    """Elementary effects from Morris points ``U (r(d+1), d)`` and outputs ``Y`` (N,) or (N, m).

    For each consecutive step ``EE_i = (y_k - y_ref) / (u_k,i - u_ref,i)`` (``ref`` = previous
    point, or the base point if ``radial``), in unit-cube coordinates.  Returns ``mu``,
    ``mu_star`` (mean of ``|EE|``, Campolongo 2007) and ``sigma`` (std, ddof=1 if ``r > 1``),
    each ``(d,)`` (or ``(d, m)``), plus ``ee`` of shape ``(r, d[, m])``.
    """
    U = np.asarray(U, float)
    Y = np.asarray(Y, float)
    squeeze = Y.ndim == 1
    Y = Y.reshape(len(U), -1)
    d = U.shape[1]
    if len(U) % (d + 1):
        raise ValueError("number of points is not a multiple of d+1")
    r = len(U) // (d + 1)
    ee = np.empty((r, d, Y.shape[1]))
    for t in range(r):
        P, F = U[t * (d + 1):(t + 1) * (d + 1)], Y[t * (d + 1):(t + 1) * (d + 1)]
        for k in range(1, d + 1):
            ref = 0 if radial else k - 1
            diff = P[k] - P[ref]
            i = int(np.argmax(np.abs(diff)))
            ee[t, i] = (F[k] - F[ref]) / diff[i]
    ddof = 1 if r > 1 else 0
    out = {"mu": ee.mean(0), "mu_star": np.abs(ee).mean(0), "sigma": ee.std(0, ddof=ddof),
           "ee": ee}
    if squeeze:
        out = {k: v[..., 0] for k, v in out.items()}
    return out

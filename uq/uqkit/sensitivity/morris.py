r"""Morris elementary-effects screening (Morris 1991; Campolongo et al. 2007).

``r`` trajectories of ``d + 1`` points (``uqkit.design.MorrisTrajectories``) give one
elementary effect per input and trajectory, in unit-cube coordinates::

    EE_i = (f(u + delta e_i) - f(u)) / delta
    mu_i = mean EE_i,  mu*_i = mean |EE_i|,  sigma_i = std EE_i  (ddof = 1)

``mu*`` ranks overall influence (for ``f = sum_i a_i theta_i`` with ``theta_i = lo_i + range_i
u_i``: ``mu*_i = |a_i| range_i``); a large ``sigma`` (or ``sigma / mu*``) flags non-linearity or
interaction.  Failed (NaN) evaluations void the effects that use them; statistics use the
remaining effects (``n_failed`` counts NaN points).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from uqkit.core.distributions import Uniform
from uqkit.core.params import Param, ParamSpace
from uqkit.design.morris import MorrisTrajectories, morris_effects
from uqkit.sensitivity._adapters import as_function
from uqkit.sensitivity._results import to_jsonable

__all__ = ["MorrisResult", "morris"]


@dataclass(frozen=True, eq=False)
class MorrisResult:
    """Morris statistics, arrays ``(d,)`` (``(d, m)`` for vector outputs); ``ee`` is
    ``(r, d[, m])``; ``mu_star_ci`` is ``(2, d[, m])`` (bootstrap over trajectories)."""

    names: tuple[str, ...]
    mu: np.ndarray
    mu_star: np.ndarray
    sigma: np.ndarray
    ee: np.ndarray
    mu_star_ci: np.ndarray | None = None
    r: int = 0
    levels: int = 4
    n_eval: int = 0
    n_failed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)

    def ranking(self, key: str = "mu_star") -> list[str]:
        """Names by decreasing ``mu_star`` (or ``sigma``/``mu``; mean over output axes)."""
        v = np.abs(np.asarray(getattr(self, key)))
        v = v.reshape(v.shape[0], -1).mean(1)
        return [self.names[i] for i in np.argsort(-v, kind="stable")]

    @property
    def nonlinearity(self) -> np.ndarray:
        """``sigma / mu*`` (0 where ``mu* == 0``): large values flag interaction/curvature."""
        return np.divide(self.sigma, self.mu_star, out=np.zeros_like(self.sigma),
                         where=self.mu_star > 0)


def morris(f, d: int | None, r: int, rng: np.random.Generator, levels: int = 4,
           delta: float | None = None, radial: bool = False, n_boot: int = 200,
           level: float = 0.95, output: str | int | None = None,
           names: list[str] | None = None, executor: Any = None) -> MorrisResult:
    """Morris screening of ``f`` (Model / Surrogate / callable on the unit cube) with
    ``r (d + 1)`` evaluations; see the module docstring.  ``d`` may be ``None`` for a Model."""
    fn, d_obj = as_function(f, output, executor)
    d = d if d is not None else d_obj
    if d is None:
        raise ValueError("dimension d is required for a plain callable")
    if names is None and hasattr(f, "space"):
        names = list(f.space.names)
    names = names or [f"x{i}" for i in range(d)]
    space = ParamSpace(tuple(Param(n, Uniform(0.0, 1.0)) for n in names))
    design = MorrisTrajectories(levels, delta, radial)
    U = design.generate(space, design.n_points(r, d), rng)
    Y = np.asarray(fn(U), dtype=float)
    n_failed = int(np.sum(~np.all(np.isfinite(Y.reshape(len(Y), -1)), axis=1)))
    ee = morris_effects(U, Y, radial)["ee"]  # NaN where a failed point is involved
    nan = np.isnan(ee)
    cnt = np.maximum((~nan).sum(0), 1)
    mu = np.where(nan, 0.0, ee).sum(0) / cnt
    mu_star = np.where(nan, 0.0, np.abs(ee)).sum(0) / cnt
    dev = np.where(nan, 0.0, (ee - mu) ** 2).sum(0)
    sigma = np.sqrt(dev / np.maximum(cnt - 1, 1))
    ci = None
    if n_boot > 0 and r > 1:
        boot = np.empty((n_boot, *mu_star.shape))
        for b in range(n_boot):
            e = ee[rng.integers(r, size=r)]
            boot[b] = np.nanmean(np.abs(e), 0)
        a = 0.5 * (1.0 - level)
        ci = np.quantile(boot, [a, 1.0 - a], axis=0)
    return MorrisResult(tuple(names), mu, mu_star, sigma, ee, ci, r, levels,
                        len(U), n_failed)

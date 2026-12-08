"""Result containers of robust optimisation (frozen, ``to_dict()``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from uqkit.core.hashing import to_jsonable

__all__ = ["RiskEstimate", "RobustResult"]


@dataclass(frozen=True)
class RiskEstimate:
    """Risk of the objective and constraints at one design with a confidence interval.

    ``method``: ``"rqmc"`` (t-interval over replicates), ``"bootstrap"`` (percentile interval over
    resampled xi rows) or ``"none"``.  Values are on loss-signed outputs (``sense="max"`` and
    ``">="`` terms negated).  ``J``: objective loss samples (for plotting the distribution).
    """

    value: float
    ci: tuple[float, float]
    constraints: np.ndarray
    constraints_ci: np.ndarray
    margins: np.ndarray
    level: float
    method: str
    N: int
    R: int
    n_failed: int
    J: np.ndarray = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "J"}
        return to_jsonable(d, inline_arrays=True)


@dataclass(frozen=True)
class RobustResult:
    """Outcome of a robust optimisation.

    ``status``: ``"ok"`` (feasible optimum), ``"infeasible"`` (least-infeasible point returned),
    ``"failed"`` (no finite risk anywhere).  ``risk`` / ``constraint_risks`` / ``margins`` are
    in-sample (the fixed xi sample); ``out_of_sample`` is an independent :class:`RiskEstimate`
    when requested and ``optimism = out_of_sample.value - risk`` (expected >= 0 for minimisation).
    ``history`` holds one row per distinct design point evaluated: ``u_x``, ``risk``,
    ``margins``, ``n_evals`` (model runs of this solve so far).
    """

    x: np.ndarray
    u_x: np.ndarray
    design_names: tuple[str, ...]
    risk: float
    constraint_risks: np.ndarray
    margins: np.ndarray
    feasible: bool
    status: str
    message: str
    method: str
    n_model_evals: int
    n_cache_hits: int
    n_failed: int
    wall: float
    history: dict[str, np.ndarray] = field(repr=False)
    starts: tuple[dict[str, Any], ...] = field(repr=False)
    config: dict[str, Any] = field(repr=False)
    out_of_sample: RiskEstimate | None = None

    @property
    def x_dict(self) -> dict[str, float]:
        return dict(zip(self.design_names, map(float, self.x), strict=True))

    @property
    def optimism(self) -> float | None:
        return None if self.out_of_sample is None else self.out_of_sample.value - self.risk

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["out_of_sample"] = None if self.out_of_sample is None else self.out_of_sample.to_dict()
        d["optimism"] = self.optimism
        return to_jsonable(d, inline_arrays=True)

    def __str__(self) -> str:
        xs = ", ".join(f"{k}={v:.6g}" for k, v in self.x_dict.items())
        s = (f"RobustResult[{self.status}] {xs}\n  risk {self.risk:.6g} (in-sample), "
             f"margins {np.round(self.margins, 6).tolist()}, feasible {self.feasible}\n"
             f"  {self.method}: {self.n_model_evals} model runs, {self.n_cache_hits} cache hits, "
             f"{self.n_failed} failed, {self.wall:.2f} s")
        if self.out_of_sample is not None:
            o = self.out_of_sample
            s += (f"\n  out-of-sample {o.value:.6g} [{o.ci[0]:.6g}, {o.ci[1]:.6g}] "
                  f"({o.method}, N={o.N}), optimism {self.optimism:.3g}")
        return s

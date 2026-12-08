"""Robust-optimisation test problems with known answers (U6).

* :func:`linear_problem` ``J(x, xi) = (x - 1)^2 + x xi``, ``xi ~ N(0, 1)``:
  ``rho(x) = (x - 1)^2 + c |x|`` for every translation-equivariant, positively homogeneous risk
  with ``c = rho[N(0,1)]``, hence ``x* = max(0, 1 - c/2)`` (:func:`linear_optimum`).
* :func:`newsvendor_problem` ``J = c x - p min(x, D)``, ``D ~ U(0, 100)``: mean optimum
  ``F^-1((p - c)/p)``, CVaR_alpha optimum ``F^-1((1 - alpha)(p - c)/p)``.
* :func:`chance_problem` ``min x  s.t.  P(xi > x) <= p``, ``xi ~ N(0, 1)``: ``x* = Phi^-1(1 - p)``.
* :func:`tail_problem` two design variables, ``xi1 ~ N(0,1)`` whose upper tail penalises ``x2``
  through a softplus, ``xi2 ~ U(-1,1)``; no closed form (reference = direct SAA).
* :class:`RobustTestModel` wraps any of the vectorised callables as a ``uqkit`` ``Model`` that
  counts and records calls and can fail on a region (``fail`` predicate on full theta).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import norm

from uqkit.core import Normal, Param, ParamSpace, Result, Role, Status, Uniform

__all__ = ["linear_problem", "linear_risk_constant", "linear_optimum", "newsvendor_problem",
           "chance_problem", "tail_problem", "RobustTestModel"]


def linear_problem(x_bounds=(-1.0, 2.0)) -> tuple[ParamSpace, Callable]:
    space = ParamSpace((Param("x", Uniform(*x_bounds), Role.DESIGN),
                        Param("xi", Normal(0.0, 1.0), Role.UNCERTAIN)))

    def f(T):
        x, xi = T[:, 0], T[:, 1]
        return {"J": (x - 1) ** 2 + x * xi}
    return space, f


def linear_risk_constant(kind: str, a: float = 0.9) -> float:
    """``c = rho[N(0,1)]`` for ``kind`` in ``mean``, ``meanstd`` (a = kappa), ``quantile``,
    ``cvar``."""
    if kind == "mean":
        return 0.0
    if kind == "meanstd":
        return a
    if kind == "quantile":
        return float(norm.ppf(a))
    if kind == "cvar":
        return float(norm.pdf(norm.ppf(a)) / (1 - a))
    raise ValueError(kind)


def linear_optimum(c: float) -> float:
    return max(0.0, 1.0 - c / 2.0)


def newsvendor_problem(c: float = 1.0, p: float = 4.0, dmax: float = 100.0):
    space = ParamSpace((Param("x", Uniform(0.0, dmax), Role.DESIGN),
                        Param("D", Uniform(0.0, dmax), Role.UNCERTAIN)))

    def f(T):
        x, D = T[:, 0], T[:, 1]
        return {"J": c * x - p * np.minimum(x, D)}
    exact = {"mean": dmax * (p - c) / p,
             "cvar": lambda alpha: dmax * (1 - alpha) * (p - c) / p}
    return space, f, exact


def chance_problem(x_bounds=(0.0, 4.0)):
    space = ParamSpace((Param("x", Uniform(*x_bounds), Role.DESIGN),
                        Param("xi", Normal(0.0, 1.0), Role.UNCERTAIN)))

    def f(T):
        x, xi = T[:, 0], T[:, 1]
        return {"x": x, "g": xi - x}
    return space, f


def tail_problem():
    space = ParamSpace((Param("x1", Uniform(0, 1), Role.DESIGN),
                        Param("x2", Uniform(0, 1), Role.DESIGN),
                        Param("xi1", Normal(0, 1), Role.UNCERTAIN),
                        Param("xi2", Uniform(-1, 1), Role.UNCERTAIN)))

    def f(T):
        x1, x2, a, b = T.T
        return {"J": (x1 - 0.8) ** 2 + (x2 - 0.6) ** 2 + 0.4 * x1 * a
                + 0.2 * x2 * np.logaddexp(0, 3 * (a - 0.5)) + 0.2 * b * x1 * x2}
    return space, f


class RobustTestModel:
    """``Model`` around a vectorised ``f(Theta) -> {name: (n,)}``.

    ``fail(theta) -> bool`` marks runs returning ``Status.MESH_FAIL``.  ``calls`` counts
    evaluations, ``thetas`` records every theta received.
    """

    fidelity = 0
    cost_estimate = 0.0
    field_specs: dict = {}

    def __init__(self, space: ParamSpace, f: Callable, names: list[str],
                 fail: Callable[[np.ndarray], bool] | None = None) -> None:
        self.space, self.f, self.scalar_names, self.fail = space, f, list(names), fail
        self.calls = 0
        self.thetas: list[np.ndarray] = []

    def config(self):
        return {"names": self.scalar_names}

    def evaluate(self, theta) -> Result:
        theta = np.asarray(theta, dtype=float)
        self.calls += 1
        self.thetas.append(theta.copy())
        if self.fail is not None and self.fail(theta):
            return Result.failed(Status.MESH_FAIL, "injected")
        out = self.f(theta[None])
        return Result(scalars={k: float(np.asarray(out[k])[0]) for k in self.scalar_names})

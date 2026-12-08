"""Robust optimisation problem: design/uncertain split, fixed uncertain sample, evaluation.

Coordinates (DECISIONS D2/D14): design variables are optimised in ``u_x in [0,1]^{d_x}``; the
uncertain sample is ``u_xi in [0,1]^{d_xi}``; the joint unit cube is ``[u_x, u_xi]`` (design
columns first).  Parameters that are neither DESIGN nor UNCERTAIN are filled by
``ParamSpace.embed`` (``fixed``, else ``nominal``).

Three kinds of evaluator (``model``):

* a ``uqkit`` ``Model`` (``evaluate`` + ``space``): one run per joint point, optional executor,
  results cached per joint unit-cube row and optionally appended to a ``Dataset``;
* a vectorised callable ``f(Theta_full (n, d)) -> {output: (n,)}`` (physical values; cached
  like a model, no ``Result`` objects, NaN = failure);
* a mapping ``{output: surrogate}`` where each surrogate has ``predict(U_joint) -> (n,)`` on the
  joint unit cube and optionally ``gradient(U_joint) -> (n, d_joint)`` (analytic risk gradients).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy.stats import qmc

from uqkit.core.dataset import Dataset
from uqkit.core.distributions import Beta, TruncNormal, Uniform
from uqkit.core.hashing import array_digest
from uqkit.core.params import ParamSpace, Role
from uqkit.core.results import Result, Status
from uqkit.robust.risk import RiskMeasure

__all__ = ["Objective", "Constraint", "UncertainSample", "RobustProblem",
           "RobustEvaluationError"]


class RobustEvaluationError(RuntimeError):
    """A model run failed under ``failure="raise"`` (message names the theta)."""


@dataclass(frozen=True)
class Objective:
    """``output`` (name, or for a ``Model`` a callable ``Result -> float``), risk and sense."""

    output: str | Callable[[Result], float]
    risk: RiskMeasure
    sense: str = "min"

    def __post_init__(self):
        if self.sense not in ("min", "max"):
            raise ValueError("sense must be 'min' or 'max'")

    @property
    def sign(self) -> float:
        return 1.0 if self.sense == "min" else -1.0


@dataclass(frozen=True)
class Constraint:
    """``risk[output] <op> bound`` with ``op`` in ``"<="``, ``">="``.

    ``">="`` is handled as ``risk[-output] <= -bound`` (risk measures act on losses).
    """

    output: str | Callable[[Result], float]
    risk: RiskMeasure
    op: str = "<="
    bound: float = 0.0

    def __post_init__(self):
        if self.op not in ("<=", ">="):
            raise ValueError("op must be '<=' or '>='")

    @property
    def sign(self) -> float:
        return 1.0 if self.op == "<=" else -1.0


def _name(out) -> str:
    return out if isinstance(out, str) else getattr(out, "__qualname__", repr(out))


@dataclass(frozen=True)
class UncertainSample:
    """Fixed (common-random-number) sample of the uncertain inputs in ``[0,1]^{d_xi}``.

    ``groups`` (``(N,)`` ints) marks independent replicates (randomised QMC); a risk is then the
    average of the per-replicate risks (weights renormalised within each replicate).
    """

    U: np.ndarray
    w: np.ndarray
    method: str = "given"
    seed: int | None = None
    groups: np.ndarray | None = None

    def __post_init__(self):
        U = np.atleast_2d(np.asarray(self.U, dtype=float))
        w = np.asarray(self.w, dtype=float)
        if w.shape != (len(U),) or np.any(w < 0) or not abs(w.sum() - 1) < 1e-9:
            raise ValueError("w must be (N,), non-negative, summing to 1")
        if np.any(U < 0) or np.any(U > 1):
            raise ValueError("U must lie in [0, 1]")
        object.__setattr__(self, "U", U)
        object.__setattr__(self, "w", w)

    @property
    def N(self) -> int:
        return len(self.U)

    @property
    def d(self) -> int:
        return self.U.shape[1]

    @staticmethod
    def _d(d_or_problem) -> int:
        return d_or_problem.d_xi if hasattr(d_or_problem, "d_xi") else int(d_or_problem)

    @classmethod
    def given(cls, U, w=None) -> UncertainSample:
        U = np.atleast_2d(np.asarray(U, dtype=float))
        return cls(U, np.full(len(U), 1 / len(U)) if w is None else w)

    @classmethod
    def sobol(cls, d_or_problem, n: int, seed: int = 0) -> UncertainSample:
        d = cls._d(d_or_problem)
        U = _sobol(d, n, seed)
        return cls(U, np.full(n, 1 / n), "sobol", seed)

    @classmethod
    def lhs(cls, d_or_problem, n: int, seed: int = 0) -> UncertainSample:
        U = qmc.LatinHypercube(d=cls._d(d_or_problem), seed=seed).random(n)
        return cls(U, np.full(n, 1 / n), "lhs", seed)

    @classmethod
    def mc(cls, d_or_problem, n: int, seed: int = 0) -> UncertainSample:
        U = np.random.default_rng(seed).random((n, cls._d(d_or_problem)))
        return cls(U, np.full(n, 1 / n), "mc", seed)

    @classmethod
    def rqmc(cls, d_or_problem, n: int, R: int = 8, seed: int = 0) -> UncertainSample:
        """``R`` independently scrambled Sobol sets of size ``n`` (seeds ``[seed, r]``)."""
        d = cls._d(d_or_problem)
        U = np.vstack([_sobol(d, n, [seed, r]) for r in range(R)])
        return cls(U, np.full(n * R, 1 / (n * R)), "rqmc", seed, np.repeat(np.arange(R), n))

    def config(self) -> dict[str, Any]:
        return {"method": self.method, "seed": self.seed, "N": self.N,
                "R": None if self.groups is None else int(self.groups.max()) + 1,
                "digest": array_digest(np.hstack([self.U, self.w[:, None]]))}


def _sobol(d: int, n: int, seed) -> np.ndarray:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # balance warning for n != 2^m
        return qmc.Sobol(d=d, scramble=True, seed=np.random.default_rng(seed)).random(n)


def _check_design_param(p) -> None:
    d = p.dist
    ok = isinstance(d, Uniform | Beta) or (
        isinstance(d, TruncNormal) and np.isfinite(d.low) and np.isfinite(d.high))
    if not ok:
        raise ValueError(f"design parameter {p.name!r} needs a bounded continuous distribution "
                         f"(Uniform, Beta or finite TruncNormal), got {type(d).__name__}")


@dataclass
class RobustProblem:
    """``min_x rho_0[J(x, xi)]  s.t.  rho_k[g_k(x, xi)] <= b_k`` (see module docstring).

    ``failure``: ``"penalize"`` (a design point with any failed run gets risk ``+inf``; the
    solver turns that into a finite penalty), ``"drop"`` (failed rows removed, weights
    renormalised, counted) or ``"raise"`` (:class:`RobustEvaluationError`).
    ``record=True`` (Model evaluators) appends every new run to ``self.dataset``.
    """

    model: Any
    objective: Objective
    constraints: Sequence[Constraint] = ()
    space: ParamSpace | None = None
    design: Sequence[str] | None = None
    uncertain: Sequence[str] | None = None
    fixed: Mapping[str, float] | None = None
    failure: str = "penalize"
    executor: Any = None
    max_batch: int = 100_000
    record: bool = False
    fd_step: float = 1e-4
    _cache: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        self.constraints = tuple(self.constraints)
        if self.failure not in ("penalize", "drop", "raise"):
            raise ValueError("failure must be 'penalize', 'drop' or 'raise'")
        m = self.model
        if isinstance(m, Mapping):
            self.kind = "surrogates"
        elif hasattr(m, "evaluate") and hasattr(m, "space"):
            self.kind = "model"
            self.space = self.space or m.space
        elif callable(m):
            self.kind = "callable"
        else:
            raise TypeError("model must be a Model, a callable or a mapping of surrogates")
        if self.space is None:
            raise ValueError("space= is required for callables and surrogates")
        sp = self.space
        self.design = list(self.design or sp.select(Role.DESIGN).names)
        self.uncertain = list(self.uncertain or sp.select(Role.UNCERTAIN).names)
        if not self.design:
            raise ValueError("no design parameters (give design= or Role.DESIGN)")
        both = set(self.design) & set(self.uncertain)
        if both:
            raise ValueError(f"parameters both design and uncertain: {sorted(both)}")
        pmap = {p.name: p for p in sp.params}
        unknown = [n for n in (*self.design, *self.uncertain) if n not in pmap]
        if unknown:
            raise ValueError(f"unknown parameters {unknown}")
        for n in self.design:
            _check_design_param(pmap[n])
        self.design_space = ParamSpace(tuple(pmap[n] for n in self.design))
        self.uncertain_space = ParamSpace(tuple(pmap[n] for n in self.uncertain))
        self.joint_space = ParamSpace(tuple(pmap[n] for n in (*self.design, *self.uncertain)))
        self.fixed = dict(self.fixed or {})
        sp.embed(np.zeros(self.joint_space.d), self.joint_space, self.fixed)  # validates fill
        self.terms = (self.objective, *self.constraints)
        self.output_names = [_name(t.output) for t in self.terms]
        if self.kind != "model" and not all(isinstance(t.output, str) for t in self.terms):
            raise ValueError("callable outputs (Result -> float) need a Model evaluator")
        if self.kind == "surrogates":
            missing = [n for n in self.output_names if n not in self.model]
            if missing:
                raise ValueError(f"no surrogate for outputs {missing}")
        self.dataset = (Dataset(sp, self.model.scalar_names, self.model.field_specs)
                        if self.record and self.kind == "model" else None)
        self.n_model_evals = self.n_cache_hits = self.n_failed = 0

    # ---------------------------------------------------------------------------- dimensions
    @property
    def d_x(self) -> int:
        return len(self.design)

    @property
    def d_xi(self) -> int:
        return len(self.uncertain)

    @property
    def K(self) -> int:
        return len(self.constraints)

    def with_objective(self, objective: Objective) -> RobustProblem:
        """Copy sharing the evaluation cache and counters' source (for sweeps)."""
        new = replace(self, objective=objective)
        new._cache = self._cache
        new.dataset = self.dataset
        return new

    def config(self) -> dict[str, Any]:
        model_cfg = (self.model.config() if hasattr(self.model, "config") and self.kind == "model"
                     else type(self.model).__name__)
        return {"space": self.space.to_config(), "design": self.design,
                "uncertain": self.uncertain, "fixed": self.fixed, "model": model_cfg,
                "objective": {"output": self.output_names[0],
                              "risk": self.objective.risk.config(), "sense": self.objective.sense},
                "constraints": [{"output": n, "risk": c.risk.config(), "op": c.op,
                                 "bound": c.bound}
                                for n, c in zip(self.output_names[1:], self.constraints,
                                                strict=True)],
                "failure": self.failure}

    # ---------------------------------------------------------------------------- coordinates
    def to_unit_x(self, x) -> np.ndarray:
        if isinstance(x, Mapping):
            x = [x[n] for n in self.design]
        return self.design_space.to_unit(np.asarray(x, dtype=float))

    def from_unit_x(self, u) -> np.ndarray:
        return self.design_space.from_unit(np.asarray(u, dtype=float))

    def joint_points(self, U_x, xi: UncertainSample) -> np.ndarray:
        """``(n_x * N, d_x + d_xi)`` joint unit-cube rows, x-major."""
        U_x = np.atleast_2d(U_x)
        n, N = len(U_x), xi.N
        return np.hstack([np.repeat(U_x, N, axis=0), np.tile(xi.U, (n, 1))])

    def theta_full(self, U_joint) -> np.ndarray:
        return self.space.embed(self.joint_space.from_unit(U_joint), self.joint_space, self.fixed)

    # ---------------------------------------------------------------------------- evaluation
    def _extract(self, r: Result | None) -> np.ndarray:
        out = np.full(len(self.terms), np.nan)
        if r is None or r.status != Status.OK:
            return out
        for i, t in enumerate(self.terms):
            try:
                v = t.output(r) if callable(t.output) else r.scalars[t.output]
                out[i] = float(v)
            except Exception:  # noqa: BLE001 - failure is data
                out[i] = np.nan
        return out

    def _safe(self, theta) -> Result | None:
        try:
            return self.model.evaluate(theta)
        except Exception:  # noqa: BLE001
            return None

    def _run(self, Uj: np.ndarray) -> np.ndarray:
        """Raw outputs ``(n, n_terms)`` for joint rows (NaN = failure)."""
        if self.kind == "surrogates":
            out = np.empty((len(Uj), len(self.terms)))
            for i, n in enumerate(self.output_names):
                out[:, i] = np.asarray(self.model[n].predict(Uj), dtype=float).reshape(len(Uj))
            return out
        out = np.empty((len(Uj), len(self.terms)))
        keys = [r.tobytes() for r in Uj]
        todo = [i for i, k in enumerate(keys) if k not in self._cache]
        self.n_cache_hits += len(Uj) - len(todo)
        if todo:
            # de-duplicate within the batch
            uniq: dict[bytes, int] = {}
            for i in todo:
                uniq.setdefault(keys[i], i)
            idx = list(uniq.values())
            theta = self.theta_full(Uj[idx])
            if self.kind == "callable":
                res = self.model(theta)
                vals = np.column_stack([np.asarray(res[n], dtype=float).reshape(len(idx))
                                        for n in self.output_names])
            else:
                if self.executor is not None:
                    try:
                        results = self.executor.map(self.model.evaluate, list(theta))
                    except Exception:  # noqa: BLE001
                        results = [self._safe(t) for t in theta]
                else:
                    results = [self._safe(t) for t in theta]
                vals = np.vstack([self._extract(r) for r in results])
                if self.dataset is not None:
                    self.dataset.append(theta, [r if r is not None else
                                                Result.failed(message="exception")
                                                for r in results])
            vals[~np.isfinite(vals)] = np.nan
            self.n_model_evals += len(idx)
            self.n_failed += int(np.any(np.isnan(vals), axis=1).sum())
            for k, v in zip(uniq, vals, strict=True):
                self._cache[k] = v
        for i, k in enumerate(keys):
            out[i] = self._cache[k]
        return out

    def samples(self, U_x, xi: UncertainSample) -> np.ndarray:
        """Loss-signed outputs ``(n_x, N, n_terms)`` (objective first, then constraints)."""
        U_x = np.atleast_2d(np.asarray(U_x, dtype=float))
        Uj = self.joint_points(U_x, xi)
        chunks = [self._run(Uj[s:s + self.max_batch]) for s in range(0, len(Uj), self.max_batch)]
        raw = np.vstack(chunks).reshape(len(U_x), xi.N, len(self.terms))
        signs = np.array([t.sign for t in self.terms])
        return raw * signs

    def _risk_rows(self, measure: RiskMeasure, L: np.ndarray, xi: UncertainSample,
                   mask: np.ndarray | None) -> np.ndarray:
        """Risk per design row of ``L (n_x, N)``; ``mask`` = valid rows (drop policy)."""
        groups = xi.groups if xi.groups is not None else np.zeros(xi.N, dtype=int)
        out = np.zeros(len(L))
        R = groups.max() + 1
        for g in range(R):
            sel = groups == g
            Lg, wg = L[:, sel], xi.w[sel]
            if mask is None:
                out += measure.value(Lg, wg / wg.sum())
            else:
                for i in range(len(L)):
                    m = mask[i, sel]
                    ww = wg * m
                    out[i] += (measure.value(Lg[i, m], ww[m] / ww.sum()) if ww.sum() > 0
                               else np.inf)
        return out / R

    def risks(self, U_x, xi: UncertainSample) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(rho_0 (n_x,), rho_k (n_x, K), n_failed_per_x (n_x,))`` on loss-signed outputs.

        Under ``"penalize"`` a design row with any failed run gets ``+inf`` everywhere.
        """
        L = self.samples(U_x, xi)
        bad = np.any(np.isnan(L), axis=2)
        nfail = bad.sum(axis=1)
        if self.failure == "raise" and nfail.any():
            i, j = np.argwhere(bad)[0]
            theta = self.theta_full(self.joint_points(np.atleast_2d(U_x)[i], xi)[j])
            raise RobustEvaluationError(f"model run failed at theta={theta.tolist()}")
        mask = ~bad if (self.failure == "drop" and nfail.any()) else None
        rho = np.column_stack([self._risk_rows(t.risk, np.nan_to_num(L[..., i]), xi, mask)
                               for i, t in enumerate(self.terms)])
        if self.failure == "penalize":
            rho[nfail > 0] = np.inf
        return rho[:, 0], rho[:, 1:], nfail

    def margins(self, rho_k: np.ndarray) -> np.ndarray:
        """``b'_k - rho_k`` (``>= 0`` feasible), ``b' = sign * bound``."""
        b = np.array([c.sign * c.bound for c in self.constraints])
        return b - rho_k

    # ---------------------------------------------------------------------------- gradients
    def has_analytic_gradient(self) -> bool:
        return self.kind == "surrogates" and all(hasattr(self.model[n], "gradient")
                                                 for n in self.output_names)

    def risk_gradients(self, u_x, xi: UncertainSample, method: str = "auto"):
        """Values and ``u_x``-gradients of all risks at one design point.

        Returns ``(rho (n_terms,), grad (n_terms, d_x))``.  ``"analytic"`` chains the risk weight
        gradients with surrogate gradients (exact gradient of the SAA risk a.e.); ``"fd"``
        differences the SAA risks (forward step ``fd_step``, backward at the upper bound;
        ``d_x * N`` extra runs).
        """
        u = np.asarray(u_x, dtype=float).reshape(self.d_x)
        if method == "auto":
            method = "analytic" if self.has_analytic_gradient() else "fd"
        if method == "analytic":
            if not self.has_analytic_gradient():
                raise ValueError("analytic gradients need surrogates with .gradient")
            if xi.groups is not None:
                raise ValueError("analytic gradients with replicated samples are not supported")
            L = self.samples(u[None], xi)[0]
            Uj = self.joint_points(u[None], xi)
            rho = np.empty(len(self.terms))
            grad = np.empty((len(self.terms), self.d_x))
            for i, (t, n) in enumerate(zip(self.terms, self.output_names, strict=True)):
                dJ = np.asarray(self.model[n].gradient(Uj)).reshape(xi.N, -1)[:, :self.d_x]
                rho[i] = t.risk.value(L[:, i], xi.w)
                grad[i] = t.sign * (t.risk.weight_grad(L[:, i], xi.w) @ dJ)
            return rho, grad
        h = self.fd_step
        steps = np.where(u + h <= 1.0, h, -h)
        P = np.vstack([u, u + np.diag(steps)])
        r0, rk, _ = self.risks(P, xi)
        R = np.column_stack([r0, rk])  # (1 + d_x, n_terms)
        with np.errstate(invalid="ignore"):
            grad = ((R[1:] - R[0]) / steps[:, None]).T
        return R[0], grad

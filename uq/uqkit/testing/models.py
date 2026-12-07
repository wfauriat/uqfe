"""Synthetic ``Model`` fixtures with known answers.

* :class:`IshigamiModel` - analytic scalar model with known Sobol indices (:func:`ishigami_exact`).
* :class:`SyntheticFieldModel` - Gaussian blob on a non-uniform node set (random points plus the
  corners of the unit square, Delaunay triangulated) with the consistent lumped (area/3) weight
  vector, optionally multi-component and time-resolved (travelling blob).
* :class:`FlakyModel` - wraps a model and injects deterministic failures (status / NaN / raise).
"""

from __future__ import annotations

import hashlib
import os
import time

import numpy as np
from scipy.spatial import Delaunay

from uqkit.core import (
    FieldSpec,
    Param,
    ParamSpace,
    Result,
    Status,
    Uniform,
    mesh_hash,
)

__all__ = ["IshigamiModel", "SyntheticFieldModel", "FlakyModel", "ishigami_exact",
           "worker_environment"]


def worker_environment() -> dict[str, str]:
    """Report thread-limiting environment variables (used to test pool workers)."""
    from uqkit.exec.executors import THREAD_ENV_VARS

    return {v: os.environ.get(v, "") for v in THREAD_ENV_VARS}


def ishigami_exact(a: float = 7.0, b: float = 0.1) -> dict[str, np.ndarray | float]:
    """Exact moments and Sobol indices of the Ishigami function on ``[-pi, pi]^3``."""
    p4, p8 = np.pi**4, np.pi**8
    var = a**2 / 8 + b * p4 / 5 + b**2 * p8 / 18 + 0.5
    v1 = 0.5 * (1 + b * p4 / 5) ** 2
    v2 = a**2 / 8
    v13 = b**2 * p8 * 8 / 225
    return {"mean": a / 2, "variance": var,
            "S1": np.array([v1, v2, 0.0]) / var,
            "ST": np.array([v1 + v13, v2, v13]) / var}


class IshigamiModel:
    """``y = sin x1 + a sin^2 x2 + b x3^4 sin x1`` with ``x_i ~ U(-pi, pi)``; scalar ``y``.

    ``delay`` (seconds) adds an artificial sleep per evaluation (for kill/resume tests).
    """

    scalar_names = ["y"]
    field_specs: dict[str, FieldSpec] = {}
    fidelity = 0
    cost_estimate = 1.0

    def __init__(self, a: float = 7.0, b: float = 0.1, delay: float = 0.0) -> None:
        self.a, self.b, self.delay = float(a), float(b), float(delay)
        self.space = ParamSpace(tuple(Param(f"x{i + 1}", Uniform(-np.pi, np.pi))
                                      for i in range(3)))

    def config(self) -> dict:
        return {"a": self.a, "b": self.b}

    def evaluate(self, theta: np.ndarray) -> Result:
        if self.delay:
            time.sleep(self.delay)
        x1, x2, x3 = np.asarray(theta, dtype=float)
        y = np.sin(x1) + self.a * np.sin(x2) ** 2 + self.b * x3**4 * np.sin(x1)
        return Result(scalars={"y": float(y)})


class SyntheticFieldModel:
    """Gaussian-blob field ``u(x; theta)`` on a non-uniform node set of the unit square.

    Parameters ``cx, cy ~ U(0.25, 0.75)``, ``s ~ U(0.08, 0.2)`` (width), ``A ~ U(0.5, 2)``
    (amplitude) and, if ``nt`` is given, ``vx ~ U(-0.2, 0.2)`` (blob drift: the centre moves to
    ``cx + vx * t``, ``t in [0, 1]``).  Component ``j`` is ``(1 + j/2) * u``.  Nodes are
    ``n_nodes - 4`` random points plus the 4 corners; weights are the lumped (one third of the
    adjacent triangle areas) weights of their Delaunay triangulation, so ``sum(weights) == 1``
    exactly.  Scalars: ``mass = <1, u_0>`` (at the final time) and ``peak = max u_0``.
    """

    fidelity = 0
    cost_estimate = 1.0

    def __init__(self, n_nodes: int = 150, seed: int = 0, n_comp: int = 1, nt: int | None = None):
        rng = np.random.default_rng(seed)
        pts = np.vstack([[[0, 0], [1, 0], [0, 1], [1, 1]], rng.random((n_nodes - 4, 2))])
        tri = Delaunay(pts)
        x = pts[tri.simplices]
        area = 0.5 * np.abs((x[:, 1, 0] - x[:, 0, 0]) * (x[:, 2, 1] - x[:, 0, 1])
                            - (x[:, 2, 0] - x[:, 0, 0]) * (x[:, 1, 1] - x[:, 0, 1]))
        w = np.zeros(n_nodes)
        for k in range(3):
            np.add.at(w, tri.simplices[:, k], area / 3.0)
        self.n_nodes, self.seed, self.n_comp, self.nt = n_nodes, seed, n_comp, nt
        self.coords, self.weights = pts, w
        t = None if nt is None else np.linspace(0.0, 1.0, nt)
        spec = FieldSpec("u", n_nodes, w, mesh_hash(pts, w), n_comp=n_comp, coords=pts, t=t)
        self.field_specs = {"u": spec}
        self.scalar_names = ["mass", "peak"]
        ps = [Param("cx", Uniform(0.25, 0.75)), Param("cy", Uniform(0.25, 0.75)),
              Param("s", Uniform(0.08, 0.2)), Param("A", Uniform(0.5, 2.0))]
        if nt is not None:
            ps.append(Param("vx", Uniform(-0.2, 0.2)))
        self.space = ParamSpace(tuple(ps))

    def config(self) -> dict:
        return {"n_nodes": self.n_nodes, "seed": self.seed, "n_comp": self.n_comp, "nt": self.nt}

    def _blob(self, cx: float, cy: float, s: float, amp: float) -> np.ndarray:
        r2 = (self.coords[:, 0] - cx) ** 2 + (self.coords[:, 1] - cy) ** 2
        return amp * np.exp(-r2 / (2 * s * s))

    def evaluate(self, theta: np.ndarray) -> Result:
        th = np.asarray(theta, dtype=float)
        cx, cy, s, amp = th[:4]
        gain = 1.0 + 0.5 * np.arange(self.n_comp)
        if self.nt is None:
            u = self._blob(cx, cy, s, amp)[:, None] * gain
            u0 = u[:, 0]
        else:
            u = np.stack([self._blob(cx + th[4] * t, cy, s, amp)[:, None] * gain
                          for t in self.field_specs["u"].t])
            u0 = u[-1, :, 0]
        return Result(scalars={"mass": float(self.weights @ u0), "peak": float(u0.max())},
                      fields={"u": u})


class FlakyModel:
    """Wrap ``base`` and fail on a deterministic subset of inputs (hash of ``theta``).

    ``mode``: ``"status"`` (returns ``Status.CFL_BLOWUP``), ``"nan"`` (status OK but NaN output),
    ``"raise"`` (raises ``RuntimeError``).  The failing set depends only on ``theta`` and
    ``seed`` so serial and parallel runs fail identically.
    """

    def __init__(self, base, p: float = 0.2, mode: str = "status", seed: int = 0) -> None:
        if mode not in ("status", "nan", "raise"):
            raise ValueError("mode must be 'status', 'nan' or 'raise'")
        self.base, self.p, self.mode, self.seed = base, float(p), mode, int(seed)
        self.space, self.scalar_names = base.space, base.scalar_names
        self.field_specs, self.fidelity = base.field_specs, base.fidelity
        self.cost_estimate = base.cost_estimate

    def config(self) -> dict:
        return {"base": getattr(self.base, "config", lambda: None)(), "p": self.p,
                "mode": self.mode, "seed": self.seed}

    def fails(self, theta: np.ndarray) -> bool:
        h = hashlib.sha256(np.asarray(theta, dtype=float).tobytes() + bytes([self.seed % 256]))
        return int.from_bytes(h.digest()[:8], "little") / 2**64 < self.p

    def evaluate(self, theta: np.ndarray) -> Result:
        res = self.base.evaluate(theta)
        if not self.fails(theta):
            return res
        if self.mode == "raise":
            raise RuntimeError("injected failure")
        if self.mode == "status":
            return Result.failed(Status.CFL_BLOWUP, "injected CFL blow-up")
        res.scalars = {k: float("nan") for k in res.scalars}
        res.fields = {k: np.full_like(v, np.nan) for k, v in res.fields.items()}
        return res

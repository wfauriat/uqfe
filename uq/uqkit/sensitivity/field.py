r"""Sobol sensitivity of FIELD outputs: per-node maps and aggregated (generalised) indices.

For a field ``Y(u) in R^{n_nodes x n_comp}`` (optionally time-resolved) with ``FieldSpec`` inner
product ``<a, b>_W = sum_c a_c^T W b_c`` (no time weights):

* **Per-node maps.**  The ordinary Sobol indices of every node/component (and time step)
  ``S1_i[x]``, ``ST_i[x]`` (estimators of ``uqkit.sensitivity.sobol``), a variance map
  ``V[x]``, and ``interaction[x] = 1 - sum_i S1_i[x]`` (the share of variance carried by
  interactions).  Nodes whose variance is negligible (``V <= rel_floor * max V``, or the
  output is constant) get indices 0 and are flagged in ``dead`` (never NaN).
* **Aggregated / generalised indices** (Gamboa, Janon, Klein & Lagnoux 2014; Lamboni et al.
  2011): with partial variances ``V_i[x] = Var(E[Y[x] | U_i])`` and ``V[x] = Var Y[x]``::

      S_i^W  =  E || E[Y|U_i] - E Y ||_W^2 / E || Y - E Y ||_W^2
             =  sum_x w_x V_i[x] / sum_x w_x V[x]            (diagonal W)
             =  sum_x [ w_x V[x] / sum_y w_y V[y] ] S_i[x]   (variance-weighted mean of the maps)

  and likewise ``ST_i^W`` from ``E[Var(Y|U_~i)]``.  For a sparse (non-diagonal) ``W`` the
  same ratio of W-integrated quantities is estimated with ``<., .>_W`` directly (the maps
  themselves remain pointwise).  By linearity the aggregated indices are exactly the
  variance-weighted combination of the per-node ones.

Inputs are Saltelli blocks (``A, B, AB_i``) in the unit cube; ``field_sobol`` evaluates the
model, ``field_sobol_from_samples`` / ``field_sobol_from_dataset`` reuse pre-evaluated data
(e.g. a ``Study`` with ``SaltelliMatrices``).  Bootstrap intervals (``n_boot``, default 100)
resample the row-tuples.  Failed rows are dropped tuple-wise and counted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from uqkit.core.fields import FieldSpec
from uqkit.design.saltelli import SaltelliLayout, SaltelliMatrices
from uqkit.sensitivity._adapters import ModelFunction
from uqkit.sensitivity._results import to_jsonable
from uqkit.sensitivity.sobol import (
    _REL_FLOOR,
    _blocks_from_stacked,
    _ci,
    _space,
    clean_blocks,
    normalise,
    partial_variances,
)

__all__ = ["FieldSobolResult", "field_sobol", "field_sobol_from_dataset",
           "field_sobol_from_samples"]


@dataclass(frozen=True, eq=False)
class FieldSobolResult:
    """Per-node maps ``S1, ST (d, *sample_shape)``, ``variance, mean, interaction, dead``
    (``sample_shape``) and aggregated indices ``S1_agg, ST_agg (d,)`` with bootstrap
    intervals ``(2, d)`` (``None`` if ``n_boot == 0``; maps get ``S1_ci, ST_ci``
    ``(2, d, *sample_shape)``)."""

    names: tuple[str, ...]
    field: str
    S1: np.ndarray
    ST: np.ndarray
    interaction: np.ndarray
    variance: np.ndarray
    mean: np.ndarray
    dead: np.ndarray
    S1_agg: np.ndarray
    ST_agg: np.ndarray
    total_variance: float
    S1_ci: np.ndarray | None = None
    ST_ci: np.ndarray | None = None
    S1_agg_ci: np.ndarray | None = None
    ST_agg_ci: np.ndarray | None = None
    estimator: str = "saltelli"
    N: int = 0
    N_dropped: int = 0
    n_eval: int = 0
    n_failed: int = 0
    level: float = 0.95
    n_boot: int = 0

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)

    def ranking(self, kind: str = "ST_agg") -> list[str]:
        v = np.asarray(getattr(self, kind))
        return [self.names[i] for i in np.argsort(-v, kind="stable")]

    def aggregate_from_maps(self, spec: FieldSpec, kind: str = "S1") -> np.ndarray:
        """Variance-weighted combination of the per-node maps (diagonal ``W`` only); equals
        ``S1_agg`` / ``ST_agg``."""
        if not spec.is_diagonal:
            raise ValueError("variance-weighted map combination needs diagonal weights")
        wv = _wfull(spec) * self.variance
        return (getattr(self, kind) * wv).reshape(len(self.names), -1).sum(1) / wv.sum()


def _wfull(spec: FieldSpec) -> np.ndarray:
    """Weights broadcast to the sample shape (diagonal weights on the node axis)."""
    w = np.asarray(spec.weights)[:, None] * np.ones(spec.n_comp)
    return np.broadcast_to(w, spec.sample_shape)


def _agg(p: dict[str, np.ndarray], wf: np.ndarray, floor_agg: float, k: int
         ) -> tuple[np.ndarray, np.ndarray]:
    axes = tuple(range(-k, 0))
    V = np.sum(p["V"] * wf, axis=axes)
    if V <= floor_agg:
        z = np.zeros(len(p["Vi"]))
        return z, z.copy()
    return (np.sum(p["Vi"] * wf, axis=axes) / V, np.sum(p["VT"] * wf, axis=axes) / V)


def field_sobol_from_blocks(blocks: dict[str, np.ndarray], spec: FieldSpec,
                            names: list[str] | None = None, estimator: str = "saltelli",
                            n_boot: int = 100, level: float = 0.95,
                            rng: np.random.Generator | None = None,
                            rel_floor: float = 1e-12, n_eval: int | None = None
                            ) -> FieldSobolResult:
    """Field Sobol maps / aggregated indices from blocks ``A, B (N, *shape)``,
    ``AB (d, N, *shape)`` (see module docstring)."""
    blocks = {k: np.asarray(v, dtype=float) for k, v in blocks.items() if k != "BA"}
    N_req, d = len(blocks["A"]), len(blocks["AB"])
    if blocks["A"].shape[1:] != spec.sample_shape:
        raise ValueError(f"block samples {blocks['A'].shape[1:]} != spec {spec.sample_shape}")
    blocks, n_failed, n_dropped = clean_blocks(blocks)
    rng = rng if rng is not None else np.random.default_rng(0)
    fA, fB, fAB = blocks["A"], blocks["B"], blocks["AB"]
    k = len(spec.sample_shape)
    p = partial_variances(fA, fB, fAB, None, estimator)
    floor = np.maximum(_REL_FLOOR * p["m0"] ** 2, rel_floor * p["V"].max())
    s = normalise(p, floor)
    dead = p["V"] <= floor
    diag = spec.is_diagonal
    wf = _wfull(spec) if diag else None

    def aggregate(pp, A_, B_, AB_):
        if diag:
            return _agg(pp, wf, 0.0, k)
        prod = lambda a, b: np.mean(spec.inner(a, b))  # noqa: E731
        q = partial_variances(A_, B_, AB_, None, estimator, prod)
        return normalise(q, 0.0)["S1"], normalise(q, 0.0)["ST"]

    a1, aT = aggregate(p, fA, fB, fAB)
    total = float(np.sum(p["V"] * wf)) if diag else float(
        0.5 * (np.mean(spec.inner(fA - p["m0"], fA - p["m0"]))
               + np.mean(spec.inner(fB - p["m0"], fB - p["m0"]))))
    kw: dict[str, Any] = {}
    if n_boot > 0:
        bs1, bst, ba1, baT = [], [], [], []
        for _ in range(n_boot):
            idx = rng.integers(len(fA), size=len(fA))
            A_, B_, AB_ = fA[idx], fB[idx], fAB[:, idx]
            pp = partial_variances(A_, B_, AB_, None, estimator)
            sb = normalise(pp, floor)
            bs1.append(sb["S1"])
            bst.append(sb["ST"])
            x1, xT = aggregate(pp, A_, B_, AB_)
            ba1.append(x1)
            baT.append(xT)
        kw = {"S1_ci": _ci(np.stack(bs1), level), "ST_ci": _ci(np.stack(bst), level),
              "S1_agg_ci": _ci(np.stack(ba1), level), "ST_agg_ci": _ci(np.stack(baT), level)}
    interaction = np.where(dead, 0.0, 1.0 - s["S1"].sum(0))
    nb = 2 + d
    return FieldSobolResult(
        tuple(names or [f"x{i}" for i in range(d)]), spec.name, s["S1"], s["ST"], interaction,
        p["V"], p["m0"], dead, a1, aT, total, estimator=estimator, N=len(fA),
        N_dropped=n_dropped, n_eval=nb * N_req if n_eval is None else n_eval,
        n_failed=n_failed, level=level, n_boot=n_boot, **kw)


def field_sobol_from_samples(Y: np.ndarray, d: int, spec: FieldSpec,
                             names: list[str] | None = None, second_order: bool = False,
                             **kw) -> FieldSobolResult:
    """As :func:`field_sobol_from_blocks` from the stacked outputs ``Y (N n_blocks, *shape)``
    of a ``SaltelliMatrices`` design (layout ``A, B, AB_1..AB_d[, BA_1..BA_d]``; the ``BA``
    blocks of a second-order design are ignored)."""
    Y = np.asarray(Y, dtype=float)
    nb = SaltelliLayout(1, d, second_order).n_blocks
    if len(Y) % nb or len(Y) == 0:
        raise ValueError(f"number of rows must be a positive multiple of {nb}")
    return field_sobol_from_blocks(_blocks_from_stacked(Y, len(Y) // nb, d, second_order),
                                   spec, names, **kw)


def field_sobol_from_dataset(ds, field: str, second_order: bool = False,
                             **kw) -> FieldSobolResult:
    """Field Sobol analysis of a ``Dataset`` whose rows follow the Saltelli layout (failed
    rows hold NaN and are dropped tuple-wise)."""
    d = ds.space.d
    nb = SaltelliLayout(1, d, second_order).n_blocks
    if len(ds) % nb or len(ds) == 0:
        raise ValueError(f"number of rows must be a positive multiple of {nb}")
    blocks = _blocks_from_stacked(np.asarray(ds.fields[field]), len(ds) // nb, d, second_order)
    return field_sobol_from_blocks(blocks, ds.field_specs[field], list(ds.space.names), **kw)


def field_sobol(model, N: int, rng: np.random.Generator, field: str | None = None,
                spec: FieldSpec | None = None, d: int | None = None,
                estimator: str = "saltelli", n_boot: int = 100, level: float = 0.95,
                names: list[str] | None = None, base: str = "sobol", executor: Any = None,
                rel_floor: float = 1e-12) -> FieldSobolResult:
    """Run a Saltelli design (``N (d+2)`` evaluations) on a field output and analyse it.

    ``model`` is a ``Model`` (``field`` selects the output) or a callable ``U -> (n, *shape)``
    (then ``spec`` and ``d`` are required)."""
    if hasattr(model, "evaluate"):
        fn = ModelFunction(model, field, executor)
        if not fn.is_field:
            raise ValueError(f"{fn.output!r} is not a field output")
        spec, d = fn.spec, fn.d
        names = names or list(model.space.names)
    else:
        if spec is None or d is None:
            raise ValueError("spec and d are required for a plain callable")
        fn = model
    U = SaltelliMatrices(False, base).generate(_space(d, names), N * (d + 2), rng)
    Y = np.asarray(fn(U), dtype=float)
    return field_sobol_from_samples(Y, d, spec, names, estimator=estimator, n_boot=n_boot,
                                    level=level, rng=rng, rel_floor=rel_floor)

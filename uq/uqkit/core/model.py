"""Protocols: ``Model`` (solver side) and ``Design`` (sampling plans, implemented in stage B)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from uqkit.core.fields import FieldSpec
from uqkit.core.params import ParamSpace
from uqkit.core.results import Result

__all__ = ["Model", "Design"]


@runtime_checkable
class Model(Protocol):
    """A forward model: ``theta -> Result``.

    Must be a deterministic function of ``theta`` (stochastic models take their seed as a
    parameter) and picklable (process pools use ``spawn``).  Optional extras, not part of the
    protocol: ``config() -> dict`` (hashed for resumability), ``evaluate_batch``, ``gradient``.
    """

    space: ParamSpace
    scalar_names: list[str]
    field_specs: dict[str, FieldSpec]
    fidelity: int
    cost_estimate: float

    def evaluate(self, theta: np.ndarray) -> Result: ...


@runtime_checkable
class Design(Protocol):
    """Sampling plan in the unit cube (implemented in the ``design`` package)."""

    def generate(self, space: ParamSpace, n: int, rng: np.random.Generator,
                 existing: np.ndarray | None = None) -> np.ndarray:
        """Return ``n`` NEW points ``(n, d)`` in ``[0,1]^d``, aware of ``existing`` points."""
        ...

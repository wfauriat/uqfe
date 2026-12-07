"""Run outcome types: ``Status`` and ``Result`` (failure is data)."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["Status", "Result"]


class Status(enum.IntEnum):
    """Outcome of a single model run."""

    OK = 0
    CFL_BLOWUP = 1
    MESH_FAIL = 2
    NO_CONVERGENCE = 3
    TIMEOUT = 4
    OTHER = 9


@dataclass
class Result:
    """Output of ``Model.evaluate``.

    ``meta`` may carry ``schema_version, config_hash, code_version, seed, fidelity, message``.
    """

    scalars: dict[str, float] = field(default_factory=dict)
    fields: dict[str, np.ndarray] = field(default_factory=dict)
    status: Status = Status.OK
    cost: float = float("nan")
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == Status.OK

    @classmethod
    def failed(cls, status: Status = Status.OTHER, message: str = "", **meta: Any) -> Result:
        """A failed result with a message (no outputs)."""
        return cls(status=Status(status), meta={"message": message, **meta})

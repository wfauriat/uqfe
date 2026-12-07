"""Run outcome codes.

The numeric values mirror ``uqkit.core.results.Status`` (contract point of PLAN §3, checked by a contract test) without
importing ``uqkit``: the solver and the UQ library stay independent.
"""

from __future__ import annotations

import enum

__all__ = ["Status", "SolverFailure"]


class Status(enum.IntEnum):
    """Outcome of one solver run."""

    OK = 0
    CFL_BLOWUP = 1
    MESH_FAIL = 2
    NO_CONVERGENCE = 3
    TIMEOUT = 4
    OTHER = 9


class SolverFailure(RuntimeError):
    """A run that failed in a known way; carries the ``Status`` to report (failures are data, not NaN)."""

    def __init__(self, status: Status, message: str, **info) -> None:
        super().__init__(f"{status.name}: {message}")
        self.status, self.message, self.info = Status(status), message, info

"""Factorised sparse linear solvers behind one small interface (SuperLU today; PARDISO / AMG can slot in later)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = ["Factorized", "factorize"]


class Factorized:
    """``solve(b)`` for ``b (n,)`` or ``(n, m)`` with a matrix factorised once."""

    def __init__(self, A: sp.spmatrix, method: str = "superlu", ordering: str = "COLAMD") -> None:
        if method != "superlu":
            raise NotImplementedError(f"linear solver {method!r}")
        self.shape = A.shape
        self._lu = spla.splu(sp.csc_matrix(A), permc_spec=ordering)

    def solve(self, b: np.ndarray) -> np.ndarray:
        return self._lu.solve(np.asarray(b, float))


def factorize(A: sp.spmatrix, method: str = "superlu", ordering: str = "COLAMD") -> Factorized:
    return Factorized(A, method, ordering)

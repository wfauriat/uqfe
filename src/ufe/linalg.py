"""Factorised sparse linear solvers behind one small interface (SuperLU today; PARDISO / AMG can slot in later).

Real or complex matrices (complex: shift-invert eigen-solves, S3); ``solve(b, trans="T")`` solves with the transpose
(the hook for adjoint solves).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = ["Factorized", "factorize"]


class Factorized:
    """``solve(b)`` for ``b (n,)`` or ``(n, m)`` with a matrix factorised once.

    Raises ``RuntimeError`` (from SuperLU) when the matrix is exactly singular."""

    def __init__(self, A: sp.spmatrix, method: str = "superlu", ordering: str = "COLAMD") -> None:
        if method != "superlu":
            raise NotImplementedError(f"linear solver {method!r}")
        self.shape = A.shape
        A = sp.csc_matrix(A)
        self.complex = np.iscomplexobj(A.data)
        self._lu = spla.splu(A, permc_spec=ordering)
        self.n_solves = 0                                       # right-hand sides solved so far (cost accounting)

    def solve(self, b: np.ndarray, trans: str = "N") -> np.ndarray:
        b = np.asarray(b)
        self.n_solves += 1 if b.ndim == 1 else b.shape[1]
        if np.iscomplexobj(b) and not self.complex:            # real factor, complex right-hand side
            return self._lu.solve(np.ascontiguousarray(b.real), trans) + 1j * self._lu.solve(
                np.ascontiguousarray(b.imag), trans)
        return self._lu.solve(np.asarray(b, complex if self.complex else float), trans)


def factorize(A: sp.spmatrix, method: str = "superlu", ordering: str = "COLAMD") -> Factorized:
    return Factorized(A, method, ordering)

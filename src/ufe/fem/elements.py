"""Lagrange P_k bases on the reference triangle in barycentric form.

Reference coordinates ``xi = (L1, L2)``, ``L0 = 1 - xi1 - xi2``.  Local node order:
P1: vertices 0, 1, 2.  P2: vertices 0, 1, 2, then midpoints of the edges opposite vertex 0, 1, 2, i.e.
``(v1, v2), (v2, v0), (v0, v1)`` (the mesh's local edge convention).
"""

from __future__ import annotations

import numpy as np

__all__ = ["lagrange", "n_local", "DL_DXI"]

DL_DXI = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])     # d L_i / d xi_j


def n_local(k: int) -> int:
    return {1: 3, 2: 6}[_check(k)]


def _check(k: int) -> int:
    if k not in (1, 2):
        raise NotImplementedError(f"Lagrange order k={k} (implemented: 1, 2)")
    return k


def lagrange(k: int, L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Values ``(nq, nloc)`` and reference gradients ``(nq, nloc, 2)`` (w.r.t. ``xi``) at barycentric points."""
    _check(k)
    L = np.atleast_2d(np.asarray(L, float))
    L0, L1, L2 = L.T
    z, o = np.zeros_like(L0), np.ones_like(L0)
    if k == 1:
        phi = np.stack([L0, L1, L2], axis=1)
        dL = np.stack([np.stack([o, z, z], 1), np.stack([z, o, z], 1), np.stack([z, z, o], 1)], axis=1)
    else:
        phi = np.stack([L0 * (2 * L0 - 1), L1 * (2 * L1 - 1), L2 * (2 * L2 - 1),
                        4 * L1 * L2, 4 * L2 * L0, 4 * L0 * L1], axis=1)
        dL = np.stack([np.stack([4 * L0 - 1, z, z], 1), np.stack([z, 4 * L1 - 1, z], 1),
                       np.stack([z, z, 4 * L2 - 1], 1), np.stack([z, 4 * L2, 4 * L1], 1),
                       np.stack([4 * L2, z, 4 * L0], 1), np.stack([4 * L1, 4 * L0, z], 1)], axis=1)
    return phi, dL @ DL_DXI

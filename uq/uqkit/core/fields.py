"""Field data model: ``FieldSpec`` carries the L2 inner product, never the mesh topology."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp

from uqkit.core.hashing import array_digest

__all__ = ["FieldSpec", "mesh_hash"]



def mesh_hash(*arrays: Any) -> str:
    """Helper to build a ``mesh_id`` from arrays (coordinates, weights, ...)."""
    import hashlib

    h = hashlib.sha256()
    for a in arrays:
        if sp.issparse(a):
            c = sp.csr_matrix(a)
            c.sort_indices()
            for part in (c.data, c.indices, c.indptr):
                h.update(array_digest(part).encode())
        else:
            h.update(array_digest(a).encode())
    return h.hexdigest()[:16]


@dataclass(frozen=True, eq=False)
class FieldSpec:
    """Description of a (possibly vector/time-resolved) field on a fixed node set.

    One sample is ``(n_nodes, n_comp)`` or ``(nt, n_nodes, n_comp)``.  ``weights`` is either a
    1D vector of positive lumped weights or a sparse SPD mass matrix; the inner product is
    ``<a, b> = sum_c a_c^T W b_c``.  ``coords`` are reference (template-mesh) coordinates for
    plotting/observation only.  ``mesh_id`` identifies the discretisation.
    """

    name: str
    n_nodes: int
    weights: Any
    mesh_id: str
    n_comp: int = 1
    coords: np.ndarray | None = None
    t: np.ndarray | None = None
    layout: Literal["template_dof", "grid"] = "template_dof"

    def __post_init__(self) -> None:
        w = self.weights
        if sp.issparse(w):
            w = sp.csr_matrix(w, dtype=float)
            if w.shape != (self.n_nodes, self.n_nodes):
                raise ValueError("sparse weights must be (n_nodes, n_nodes)")
            if abs(w - w.T).max() > 1e-12 * max(1.0, abs(w).max()):
                raise ValueError("sparse weights must be symmetric")
            if np.any(w.diagonal() <= 0):
                raise ValueError("weights must have a positive diagonal (SPD)")
        else:
            w = np.asarray(w, dtype=float)
            if w.shape != (self.n_nodes,):
                raise ValueError("diagonal weights must have shape (n_nodes,)")
            if not np.all(w > 0) or not np.all(np.isfinite(w)):
                raise ValueError("diagonal weights must be finite and strictly positive")
        object.__setattr__(self, "weights", w)
        if self.coords is not None:
            c = np.asarray(self.coords, dtype=float)
            if c.ndim != 2 or c.shape[0] != self.n_nodes:
                raise ValueError("coords must be (n_nodes, dim)")
            object.__setattr__(self, "coords", c)
        if self.t is not None:
            object.__setattr__(self, "t", np.asarray(self.t, dtype=float).reshape(-1))
        if self.layout not in ("template_dof", "grid"):
            raise ValueError("layout must be 'template_dof' or 'grid'")
        if self.n_comp < 1 or self.n_nodes < 1:
            raise ValueError("n_nodes and n_comp must be >= 1")

    @property
    def nt(self) -> int | None:
        return None if self.t is None else int(self.t.size)

    @property
    def sample_shape(self) -> tuple[int, ...]:
        """Shape of one sample."""
        base = (self.n_nodes, self.n_comp)
        return base if self.t is None else (self.nt, *base)

    @property
    def is_diagonal(self) -> bool:
        return not sp.issparse(self.weights)

    def apply_weights(self, a: np.ndarray) -> np.ndarray:
        """``W a`` along the node axis (axis -2) of an array ``(..., n_nodes, n_comp)``."""
        a = np.asarray(a, dtype=float)
        if self.is_diagonal:
            return a * self.weights[:, None]
        front = np.moveaxis(a, -2, 0)
        out = (self.weights @ front.reshape(self.n_nodes, -1)).reshape(front.shape)
        return np.moveaxis(out, 0, -2)

    def inner(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """W-inner product, summed over the trailing sample axes (``(n_nodes, n_comp)`` or
        ``(nt, n_nodes, n_comp)``); leading axes broadcast.  No time weights are applied."""
        k = len(self.sample_shape)
        return np.sum(np.asarray(a, dtype=float) * self.apply_weights(b),
                      axis=tuple(range(-k, 0)))

    def to_config(self) -> dict[str, Any]:
        return {"name": self.name, "n_nodes": self.n_nodes, "n_comp": self.n_comp,
                "mesh_id": self.mesh_id, "layout": self.layout, "diagonal": self.is_diagonal,
                "has_coords": self.coords is not None, "nt": self.nt}

    def fingerprint(self) -> str:
        """Digest of everything defining the inner product and axes (arrays included)."""
        return mesh_hash(self.weights, *(x for x in (self.coords, self.t) if x is not None))

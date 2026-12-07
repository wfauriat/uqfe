"""Lagrange finite-element space on a mesh with a geometry map, and its evaluation operators.

Global dof numbering: P1 = vertices; P2 = vertices ``[0, nv)`` then edges ``[nv, nv + ne)`` (P1 dofs are the first
P2 dofs).  Every bilinear form is ``Aᵀ W B`` with ``A, B`` sparse *evaluation operators* (basis values or physical
gradients at all quadrature points, shape ``(nt * nq, ndof)``) and ``W = diag(|cell| * w)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import scipy.sparse as sp

from ufe.fem.elements import lagrange, n_local
from ufe.fem.geometry import GeometryMap, GeoQuad
from ufe.fem.quadrature import triangle_rule
from ufe.mesh.core import Mesh

__all__ = ["Space", "EvalOps", "form"]


@dataclass
class EvalOps:
    """Evaluation operators of a space at the points of one quadrature rule (rows ordered cell-major)."""

    val: sp.csr_matrix
    dx: sp.csr_matrix
    dy: sp.csr_matrix
    wq: np.ndarray            # (nt * nq,) quadrature weights times |cell|
    xq: np.ndarray            # (nt * nq, 2) physical quadrature points
    phys_grad: np.ndarray     # (nt, nq, nloc, 2) physical gradients of the local basis
    phi: np.ndarray           # (nq, nloc) reference basis values
    geo: GeoQuad


def form(A: sp.spmatrix, B: sp.spmatrix, wq: np.ndarray, coeff: np.ndarray | None = None) -> sp.csr_matrix:
    """``Aᵀ diag(wq * coeff) B`` (coefficients are fields: values at the quadrature points)."""
    w = wq if coeff is None else wq * coeff
    return (A.T @ sp.diags(w) @ B).tocsr()


class Space:
    def __init__(self, mesh: Mesh, k: int = 2, geometry: GeometryMap | int = 1) -> None:
        self.mesh, self.k = mesh, k
        self.geometry = geometry if isinstance(geometry, GeometryMap) else GeometryMap(mesh, geometry)
        self.nloc = n_local(k)
        self._ops: dict[int, EvalOps] = {}

    @cached_property
    def cell_dofs(self) -> np.ndarray:
        m = self.mesh
        if self.k == 1:
            return m.cells
        return np.ascontiguousarray(np.hstack([m.cells, m.nv + m.cell_edges]), dtype=np.int64)

    @property
    def ndof(self) -> int:
        return self.mesh.nv + (self.mesh.ne if self.k == 2 else 0)

    @cached_property
    def dof_coords(self) -> np.ndarray:
        """Physical position of the dofs (edge dofs of curved cells lie on the curve)."""
        if self.k == 1:
            return self.mesh.points
        return np.vstack([self.mesh.points, self.geometry.edge_nodes])

    def dofs_on(self, tags: str | list[str]) -> np.ndarray:
        """Sorted dofs on the boundary facets carrying ``tags`` (vertices and, for P2, edge dofs)."""
        m = self.mesh
        f = m.facets_of(tags)
        d = [np.unique(f)]
        if self.k == 2:
            tags_l = [tags] if isinstance(tags, str) else list(tags)
            et = m.edge_tags
            d.append(m.nv + np.array([e for e, t in et.items() if t in tags_l], dtype=np.int64))
        return np.unique(np.concatenate(d)).astype(np.int64)

    def interpolate(self, f) -> np.ndarray:
        """Nodal interpolant of ``f(x (n, 2)) -> (n,) or (n, c)``."""
        return np.asarray(f(self.dof_coords), float)

    def ops(self, degree: int = 5) -> EvalOps:
        """Evaluation operators for the rule of the given degree (cached)."""
        if degree not in self._ops:
            self._ops[degree] = self._build_ops(degree)
        return self._ops[degree]

    def _build_ops(self, degree: int) -> EvalOps:
        L, w = triangle_rule(degree)
        geo = self.geometry.at(L, w)
        phi, dref = lagrange(self.k, L)
        nt, nq, nl = self.mesh.nt, len(w), self.nloc
        G = np.einsum("qaj,tqjd->tqad", dref, geo.invJ)               # physical gradients (nt, nq, nl, 2)
        rows = np.repeat(np.arange(nt * nq), nl)
        cols = np.repeat(self.cell_dofs, nq, axis=0).ravel()
        shape = (nt * nq, self.ndof)
        val = sp.csr_matrix((np.tile(phi, (nt, 1)).ravel(), (rows, cols)), shape=shape)
        dx = sp.csr_matrix((G[..., 0].reshape(-1), (rows, cols)), shape=shape)
        dy = sp.csr_matrix((G[..., 1].reshape(-1), (rows, cols)), shape=shape)
        return EvalOps(val, dx, dy, geo.wdet.ravel(), geo.x.reshape(-1, 2), np.ascontiguousarray(G),
                       np.ascontiguousarray(phi), geo)

    # -- norms (verification) --------------------------------------------------------------------------------
    def l2_error(self, uh: np.ndarray, exact, degree: int = 8) -> float:
        """``|| u_h - u ||_{L2}`` for a scalar or vector field ``uh (ndof,)`` / ``(ndof, c)``."""
        o = self.ops(degree)
        e = o.val @ uh - np.asarray(exact(o.xq), float).reshape((len(o.wq),) + np.shape(uh)[1:])
        return float(np.sqrt(np.sum(o.wq[:, None] * e.reshape(len(o.wq), -1) ** 2)))

    def h1_error(self, uh: np.ndarray, exact_grad, degree: int = 8) -> float:
        """``| u_h - u |_{H1}``; ``exact_grad(x) -> (n, 2)`` (scalar) or ``(n, c, 2)`` (vector)."""
        o = self.ops(degree)
        g = np.stack([o.dx @ uh, o.dy @ uh], axis=-1)
        e = g - np.asarray(exact_grad(o.xq), float).reshape(g.shape)
        return float(np.sqrt(np.sum(o.wq[:, None] * e.reshape(len(o.wq), -1) ** 2)))

    def integrate(self, uh: np.ndarray, degree: int = 5) -> float:
        o = self.ops(degree)
        return float(o.wq @ (o.val @ uh))

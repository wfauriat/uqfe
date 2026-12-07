"""Geometry map reference triangle -> physical cell: affine (order 1) or isoparametric P2 (order 2).

With order 2 the edge nodes of boundary edges whose tag carries an exact curve (``mesh.curves``) are projected onto
the curve; all other cells stay exactly affine (their Jacobian is computed from the vertices only), so straight
cells are bit-identical between orders 1 and 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ufe.fem.elements import lagrange
from ufe.mesh.core import Mesh, MeshError

__all__ = ["GeometryMap", "GeoQuad"]


@dataclass
class GeoQuad:
    """Geometry evaluated at the points of a quadrature rule: physical points ``x (nt, nq, 2)``, Jacobian
    ``J (nt, nq, 2, 2)`` (``J[..., i, j] = d x_i / d xi_j``), ``detJ``, ``invJ`` and ``wdet = |cell area| * w``."""

    L: np.ndarray
    w: np.ndarray
    x: np.ndarray
    J: np.ndarray
    detJ: np.ndarray
    invJ: np.ndarray
    wdet: np.ndarray


class GeometryMap:
    def __init__(self, mesh: Mesh, order: int = 1) -> None:
        if order not in (1, 2):
            raise NotImplementedError(f"geometry order {order} (implemented: 1, 2)")
        self.mesh, self.order = mesh, order

    @cached_property
    def edge_nodes(self) -> np.ndarray:
        """``(ne, 2)`` physical position of the edge nodes (midpoint, or its projection onto a tagged curve)."""
        m = self.mesh
        X = 0.5 * (m.points[m.edge_vertices[:, 0]] + m.points[m.edge_vertices[:, 1]])
        if self.order == 2 and m.curves:
            et = m.edge_tags
            for tag, curve in m.curves.items():
                idx = np.array([e for e, t in et.items() if t == tag], dtype=np.int64)
                if len(idx):
                    X[idx] = curve.project(X[idx])
        return X

    @cached_property
    def curved_cells(self) -> np.ndarray:
        """Indices of cells with at least one curved edge (empty for order 1)."""
        m = self.mesh
        if self.order == 1 or not m.curves:
            return np.zeros(0, np.int64)
        et = m.edge_tags
        curved_edges = np.array([e for e, t in et.items() if t in m.curves], dtype=np.int64)
        return np.where(np.isin(m.cell_edges, curved_edges).any(axis=1))[0]

    def at(self, L: np.ndarray, w: np.ndarray) -> GeoQuad:
        m = self.mesh
        P, T = m.points, m.cells
        phi1, dphi1 = lagrange(1, L)
        V = P[T]                                                        # (nt, 3, 2)
        x = np.einsum("qa,tad->tqd", phi1, V)
        a, b, c = V[:, 0], V[:, 1], V[:, 2]
        J1 = np.stack([np.stack([b[:, 0] - a[:, 0], c[:, 0] - a[:, 0]], -1),
                       np.stack([b[:, 1] - a[:, 1], c[:, 1] - a[:, 1]], -1)], axis=1)   # (nt, 2, 2)
        J = np.repeat(J1[:, None], len(w), axis=1)
        cc = self.curved_cells
        if len(cc):
            phi2, dphi2 = lagrange(2, L)
            X6 = np.concatenate([V[cc], self.edge_nodes[m.cell_edges[cc]]], axis=1)    # (ncc, 6, 2)
            x[cc] = np.einsum("qa,tad->tqd", phi2, X6)
            J[cc] = np.einsum("qaj,tai->tqij", dphi2, X6)
        detJ = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
        if np.any(detJ <= 0):
            raise MeshError(f"non-positive Jacobian in {int(np.any(detJ <= 0, axis=1).sum())} cell(s)")
        invJ = np.empty_like(J)
        invJ[..., 0, 0], invJ[..., 1, 1] = J[..., 1, 1] / detJ, J[..., 0, 0] / detJ
        invJ[..., 0, 1], invJ[..., 1, 0] = -J[..., 0, 1] / detJ, -J[..., 1, 0] / detJ
        wdet = (0.5 * detJ) * w[None, :]
        return GeoQuad(L, w, x, J, detJ, invJ, wdet)

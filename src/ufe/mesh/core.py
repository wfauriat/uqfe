"""Triangle mesh with string boundary tags and exact curve descriptors (for isoparametric cells)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

__all__ = ["Circle", "Mesh", "MeshError"]


class MeshError(ValueError):
    """Invalid mesh (reported as ``Status.MESH_FAIL`` by the runner)."""


@dataclass(frozen=True)
class Circle:
    """Exact boundary curve: circle of centre ``(cx, cy)`` and radius ``r``."""

    cx: float
    cy: float
    r: float

    def project(self, x: np.ndarray) -> np.ndarray:
        """Radial projection of points ``(n, 2)`` onto the circle (maps a chord midpoint to the arc midpoint)."""
        c = np.array([self.cx, self.cy])
        d = np.asarray(x, float) - c
        return c + d * (self.r / np.hypot(d[:, 0], d[:, 1]))[:, None]

    def distance(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        return np.abs(np.hypot(x[:, 0] - self.cx, x[:, 1] - self.cy) - self.r)


@dataclass(eq=False)
class Mesh:
    """Conforming triangle mesh.

    ``points (nv, 2)``, counter-clockwise ``cells (nt, 3)``, boundary ``facets (nf, 2)`` (vertex pairs) with string
    ``facet_tags (nf,)``, and ``curves``: tag -> exact curve for curved boundaries.  Topology convention: local edge
    ``i`` of a cell is opposite its vertex ``i``, i.e. ``(v1, v2), (v2, v0), (v0, v1)``; global edges are numbered in
    increasing order of the key ``min(v) * nv + max(v)``.
    """

    points: np.ndarray
    cells: np.ndarray
    facets: np.ndarray
    facet_tags: np.ndarray
    curves: dict[str, Circle] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.points = np.ascontiguousarray(self.points, dtype=float)
        self.cells = np.ascontiguousarray(self.cells, dtype=np.int64)
        self.facets = np.ascontiguousarray(self.facets, dtype=np.int64).reshape(-1, 2)
        self.facet_tags = np.asarray(self.facet_tags, dtype=str)
        self.validate()

    # -- checks ------------------------------------------------------------------------------------------------
    def validate(self) -> None:
        P, T = self.points, self.cells
        if P.ndim != 2 or P.shape[1] != 2 or T.ndim != 2 or T.shape[1] != 3:
            raise MeshError("points must be (nv, 2) and cells (nt, 3)")
        if T.min() < 0 or T.max() >= len(P):
            raise MeshError("cell vertex index out of range")
        if np.any(self.signed_area2 <= 0):
            raise MeshError(f"{int(np.sum(self.signed_area2 <= 0))} cell(s) not counter-clockwise or degenerate")
        if len(self.facet_tags) != len(self.facets):
            raise MeshError("one tag per facet expected")
        b = self.edge_vertices[self.boundary_edges]
        have = {tuple(e) for e in np.sort(self.facets, axis=1)}
        if have != {tuple(e) for e in b}:
            raise MeshError("facets must be exactly the boundary edges of the triangulation")
        for t in self.curves:
            if t not in self.tags:
                raise MeshError(f"curve given for unknown tag {t!r}")

    # -- geometry / topology ------------------------------------------------------------------------------------
    @property
    def nv(self) -> int:
        return len(self.points)

    @property
    def nt(self) -> int:
        return len(self.cells)

    @cached_property
    def signed_area2(self) -> np.ndarray:
        a, b, c = (self.points[self.cells[:, i]] for i in range(3))
        return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])

    @cached_property
    def _edges(self):
        T, nv = self.cells, self.nv
        e = np.sort(np.stack([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]], axis=1), axis=2)
        key = e[..., 0] * nv + e[..., 1]
        ukey, inv, cnt = np.unique(key.ravel(), return_inverse=True, return_counts=True)
        return np.column_stack([ukey // nv, ukey % nv]), inv.reshape(-1, 3), cnt

    @property
    def edge_vertices(self) -> np.ndarray:
        """``(ne, 2)`` vertex pairs (sorted) of the global edges."""
        return self._edges[0]

    @property
    def cell_edges(self) -> np.ndarray:
        """``(nt, 3)`` global edge index of the local edges (local edge i opposite vertex i)."""
        return self._edges[1]

    @property
    def ne(self) -> int:
        return len(self._edges[0])

    @cached_property
    def boundary_edges(self) -> np.ndarray:
        if np.any(self._edges[2] > 2):
            raise MeshError("non-manifold edge (shared by more than two cells)")
        return np.where(self._edges[2] == 1)[0]

    @cached_property
    def edge_tags(self) -> dict[int, str]:
        """Global edge index -> tag, for boundary edges."""
        nv = self.nv
        f = np.sort(self.facets, axis=1)
        key = f[:, 0] * nv + f[:, 1]
        ek = self.edge_vertices[:, 0] * nv + self.edge_vertices[:, 1]
        idx = np.searchsorted(ek, key)
        return dict(zip(idx.tolist(), self.facet_tags.tolist(), strict=True))

    @property
    def tags(self) -> list[str]:
        return sorted(set(self.facet_tags.tolist()))

    def facets_of(self, tags: str | list[str]) -> np.ndarray:
        tags = [tags] if isinstance(tags, str) else list(tags)
        unknown = set(tags) - set(self.tags)
        if unknown:
            raise KeyError(f"unknown boundary tag(s) {sorted(unknown)}; mesh has {self.tags}")
        return self.facets[np.isin(self.facet_tags, tags)]

    def vertices_of(self, tags: str | list[str]) -> np.ndarray:
        return np.unique(self.facets_of(tags))

    def h_cells(self) -> np.ndarray:
        """Longest edge of each cell."""
        P, T = self.points, self.cells
        e = [np.hypot(*(P[T[:, (i + 1) % 3]] - P[T[:, i]]).T) for i in range(3)]
        return np.max(e, axis=0)

    # -- identity / io ------------------------------------------------------------------------------------------
    @cached_property
    def mesh_id(self) -> str:
        """Digest of points, cells, facets, tags and curves (first 16 hex chars of sha256)."""
        h = hashlib.sha256()
        for a in (self.points, self.cells, self.facets):
            h.update(f"{a.dtype.str}|{a.shape}|".encode())
            h.update(np.ascontiguousarray(a).tobytes())
        h.update("|".join(self.facet_tags.tolist()).encode())
        h.update(repr(sorted((k, (c.cx, c.cy, c.r)) for k, c in self.curves.items())).encode())
        return h.hexdigest()[:16]

    def save(self, path) -> None:
        curves = np.array([[c.cx, c.cy, c.r] for c in self.curves.values()]).reshape(-1, 3)
        np.savez(path, points=self.points, cells=self.cells, facets=self.facets, facet_tags=self.facet_tags,
                 curve_tags=np.array(list(self.curves), dtype=str), curves=curves, mesh_id=self.mesh_id)

    @classmethod
    def load(cls, path) -> Mesh:
        z = np.load(path, allow_pickle=False)
        curves = {str(t): Circle(*map(float, c)) for t, c in zip(z["curve_tags"], z["curves"], strict=True)}
        m = cls(z["points"], z["cells"], z["facets"], z["facet_tags"], curves)
        if str(z["mesh_id"]) != m.mesh_id:
            raise MeshError(f"{path}: stored mesh_id {z['mesh_id']} does not match the content ({m.mesh_id})")
        return m

    @classmethod
    def from_triangulation(cls, points, cells, tagger, curves=None) -> Mesh:
        """Build from points/cells; ``tagger(a, b) -> array of str`` tags boundary edges from their end points."""
        points = np.asarray(points, float)
        cells = np.asarray(cells, np.int64)
        tmp = cls.__new__(cls)
        tmp.points, tmp.cells = points, cells
        ev, _, cnt = cls._edges.func(tmp)
        f = ev[cnt == 1]
        tags = np.asarray(tagger(points[f[:, 0]], points[f[:, 1]]), dtype=str)
        if np.any(tags == ""):
            raise MeshError(f"{int(np.sum(tags == ''))} boundary edge(s) could not be tagged")
        return cls(points, cells, f, tags, dict(curves or {}))

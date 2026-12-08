"""Triangle mesh with string boundary tags and exact curve descriptors (for isoparametric cells)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

__all__ = ["Circle", "Curve", "Ellipse", "Mesh", "MeshError"]


class MeshError(ValueError):
    """Invalid mesh (reported as ``Status.MESH_FAIL`` by the runner)."""


@dataclass(frozen=True)
class Circle:
    """Exact boundary curve: circle of centre ``(cx, cy)`` and radius ``r``."""

    cx: float
    cy: float
    r: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.r) and self.r > 0):
            raise MeshError(f"circle radius must be positive, got {self.r}")

    def project(self, x: np.ndarray) -> np.ndarray:
        """Radial projection of points ``(n, 2)`` onto the circle (maps a chord midpoint to the arc midpoint)."""
        c = np.array([self.cx, self.cy])
        d = np.asarray(x, float) - c
        return c + d * (self.r / np.hypot(d[:, 0], d[:, 1]))[:, None]

    def distance(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        return np.abs(np.hypot(x[:, 0] - self.cx, x[:, 1] - self.cy) - self.r)


@dataclass(frozen=True)
class Ellipse:
    """Exact boundary curve: ellipse of centre ``(cx, cy)``, semi-axes ``(rx, ry)`` and CCW rotation ``angle`` (rad)."""

    cx: float
    cy: float
    rx: float
    ry: float
    angle: float = 0.0

    def __post_init__(self) -> None:
        if not (np.isfinite(self.rx) and np.isfinite(self.ry) and self.rx > 0 and self.ry > 0):
            raise MeshError(f"ellipse semi-axes must be positive, got rx={self.rx}, ry={self.ry}")

    def project(self, x: np.ndarray) -> np.ndarray:
        """Parametric radial projection of points ``(n, 2)`` onto the ellipse.

        Maps the chord midpoint between ``phi_1`` and ``phi_2`` onto the exact parametric arc midpoint
        ``(phi_1 + phi_2) / 2`` in closed form, and reduces identically to :meth:`Circle.project` when ``rx == ry``.
        """
        pts = np.asarray(x, float)
        ca, sa = float(np.cos(self.angle)), float(np.sin(self.angle))
        dx, dy = pts[:, 0] - self.cx, pts[:, 1] - self.cy
        tx = ca * dx + sa * dy
        ty = -sa * dx + ca * dy
        phi = np.arctan2(ty / self.ry, tx / self.rx)
        ex, ey = self.rx * np.cos(phi), self.ry * np.sin(phi)
        return np.column_stack([self.cx + ca * ex - sa * ey, self.cy + sa * ex + ca * ey])

    def distance(self, x: np.ndarray) -> np.ndarray:
        """Orthogonal Euclidean distance from points ``(n, 2)`` to the ellipse (quadrant-reduced safeguarded Newton)."""
        pts = np.asarray(x, float)
        ca, sa = float(np.cos(self.angle)), float(np.sin(self.angle))
        dx, dy = pts[:, 0] - self.cx, pts[:, 1] - self.cy
        u = np.abs(ca * dx + sa * dy)
        v = np.abs(-sa * dx + ca * dy)
        lo = np.zeros_like(u)
        hi = np.full_like(u, 0.5 * np.pi)
        phi = np.arctan2(v / self.ry, u / self.rx)
        c2 = self.rx ** 2 - self.ry ** 2
        tol_f = 1e-15 * (self.rx ** 2 + self.ry ** 2)
        for _ in range(25):
            sp_, cp_ = np.sin(phi), np.cos(phi)
            f = -self.rx * u * sp_ + self.ry * v * cp_ + c2 * sp_ * cp_
            done = np.abs(f) <= tol_f
            if np.all(done):
                break
            lo = np.where((f > 0.0) & ~done, phi, lo)
            hi = np.where((f < 0.0) & ~done, phi, hi)
            fp = -self.rx * u * cp_ - self.ry * v * sp_ + c2 * (cp_ ** 2 - sp_ ** 2)
            safe = np.abs(fp) > 1e-30
            cand = phi - np.where(safe, f / np.where(safe, fp, 1.0), 0.0)
            in_bracket = safe & (cand > lo) & (cand < hi)
            phi = np.where(done, phi, np.where(in_bracket, cand, 0.5 * (lo + hi)))
        ex, ey = self.rx * np.cos(phi), self.ry * np.sin(phi)
        return np.hypot(u - ex, v - ey)


Curve = Circle | Ellipse


def _curve_digest_entry(c: Curve) -> tuple:
    if isinstance(c, Circle):
        return (c.cx, c.cy, c.r)
    if isinstance(c, Ellipse):
        return ("ellipse", c.cx, c.cy, c.rx, c.ry, c.angle)
    raise TypeError(f"unsupported curve descriptor {type(c)!r}")


@dataclass(eq=False)
class Mesh:
    """Conforming triangle mesh.

    ``points (nv, 2)``, counter-clockwise ``cells (nt, 3)``, boundary ``facets (nf, 2)`` (vertex pairs) with string
    ``facet_tags (nf,)``, ``curves``: tag -> exact curve for curved boundaries, and ``template_id``: digest of the
    reference template mesh (equal to ``mesh_id`` for an undeformed mesh, and preserved across morphed geometry
    samples).  Topology convention: local edge ``i`` of a cell is opposite its vertex ``i``, i.e.
    ``(v1, v2), (v2, v0), (v0, v1)``; global edges are numbered in increasing order of ``min(v) * nv + max(v)``.
    """

    points: np.ndarray
    cells: np.ndarray
    facets: np.ndarray
    facet_tags: np.ndarray
    curves: dict[str, Curve] = field(default_factory=dict)
    template_id: str | None = None

    def __post_init__(self) -> None:
        self.points = np.ascontiguousarray(self.points, dtype=float)
        self.cells = np.ascontiguousarray(self.cells, dtype=np.int64)
        self.facets = np.ascontiguousarray(self.facets, dtype=np.int64).reshape(-1, 2)
        self.facet_tags = np.asarray(self.facet_tags, dtype=str)
        self.validate()
        if self.template_id is None:
            self.template_id = self.mesh_id

    # -- checks ------------------------------------------------------------------------------------------------
    def validate(self) -> None:
        P, T = self.points, self.cells
        if P.ndim != 2 or P.shape[1] != 2 or T.ndim != 2 or T.shape[1] != 3:
            raise MeshError("points must be (nv, 2) and cells (nt, 3)")
        if not np.all(np.isfinite(P)):
            raise MeshError("mesh points contain non-finite coordinates")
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
        h.update(repr(sorted((k, _curve_digest_entry(c)) for k, c in self.curves.items())).encode())
        return h.hexdigest()[:16]

    def save(self, path) -> None:
        all_circles = all(isinstance(c, Circle) for c in self.curves.values())
        if all_circles:
            curves = np.array([[c.cx, c.cy, c.r] for c in self.curves.values()], dtype=float).reshape(-1, 3)
            extra = {}
        else:
            rows, kinds = [], []
            for c in self.curves.values():
                if isinstance(c, Circle):
                    rows.append([c.cx, c.cy, c.r, c.r, 0.0])
                    kinds.append("circle")
                else:
                    rows.append([c.cx, c.cy, c.rx, c.ry, c.angle])
                    kinds.append("ellipse")
            curves = np.array(rows, dtype=float).reshape(-1, 5)
            extra = {"curve_kinds": np.array(kinds, dtype=str)}
        np.savez(path, points=self.points, cells=self.cells, facets=self.facets, facet_tags=self.facet_tags,
                 curve_tags=np.array(list(self.curves), dtype=str), curves=curves, mesh_id=self.mesh_id,
                 template_id=self.template_id, **extra)

    @classmethod
    def load(cls, path) -> Mesh:
        z = np.load(path, allow_pickle=False)
        curves: dict[str, Curve] = {}
        if "curve_kinds" in z:
            for t, kind, row in zip(z["curve_tags"], z["curve_kinds"], z["curves"], strict=True):
                vals = list(map(float, row))
                curves[str(t)] = Circle(vals[0], vals[1], vals[2]) if str(kind) == "circle" else Ellipse(*vals)
        else:
            curves = {str(t): Circle(*map(float, c)) for t, c in zip(z["curve_tags"], z["curves"], strict=True)}
        tid = str(z["template_id"]) if "template_id" in z else None
        m = cls(z["points"], z["cells"], z["facets"], z["facet_tags"], curves, template_id=tid)
        if str(z["mesh_id"]) != m.mesh_id:
            raise MeshError(f"{path}: stored mesh_id {z['mesh_id']} does not match the content ({m.mesh_id})")
        return m

    @classmethod
    def from_triangulation(cls, points, cells, tagger, curves=None, template_id: str | None = None) -> Mesh:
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
        return cls(points, cells, f, tags, dict(curves or {}), template_id=template_id)

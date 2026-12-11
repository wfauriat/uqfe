"""Triangle mesh with string boundary tags and exact curve descriptors (for isoparametric cells)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

__all__ = ["Circle", "Curve", "Ellipse", "Mesh", "MeshError", "Naca4"]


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


@dataclass(frozen=True)
class Naca4:
    """Exact boundary curve: closed-TE NACA 4-digit airfoil pivoted at quarter-chord ``(cx, cy)``.

    ``angle`` is angle of attack in radians (positive = nose-up into ``+x`` flow, clockwise in ``(x, y)``).
    Uses the NASA TMR closed trailing-edge coefficient ``a4 = -0.1036`` so ``y_t(1) = 0``.
    """

    cx: float
    cy: float
    chord: float
    thickness: float = 0.12
    camber: float = 0.0
    camber_pos: float = 0.4
    angle: float = 0.0

    def __post_init__(self) -> None:
        vals = (self.cx, self.cy, self.chord, self.thickness, self.camber, self.camber_pos, self.angle)
        if not all(np.isfinite(v) for v in vals):
            raise MeshError(f"Naca4 parameters must be finite, got {vals}")
        if self.chord <= 0.0:
            raise MeshError(f"Naca4 chord must be positive, got {self.chord}")
        if not (0.01 <= self.thickness <= 0.45):
            raise MeshError(f"Naca4 thickness must be in [0.01, 0.45], got {self.thickness}")
        if not (-0.15 <= self.camber <= 0.15):
            raise MeshError(f"Naca4 camber must be in [-0.15, 0.15], got {self.camber}")
        if not (0.05 <= self.camber_pos <= 0.95):
            raise MeshError(f"Naca4 camber_pos must be in [0.05, 0.95], got {self.camber_pos}")

    def _camber(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m, p = self.camber, self.camber_pos
        if m == 0.0:
            z = np.zeros_like(s)
            return z, z
        left = s <= p
        yc = np.where(left, (m / (p * p)) * (2.0 * p * s - s * s),
                      (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * s - s * s))
        dyc = np.where(left, (2.0 * m / (p * p)) * (p - s),
                       (2.0 * m / ((1.0 - p) ** 2)) * (p - s))
        return yc, dyc

    def _surface_body_u(self, u: np.ndarray, side: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """Body-frame ``(xb, yb)`` for cosine parameter ``u in [0, pi]`` (``s = sin^2(u/2)``) and ``side``."""
        sh = np.sin(0.5 * u)
        s = sh * sh
        yt = 5.0 * self.thickness * (0.2969 * sh - 0.1260 * s - 0.3516 * s * s + 0.2843 * s ** 3 - 0.1036 * s ** 4)
        yc, dyc = self._camber(s)
        th = np.arctan(dyc)
        xb = self.chord * (s - 0.25 - side * yt * np.sin(th))
        yb = self.chord * (yc + side * yt * np.cos(th))
        return xb, yb

    def surface_body(self, s: np.ndarray, side: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """Body-frame ``(xb, yb)`` at chord fraction ``s in [0, 1]`` and ``side in {+1, -1}``."""
        s = np.clip(np.asarray(s, float), 0.0, 1.0)
        u = 2.0 * np.arcsin(np.sqrt(s))
        return self._surface_body_u(u, side)

    def body_to_world(self, xb: np.ndarray, yb: np.ndarray) -> np.ndarray:
        ca, sa = float(np.cos(self.angle)), float(np.sin(self.angle))
        return np.column_stack([self.cx + ca * xb + sa * yb, self.cy - sa * xb + ca * yb])

    def world_to_body(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(x, float).reshape(-1, 2)
        ca, sa = float(np.cos(self.angle)), float(np.sin(self.angle))
        dx, dy = pts[:, 0] - self.cx, pts[:, 1] - self.cy
        return ca * dx - sa * dy, sa * dx + ca * dy

    def surface(self, s: np.ndarray, side: np.ndarray | float) -> np.ndarray:
        """World coordinates ``(n, 2)`` at chord fraction ``s in [0, 1]`` and ``side in {+1, -1}``."""
        xb, yb = self.surface_body(s, side)
        return self.body_to_world(xb, yb)

    def le_point(self) -> np.ndarray:
        return self.body_to_world(np.array([-0.25 * self.chord]), np.array([0.0]))[0]

    def te_point(self) -> np.ndarray:
        return self.body_to_world(np.array([0.75 * self.chord]), np.array([0.0]))[0]

    def _closest_u_on_side(
        self, xb: np.ndarray, yb: np.ndarray, side: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Closest parameter ``u in [0, pi]`` and squared distance on the given surface(s)."""
        n = len(xb)
        if n == 0:
            return np.zeros(0), np.zeros(0)
        # Coarse 96-point cosine grid to bracket the global minimum
        ug = np.linspace(0.0, np.pi, 97)
        s_arr = np.broadcast_to(np.asarray(side, float), (n,))
        if np.all(s_arr == s_arr[0]):
            xg, yg = self._surface_body_u(ug, float(s_arr[0]))
            d2 = (xb[:, None] - xg[None, :]) ** 2 + (yb[:, None] - yg[None, :]) ** 2
        else:
            xg_p, yg_p = self._surface_body_u(ug, 1.0)
            xg_m, yg_m = self._surface_body_u(ug, -1.0)
            d2_p = (xb[:, None] - xg_p[None, :]) ** 2 + (yb[:, None] - yg_p[None, :]) ** 2
            d2_m = (xb[:, None] - xg_m[None, :]) ** 2 + (yb[:, None] - yg_m[None, :]) ** 2
            d2 = np.where(s_arr[:, None] > 0.0, d2_p, d2_m)
        idx = np.argmin(d2, axis=1)
        du = ug[1] - ug[0]
        lo = np.maximum(0.0, ug[idx] - du)
        hi = np.minimum(np.pi, ug[idx] + du)

        # Safeguarded golden-section refinement on [lo, hi] (exact to ~1e-14 without singular derivs)
        inv_phi = (np.sqrt(5.0) - 1.0) / 2.0
        inv_phi2 = (3.0 - np.sqrt(5.0)) / 2.0

        def eval_d2(u_val: np.ndarray) -> np.ndarray:
            xs, ys = self._surface_body_u(u_val, s_arr)
            return (xs - xb) ** 2 + (ys - yb) ** 2

        c = lo + inv_phi2 * (hi - lo)
        d = lo + inv_phi * (hi - lo)
        fc = eval_d2(c)
        fd = eval_d2(d)
        for _ in range(52):
            left = fc < fd
            lo_new = np.where(left, lo, c)
            hi_new = np.where(left, d, hi)
            c_new = np.where(left, lo_new + inv_phi2 * (hi_new - lo_new), d)
            d_new = np.where(left, c, lo_new + inv_phi * (hi_new - lo_new))
            fc_new = np.where(left, eval_d2(c_new), fd)
            fd_new = np.where(left, fc, eval_d2(d_new))
            lo, hi, c, d, fc, fd = lo_new, hi_new, c_new, d_new, fc_new, fd_new
        u_best = 0.5 * (lo + hi)
        d2_best = eval_d2(u_best)
        # Check exact endpoints u=0 and u=pi
        d2_0 = eval_d2(np.zeros(n))
        d2_pi = eval_d2(np.full(n, np.pi))
        u_best = np.where(d2_0 < d2_best, 0.0, u_best)
        d2_best = np.minimum(d2_best, d2_0)
        u_best = np.where(d2_pi < d2_best, np.pi, u_best)
        d2_best = np.minimum(d2_best, d2_pi)
        return u_best, d2_best

    def sdf(self, x: np.ndarray) -> np.ndarray:
        """Signed Euclidean distance to the airfoil (negative inside, positive outside)."""
        xb, yb = self.world_to_body(x)
        _, d2_p = self._closest_u_on_side(xb, yb, 1.0)
        _, d2_m = self._closest_u_on_side(xb, yb, -1.0)
        dist = np.sqrt(np.minimum(d2_p, d2_m))
        # Exact inside test in body frame using chord fraction s = xb / chord + 0.25
        s_raw = xb / self.chord + 0.25
        in_x = (s_raw > 0.0) & (s_raw < 1.0)
        s_clip = np.clip(s_raw, 0.0, 1.0)
        u_clip = 2.0 * np.arcsin(np.sqrt(s_clip))
        _, y_up = self._surface_body_u(u_clip, 1.0)
        _, y_lo = self._surface_body_u(u_clip, -1.0)
        inside = in_x & (yb >= y_lo) & (yb <= y_up)
        return np.where(inside, -dist, dist)

    def polyline_segments(self, n_per_side: int = 80) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(seg_a, seg_b)`` segment endpoints ``(2*n_per_side, 2)`` approximating the closed airfoil."""
        u = np.linspace(0.0, np.pi, n_per_side + 1)
        xu, yu = self._surface_body_u(u, 1.0)
        xl, yl = self._surface_body_u(u[::-1], -1.0)
        pu = self.body_to_world(xu, yu)
        pl = self.body_to_world(xl, yl)
        ring = np.vstack([pu[:-1], pl[:-1]])
        return ring, np.roll(ring, -1, axis=0)

    def fast_sdf(self, x: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> np.ndarray:
        """Fast vectorized signed distance using precomputed polyline segments (for DistMesh inner loops)."""
        pts = np.asarray(x, float).reshape(-1, 2)
        ab = seg_b - seg_a
        ab2 = np.maximum(np.sum(ab * ab, axis=1), 1e-30)
        # Chunk over points to keep peak memory small
        n = len(pts)
        dist = np.empty(n, dtype=float)
        for i0 in range(0, n, 2048):
            q = pts[i0:i0 + 2048]
            ap = q[:, None, :] - seg_a[None, :, :]
            t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab2[None, :], 0.0, 1.0)
            diff = ap - t[:, :, None] * ab[None, :, :]
            dist[i0:i0 + 2048] = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
        xb, yb = self.world_to_body(pts)
        s_raw = xb / self.chord + 0.25
        in_x = (s_raw > 0.0) & (s_raw < 1.0)
        s_clip = np.clip(s_raw, 0.0, 1.0)
        u_clip = 2.0 * np.arcsin(np.sqrt(s_clip))
        _, y_up = self._surface_body_u(u_clip, 1.0)
        _, y_lo = self._surface_body_u(u_clip, -1.0)
        inside = in_x & (yb >= y_lo) & (yb <= y_up)
        return np.where(inside, -dist, dist)

    def distance(self, x: np.ndarray) -> np.ndarray:
        """Unsigned Euclidean distance from points ``(n, 2)`` to the airfoil boundary."""
        return np.abs(self.sdf(x))

    def project(self, x: np.ndarray) -> np.ndarray:
        """Project points ``(n, 2)`` onto the nearest exact NACA 4-digit surface (upper or lower)."""
        xb, yb = self.world_to_body(x)
        s_est = np.clip(xb / self.chord + 0.25, 0.0, 1.0)
        yc, _ = self._camber(s_est)
        side = np.where(yb >= self.chord * yc, 1.0, -1.0)
        u_best, _ = self._closest_u_on_side(xb, yb, side)
        xs, ys = self._surface_body_u(u_best, side)
        return self.body_to_world(xs, ys)

    def classify_vertices(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(s, side)`` in ``[0, 1] x {+1, -1}`` for boundary vertices ``x (n, 2)`` (for template morphing)."""
        xb, yb = self.world_to_body(x)
        s_est = np.clip(xb / self.chord + 0.25, 0.0, 1.0)
        yc, _ = self._camber(s_est)
        side = np.where(yb >= self.chord * yc, 1.0, -1.0)
        u_best, _ = self._closest_u_on_side(xb, yb, side)
        sh = np.sin(0.5 * u_best)
        return sh * sh, side


Curve = Circle | Ellipse | Naca4


def _curve_digest_entry(c: Curve) -> tuple:
    if isinstance(c, Circle):
        return (c.cx, c.cy, c.r)
    if isinstance(c, Ellipse):
        return ("ellipse", c.cx, c.cy, c.rx, c.ry, c.angle)
    if isinstance(c, Naca4):
        return ("naca4", c.cx, c.cy, c.chord, c.thickness, c.camber, c.camber_pos, c.angle)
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
            has_naca = any(isinstance(c, Naca4) for c in self.curves.values())
            ncol = 7 if has_naca else 5
            rows, kinds = [], []
            for c in self.curves.values():
                if isinstance(c, Circle):
                    row = [c.cx, c.cy, c.r, c.r, 0.0] + ([0.0, 0.0] if has_naca else [])
                    kinds.append("circle")
                elif isinstance(c, Ellipse):
                    row = [c.cx, c.cy, c.rx, c.ry, c.angle] + ([0.0, 0.0] if has_naca else [])
                    kinds.append("ellipse")
                elif isinstance(c, Naca4):
                    row = [c.cx, c.cy, c.chord, c.thickness, c.camber, c.camber_pos, c.angle]
                    kinds.append("naca4")
                else:
                    raise TypeError(f"unsupported curve descriptor {type(c)!r}")
                rows.append(row)
            curves = np.array(rows, dtype=float).reshape(-1, ncol)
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
                k = str(kind)
                if k == "circle":
                    curves[str(t)] = Circle(vals[0], vals[1], vals[2])
                elif k == "ellipse":
                    curves[str(t)] = Ellipse(*vals[:5])
                elif k == "naca4":
                    curves[str(t)] = Naca4(*vals[:7])
                else:
                    raise MeshError(f"{path}: unsupported curve kind {k!r}")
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

"""Fixed-topology harmonic-extension mesh morphing and mesh-quality guards (S4).

Deforms a reference template mesh ``T_h^0`` on ``Omega_0`` by ``X = X_0 + d(X_0)``, keeping vertex/edge/cell
numbering, connectivity, boundary tags and ``template_id`` invariant across geometry samples.  The vertex displacement
``d`` solves the stiffened harmonic extension in reference coordinates with ``ufe``'s own P1 finite elements:

    -div_0 ( kappa(x_0) grad_0 d ) = 0   in Omega_0,

with ``kappa(x_0) = 1 + (l_0 / max(d_obs(x_0), d_min))^p`` increased near obstacle boundaries so small curved
boundary-layer cells move almost rigidly while larger far-field cells absorb the deformation.  Because ``K_kappa``
depends only on the template mesh, it is assembled and SuperLU-factorised once per template.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ufe.mesh.core import Curve, Mesh, MeshError

__all__ = [
    "HarmonicMorpher",
    "MeshQuality",
    "check_mesh_quality",
    "interior_angles",
    "mesh_quality",
    "morph_mesh",
    "segment_distance",
]

_P2_NODES = np.array(
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
    dtype=float,
)

BoundaryDisp = np.ndarray | Sequence[float] | Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class MeshQuality:
    """Quality summary of a deformed mesh relative to its reference template mesh."""

    n_inverted: int
    min_angle_deg: float
    max_angle_deg: float
    min_area_ratio: float
    max_area_ratio: float
    min_det_ratio: float
    min_curved_jac_ratio: float

    def ok(self, min_angle: float = 10.0, min_det_ratio: float = 0.05) -> bool:
        return (
            self.n_inverted == 0
            and self.min_angle_deg >= min_angle
            and self.min_det_ratio >= min_det_ratio
            and self.min_curved_jac_ratio > 0.0
        )


def _signed_area2(P: np.ndarray, cells: np.ndarray) -> np.ndarray:
    a, b, c = (P[cells[:, i]] for i in range(3))
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def interior_angles(P: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """All three interior angles ``(nt, 3)`` of each triangle, in degrees."""
    a, b, c = (P[tri[:, i]] for i in range(3))

    def ang(u, v, w):
        e1, e2 = v - u, w - u
        denom = np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-300)
        cs = (e1 * e2).sum(axis=1) / denom
        return np.degrees(np.arccos(np.clip(cs, -1.0, 1.0)))

    return np.column_stack([ang(a, b, c), ang(b, c, a), ang(c, a, b)])


def segment_distance(xq: np.ndarray, a: np.ndarray, b: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Exact minimum Euclidean distance from points ``xq (n, 2)`` to line segments ``[a_j, b_j] (m, 2)``."""
    xq = np.asarray(xq, float)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) == 0:
        raise ValueError("segment_distance requires at least one segment")
    ab = b - a
    l2 = np.maximum(np.sum(ab ** 2, axis=1), 1e-300)
    out = np.empty(len(xq), dtype=float)
    for start in range(0, len(xq), chunk):
        xs = xq[start : start + chunk]
        ap = xs[:, None, :] - a[None, :, :]
        t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / l2[None, :], 0.0, 1.0)
        proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        out[start : start + chunk] = np.min(
            np.hypot(xs[:, None, 0] - proj[:, :, 0], xs[:, None, 1] - proj[:, :, 1]), axis=1
        )
    return out


def _curved_cell_detj(points: np.ndarray, template: Mesh, curves: Mapping[str, Curve], L_check: np.ndarray):
    """Evaluate P2 isoparametric ``detJ (ncc, ncheck)`` on cells with at least one curved boundary edge."""
    from ufe.fem.elements import lagrange

    et = template.edge_tags
    curved_edges = np.array([e for e, t in et.items() if t in curves], dtype=np.int64)
    if len(curved_edges) == 0:
        return np.zeros(0, dtype=np.int64), np.empty((0, len(L_check)), dtype=float)
    cc = np.where(np.isin(template.cell_edges, curved_edges).any(axis=1))[0]
    ev = template.edge_vertices
    edge_nodes = 0.5 * (points[ev[:, 0]] + points[ev[:, 1]])
    for tag, curve in curves.items():
        idx = np.array([e for e, t in et.items() if t == tag], dtype=np.int64)
        if len(idx):
            edge_nodes[idx] = curve.project(edge_nodes[idx])
    _, dphi2 = lagrange(2, L_check)
    V = points[template.cells[cc]]
    X6 = np.concatenate([V, edge_nodes[template.cell_edges[cc]]], axis=1)  # (ncc, 6, 2)
    J = np.einsum("qaj,tai->tqij", dphi2, X6)
    detJ = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    return cc, detJ


def mesh_quality(
    points_or_mesh: Mesh | np.ndarray,
    template: Mesh,
    curves: Mapping[str, Curve] | None = None,
    geometry_order: int = 2,
) -> MeshQuality:
    """Measure affine and isoparametric curved-cell quality of deformed ``points`` against ``template``."""
    if isinstance(points_or_mesh, Mesh):
        P = points_or_mesh.points
        eff_curves = points_or_mesh.curves if curves is None else dict(curves)
    else:
        P = np.asarray(points_or_mesh, float)
        eff_curves = dict(template.curves if curves is None else curves)

    if P.shape != template.points.shape or not np.all(np.isfinite(P)):
        return MeshQuality(
            n_inverted=template.nt,
            min_angle_deg=0.0,
            max_angle_deg=180.0,
            min_area_ratio=-np.inf,
            max_area_ratio=np.inf,
            min_det_ratio=-np.inf,
            min_curved_jac_ratio=-np.inf,
        )

    area2_0 = template.signed_area2
    area2 = _signed_area2(P, template.cells)
    area_ratio = area2 / area2_0
    n_inv = int(np.sum(area2 <= 0.0))
    min_ar, max_ar = float(area_ratio.min()), float(area_ratio.max())
    if n_inv > 0:
        return MeshQuality(
            n_inverted=n_inv,
            min_angle_deg=0.0,
            max_angle_deg=180.0,
            min_area_ratio=min_ar,
            max_area_ratio=max_ar,
            min_det_ratio=min_ar,
            min_curved_jac_ratio=0.0,
        )

    angs = interior_angles(P, template.cells)
    min_ang, max_ang = float(angs.min()), float(angs.max())
    min_det_r = min_ar
    min_cjac_r = 1.0

    if geometry_order == 2 and eff_curves:
        from ufe.fem.quadrature import triangle_rule

        Lq, _ = triangle_rule(5)
        L_check = np.vstack([Lq, _P2_NODES])
        cc, detJ = _curved_cell_detj(P, template, eff_curves, L_check)
        if len(cc):
            min_cjac_r = float((detJ / area2[cc][:, None]).min())
            # Reference detJ on those same cells in the template mesh
            _, detJ0_all = _curved_cell_detj(template.points, template, template.curves, L_check)
            if len(detJ0_all) == len(cc) and template.curves.keys() == eff_curves.keys():
                detJ0 = detJ0_all
            else:
                detJ0 = np.repeat(area2_0[cc][:, None], len(L_check), axis=1)
            curved_det_r = float((detJ / detJ0).min())
            straight_mask = np.ones(template.nt, dtype=bool)
            straight_mask[cc] = False
            straight_min = float(area_ratio[straight_mask].min()) if straight_mask.any() else np.inf
            min_det_r = min(straight_min, curved_det_r)
            if min_cjac_r <= 0.0:
                min_det_r = min(min_det_r, min_cjac_r)

    return MeshQuality(
        n_inverted=0,
        min_angle_deg=min_ang,
        max_angle_deg=max_ang,
        min_area_ratio=min_ar,
        max_area_ratio=max_ar,
        min_det_ratio=min_det_r,
        min_curved_jac_ratio=min_cjac_r,
    )


def check_mesh_quality(
    points_or_mesh: Mesh | np.ndarray,
    template: Mesh,
    curves: Mapping[str, Curve] | None = None,
    *,
    geometry_order: int = 2,
    min_angle: float = 10.0,
    min_det_ratio: float = 0.05,
) -> MeshQuality:
    """Validate deformed mesh quality against guards; raise :class:`MeshError` (``Status.MESH_FAIL``) on violation."""
    q = mesh_quality(points_or_mesh, template, curves=curves, geometry_order=geometry_order)
    if q.n_inverted > 0:
        raise MeshError(
            f"morphed mesh has {q.n_inverted} inverted/degenerate triangle(s) (min area ratio {q.min_area_ratio:.3g})"
        )
    if q.min_curved_jac_ratio <= 0.0:
        raise MeshError(
            f"morphed mesh has folded isoparametric curved cell(s) "
            f"(min curved detJ/2|T| = {q.min_curved_jac_ratio:.3g})"
        )
    if q.min_angle_deg < min_angle:
        raise MeshError(f"morphed mesh quality guard: min angle {q.min_angle_deg:.2f} deg < {min_angle:.2f} deg")
    if q.min_det_ratio < min_det_ratio:
        raise MeshError(
            f"morphed mesh quality guard: min detJ/detJ0 {q.min_det_ratio:.3g} < {min_det_ratio:.3g}"
        )
    return q


class HarmonicMorpher:
    """Pre-factorised P1 stiffened harmonic-extension mesh morpher on a fixed template mesh.

    Parameters
    ----------
    template : Mesh
        Reference template mesh ``T_h^0``.
    stiff_tags : sequence of str
        Obstacle boundary tag(s) around which stiffness ``kappa(x_0)`` is increased (empty for uniform ``kappa = 1``).
    stiff_power : float
        Exponent ``p`` in ``kappa(x_0) = 1 + (l_0 / max(d_obs(x_0), d_min))^p`` (``0.0`` gives uniform Laplace).
    stiff_scale : float, optional
        Length scale ``l_0``; defaults to half the bounding-box span of ``stiff_tags``.
    stiff_floor : float, optional
        Distance floor ``d_min``; defaults to half the mean facet length on ``stiff_tags``.
    kappa : callable, optional
        Custom stiffness function ``kappa(xq (nq, 2)) -> (nq,)``, overriding ``stiff_tags`` / ``stiff_power``.
    slide_tags : mapping of str -> {0, 1}, optional
        Optional tangential sliding on axis-aligned straight walls: maps a boundary tag to its constrained normal
        coordinate axis (``0`` for vertical boundaries ``x = const``, ``1`` for horizontal walls ``y = const``),
        leaving the tangential component natural Neumann while pinning shared corner vertices.  Default ``None``
        prescribes full vector Dirichlet ``d = delta`` on all boundary vertices.
    """

    def __init__(
        self,
        template: Mesh,
        stiff_tags: Sequence[str] = ("cylinder",),
        *,
        stiff_power: float = 1.0,
        stiff_scale: float | None = None,
        stiff_floor: float | None = None,
        kappa: Callable[[np.ndarray], np.ndarray] | None = None,
        slide_tags: Mapping[str, int] | None = None,
    ) -> None:
        from ufe.fem.space import Space, form
        from ufe.linalg import factorize

        self.template = template
        self.stiff_tags = tuple(stiff_tags)
        self.stiff_power = float(stiff_power)
        self.slide_tags = dict(slide_tags or {})
        for tag, axis in self.slide_tags.items():
            if tag not in template.tags:
                raise KeyError(f"unknown slide tag {tag!r}; template has {template.tags}")
            if axis not in (0, 1):
                raise ValueError(f"slide axis for {tag!r} must be 0 or 1, got {axis!r}")

        V1 = Space(template, k=1, geometry=1)
        o = V1.ops(degree=2)
        if kappa is not None:
            kq = np.asarray(kappa(o.xq), dtype=float).ravel()
            if len(kq) != len(o.wq) or np.any(kq <= 0) or not np.all(np.isfinite(kq)):
                raise ValueError("kappa(xq) must return positive finite values at all quadrature points")
            self.stiff_scale = float("nan")
            self.stiff_floor = float("nan")
        elif self.stiff_tags and self.stiff_power != 0.0:
            facets = template.facets_of(list(self.stiff_tags))
            a_seg, b_seg = template.points[facets[:, 0]], template.points[facets[:, 1]]
            h_mean = float(np.mean(np.hypot(*(b_seg - a_seg).T)))
            p_obs = template.points[template.vertices_of(list(self.stiff_tags))]
            span = p_obs.max(axis=0) - p_obs.min(axis=0)
            l0 = float(0.5 * max(span)) if stiff_scale is None else float(stiff_scale)
            d_min = float(0.5 * h_mean) if stiff_floor is None else float(stiff_floor)
            if l0 <= 0 or d_min <= 0:
                raise ValueError(f"stiff_scale ({l0}) and stiff_floor ({d_min}) must be positive")
            self.stiff_scale = l0
            self.stiff_floor = d_min
            d_obs = segment_distance(o.xq, a_seg, b_seg)
            kq = 1.0 + (l0 / np.maximum(d_obs, d_min)) ** self.stiff_power
        else:
            kq = np.ones(len(o.wq), dtype=float)
            self.stiff_scale = 0.0
            self.stiff_floor = 0.0

        self.K = (form(o.dx, o.dx, o.wq, kq) + form(o.dy, o.dy, o.wq, kq)).tocsr()
        self._tag_verts = {t: template.vertices_of(t) for t in template.tags}
        nv = template.nv

        if not self.slide_tags:
            B = np.unique(template.facets)
            F = np.setdiff1d(np.arange(nv, dtype=np.int64), B)
            self._Bx = self._By = B
            self._Fx = self._Fy = F
            self._lu_x = self._lu_y = factorize(self.K[F][:, F])
            self._Kfb_x = self._Kfb_y = self.K[F][:, B].tocsr()
        else:
            bx_list, by_list = [], []
            for t, vt in self._tag_verts.items():
                axis = self.slide_tags.get(t)
                if axis is None:
                    bx_list.append(vt)
                    by_list.append(vt)
                elif axis == 0:
                    bx_list.append(vt)
                else:
                    by_list.append(vt)
            self._Bx = np.unique(np.concatenate(bx_list)) if bx_list else np.zeros(0, np.int64)
            self._By = np.unique(np.concatenate(by_list)) if by_list else np.zeros(0, np.int64)
            self._Fx = np.setdiff1d(np.arange(nv, dtype=np.int64), self._Bx)
            self._Fy = np.setdiff1d(np.arange(nv, dtype=np.int64), self._By)
            self._lu_x = factorize(self.K[self._Fx][:, self._Fx])
            self._lu_y = factorize(self.K[self._Fy][:, self._Fy])
            self._Kfb_x = self.K[self._Fx][:, self._Bx].tocsr()
            self._Kfb_y = self.K[self._Fy][:, self._By].tocsr()

    def _eval_boundary(self, boundary_disp: Mapping[str, BoundaryDisp]) -> np.ndarray:
        unknown = set(boundary_disp) - set(self._tag_verts)
        if unknown:
            raise KeyError(f"unknown boundary tag(s) {sorted(unknown)}; template has {sorted(self._tag_verts)}")
        nv = self.template.nv
        d = np.zeros((nv, 2), dtype=float)
        assigned = np.zeros((nv, 2), dtype=bool)
        for tag in sorted(self._tag_verts):
            vt = self._tag_verts[tag]
            if tag in boundary_disp:
                spec = boundary_disp[tag]
                if callable(spec):
                    val = np.asarray(spec(self.template.points[vt]), dtype=float)
                else:
                    val = np.broadcast_to(np.asarray(spec, dtype=float), (len(vt), 2))
                if val.shape != (len(vt), 2) or not np.all(np.isfinite(val)):
                    raise MeshError(f"invalid boundary displacement on tag {tag!r} (shape {val.shape})")
            else:
                val = np.zeros((len(vt), 2), dtype=float)
            axis = self.slide_tags.get(tag)
            axes = (0, 1) if axis is None else (axis,)
            for c in axes:
                overlap = assigned[vt, c]
                if np.any(overlap):
                    diff = float(np.max(np.abs(d[vt[overlap], c] - val[overlap, c])))
                    if diff > 1e-11:
                        raise MeshError(
                            f"incompatible boundary displacements at shared corner vertex on tag {tag!r} "
                            f"(component {c}, diff {diff:.2e})"
                        )
                d[vt, c] = val[:, c]
                assigned[vt, c] = True
        return d

    def displacement(self, boundary_disp: Mapping[str, BoundaryDisp]) -> np.ndarray:
        """Solve the harmonic extension for ``boundary_disp``; returns ``d (nv, 2)`` on ``template``."""
        d = self._eval_boundary(boundary_disp)
        if not self.slide_tags:
            db = d[self._Bx]
            if np.max(np.abs(db)) == 0.0:
                return np.zeros_like(d)
            d[self._Fx] = -self._lu_x.solve(self._Kfb_x @ db)
            return d
        dbx, dby = d[self._Bx, 0], d[self._By, 1]
        if (len(dbx) == 0 or np.max(np.abs(dbx)) == 0.0) and (len(dby) == 0 or np.max(np.abs(dby)) == 0.0):
            return np.zeros_like(d)
        if len(self._Fx):
            d[self._Fx, 0] = -self._lu_x.solve(self._Kfb_x @ dbx)
        if len(self._Fy):
            d[self._Fy, 1] = -self._lu_y.solve(self._Kfb_y @ dby)
        return d

    def morph(
        self,
        boundary_disp: Mapping[str, BoundaryDisp],
        curves: Mapping[str, Curve] | None = None,
        *,
        geometry_order: int = 2,
        min_angle: float = 10.0,
        min_det_ratio: float = 0.05,
    ) -> tuple[Mesh, MeshQuality]:
        """Deform ``template``, enforce quality guards, and return ``(morphed_mesh, quality)``."""
        d = self.displacement(boundary_disp)
        P = self.template.points + d
        new_curves = dict(self.template.curves if curves is None else curves)
        qual = check_mesh_quality(
            P,
            self.template,
            new_curves,
            geometry_order=geometry_order,
            min_angle=min_angle,
            min_det_ratio=min_det_ratio,
        )
        mesh = Mesh(
            P,
            self.template.cells,
            self.template.facets,
            self.template.facet_tags,
            new_curves,
            template_id=self.template.template_id,
        )
        return mesh, qual


def morph_mesh(
    template: Mesh,
    boundary_disp: Mapping[str, BoundaryDisp],
    curves: Mapping[str, Curve] | None = None,
    *,
    stiff_tags: Sequence[str] = ("cylinder",),
    stiff_power: float = 1.0,
    slide_tags: Mapping[str, int] | None = None,
    geometry_order: int = 2,
    min_angle: float = 10.0,
    min_det_ratio: float = 0.05,
) -> tuple[Mesh, MeshQuality]:
    """One-shot convenience wrapper around :class:`HarmonicMorpher`."""
    morpher = HarmonicMorpher(template, stiff_tags=stiff_tags, stiff_power=stiff_power, slide_tags=slide_tags)
    return morpher.morph(
        boundary_disp,
        curves=curves,
        geometry_order=geometry_order,
        min_angle=min_angle,
        min_det_ratio=min_det_ratio,
    )

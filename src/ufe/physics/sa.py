"""Spalart-Allmaras (``SA-neg``, Allmaras, Johnson & Spalart 2012 / NASA TMR) 1-equation RANS closure.

Governing steady transport PDE for the working variable ``nt`` (nu_tilde):

    (u . grad) nt - (1/sigma) div((nu + nt * f_n) grad nt) - (c_b2 / sigma) |grad nt|^2 + (D - P) = 0

with exact C^1-continuous negative branch (``nt < 0``) and optional SUPG stabilization on ``P1`` (default) or ``P2``
Lagrange spaces.  Wall distance ``d(x)`` is computed exactly to no-slip wall/obstacle boundary facets via
:func:`ufe.mesh.segment_distance`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ufe.fem.space import Space, form
from ufe.mesh import Mesh, segment_distance

__all__ = [
    "SAConstants",
    "SAOperators",
    "sa_neg_pointwise",
    "wall_distance",
]


@dataclass(frozen=True)
class SAConstants:
    """NASA TMR standard Spalart-Allmaras (``SA-neg``) closure constants (no trip term ``f_t2 = 0``)."""

    cb1: float = 0.1355
    cb2: float = 0.622
    sigma: float = 2.0 / 3.0
    kappa: float = 0.41
    cw2: float = 0.3
    cw3: float = 2.0
    cv1: float = 7.1
    cv2: float = 0.7
    cv3: float = 0.9
    ct3: float = 1.2
    cn1: float = 16.0
    r_lim: float = 10.0

    @property
    def cw1(self) -> float:
        return self.cb1 / (self.kappa ** 2) + (1.0 + self.cb2) / self.sigma

    @classmethod
    def from_overrides(cls, overrides: Mapping[str, float] | None = None) -> SAConstants:
        if not overrides:
            return cls()
        kw = {k: float(v) for k, v in overrides.items()}
        return cls(**kw)


def wall_distance(mesh: Mesh, wall_tags: Sequence[str], pts: np.ndarray, d_min: float = 1e-12) -> np.ndarray:
    """Exact Euclidean distance from ``pts (n, 2)`` to all boundary facets tagged in ``wall_tags``."""
    tags = [t for t in wall_tags if t in mesh.tags]
    if not tags:
        raise ValueError(f"wall_distance: none of {list(wall_tags)} found in mesh tags {mesh.tags}")
    facets = mesh.facets_of(tags)
    seg_a = mesh.points[facets[:, 0]]
    seg_b = mesh.points[facets[:, 1]]
    d = segment_distance(np.asarray(pts, float).reshape(-1, 2), seg_a, seg_b)
    return np.maximum(d, float(d_min))


def sa_neg_pointwise(
    nt: np.ndarray,
    nu: float,
    omega: np.ndarray,
    d: np.ndarray,
    c: SAConstants = SAConstants(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate ``SA-neg`` pointwise quantities and exact analytic derivatives w.r.t. ``nt``.

    Returns ``(nu_t, dnut_dnt, diff, ddiff_dnt, react, dreact_dnt)`` where:
    * ``nu_t`` is the eddy viscosity (>= 0),
    * ``diff = (nu + nt * f_n) / sigma`` is the diffusion coefficient,
    * ``react = D - P`` is the LHS reaction term (destruction minus production).
    """
    nt = np.asarray(nt, float)
    omega = np.maximum(np.asarray(omega, float), 0.0)
    d = np.asarray(d, float)
    nu = float(nu)

    pos = nt >= 0.0
    chi = nt / nu
    inv_d2 = 1.0 / (d * d)
    inv_kd2 = inv_d2 / (c.kappa * c.kappa)

    # ---- Positive branch (nt >= 0) ----
    nt_p = np.where(pos, nt, 0.0)
    chi_p = np.where(pos, chi, 0.0)
    chi2_p = chi_p * chi_p
    chi3_p = chi2_p * chi_p

    cv1_3 = c.cv1 ** 3
    den1 = chi3_p + cv1_3
    fv1 = chi3_p / den1
    dfv1_dchi = 3.0 * chi2_p * cv1_3 / (den1 * den1)
    nut_p = nt_p * fv1
    dnut_p = fv1 + chi_p * dfv1_dchi

    diff_p = (nu + nt_p) / c.sigma
    ddiff_p = np.full_like(nt, 1.0 / c.sigma)

    den2 = 1.0 + chi_p * fv1
    fv2 = 1.0 - chi_p / den2
    dfv2_dchi = -(1.0 - chi2_p * dfv1_dchi) / (den2 * den2)

    sbar = nt_p * fv2 * inv_kd2
    dsbar_dnt = (fv2 + chi_p * dfv2_dchi) * inv_kd2

    # Allmaras (2012) smooth S_tilde clipping
    unclipped = sbar >= -c.cv2 * omega
    st_lin = omega + sbar
    den_clip = np.where(unclipped, 1.0, (c.cv3 - 2.0 * c.cv2) * omega - sbar)
    den_clip = np.where(np.abs(den_clip) > 1e-30, den_clip, 1e-30)
    st_clip = omega + omega * (c.cv2 * c.cv2 * omega + c.cv3 * sbar) / den_clip
    st_raw = np.where(unclipped, st_lin, st_clip)
    dst_dsbar = np.where(
        unclipped,
        1.0,
        (omega * omega * (c.cv3 - c.cv2) ** 2) / (den_clip * den_clip),
    )
    st_floor = 1e-30
    above_floor = st_raw > st_floor
    st = np.where(above_floor, st_raw, st_floor)
    dst_dnt = np.where(above_floor, dst_dsbar * dsbar_dnt, 0.0)

    P_p = c.cb1 * st * nt_p
    dP_p = c.cb1 * (st + nt_p * dst_dnt)

    r_raw = nt_p * inv_kd2 / st
    r_uncapped = r_raw < c.r_lim
    r = np.where(r_uncapped, r_raw, c.r_lim)
    dr_dnt = np.where(r_uncapped, (st - nt_p * dst_dnt) * inv_kd2 / (st * st), 0.0)

    r5 = r ** 5
    g = r + c.cw2 * (r5 * r - r)
    dg_dr = 1.0 + c.cw2 * (6.0 * r5 - 1.0)

    cw3_6 = c.cw3 ** 6
    g6 = g ** 6
    A = (1.0 + cw3_6) / (g6 + cw3_6)
    A16 = A ** (1.0 / 6.0)
    fw = g * A16
    dfw_dg = A16 * cw3_6 / (g6 + cw3_6)
    dfw_dnt = dfw_dg * dg_dr * dr_dnt

    cw1 = c.cw1
    D_p = cw1 * fw * (nt_p * nt_p) * inv_d2
    dD_p = cw1 * (dfw_dnt * (nt_p * nt_p) + 2.0 * fw * nt_p) * inv_d2
    react_p = D_p - P_p
    dreact_p = dD_p - dP_p

    # ---- Negative branch (nt < 0, SA-neg) ----
    nt_n = np.where(pos, 0.0, nt)
    chi_n = np.where(pos, 0.0, chi)
    chi2_n = chi_n * chi_n
    chi3_n = chi2_n * chi_n

    den_n = c.cn1 - chi3_n                           # strictly > cn1 since chi_n <= 0
    fn = (c.cn1 + chi3_n) / den_n
    dfn_dchi = 6.0 * c.cn1 * chi2_n / (den_n * den_n)
    diff_n = (nu + nt_n * fn) / c.sigma
    ddiff_n = (fn + chi_n * dfn_dchi) / c.sigma

    P_n = c.cb1 * (1.0 - c.ct3) * omega * nt_n
    dP_n = c.cb1 * (1.0 - c.ct3) * omega
    D_n = -cw1 * (nt_n * nt_n) * inv_d2
    dD_n = -2.0 * cw1 * nt_n * inv_d2
    react_n = D_n - P_n
    dreact_n = dD_n - dP_n

    nu_t = np.where(pos, nut_p, 0.0)
    dnut_dnt = np.where(pos, dnut_p, 0.0)
    diff = np.where(pos, diff_p, diff_n)
    ddiff_dnt = np.where(pos, ddiff_p, ddiff_n)
    react = np.where(pos, react_p, react_n)
    dreact_dnt = np.where(pos, dreact_p, dreact_n)
    return nu_t, dnut_dnt, diff, ddiff_dnt, react, dreact_dnt


class SAOperators:
    """Finite-element residual and exact analytic Jacobian for the steady ``SA-neg`` equation on scalar space ``S``.

    Supports ``P1`` (default, monotone/fast) or ``P2`` scalar spaces sharing the mesh and quadrature degree with the
    velocity space ``V``.
    """

    def __init__(
        self,
        V: Space,
        S: Space,
        wall_tags: Sequence[str],
        *,
        degree: int = 5,
        constants: SAConstants = SAConstants(),
        supg: bool = True,
    ) -> None:
        if V.mesh is not S.mesh or V.geometry.order != S.geometry.order:
            raise ValueError("V and S must share the mesh and geometry order")
        self.V, self.S, self.mesh = V, S, V.mesh
        self.degree = degree
        self.constants = constants
        self.supg = bool(supg)
        self.ov = V.ops(degree)
        self.os = S.ops(degree)
        self.wq = self.os.wq
        self.ns = S.ndof
        self.M = (0.5 * (form(self.os.val, self.os.val, self.wq) + form(self.os.val, self.os.val, self.wq).T)).tocsr()
        self.d_q = wall_distance(self.mesh, wall_tags, self.os.xq)
        # Element length scale h_T = sqrt(4 |T| / pi) broadcast to quadrature points
        nt_cells = self.mesh.nt
        nq_cell = len(self.wq) // nt_cells
        areas = 0.5 * self.mesh.signed_area2
        h_cell = np.sqrt(4.0 * areas / np.pi)
        self.h_q = np.repeat(h_cell, nq_cell)

    def velocity_fields_at_q(self, U: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``(ux_q, uy_q, omega_q)`` at quadrature points from P2 velocity ``U (nd, 2)``."""
        ov = self.ov
        ux_q = ov.val @ U[:, 0]
        uy_q = ov.val @ U[:, 1]
        omega_q = np.abs(ov.dx @ U[:, 1] - ov.dy @ U[:, 0])
        return ux_q, uy_q, omega_q

    def eddy_viscosity_at_q(self, nt_dof: np.ndarray, nu: float) -> np.ndarray:
        """Compute ``nu_t`` at quadrature points from scalar dof vector ``nt_dof``."""
        nt_q = self.os.val @ nt_dof
        pos = nt_q >= 0.0
        chi = np.where(pos, nt_q / nu, 0.0)
        chi3 = chi ** 3
        fv1 = chi3 / (chi3 + self.constants.cv1 ** 3)
        return np.where(pos, nt_q * fv1, 0.0)

    def eddy_viscosity_p1(self, nt_dof: np.ndarray, nu: float) -> np.ndarray:
        """Compute ``nu_t`` at mesh vertices ``(nv,)`` (for visualization and field export)."""
        nt_v = nt_dof[: self.mesh.nv]
        pos = nt_v >= 0.0
        chi = np.where(pos, nt_v / nu, 0.0)
        chi3 = chi ** 3
        fv1 = chi3 / (chi3 + self.constants.cv1 ** 3)
        return np.where(pos, nt_v * fv1, 0.0)

    def _tau_supg(self, ux_q: np.ndarray, uy_q: np.ndarray, diff_q: np.ndarray) -> np.ndarray:
        """Element-wise SUPG stabilization parameter ``tau_T`` (frozen w.r.t. ``nt`` inside each Newton step)."""
        if not self.supg:
            return np.zeros_like(ux_q)
        umag = np.hypot(ux_q, uy_q)
        h = self.h_q
        nu_eff = np.maximum(diff_q, 1e-14)
        return 1.0 / np.sqrt((2.0 * umag / h) ** 2 + 9.0 * (4.0 * nu_eff / (h * h)) ** 2 + 1e-30)

    def residual_and_jacobian(
        self,
        nt_dof: np.ndarray,
        ux_q: np.ndarray,
        uy_q: np.ndarray,
        omega_q: np.ndarray,
        nu: float,
        *,
        f_q: np.ndarray | None = None,
        need_jacobian: bool = True,
        tau_override: np.ndarray | None = None,
    ) -> tuple[np.ndarray, sp.csr_matrix | None]:
        """Assemble Galerkin (+ optional SUPG) residual ``R_SA(nt)`` and exact Jacobian ``dR_SA/dnt``.

        ``f_q`` is an optional quadrature-point source term (for MMS verification; subtracted from LHS residual).
        When ``tau_override`` is None and ``supg=True``, ``tau`` is computed from the current state and held frozen
        when differentiating (standard frozen-tau Newton, quadratic near convergence; pass a fixed ``tau_override``
        to verify exact Jacobian derivatives against FD).
        """
        os_, wq, c = self.os, self.wq, self.constants
        nt_q = os_.val @ nt_dof
        gx_q = os_.dx @ nt_dof
        gy_q = os_.dy @ nt_dof

        _, _, diff, ddiff, react, dreact = sa_neg_pointwise(nt_q, nu, omega_q, self.d_q, c)
        grad2 = gx_q * gx_q + gy_q * gy_q
        cb2_s = c.cb2 / c.sigma
        adv_q = ux_q * gx_q + uy_q * gy_q

        # Strong element residual (for P1, diffusive second derivative vanishes elementwise)
        r_strong = adv_q - cb2_s * grad2 + react
        if f_q is not None:
            r_strong = r_strong - f_q

        # Galerkin residual
        R = (
            os_.val.T @ (wq * r_strong)
            + os_.dx.T @ (wq * diff * gx_q)
            + os_.dy.T @ (wq * diff * gy_q)
        )

        tau = self._tau_supg(ux_q, uy_q, diff) if tau_override is None else tau_override
        has_supg = self.supg and np.any(tau > 0.0)
        if has_supg:
            R = R + os_.dx.T @ (wq * tau * ux_q * r_strong) + os_.dy.T @ (wq * tau * uy_q * r_strong)

        R = np.asarray(R, float).ravel()
        if not need_jacobian:
            return R, None

        # Exact Jacobian of Galerkin residual (with tau held fixed if SUPG is active)
        # d(adv_q - cb2_s * |grad nt|^2)/dnt * phi_j = (u_x - 2 cb2_s gx) d_x phi_j + (u_y - 2 cb2_s gy) d_y phi_j
        ax = ux_q - 2.0 * cb2_s * gx_q
        ay = uy_q - 2.0 * cb2_s * gy_q

        J = (
            form(os_.val, os_.dx, wq, ax)
            + form(os_.val, os_.dy, wq, ay)
            + form(os_.val, os_.val, wq, dreact)
            + form(os_.dx, os_.dx, wq, diff)
            + form(os_.dy, os_.dy, wq, diff)
            + form(os_.dx, os_.val, wq, ddiff * gx_q)
            + form(os_.dy, os_.val, wq, ddiff * gy_q)
        )

        if has_supg:
            tux = tau * ux_q
            tuy = tau * uy_q
            J = (
                J
                + form(os_.dx, os_.dx, wq, tux * ax)
                + form(os_.dx, os_.dy, wq, tux * ay)
                + form(os_.dx, os_.val, wq, tux * dreact)
                + form(os_.dy, os_.dx, wq, tuy * ax)
                + form(os_.dy, os_.dy, wq, tuy * ay)
                + form(os_.dy, os_.val, wq, tuy * dreact)
            )

        return R, J.tocsr()

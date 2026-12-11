"""Taylor-Hood (P2 velocity / P1 pressure) operator set for incompressible Navier-Stokes, density 1.

All operators are ``Aᵀ W B`` forms of the spaces' evaluation operators (PLAN D6).  The convective term
``int (u . grad u_c) phi_i`` is evaluated at run time either with sparse mat-vecs (``convect``) or with a fused numba
element loop on the per-quadrature-point physical gradients (``convect_fast``, same result to round-off).  The steady
solvers use its matrix ``C(w)`` (Picard) and its Jacobian ``C(w) + C'(w)`` (Newton, S3).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ufe.fem.space import Space, form

try:
    from numba import njit
except ImportError:                     # numba is optional: the sparse path is always available
    njit = None

__all__ = ["TaylorHoodOperators"]

if njit is not None:
    @njit(cache=True)
    def _convect_kernel(cell_dofs, G, wdet, U, phi, out):
        nt, nq, nl = G.shape[0], G.shape[1], G.shape[2]
        ux = np.empty(nl)
        uy = np.empty(nl)
        for t in range(nt):
            for a in range(nl):
                d = cell_dofs[t, a]
                ux[a] = U[d, 0]
                uy[a] = U[d, 1]
            for q in range(nq):
                uq = 0.0
                vq = 0.0
                dux = 0.0
                duy = 0.0
                dvx = 0.0
                dvy = 0.0
                for a in range(nl):
                    uq += phi[q, a] * ux[a]
                    vq += phi[q, a] * uy[a]
                    dux += G[t, q, a, 0] * ux[a]
                    duy += G[t, q, a, 1] * ux[a]
                    dvx += G[t, q, a, 0] * uy[a]
                    dvy += G[t, q, a, 1] * uy[a]
                cu = wdet[t, q] * (uq * dux + vq * duy)
                cv = wdet[t, q] * (uq * dvx + vq * dvy)
                for a in range(nl):
                    d = cell_dofs[t, a]
                    out[d, 0] += phi[q, a] * cu
                    out[d, 1] += phi[q, a] * cv


class TaylorHoodOperators:
    """Constant operators of the Taylor-Hood discretisation on spaces ``V`` (P2) and ``Q`` (P1) sharing a geometry."""

    def __init__(self, V: Space, Q: Space, degree: int = 5) -> None:
        if V.k != 2 or Q.k != 1:
            raise ValueError("Taylor-Hood needs V = P2 and Q = P1")
        if V.mesh is not Q.mesh or V.geometry.order != Q.geometry.order:
            raise ValueError("V and Q must share the mesh and the geometry order")
        self.V, self.Q, self.mesh, self.degree = V, Q, V.mesh, degree
        self.nd, self.nv = V.ndof, Q.ndof
        ov, oq = V.ops(degree), Q.ops(degree)
        self._ov, self._oq = ov, oq
        wq = ov.wq
        self.wq = wq
        M2 = form(ov.val, ov.val, wq)
        self.M2 = (0.5 * (M2 + M2.T)).tocsr()                                # P2 mass (symmetrised)
        M1 = form(oq.val, oq.val, wq)
        self.M1 = (0.5 * (M1 + M1.T)).tocsr()                                # P1 consistent mass (symmetrised)
        self.K2 = (form(ov.dx, ov.dx, wq) + form(ov.dy, ov.dy, wq)).tocsr()  # P2 stiffness
        self.Kp = (form(oq.dx, oq.dx, wq) + form(oq.dy, oq.dy, wq)).tocsr()  # P1 stiffness
        self.Dx = form(oq.val, ov.dx, wq)                                    # (nv x nd)  int psi_i d_x phi_j
        self.Dy = form(oq.val, ov.dy, wq)
        self.Gx = form(ov.val, oq.dx, wq)                                    # (nd x nv)  int phi_j d_x psi_i
        self.Gy = form(ov.val, oq.dy, wq)
        self.m1 = np.asarray(oq.val.T @ wq).ravel()                         # lumped P1 mass
        self._cd = np.ascontiguousarray(V.cell_dofs, dtype=np.int64)
        self._G = np.ascontiguousarray(ov.phys_grad)
        self._wdet = np.ascontiguousarray(ov.geo.wdet)
        self._phi = np.ascontiguousarray(ov.phi)

    def convect(self, U: np.ndarray) -> np.ndarray:
        """``int (u . grad u_c) phi_i`` for both components, ``U (nd, 2)`` -> ``(nd, 2)`` (sparse path)."""
        o = self._ov
        q = o.val @ U
        gx, gy = o.dx @ U, o.dy @ U
        return o.val.T @ (self.wq[:, None] * (q[:, [0]] * gx + q[:, [1]] * gy))

    def convection_matrix(self, W: np.ndarray) -> sp.csr_matrix:
        """``C(w)_ij = int (w . grad phi_j) phi_i`` (same for both velocity components); ``C(u) u_c = convect(u)_c``."""
        o = self._ov
        wq = o.val @ W
        return (form(o.val, o.dx, self.wq, wq[:, 0]) + form(o.val, o.dy, self.wq, wq[:, 1])).tocsr()

    def convection_jacobian(self, W: np.ndarray) -> sp.csr_matrix:
        """Jacobian of ``u -> convect(u)`` at ``w``, a ``(2 nd, 2 nd)`` block matrix (component-major unknowns)::

            [[C(w) + C'_xx(w), C'_xy(w)], [C'_yx(w), C(w) + C'_yy(w)]],   C'_cd(w)_ij = int phi_j (d_d w_c) phi_i

        ``C'`` is the matrix of ``(du . grad) w``; Picard keeps ``C`` only."""
        o = self._ov
        C = self.convection_matrix(W)
        g = [[o.dx @ W[:, c], o.dy @ W[:, c]] for c in range(2)]          # g[c][d] = d_d w_c at quadrature points
        blk = [[form(o.val, o.val, self.wq, g[c][d]) for d in range(2)] for c in range(2)]
        blk[0][0] = blk[0][0] + C
        blk[1][1] = blk[1][1] + C
        return sp.bmat(blk).tocsr()

    def stiffness_sym(self, nu_q: np.ndarray) -> sp.csr_matrix:
        """Symmetric-gradient viscous block ``(2 nd, 2 nd)`` for quadrature-point viscosity ``nu_q (nq_total,)``.

        Assembles ``int 2 nu_eff S(u) : S(v) dx`` where ``S(u) = (grad u + grad u^T) / 2`` (required whenever
        ``grad nu_eff != 0``, e.g. RANS eddy viscosity).
        """
        o = self._ov
        nu_q = np.asarray(nu_q, float).ravel()
        if len(nu_q) != len(self.wq):
            raise ValueError(f"nu_q length {len(nu_q)} != quadrature point count {len(self.wq)}")
        k_xx = form(o.dx, o.dx, self.wq, 2.0 * nu_q) + form(o.dy, o.dy, self.wq, nu_q)
        k_yy = form(o.dx, o.dx, self.wq, nu_q) + form(o.dy, o.dy, self.wq, 2.0 * nu_q)
        k_xy = form(o.dy, o.dx, self.wq, nu_q)
        return sp.bmat([[k_xx, k_xy], [k_xy.T, k_yy]]).tocsr()

    def convect_fast(self, U: np.ndarray) -> np.ndarray:
        """Same as :meth:`convect` (to round-off) via the fused numba element loop."""
        if njit is None:
            return self.convect(U)
        out = np.zeros((self.nd, 2))
        _convect_kernel(self._cd, self._G, self._wdet, np.ascontiguousarray(U), self._phi, out)
        return out

    def vorticity_p1(self, U: np.ndarray) -> np.ndarray:
        """Vertex vorticity: lumped L2 projection of ``dv/dx - du/dy``."""
        return (self.Dx @ U[:, 1] - self.Dy @ U[:, 0]) / self.m1

    def hrz_lumped_mass(self) -> np.ndarray:
        """HRZ-lumped P2 mass: element diagonal scaled to preserve the cell area (positive weights)."""
        o = self._ov
        d = np.einsum("tq,qa->ta", o.geo.wdet, self._phi ** 2)
        area = o.geo.wdet.sum(axis=1)
        loc = area[:, None] * d / d.sum(axis=1, keepdims=True)
        return np.bincount(self._cd.ravel(), weights=loc.ravel(), minlength=self.nd)

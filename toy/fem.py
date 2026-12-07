"""Taylor-Hood (P2 velocity / P1 pressure) finite-element kit on triangles, vectorised numpy/scipy.

Every operator is written as  Q1^T W Q2  with Q* sparse "evaluation at quadrature points" matrices
(values or gradients of the P1/P2 bases), W = diag(area * quadrature weights).
The same Q matrices evaluate the convective term at run time with a few mat-vecs.

Local P2 node order on a triangle (v0,v1,v2):  0,1,2 vertices; 3 mid(v1,v2); 4 mid(v2,v0); 5 mid(v0,v1).
Global P2 dofs: [0,nv) vertices (== P1 dofs, same numbering), [nv, nv+ne) edge midpoints.
"""
import numpy as np
import scipy.sparse as sp

try:
    from numba import njit
except ImportError:                      # numba is optional: fall back to the sparse-matrix path
    njit = None


def quad7():
    """Radon 7-point rule, degree 5, area-normalised (weights sum to 1)."""
    s = np.sqrt(15.0)
    a, b = (6 - s) / 21, (6 + s) / 21
    w1, w2 = (155 - s) / 1200, (155 + s) / 1200
    Lq = np.array([[1 / 3, 1 / 3, 1 / 3],
                   [a, a, 1 - 2 * a], [a, 1 - 2 * a, a], [1 - 2 * a, a, a],
                   [b, b, 1 - 2 * b], [b, 1 - 2 * b, b], [1 - 2 * b, b, b]])
    w = np.array([9 / 40] + [w1] * 3 + [w2] * 3)
    return Lq, w


def p2_basis(L):
    L0, L1, L2 = L.T
    phi = np.stack([L0 * (2 * L0 - 1), L1 * (2 * L1 - 1), L2 * (2 * L2 - 1),
                    4 * L1 * L2, 4 * L2 * L0, 4 * L0 * L1], axis=1)
    z = np.zeros_like(L0)
    dphi = np.stack([np.stack([4 * L0 - 1, z, z], 1), np.stack([z, 4 * L1 - 1, z], 1),
                     np.stack([z, z, 4 * L2 - 1], 1), np.stack([z, 4 * L2, 4 * L1], 1),
                     np.stack([4 * L2, z, 4 * L0], 1), np.stack([4 * L1, 4 * L0, z], 1)], axis=1)
    return phi, dphi                                   # (nq,6), (nq,6,3)


def tri_geometry(P, tri):
    a, b, c = (P[tri[:, i]] for i in range(3))
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    gL = np.empty((len(tri), 3, 2))
    gL[:, 0] = np.column_stack([b[:, 1] - c[:, 1], c[:, 0] - b[:, 0]]) / area2[:, None]
    gL[:, 1] = np.column_stack([c[:, 1] - a[:, 1], a[:, 0] - c[:, 0]]) / area2[:, None]
    gL[:, 2] = np.column_stack([a[:, 1] - b[:, 1], b[:, 0] - a[:, 0]]) / area2[:, None]
    return 0.5 * area2, gL


if njit is not None:
    @njit(cache=True)
    def _convect_kernel(t2d, area, gL, U, phi, dphi, w, out):
        """Fused element loop for  int (u.grad u_c) phi_a  : streams ~nodal data + gL only (compute-bound)."""
        nt, nq = t2d.shape[0], phi.shape[0]
        ge = np.empty((6, 2))
        for t in range(nt):
            ux0 = np.empty(6); uy0 = np.empty(6)
            for a in range(6):
                d = t2d[t, a]; ux0[a] = U[d, 0]; uy0[a] = U[d, 1]
            for q in range(nq):
                for a in range(6):
                    ge[a, 0] = dphi[q, a, 0] * gL[t, 0, 0] + dphi[q, a, 1] * gL[t, 1, 0] + dphi[q, a, 2] * gL[t, 2, 0]
                    ge[a, 1] = dphi[q, a, 0] * gL[t, 0, 1] + dphi[q, a, 1] * gL[t, 1, 1] + dphi[q, a, 2] * gL[t, 2, 1]
                uq = 0.0; vq = 0.0; dux = 0.0; duy = 0.0; dvx = 0.0; dvy = 0.0
                for a in range(6):
                    uq += phi[q, a] * ux0[a]; vq += phi[q, a] * uy0[a]
                    dux += ge[a, 0] * ux0[a]; duy += ge[a, 1] * ux0[a]
                    dvx += ge[a, 0] * uy0[a]; dvy += ge[a, 1] * uy0[a]
                cu = w[q] * area[t] * (uq * dux + vq * duy)
                cv = w[q] * area[t] * (uq * dvx + vq * dvy)
                for a in range(6):
                    d = t2d[t, a]
                    out[d, 0] += phi[q, a] * cu
                    out[d, 1] += phi[q, a] * cv


class TaylorHood:
    def __init__(self, P, tri, geom):
        self.P, self.tri, self.geom = P, tri, geom
        nv, nt = len(P), len(tri)
        self.nv, self.nt = nv, nt
        # ---- edges / P2 numbering
        e = np.sort(np.stack([tri[:, [1, 2]], tri[:, [2, 0]], tri[:, [0, 1]]], axis=1), axis=2)
        key = e[..., 0] * nv + e[..., 1]
        ukey, inv, cnt = np.unique(key.ravel(), return_inverse=True, return_counts=True)
        self.ne = len(ukey)
        self.edge_v = np.column_stack([ukey // nv, ukey % nv])
        self.t2d = np.hstack([tri, nv + inv.reshape(nt, 3)])
        self.nd = nv + self.ne
        self.xy = np.vstack([P, 0.5 * (P[self.edge_v[:, 0]] + P[self.edge_v[:, 1]])])
        self.bedges = np.where(cnt == 1)[0]
        self._classify_boundary()
        self._build_operators()

    # ------------------------------------------------------------ boundary tagging
    def _classify_boundary(self):
        g, P, tol = self.geom, self.P, 1e-9
        on = dict(x0=np.abs(P[:, 0]) < tol, xL=np.abs(P[:, 0] - g["L"]) < tol,
                  y0=np.abs(P[:, 1]) < tol, yH=np.abs(P[:, 1] - g["H"]) < tol,
                  cyl=np.abs(np.hypot(P[:, 0] - g["cx"], P[:, 1] - g["cy"]) - g["R"]) < tol)
        self.on = on
        ev = self.edge_v[self.bedges]
        both = lambda k: on[k][ev[:, 0]] & on[k][ev[:, 1]]
        wall = both("y0") | both("yH")
        cyl, inflow, outflow = both("cyl"), both("x0"), both("xL")
        assert (wall | cyl | inflow | outflow).all(), "unclassified boundary edge"
        mid = self.nv + self.bedges
        self.mid = dict(wall=mid[wall], cyl=mid[cyl], inflow=mid[inflow], outflow=mid[outflow])
        # velocity Dirichlet: walls, cylinder, inflow (vertices + midpoints); outflow free
        vD = on["y0"] | on["yH"] | on["x0"] | on["cyl"]
        self.vel_dir = np.unique(np.concatenate([np.where(vD)[0], self.mid["wall"], self.mid["cyl"], self.mid["inflow"]]))
        m = np.ones(self.nd, bool); m[self.vel_dir] = False
        self.vel_free = np.where(m)[0]
        self.inflow_dofs = np.unique(np.concatenate([np.where(on["x0"])[0], self.mid["inflow"]]))
        self.cyl_dofs = np.unique(np.concatenate([np.where(on["cyl"])[0], self.mid["cyl"]]))
        # pressure Dirichlet (p = 0) on the outflow line
        self.p_dir = np.where(on["xL"])[0]
        m = np.ones(self.nv, bool); m[self.p_dir] = False
        self.p_free = np.where(m)[0]

    # ------------------------------------------------------------ operators
    def _build_operators(self):
        Lq, w = quad7(); nq = len(w)
        phi, dphi = p2_basis(Lq)
        A, gL = tri_geometry(self.P, self.tri)
        self.area = A
        self.gL = np.ascontiguousarray(gL)
        self.t2d = np.ascontiguousarray(self.t2d, dtype=np.int64)
        self._phi_ref, self._dphi_ref, self._w_ref = np.ascontiguousarray(phi), np.ascontiguousarray(dphi), w
        nt = self.nt
        G = np.einsum("qai,tid->tqad", dphi, gL)                      # (nt,nq,6,2)
        rows = np.repeat(np.arange(nt * nq), 6)
        cols = np.repeat(self.t2d, nq, axis=0).ravel()               # (nt*nq*6)
        shp2 = (nt * nq, self.nd)
        self.PhiQ = sp.csr_matrix((np.tile(phi, (nt, 1)).ravel(), (rows, cols)), shape=shp2)
        self.GxQ = sp.csr_matrix((G[..., 0].reshape(-1), (rows, cols)), shape=shp2)
        self.GyQ = sp.csr_matrix((G[..., 1].reshape(-1), (rows, cols)), shape=shp2)
        rows1 = np.repeat(np.arange(nt * nq), 3)
        cols1 = np.repeat(self.tri, nq, axis=0).ravel()
        shp1 = (nt * nq, self.nv)
        self.PsiQ = sp.csr_matrix((np.tile(Lq, (nt, 1)).ravel(), (rows1, cols1)), shape=shp1)
        gx1 = np.repeat(gL[:, :, 0], nq, axis=0).ravel(); gy1 = np.repeat(gL[:, :, 1], nq, axis=0).ravel()
        self.PxQ = sp.csr_matrix((gx1, (rows1, cols1)), shape=shp1)
        self.PyQ = sp.csr_matrix((gy1, (rows1, cols1)), shape=shp1)
        self.Wq = (A[:, None] * w[None, :]).ravel()
        W = sp.diags(self.Wq)
        self.M2 = (self.PhiQ.T @ W @ self.PhiQ).tocsr()                      # P2 mass
        self.K2 = (self.GxQ.T @ W @ self.GxQ + self.GyQ.T @ W @ self.GyQ).tocsr()   # P2 stiffness
        self.Kp = (self.PxQ.T @ W @ self.PxQ + self.PyQ.T @ W @ self.PyQ).tocsr()   # P1 stiffness
        self.Dx = (self.PsiQ.T @ W @ self.GxQ).tocsr()                       # (nv x nd) int psi_i d_x phi_j
        self.Dy = (self.PsiQ.T @ W @ self.GyQ).tocsr()
        self.Gx = (self.PhiQ.T @ W @ self.PxQ).tocsr()                       # (nd x nv) int phi_j d_x psi_i
        self.Gy = (self.PhiQ.T @ W @ self.PyQ).tocsr()
        self.m1 = np.asarray((self.PsiQ.T @ self.Wq)).ravel()                # lumped P1 mass

    # ------------------------------------------------------------ evaluation helpers
    def convect(self, U):
        """Weak convective term  int (u.grad u_c) phi_i  for both components. U: (nd,2)."""
        q = self.PhiQ @ U
        gx, gy = self.GxQ @ U, self.GyQ @ U
        return self.PhiQ.T @ (self.Wq[:, None] * (q[:, [0]] * gx + q[:, [1]] * gy))

    def convect_fast(self, U):
        """Same result as convect() (to round-off) but via a fused numba element loop (~10x less memory traffic)."""
        if njit is None:
            return self.convect(U)
        out = np.zeros((self.nd, 2))
        _convect_kernel(self.t2d, self.area, self.gL, np.ascontiguousarray(U), self._phi_ref, self._dphi_ref, self._w_ref, out)
        return out

    def hrz_lumped_mass(self):
        """HRZ-lumped P2 mass (diagonal, positive) : element diagonal scaled to preserve the element area."""
        d = np.einsum("q,qa->a", self._w_ref, self._phi_ref ** 2)           # reference diagonal
        loc = self.area[:, None] * (d / d.sum())[None, :]
        return np.bincount(self.t2d.ravel(), weights=loc.ravel(), minlength=self.nd)

    def vorticity_p1(self, U):
        """Vertex vorticity (lumped L2 projection of dv/dx - du/dy)."""
        return (self.Dx @ U[:, 1] - self.Dy @ U[:, 0]) / self.m1

    def locate(self, pts):
        """(tri index, barycentric coords) of points, brute force (few points)."""
        out = []
        for x, y in pts:
            a, b, c = (self.P[self.tri[:, i]] for i in range(3))
            det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
            l0 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / det
            l1 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / det
            l2 = 1 - l0 - l1
            ok = np.where((l0 > -1e-12) & (l1 > -1e-12) & (l2 > -1e-12))[0][0]
            out.append((ok, np.array([l0[ok], l1[ok], l2[ok]])))
        return out

"""Minimal vectorised P1/P2 triangle FE kit -- benchmark scaffold (throw-away seed of the real brick).

Conventions
-----------
Local P2 node order on a triangle with vertices (v0,v1,v2) and barycentrics (L0,L1,L2):
    0,1,2 : vertices          phi_i = L_i (2 L_i - 1)
    3     : midpoint of edge (v1,v2)   phi = 4 L1 L2
    4     : midpoint of edge (v2,v0)   phi = 4 L2 L0
    5     : midpoint of edge (v0,v1)   phi = 4 L0 L1
Global P2 dofs: [0,nv) vertices, [nv, nv+ne) edge midpoints.
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import Delaunay


# ---------------------------------------------------------------- mesh
def rect_mesh(nt_target, Lx=2.2, Ly=0.41, jitter=0.18, seed=0):
    """Jittered-lattice Delaunay mesh of a rectangle with ~nt_target triangles."""
    rng = np.random.default_rng(seed)
    h = np.sqrt(Lx * Ly / (nt_target / 2.0))          # 2 triangles per lattice cell
    nx = max(2, int(round(Lx / h)))
    ny = max(2, int(round(Ly / h)))
    x = np.linspace(0, Lx, nx + 1)
    y = np.linspace(0, Ly, ny + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    P = np.column_stack([X.ravel(), Y.ravel()])
    interior = (P[:, 0] > 0) & (P[:, 0] < Lx) & (P[:, 1] > 0) & (P[:, 1] < Ly)
    hx, hy = Lx / nx, Ly / ny
    P[interior, 0] += jitter * hx * rng.uniform(-1, 1, interior.sum())
    P[interior, 1] += jitter * hy * rng.uniform(-1, 1, interior.sum())
    tri = Delaunay(P).simplices.copy()
    # enforce counter-clockwise orientation
    a, b, c = (P[tri[:, i]] for i in range(3))
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    flip = area2 < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return P, tri


class P2Space:
    """P2 dof numbering + edge data for a triangle mesh."""

    def __init__(self, P, tri):
        self.P, self.tri = P, tri
        nv, nt = len(P), len(tri)
        # local edge i is opposite vertex i : (v1,v2), (v2,v0), (v0,v1)
        e = np.stack([tri[:, [1, 2]], tri[:, [2, 0]], tri[:, [0, 1]]], axis=1)  # (nt,3,2)
        e = np.sort(e, axis=2)
        key = e[..., 0] * nv + e[..., 1]
        ukey, inv, cnt = np.unique(key.ravel(), return_inverse=True, return_counts=True)
        self.nv, self.nt, self.ne = nv, nt, len(ukey)
        self.edge_vertices = np.column_stack([ukey // nv, ukey % nv])
        self.tri_edges = inv.reshape(nt, 3)
        self.ndof = nv + self.ne
        self.t2d = np.hstack([tri, nv + self.tri_edges])           # (nt,6) local->global P2 dof
        self.dof_xy = np.vstack([P, 0.5 * (P[self.edge_vertices[:, 0]] + P[self.edge_vertices[:, 1]])])
        bedge = np.where(cnt == 1)[0]
        bnd = np.unique(np.concatenate([nv + bedge, self.edge_vertices[bedge].ravel()]))
        self.bdofs = bnd
        mask = np.ones(self.ndof, bool)
        mask[bnd] = False
        self.idofs = np.where(mask)[0]


# ---------------------------------------------------------------- quadrature + basis
def _quad6():
    a1, b1 = 0.445948490915965, 0.091576213509771
    w1, w2 = 0.223381589678011, 0.109951743655322
    L = np.array([[a1, a1, 1 - 2 * a1], [a1, 1 - 2 * a1, a1], [1 - 2 * a1, a1, a1],
                  [b1, b1, 1 - 2 * b1], [b1, 1 - 2 * b1, b1], [1 - 2 * b1, b1, b1]])
    w = np.array([w1] * 3 + [w2] * 3)        # sums to 1 (area-normalised)
    return L, w


def _p2_basis(L):
    L0, L1, L2 = L.T
    phi = np.stack([L0 * (2 * L0 - 1), L1 * (2 * L1 - 1), L2 * (2 * L2 - 1),
                    4 * L1 * L2, 4 * L2 * L0, 4 * L0 * L1], axis=1)           # (nq,6)
    z = np.zeros_like(L0)
    dphi = np.stack([np.stack([4 * L0 - 1, z, z], 1),
                     np.stack([z, 4 * L1 - 1, z], 1),
                     np.stack([z, z, 4 * L2 - 1], 1),
                     np.stack([z, 4 * L2, 4 * L1], 1),
                     np.stack([4 * L2, z, 4 * L0], 1),
                     np.stack([4 * L1, 4 * L0, z], 1)], axis=1)               # (nq,6,3) d/dL_i
    return phi, dphi


def _geom(P, tri):
    a, b, c = (P[tri[:, i]] for i in range(3))
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    A = 0.5 * area2
    gL = np.empty((len(tri), 3, 2))           # grad L_i  (constant per element)
    gL[:, 0] = np.column_stack([b[:, 1] - c[:, 1], c[:, 0] - b[:, 0]]) / area2[:, None]
    gL[:, 1] = np.column_stack([c[:, 1] - a[:, 1], a[:, 0] - c[:, 0]]) / area2[:, None]
    gL[:, 2] = np.column_stack([a[:, 1] - b[:, 1], b[:, 0] - a[:, 0]]) / area2[:, None]
    return A, gL


def _coo(vals, t2d):
    nt, n, _ = vals.shape
    I = np.repeat(t2d, n, axis=1).ravel()
    J = np.tile(t2d, (1, n)).ravel()
    return I, J


def assemble_p2(S: P2Space, f=None):
    """Return stiffness K, mass M (P2, scalar) and optional load vector for f(x,y)."""
    Lq, w = _quad6()
    phi, dphi = _p2_basis(Lq)
    A, gL = _geom(S.P, S.tri)
    G = np.einsum("qai,tid->tqad", dphi, gL)                      # (nt,nq,6,2)
    Kloc = A[:, None, None] * np.einsum("q,tqad,tqbd->tab", w, G, G)
    Mref = np.einsum("q,qa,qb->ab", w, phi, phi)
    Mloc = A[:, None, None] * Mref
    I, J = _coo(Kloc, S.t2d)
    n = S.ndof
    K = sp.coo_matrix((Kloc.ravel(), (I, J)), shape=(n, n)).tocsr()
    M = sp.coo_matrix((Mloc.ravel(), (I, J)), shape=(n, n)).tocsr()
    b = None
    if f is not None:
        xq = np.einsum("qi,tid->tqd", Lq, S.P[S.tri])             # (nt,nq,2)
        fq = f(xq[..., 0], xq[..., 1])
        bloc = A[:, None] * np.einsum("q,tq,qa->ta", w, fq, phi)
        b = np.bincount(S.t2d.ravel(), weights=bloc.ravel(), minlength=n)
    return K, M, b


def assemble_p1_stiffness(P, tri):
    A, gL = _geom(P, tri)
    Kloc = A[:, None, None] * np.einsum("tid,tjd->tij", gL, gL)
    I, J = _coo(Kloc, tri)
    n = len(P)
    return sp.coo_matrix((Kloc.ravel(), (I, J)), shape=(n, n)).tocsr()

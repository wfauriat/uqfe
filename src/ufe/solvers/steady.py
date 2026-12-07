"""Coupled steady Stokes / Navier-Stokes solver on the Taylor-Hood operators (Picard-Oseen iteration).

    nu (grad u, grad v) + (w . grad u, v) - (p, div v) = (f, v),     -(q, div u) = 0,     w = previous iterate

Velocity Dirichlet conditions by tag (as in IPCS); boundaries without a velocity condition are natural
("do-nothing": nu du/dn - p n = 0), so no pressure condition is needed when such a boundary exists; enclosed flows
pin one pressure dof (``pin_pressure=True``).  This is the S2 verification solver; S3 adds Newton on the same blocks.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ufe.fem.space import form
from ufe.physics.ns import TaylorHoodOperators
from ufe.status import SolverFailure, Status

__all__ = ["SteadyNS", "SteadyResult"]


@dataclass
class SteadyResult:
    U: np.ndarray
    p: np.ndarray
    iterations: int
    increments: list[float] = field(default_factory=list)
    forces: dict[str, np.ndarray] = field(default_factory=dict)


class SteadyNS:
    def __init__(self, ops: TaylorHoodOperators, nu: float, velocity_bc: Mapping[str, object],
                 pin_pressure: bool = False, force_tags: Sequence[str] = (), degree_rhs: int = 8) -> None:
        self.ops, self.nu = ops, float(nu)
        V = ops.V
        per_tag = {t: V.dofs_on(t) for t in velocity_bc}
        B = np.unique(np.concatenate(list(per_tag.values()))) if per_tag else np.zeros(0, np.int64)
        self.B = B
        self._bc = []
        for t, val in velocity_bc.items():
            d = per_tag[t]
            self._bc.append((np.searchsorted(B, d), V.dof_coords[d], val))
        nd, nv = ops.nd, ops.nv
        free_v = np.ones(nd, bool)
        free_v[B] = False
        free_p = np.ones(nv, bool)
        if pin_pressure:
            free_p[0] = False
        self.free = np.concatenate([np.where(free_v)[0], nd + np.where(free_v)[0], 2 * nd + np.where(free_p)[0]])
        self.pinned = pin_pressure
        self.force_tags = tuple(force_tags)
        self.degree_rhs = degree_rhs
        self._K = (self.nu * ops.K2).tocsr()
        self._DT = sp.bmat([[-ops.Dx.T], [-ops.Dy.T]]).tocsr()

    def bc_values(self, t: float = 0.0) -> np.ndarray:
        ub = np.zeros((len(self.B), 2))
        for idx, x, val in self._bc:
            ub[idx] = val(x, t) if callable(val) else np.broadcast_to(np.asarray(val, float), (len(idx), 2))
        return ub

    def convection_matrix(self, W: np.ndarray) -> sp.csr_matrix:
        """``C(w)_{ij} = int (w . grad phi_j) phi_i`` (same for both velocity components)."""
        o = self.ops._ov
        wq = o.val @ W
        return (form(o.val, o.dx, self.ops.wq, wq[:, 0]) + form(o.val, o.dy, self.ops.wq, wq[:, 1])).tocsr()

    def load_vector(self, f: Callable[[np.ndarray], np.ndarray] | None) -> np.ndarray:
        if f is None:
            return np.zeros((self.ops.nd, 2))
        o = self.ops.V.ops(self.degree_rhs)
        return np.asarray(o.val.T @ (o.wq[:, None] * np.asarray(f(o.xq), float)))

    def _system(self, W: np.ndarray | None) -> sp.csr_matrix:
        A = self._K if W is None else (self._K + self.convection_matrix(W)).tocsr()
        Z = None
        top = sp.bmat([[A, Z], [Z, A]])
        return sp.bmat([[top, self._DT], [self._DT.T, None]]).tocsr()

    def solve(self, f=None, nonlinear: bool = True, U0: np.ndarray | None = None, tol: float = 1e-10,
              maxit: int = 60) -> SteadyResult:
        ops, nd, nv = self.ops, self.ops.nd, self.ops.nv
        ub = self.bc_values()
        x = np.zeros(2 * nd + nv)
        x[self.B], x[nd + self.B] = ub[:, 0], ub[:, 1]
        b = np.concatenate([self.load_vector(f).T.ravel(), np.zeros(nv)])
        fixed = np.setdiff1d(np.arange(2 * nd + nv), self.free)
        W = None if U0 is None or not nonlinear else np.asarray(U0, float)
        incs, it = [], 0
        for it in range(1, (maxit if nonlinear else 1) + 1):
            S = self._system(W)
            rhs = b[self.free] - S[self.free][:, fixed] @ x[fixed]
            xf = spla.splu(S[self.free][:, self.free].tocsc(), permc_spec="COLAMD").solve(rhs)
            x[self.free] = xf
            Unew = np.column_stack([x[:nd], x[nd:2 * nd]])
            if not nonlinear:
                break
            if W is not None:
                inc = float(np.max(np.abs(Unew - W)) / max(np.max(np.abs(Unew)), 1e-300))
                incs.append(inc)
                if not np.isfinite(inc):
                    raise SolverFailure(Status.NO_CONVERGENCE, f"Picard iteration diverged at iteration {it}")
                if inc < tol:
                    W = Unew
                    break
            W = Unew
        else:
            raise SolverFailure(Status.NO_CONVERGENCE, f"Picard: no convergence in {maxit} iterations "
                                f"(last relative increment {incs[-1] if incs else float('nan'):.2e})")
        U, p = np.column_stack([x[:nd], x[nd:2 * nd]]), x[2 * nd:].copy()
        res = SteadyResult(U, p, it, incs)
        for t in self.force_tags:
            c = ops.V.dofs_on(t)
            C = self.convection_matrix(U) if nonlinear else None
            r = self._K[c] @ U - np.column_stack([ops.Dx.T[c] @ p, ops.Dy.T[c] @ p])
            if C is not None:
                r = r + C[c] @ U
            if f is not None:
                r = r - self.load_vector(f)[c]
            res.forces[t] = -r.sum(axis=0)
        return res

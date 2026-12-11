"""Coupled steady Stokes / Navier-Stokes solver on the Taylor-Hood operators: Newton (default) or Picard-Oseen.

    nu (grad u, grad v) + ((u . grad) u, v) - (p, div v) = (f, v),     -(q, div u) = 0

Unknowns ``x = (u_x, u_y, p)`` (length ``2 nd + nv``).  Velocity Dirichlet conditions by tag (as in IPCS); boundaries
without a velocity condition are natural ("do-nothing": nu du/dn - p n = 0), so no pressure condition is needed when
such a boundary exists; enclosed flows pin one pressure dof (``pin_pressure=True``).

* Picard-Oseen: ``(nu K + C(w)) u - Dᵀ p = f`` with ``w`` the previous iterate (linear convergence, S2).
* Newton (S3): ``J(x_k) dx = -R(x_k)`` with ``J`` adding ``C'(w)``, the matrix of ``(du . grad) w``
  (``TaylorHoodOperators.convection_jacobian``); quadratic convergence.  Globalisation, in this order: start from
  ``x0`` or the Stokes solution (after ``picard_warmup`` Picard steps if asked), backtracking on ``|R_F|_2``;
  on failure, Picard steps then Newton; then natural-parameter continuation in ``nu`` from ``continuation_nu0``
  (``ufe.solvers.continuation.reach``).  Failures raise ``SolverFailure(NO_CONVERGENCE)`` naming every stage.

Stopping rule (Newton): ``|R_F(x_k)|_2 <= tol |R_F(x_lift)|_2 + atol`` with ``x_lift`` the boundary data with zero
interior (a scale of the data that does not depend on the start), or a full Newton step with relative velocity
increment below ``1e-11`` (the next iterate would be at round-off).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from ufe.linalg import Factorized, factorize
from ufe.physics.ns import TaylorHoodOperators
from ufe.status import SolverFailure, Status

__all__ = ["SteadyNS", "SteadyResult"]

_INC_TOL = 1e-11            # full Newton step this small (relative): converged to round-off
_ALPHA_MIN = 1.0 / 64       # smallest damping factor of the backtracking line search
_DIVERGED = 1e6             # residual growth (vs the start and the data scale) taken as divergence
_PICARD_FALLBACK = 5        # Picard steps of the second globalisation stage


@dataclass
class SteadyResult:
    U: np.ndarray
    p: np.ndarray
    iterations: int
    increments: list[float] = field(default_factory=list)
    forces: dict[str, np.ndarray] = field(default_factory=dict)
    x: np.ndarray | None = None                       # full unknown vector (u_x, u_y, p)
    method: str = "picard"
    residuals: list[float] = field(default_factory=list)    # |R_F|_2 per Newton iterate (final one for Picard)
    orders: list[float] = field(default_factory=list)       # observed convergence orders (Newton)
    stages: str = ""                                  # globalisation stages used, e.g. "newton", "continuation"
    nu: float = float("nan")
    jacobian: sp.csr_matrix | None = None            # J at x (full rows), set by SteadyNS.factor_at
    factor: Factorized | None = None                 # factorised J_FF at x, set by SteadyNS.factor_at
    extras: dict[str, np.ndarray] = field(default_factory=dict)   # sensitivity fields, modes (case families)

    @property
    def residual(self) -> float:
        return self.residuals[-1] if self.residuals else float("nan")


def _orders(r: list[float]) -> list[float]:
    out = []
    for k in range(1, len(r) - 1):
        a, b = r[k] / r[k - 1], r[k + 1] / r[k]
        out.append(float(np.log(b) / np.log(a)) if 0 < a < 1 and b > 0 else float("nan"))
    return out


class SteadyNS:
    def __init__(self, ops: TaylorHoodOperators, nu: float, velocity_bc: Mapping[str, object],
                 pin_pressure: bool = False, force_tags: Sequence[str] = (), degree_rhs: int = 8,
                 method: str = "newton", slip_y_tags: Sequence[str] = ()) -> None:
        if method not in ("newton", "picard"):
            raise ValueError(f"steady method {method!r} (have: newton, picard)")
        self.ops, self.method = ops, method
        V = ops.V
        self.velocity_bc = dict(velocity_bc)
        per_tag = {t: V.dofs_on(t) for t in velocity_bc}
        B = np.unique(np.concatenate(list(per_tag.values()))) if per_tag else np.zeros(0, np.int64)
        self.B = B
        self.slip_y_tags = tuple(slip_y_tags)
        B_sy = (np.unique(np.concatenate([V.dofs_on(t) for t in self.slip_y_tags]))
                if self.slip_y_tags else np.zeros(0, np.int64))
        self.B_sy = B_sy
        self._bc_dofs = [(t, np.searchsorted(B, d), V.dof_coords[d]) for t, d in per_tag.items()]
        nd, nv = ops.nd, ops.nv
        self.nd, self.nv, self.N = nd, nv, 2 * nd + nv
        free_vx = np.ones(nd, bool)
        free_vx[B] = False
        free_vy = np.ones(nd, bool)
        free_vy[B] = False
        free_vy[B_sy] = False
        free_p = np.ones(nv, bool)
        if pin_pressure:
            free_p[0] = False
        self.free = np.concatenate([np.where(free_vx)[0], nd + np.where(free_vy)[0], 2 * nd + np.where(free_p)[0]])
        self.fixed = np.setdiff1d(np.arange(self.N), self.free)
        self._vfree = self.free[self.free < 2 * nd]
        self.pinned = pin_pressure
        self.force_tags = tuple(force_tags)
        self._force_rows = {t: V.dofs_on(t) for t in self.force_tags}
        self.degree_rhs = degree_rhs
        self._DT = sp.bmat([[-ops.Dx.T], [-ops.Dy.T]]).tocsr()
        self.n_factorizations = 0
        self._Kb: sp.csr_matrix | None = None
        self.set_nu(nu)

    # -- data ------------------------------------------------------------------------------------------------
    def set_nu(self, nu: float) -> None:
        self.nu = float(nu)
        self._K = (self.nu * self.ops.K2).tocsr()
        self._Kb = None

    def set_nu_field(self, nu_q: np.ndarray | None) -> None:
        """Set spatially varying quadrature-point effective viscosity ``nu_q`` (uses symmetric-gradient form)."""
        self._Kb = None if nu_q is None else self.ops.stiffness_sym(nu_q)

    def bc_values(self, t: float = 0.0, bc: Mapping[str, object] | None = None) -> np.ndarray:
        """Dirichlet values ``(len(B), 2)`` (tags in order, later tags win on shared dofs); ``bc`` evaluates another
        map with the same tags on the same dofs (e.g. the derivative of the data with respect to a parameter)."""
        bc = self.velocity_bc if bc is None else bc
        ub = np.zeros((len(self.B), 2))
        for t, idx, x in self._bc_dofs:
            val = bc[t]
            ub[idx] = val(x, t) if callable(val) else np.broadcast_to(np.asarray(val, float), (len(idx), 2))
        return ub

    def lift(self, ub: np.ndarray | None = None, x: np.ndarray | None = None) -> np.ndarray:
        """``x`` (copy, zeros by default) with the Dirichlet values written in."""
        ub = self.bc_values() if ub is None else ub
        x = np.zeros(self.N) if x is None else np.array(x, float)
        if len(self.B_sy):
            x[self.nd + self.B_sy] = 0.0
        x[self.B], x[self.nd + self.B] = ub[:, 0], ub[:, 1]
        return x

    def load_vector(self, f: Callable[[np.ndarray], np.ndarray] | None) -> np.ndarray:
        if f is None:
            return np.zeros((self.ops.nd, 2))
        o = self.ops.V.ops(self.degree_rhs)
        return np.asarray(o.val.T @ (o.wq[:, None] * np.asarray(f(o.xq), float)))

    def _rhs(self, f) -> np.ndarray:
        return np.concatenate([self.load_vector(f).T.ravel(), np.zeros(self.nv)])

    def split(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nd = self.nd
        return np.column_stack([x[:nd], x[nd:2 * nd]]), x[2 * nd:]

    # -- residual and Jacobian -------------------------------------------------------------------------------
    def convection_matrix(self, W: np.ndarray) -> sp.csr_matrix:
        return self.ops.convection_matrix(W)

    def residual(self, x: np.ndarray, b: np.ndarray | None = None, nonlinear: bool = True) -> np.ndarray:
        """Full residual ``R(x)`` (all rows, Dirichlet rows included: their sums are the boundary reactions)."""
        ops = self.ops
        U, p = self.split(x)
        if self._Kb is not None:
            ku = self._Kb @ np.concatenate([U[:, 0], U[:, 1]])
            r1 = np.column_stack([ku[:self.nd] - ops.Dx.T @ p, ku[self.nd:] - ops.Dy.T @ p])
        else:
            r1 = self._K @ U - np.column_stack([ops.Dx.T @ p, ops.Dy.T @ p])
        if nonlinear:
            r1 = r1 + ops.convect_fast(U)
        R = np.concatenate([r1[:, 0], r1[:, 1], -(ops.Dx @ U[:, 0] + ops.Dy @ U[:, 1])])
        return R if b is None else R - b

    def jacobian(self, x: np.ndarray, newton: bool = True, nu: float | None = None) -> sp.csr_matrix:
        """``dR/dx`` (Newton) or the Picard-Oseen matrix at ``x`` (``newton=False``), all rows and columns, for the
        viscosity ``nu`` (default: the solver's current one).  A state stored in a :class:`SteadyResult` must be
        linearised with its own ``res.nu``: use :meth:`jacobian_at`."""
        U, _ = self.split(x)
        if self._Kb is not None and nu is None:
            Kb = self._Kb
        else:
            K = self._K if nu is None or nu == self.nu else (nu * self.ops.K2).tocsr()
            Kb = sp.block_diag([K, K])
        if newton:
            A = Kb + self.ops.convection_jacobian(U)
        else:
            C = self.convection_matrix(U)
            A = Kb + sp.block_diag([C, C])
        return sp.bmat([[A, self._DT], [self._DT.T, None]]).tocsr()

    def dR_dnu(self, x: np.ndarray) -> np.ndarray:
        """Partial derivative of the residual with respect to the viscosity."""
        U, _ = self.split(x)
        KU = self.ops.K2 @ U
        return np.concatenate([KU[:, 0], KU[:, 1], np.zeros(self.nv)])

    def _factor(self, A: sp.spmatrix) -> Factorized:
        self.n_factorizations += 1
        return factorize(A[self.free][:, self.free])

    def jacobian_at(self, res: SteadyResult) -> sp.csr_matrix:
        """Newton Jacobian at the converged state of ``res``, with the viscosity of ``res`` (kept on the result)."""
        if res.jacobian is None:
            res.jacobian = self.jacobian(res.x, nu=res.nu)
        return res.jacobian

    def factor_at(self, res: SteadyResult) -> Factorized:
        """Factorised ``J_FF`` at the converged state of ``res`` (computed once, kept on the result)."""
        if res.factor is None:
            res.factor = self._factor(self.jacobian_at(res))
        return res.factor

    def forces_at(self, x: np.ndarray, b: np.ndarray | None = None, nonlinear: bool = True) -> dict[str, np.ndarray]:
        """Variational force on each force tag: minus the sum of the momentum residual over the tag's dofs."""
        R = self.residual(x, b, nonlinear)
        return {t: -np.array([R[c].sum(), R[self.nd + c].sum()]) for t, c in self._force_rows.items()}

    # -- iterations ------------------------------------------------------------------------------------------
    def _oseen_step(self, x: np.ndarray, b: np.ndarray, W: np.ndarray | None) -> np.ndarray:
        """Solve the linear system with transport velocity ``W`` (``None``: Stokes) for the free unknowns."""
        if self._Kb is not None:
            if W is None:
                A = self._Kb
            else:
                C = self.convection_matrix(W)
                A = (self._Kb + sp.block_diag([C, C])).tocsr()
            S = sp.bmat([[A, self._DT], [self._DT.T, None]]).tocsr()
        else:
            A = self._K if W is None else (self._K + self.convection_matrix(W)).tocsr()
            S = sp.bmat([[sp.block_diag([A, A]), self._DT], [self._DT.T, None]]).tocsr()
        F, X = self.free, self.fixed
        rhs = b[F] - S[F][:, X] @ x[X]
        try:
            xf = self._factor(S).solve(rhs)
        except RuntimeError as e:
            raise SolverFailure(Status.NO_CONVERGENCE, f"singular Oseen matrix: {e}") from e
        x = x.copy()
        x[F] = xf
        return x

    def _picard(self, x: np.ndarray, b: np.ndarray, W: np.ndarray | None, tol: float, maxit: int,
                strict: bool = True) -> tuple[np.ndarray, int, list[float]]:
        nd = self.nd
        incs, it = [], 0
        for it in range(1, maxit + 1):
            x = self._oseen_step(x, b, W)
            Unew = np.column_stack([x[:nd], x[nd:2 * nd]])
            if W is not None:
                inc = float(np.max(np.abs(Unew - W)) / max(np.max(np.abs(Unew)), 1e-300))
                incs.append(inc)
                if not np.isfinite(inc):
                    raise SolverFailure(Status.NO_CONVERGENCE, f"Picard iteration diverged at iteration {it}")
                if inc < tol:
                    return x, it, incs
            W = Unew
        if strict:
            raise SolverFailure(Status.NO_CONVERGENCE, f"Picard: no convergence in {maxit} iterations "
                                f"(last relative increment {incs[-1] if incs else float('nan'):.2e})")
        return x, it, incs

    def _newton(self, x: np.ndarray, b: np.ndarray, r_ref: float, tol: float, atol: float, maxit: int,
                line_search: bool = True) -> tuple[np.ndarray, list[float], list[float]]:
        F = self.free
        R = self.residual(x, b)
        r = float(np.linalg.norm(R[F]))
        res, incs = [r], []
        r_div = _DIVERGED * max(r_ref, r)
        for k in range(maxit + 1):
            if not np.isfinite(r) or r > r_div:
                raise SolverFailure(Status.NO_CONVERGENCE, f"Newton diverged at iteration {k} (|R| = {r:.2e})")
            if r <= tol * r_ref + atol:
                return x, res, incs
            if k == maxit:
                break
            try:
                d = -self._factor(self.jacobian(x)).solve(R[F])
            except RuntimeError as e:
                raise SolverFailure(Status.NO_CONVERGENCE, f"singular Jacobian at Newton iteration {k}: {e}") from e
            if not np.all(np.isfinite(d)):
                raise SolverFailure(Status.NO_CONVERGENCE, f"non-finite Newton step at iteration {k}")
            nf = len(self._vfree)
            inc = float(np.max(np.abs(d[:nf])) / max(np.max(np.abs(x[:2 * self.nd])), 1e-300))
            alpha = 1.0
            while True:
                xt = x.copy()
                xt[F] += alpha * d
                Rt = self.residual(xt, b)
                rt = float(np.linalg.norm(Rt[F]))
                if not line_search or (np.isfinite(rt) and rt <= (1 - 1e-4 * alpha) * r):
                    break
                alpha *= 0.5
                if alpha < _ALPHA_MIN:
                    raise SolverFailure(Status.NO_CONVERGENCE, f"Newton line search failed at iteration {k} "
                                        f"(|R| = {r:.2e})")
            x, R, r = xt, Rt, rt
            res.append(r)
            incs.append(alpha * inc)
            if alpha == 1.0 and inc <= _INC_TOL and np.isfinite(r):
                return x, res, incs
        raise SolverFailure(Status.NO_CONVERGENCE, f"Newton: no convergence in {maxit} iterations "
                            f"(|R| = {res[-1]:.2e}, target {tol * r_ref + atol:.2e})")

    # -- driver ----------------------------------------------------------------------------------------------
    def solve(self, f=None, nonlinear: bool = True, U0: np.ndarray | None = None, tol: float = 1e-10,
              maxit: int = 60, method: str | None = None, x0: np.ndarray | None = None, picard_warmup: int = 0,
              continuation_nu0: float | None = None, fallback: bool = True, line_search: bool = True,
              atol: float = 1e-13) -> SteadyResult:
        """Solve the steady problem.  ``U0``: initial transport velocity (Picard) / initial velocity (Newton);
        ``x0``: full initial vector (Newton; Dirichlet values are overwritten by the boundary data)."""
        method = method or self.method
        b = self._rhs(f)
        ub = self.bc_values()
        x = self.lift(ub)
        if not nonlinear:
            x = self._oseen_step(x, b, None)
            return self._finish(x, b, 1, [], "stokes", "stokes", [], nonlinear=False)
        if method == "picard":
            W = None if U0 is None else np.asarray(U0, float)
            x, it, incs = self._picard(x, b, W, tol, maxit)
            R = self.residual(x, b)
            return self._finish(x, b, it, incs, "picard", "picard", [float(np.linalg.norm(R[self.free]))])
        if method != "newton":
            raise ValueError(f"steady method {method!r} (have: newton, picard)")
        r_ref = float(np.linalg.norm(self.residual(x, b)[self.free])) or 1.0
        if x0 is not None:
            start = self.lift(ub, x0)
        elif U0 is not None:
            start = self.lift(ub, np.concatenate([np.asarray(U0, float).T.ravel(), np.zeros(self.nv)]))
        else:
            start = self._oseen_step(x, b, None)                                 # Stokes solution
        failures, stages = [], []
        if picard_warmup:
            start, _, _ = self._picard(start, b, self.split(start)[0], tol, picard_warmup, strict=False)
            stages.append(f"picard{picard_warmup}")
        try:
            xs, res, incs = self._newton(start, b, r_ref, tol, atol, maxit, line_search)
            return self._finish(xs, b, len(res) - 1, incs, "newton", "+".join(stages + ["newton"]), res)
        except SolverFailure as e:
            failures.append(f"newton: {e.message}")
        if fallback:
            try:
                xp, _, _ = self._picard(start, b, self.split(start)[0], tol, _PICARD_FALLBACK, strict=False)
                xs, res, incs = self._newton(xp, b, r_ref, tol, atol, maxit, line_search)
                return self._finish(xs, b, len(res) - 1, incs, "newton",
                                    "+".join(stages + [f"picard{_PICARD_FALLBACK}", "newton"]), res)
            except SolverFailure as e:
                failures.append(f"picard{_PICARD_FALLBACK}+newton: {e.message}")
        if fallback and continuation_nu0 is not None and continuation_nu0 > self.nu * (1 + 1e-12):
            from ufe.solvers.continuation import reach
            try:
                r, path = reach(self, self.nu, continuation_nu0, f=f, tol=tol, maxit=maxit, atol=atol)
                r.stages = "+".join(stages + [f"continuation({len(path)} steps)"])
                return r
            except SolverFailure as e:
                failures.append(f"continuation: {e.message}")
        raise SolverFailure(Status.NO_CONVERGENCE, "; ".join(failures))

    def _finish(self, x, b, iterations, incs, method, stages, residuals, nonlinear=True) -> SteadyResult:
        U, p = self.split(x)
        return SteadyResult(U, p.copy(), iterations, list(incs), self.forces_at(x, b, nonlinear), x=x, method=method,
                            residuals=list(residuals), orders=_orders(residuals), stages=stages, nu=self.nu)

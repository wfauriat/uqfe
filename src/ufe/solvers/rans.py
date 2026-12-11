"""Steady RANS solver coupling Taylor-Hood Navier-Stokes with Spalart-Allmaras (``SA-neg``).

Uses a robust segregated outer iteration:
1. Momentum-continuity (variable-viscosity :class:`~ufe.solvers.steady.SteadyNS` with ``stiffness_sym(nu + nu_t)``):
   1-2 damped Newton steps per outer iteration with optional under-relaxation ``relax_u``.
2. ``SA-neg`` transport (:class:`~ufe.physics.sa.SAOperators` with SUPG):
   damped Newton with Pseudo-Transient Continuation (PTC) ``(M / dtau + J_SA) dnt = -R_SA`` and Switched Evolution
   Relaxation (SER) growing ``dtau`` as the SA residual drops.
3. Optional natural-parameter continuation in ``nu`` (stepping geometrically from a higher-viscosity converged RANS
   state) when a direct solve at high ``Re`` stalls.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ufe.linalg import factorize
from ufe.physics.sa import SAOperators
from ufe.solvers.steady import SteadyNS, SteadyResult
from ufe.status import SolverFailure, Status

__all__ = ["RANSResult", "SteadyRANS"]


@dataclass
class RANSResult(SteadyResult):
    """Result of a steady RANS solve (extends :class:`SteadyResult` with ``nt`` and ``nu_t``)."""

    nt: np.ndarray | None = None
    nu_t: np.ndarray | None = None
    sa_residuals: list[float] = field(default_factory=list)
    ns_residuals: list[float] = field(default_factory=list)


class SteadyRANS:
    """Coupled steady ``SteadyNS`` + ``SA-neg`` RANS solver."""

    def __init__(
        self,
        ns: SteadyNS,
        sa: SAOperators,
        sa_bc: Mapping[str, float],
    ) -> None:
        self.ns = ns
        self.sa = sa
        self.sa_bc = dict(sa_bc)
        S = sa.S
        per_tag = {t: S.dofs_on(t) for t in sa_bc}
        B = np.unique(np.concatenate(list(per_tag.values()))) if per_tag else np.zeros(0, np.int64)
        free = np.ones(S.ndof, bool)
        free[B] = False
        self.B_sa = B
        self.F_sa = np.where(free)[0]
        self._sa_bc_idx = [(t, np.searchsorted(B, d)) for t, d in per_tag.items()]
        self.n_factorizations = 0

    def sa_bc_values(self, nu: float | None = None, chi_inf: float | None = None) -> np.ndarray:
        """Dirichlet values on ``B_sa`` (if ``chi_inf`` is given, scales nonzero inflow tags as ``chi_inf * nu``)."""
        vb = np.zeros(len(self.B_sa))
        for t, idx in self._sa_bc_idx:
            val = float(self.sa_bc[t])
            if nu is not None and chi_inf is not None and val > 0.0:
                val = chi_inf * nu
            vb[idx] = val
        return vb

    def lift_sa(self, vb: np.ndarray, nt: np.ndarray | None = None, init_val: float = 0.0) -> np.ndarray:
        out = np.full(self.sa.ns, float(init_val)) if nt is None else np.array(nt, float)
        out[self.B_sa] = vb
        return out

    def solve_sa_fixed_u(
        self,
        U: np.ndarray,
        nu: float,
        nt0: np.ndarray,
        vb: np.ndarray,
        *,
        dtau: float = 1.0,
        maxit: int = 8,
        tol: float = 1e-10,
        f_q: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """Solve (or advance) the ``SA-neg`` equation for frozen velocity ``U`` using PTC-Newton."""
        ux_q, uy_q, omega_q = self.sa.velocity_fields_at_q(U)
        nt = self.lift_sa(vb, nt0)
        F = self.F_sa
        M_ff = self.sa.M[F][:, F]
        R0, _ = self.sa.residual_and_jacobian(nt, ux_q, uy_q, omega_q, nu, f_q=f_q, need_jacobian=False)
        r_prev = float(np.linalg.norm(R0[F]))
        if not np.isfinite(r_prev):
            raise SolverFailure(Status.NO_CONVERGENCE, "SA-neg: non-finite initial residual")
        r_ref = max(r_prev, 1e-15)
        r_cur = r_prev

        for _ in range(maxit):
            R, J = self.sa.residual_and_jacobian(nt, ux_q, uy_q, omega_q, nu, f_q=f_q, need_jacobian=True)
            rf = R[F]
            r_cur = float(np.linalg.norm(rf))
            if not np.isfinite(r_cur):
                raise SolverFailure(Status.NO_CONVERGENCE, "SA-neg: non-finite residual")
            if r_cur <= tol * r_ref + 1e-15:
                break
            A_ff = J[F][:, F] + (M_ff / dtau if np.isfinite(dtau) and dtau < 1e12 else 0.0)
            try:
                self.n_factorizations += 1
                dnt = factorize(A_ff).solve(-rf)
            except RuntimeError as e:
                raise SolverFailure(Status.NO_CONVERGENCE, f"SA-neg: singular Jacobian: {e}") from e
            # Backtracking line search on unrelaxed residual norm
            alpha = 1.0
            accepted = False
            while alpha >= 1.0 / 32.0:
                cand = nt.copy()
                cand[F] += alpha * dnt
                Rc, _ = self.sa.residual_and_jacobian(cand, ux_q, uy_q, omega_q, nu, f_q=f_q, need_jacobian=False)
                rc = float(np.linalg.norm(Rc[F]))
                if np.isfinite(rc) and (rc <= (1.0 - 1e-4 * alpha) * r_cur or alpha <= 1.0 / 32.0):
                    nt = cand
                    # SER update of pseudo-time step
                    if rc < r_cur and rc > 0.0:
                        dtau = min(1e12, dtau * min(4.0, r_cur / max(rc, 1e-30)))
                    else:
                        dtau = max(1e-4, 0.5 * dtau)
                    r_cur = rc
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                dtau = max(1e-4, 0.25 * dtau)
        return nt, r_cur, dtau

    def _solve_at_nu(
        self,
        nu: float,
        chi_inf: float,
        *,
        x0: np.ndarray | None = None,
        nt0: np.ndarray | None = None,
        f=None,
        tol: float = 1e-8,
        maxit: int = 80,
        relax_u: float = 0.8,
        ptc_dtau0: float = 1.0,
        ns_steps: int = 2,
        sa_steps: int = 4,
    ) -> RANSResult:
        ns, sa = self.ns, self.sa
        ns.set_nu(nu)
        ub = ns.bc_values()
        b = ns._rhs(f)
        F_ns = ns.free
        vb = self.sa_bc_values(nu=nu, chi_inf=chi_inf)

        # Initial guess
        if x0 is None:
            x = ns.lift(ub)
            x = ns._oseen_step(x, b, None)          # Stokes start
        else:
            x = ns.lift(ub, x0)
        if nt0 is None:
            nt = self.lift_sa(vb, init_val=chi_inf * nu)
        else:
            nt = self.lift_sa(vb, nt0)

        # Reference residual scales
        nu_eff = nu + sa.eddy_viscosity_at_q(nt, nu)
        ns.set_nu_field(nu_eff)
        r_ns0 = max(float(np.linalg.norm(ns.residual(ns.lift(ub), b)[F_ns])), 1e-12)
        U, _ = ns.split(x)
        ux_q, uy_q, omega_q = sa.velocity_fields_at_q(U)
        R_sa0, _ = sa.residual_and_jacobian(nt, ux_q, uy_q, omega_q, nu, need_jacobian=False)
        r_sa0 = max(float(np.linalg.norm(R_sa0[self.F_sa])), 1e-12)

        ns_hist: list[float] = []
        sa_hist: list[float] = []
        dtau = float(ptc_dtau0)
        converged = False

        for it in range(1, maxit + 1):
            # 1) Momentum-continuity Newton steps with frozen nu_eff
            nu_eff = nu + sa.eddy_viscosity_at_q(nt, nu)
            ns.set_nu_field(nu_eff)
            for _ in range(ns_steps):
                R_ns = ns.residual(x, b)
                rn = float(np.linalg.norm(R_ns[F_ns]))
                if not np.isfinite(rn):
                    raise SolverFailure(Status.NO_CONVERGENCE, f"RANS: non-finite NS residual at outer iter {it}")
                if rn <= 0.1 * tol * r_ns0:
                    break
                J_ns = ns.jacobian(x, newton=True)
                try:
                    dx_f = ns._factor(J_ns).solve(-R_ns[F_ns])
                except RuntimeError as e:
                    raise SolverFailure(Status.NO_CONVERGENCE, f"RANS: singular NS Jacobian: {e}") from e
                alpha = float(relax_u) if it <= 3 else 1.0
                while alpha >= 1.0 / 32.0:
                    xc = x.copy()
                    xc[F_ns] += alpha * dx_f
                    rnc = float(np.linalg.norm(ns.residual(xc, b)[F_ns]))
                    if np.isfinite(rnc) and (rnc <= (1.0 - 1e-4 * alpha) * rn or alpha <= 1.0 / 32.0):
                        x = xc
                        break
                    alpha *= 0.5

            # 2) SA-neg PTC-Newton steps with frozen velocity U
            U, _ = ns.split(x)
            nt, r_sa, dtau = self.solve_sa_fixed_u(U, nu, nt, vb, dtau=dtau, maxit=sa_steps, tol=0.1 * tol)

            # 3) Evaluate coupled unrelaxed residuals
            nu_eff = nu + sa.eddy_viscosity_at_q(nt, nu)
            ns.set_nu_field(nu_eff)
            r_ns = float(np.linalg.norm(ns.residual(x, b)[F_ns]))
            ns_hist.append(r_ns)
            sa_hist.append(r_sa)
            if not (np.isfinite(r_ns) and np.isfinite(r_sa)):
                raise SolverFailure(Status.NO_CONVERGENCE, f"RANS: non-finite residuals at iter {it}")
            if r_ns <= tol * r_ns0 + 1e-13 and r_sa <= tol * r_sa0 + 1e-14:
                converged = True
                break

        if not converged:
            raise SolverFailure(
                Status.NO_CONVERGENCE,
                f"RANS: no convergence in {maxit} outer iterations "
                f"(NS rel={ns_hist[-1] / r_ns0:.2e}, SA rel={sa_hist[-1] / r_sa0:.2e})",
            )

        U, p = ns.split(x)
        forces = ns.forces_at(x, b)
        nu_t_p1 = sa.eddy_viscosity_p1(nt, nu)
        return RANSResult(
            U=U,
            p=p,
            iterations=len(ns_hist),
            forces=forces,
            x=x,
            method="rans_sa_neg",
            residuals=ns_hist,
            stages="rans",
            nu=nu,
            nt=nt,
            nu_t=nu_t_p1,
            sa_residuals=sa_hist,
            ns_residuals=ns_hist,
        )

    def solve(
        self,
        *,
        chi_inf: float = 3.0,
        f=None,
        tol: float = 1e-8,
        maxit: int = 80,
        relax_u: float = 0.8,
        ptc_dtau0: float = 1.0,
        continuation_nu0: float | None = None,
    ) -> RANSResult:
        """Solve coupled steady RANS at ``self.ns.nu``, with optional geometric continuation in ``nu``."""
        nu_target = self.ns.nu
        try:
            return self._solve_at_nu(
                nu_target, chi_inf, f=f, tol=tol, maxit=maxit, relax_u=relax_u, ptc_dtau0=ptc_dtau0
            )
        except SolverFailure:
            if continuation_nu0 is None or continuation_nu0 <= nu_target * 1.05:
                raise

        # Natural-parameter continuation in nu from continuation_nu0 down to nu_target
        nu_cur = float(continuation_nu0)
        res = self._solve_at_nu(
            nu_cur, chi_inf, f=f, tol=max(tol, 1e-6), maxit=maxit, relax_u=relax_u, ptc_dtau0=ptc_dtau0
        )
        ratio = 0.5
        total_its = res.iterations
        halvings = 0
        while nu_cur > nu_target * (1.0 + 1e-12):
            nu_next = max(nu_target, nu_cur * ratio)
            step_tol = tol if nu_next <= nu_target * (1.0 + 1e-12) else max(tol, 1e-6)
            try:
                res = self._solve_at_nu(
                    nu_next, chi_inf, x0=res.x, nt0=res.nt, f=f, tol=step_tol,
                    maxit=maxit, relax_u=relax_u, ptc_dtau0=ptc_dtau0,
                )
                total_its += res.iterations
                nu_cur = nu_next
                halvings = 0
                ratio = max(0.35, ratio * 0.9)
            except SolverFailure as e:
                halvings += 1
                if halvings > 6:
                    raise SolverFailure(
                        Status.NO_CONVERGENCE,
                        f"RANS continuation failed near nu={nu_next:.3e} (target {nu_target:.3e}): {e.message}",
                    ) from e
                ratio = np.sqrt(ratio)
        res.iterations = total_its
        res.stages = "rans+continuation"
        return res

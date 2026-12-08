"""Linear stability of steady states (S3c): the generalised eigenproblem of the linearised steady operator.

Perturbations ``x_s + eps v exp(lambda t)`` of a steady state satisfy, on the free dofs,

    -J(x_s) v = lambda M v,     M = blockdiag(M2, M2, 0)

The singular ``M`` (pressure / incompressibility constraint) gives infinite eigenvalues, which shift-invert maps to
``mu = 0``.  ARPACK runs on ``(-J - sigma M)^{-1} M`` (``lambda = sigma + 1/mu``) for each shift; the union over shifts
is deduplicated and sorted by real part.  ``J`` is real: eigenvalues come in conjugate pairs and one member
(``Im >= 0``) is reported.  The steady state is stable when every reported eigenvalue has a negative real part.

:func:`critical_reynolds` locates the Hopf point (sign change of the leading real part) by continuation of the steady
branch in the viscosity and a regula-falsi (Illinois) iteration on ``Re -> Re lambda_1(Re)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ufe.linalg import factorize
from ufe.solvers.steady import SteadyNS, SteadyResult
from ufe.status import SolverFailure, Status

__all__ = ["Eigenpairs", "mass_matrix", "leading_eigenpairs", "CriticalPoint", "critical_reynolds"]

RESIDUAL_TOL = 1e-8


@dataclass
class Eigenpairs:
    values: np.ndarray                  # (k,) complex, Im >= 0, sorted by decreasing real part
    modes: np.ndarray                   # (N, k) complex full vectors (zero on Dirichlet dofs), max |velocity| = 1
    residuals: np.ndarray               # (k,) relative residuals |J v + lambda M v| / (|lambda| |M v| + |J v|)
    shifts: tuple = ()

    @property
    def leading(self) -> complex:
        return complex(self.values[0])

    @property
    def stable(self) -> bool:
        return bool(self.values[0].real < 0)


def mass_matrix(solver: SteadyNS) -> sp.csr_matrix:
    """``blockdiag(M2, M2, 0)`` on the full unknown vector."""
    M2 = solver.ops.M2
    return sp.block_diag([M2, M2, sp.csr_matrix((solver.nv, solver.nv))]).tocsr()


def leading_eigenpairs(solver: SteadyNS, state: SteadyResult, n_eig: int = 6, shifts: Sequence[complex] = (0.0,),
                       k_per_shift: int | None = None, tol: float = 1e-10, v0: np.ndarray | None = None) -> Eigenpairs:
    """The ``n_eig`` eigenvalues of largest real part found near ``shifts``, around the steady state ``state``
    (linearised with its own viscosity ``state.nu``).

    Raises ``SolverFailure(NO_CONVERGENCE)`` if ARPACK fails or a reported pair misses the residual check."""
    F = solver.free
    J = solver.jacobian_at(state)
    Jf, Mf = J[F][:, F].tocsc(), mass_matrix(solver)[F][:, F].tocsc()
    k = k_per_shift or max(n_eig, 6)
    lams, vecs = [], []
    for sigma in shifts:
        cplx = complex(sigma).imag != 0
        A = (-Jf - sigma * Mf) if cplx else (-Jf - float(np.real(sigma)) * Mf)
        try:
            lu = factorize(A.astype(complex) if cplx else A)
        except RuntimeError as e:
            raise SolverFailure(Status.NO_CONVERGENCE, f"shift {sigma}: singular shifted matrix ({e})") from e
        dt = complex if cplx else float
        op = spla.LinearOperator(Jf.shape, matvec=lambda v, lu=lu: lu.solve(Mf @ v), dtype=dt)
        start = None
        if v0 is not None:
            start = np.asarray(v0)[F]
            start = start if cplx else np.ascontiguousarray(start.real)
        try:
            mu, V = spla.eigs(op, k=k, which="LM", tol=tol, v0=start)
        except spla.ArpackNoConvergence as e:
            raise SolverFailure(Status.NO_CONVERGENCE, f"ARPACK did not converge (shift {sigma}): {e}") from e
        ok = np.abs(mu) > 1e-12 * np.max(np.abs(mu))
        lams.append(sigma + 1.0 / mu[ok])
        vecs.append(V[:, ok])
    lam, V = np.concatenate(lams), np.concatenate(vecs, axis=1)
    neg = lam.imag < 0
    lam[neg], V[:, neg] = np.conj(lam[neg]), np.conj(V[:, neg])
    res = np.array([np.linalg.norm(Jf @ v + lm * (Mf @ v)) / (abs(lm) * np.linalg.norm(Mf @ v) + np.linalg.norm(Jf @ v))
                    for lm, v in zip(lam, V.T, strict=True)])
    order = np.lexsort((res, -lam.real))
    keep: list[int] = []
    for i in order:                                   # deduplicate (same eigenvalue found from several shifts)
        if all(abs(lam[i] - lam[j]) > 1e-6 * (1 + abs(lam[j])) for j in keep):
            keep.append(i)
        if len(keep) == n_eig:
            break
    lam, V, res = lam[keep], V[:, keep], res[keep]
    if np.any(res > RESIDUAL_TOL):
        raise SolverFailure(Status.NO_CONVERGENCE, f"eigenpair residual {res.max():.1e} > {RESIDUAL_TOL:.0e}")
    modes = np.zeros((solver.N, len(keep)), complex)
    modes[F] = V
    nvel = 2 * solver.nd
    for j in range(modes.shape[1]):                   # normalise: max |velocity| = 1, real at its maximum
        i = int(np.argmax(np.abs(modes[:nvel, j])))
        modes[:, j] /= modes[i, j]
    return Eigenpairs(lam, modes, res, tuple(shifts))


@dataclass
class CriticalPoint:
    Re_c: float
    omega_c: float
    St_c: float
    mode: np.ndarray
    history: list[tuple[float, complex]] = field(default_factory=list)    # (Re, leading eigenvalue) evaluations
    level: str = ""


def critical_reynolds(cfg, bracket: tuple[float, float] = (40.0, 60.0), tol: float = 0.01, maxit: int = 30,
                      progress: bool = False) -> CriticalPoint:
    """Reynolds number (``Ubar D / nu``) at which the leading eigenvalue of the steady branch crosses the imaginary
    axis, for the case and data of ``cfg`` (its viscosity is ignored).  The bracket ends are checked with the full
    shift set of the case; inner iterations use the shift nearest to the leading eigenvalue."""
    from ufe.cases import FAMILIES

    S = FAMILIES[cfg.case].setup(cfg.replace(numerics={"solver": "steady"}))
    s, Ubar, D = S.solver, cfg.physics.Ubar, S.D
    nu0 = Ubar * D / 20.0
    states: dict[float, np.ndarray] = {}
    hist: list[tuple[float, complex]] = []
    modes: dict[float, np.ndarray] = {}

    def lam1(Re: float, full: bool) -> float:
        near = min(states, key=lambda r: abs(r - Re)) if states else None
        s.set_nu(Ubar * D / Re)
        r = s.solve(x0=None if near is None else states[near], continuation_nu0=nu0)
        states[Re] = r.x
        shifts = S.default_shifts() if full else (1j * hist[-1][1].imag,)
        ep = leading_eigenpairs(s, r, n_eig=3 if full else 1, shifts=shifts, v0=modes.get(near))
        hist.append((Re, ep.leading))
        modes[Re] = ep.modes[:, 0]
        if progress:
            print(f"  Re = {Re:8.4f}: lambda_1 = {ep.leading:.6f} (Newton {r.iterations}, {r.stages})", flush=True)
        return ep.leading.real

    a, b = bracket
    fa, fb = lam1(a, True), lam1(b, True)
    if fa * fb > 0:
        raise SolverFailure(Status.NO_CONVERGENCE, f"no sign change of Re(lambda_1) on [{a}, {b}] ({fa:.3g}, {fb:.3g})")
    c, side = b, 0
    for _ in range(maxit):
        c_new = (a * fb - b * fa) / (fb - fa)
        fc = lam1(c_new, False)
        done = abs(c_new - c) < tol
        c = c_new
        if done or fc == 0:
            break
        if fc * fb > 0:                                # Illinois modification of regula falsi
            b, fb = c, fc
            if side == -1:
                fa /= 2
            side = -1
        else:
            a, fa = c, fc
            if side == 1:
                fb /= 2
            side = 1
    else:
        raise SolverFailure(Status.NO_CONVERGENCE, f"critical Re: no convergence in {maxit} iterations")
    lc = dict(hist)[c]
    return CriticalPoint(float(c), float(lc.imag), float(lc.imag * D / (2 * np.pi * Ubar)), modes[c], hist,
                         cfg.mesh.level)

"""Incompressible Navier-Stokes, incremental pressure-correction (IPCS) with Crank-Nicolson diffusion and
Adams-Bashforth-2 convection, Taylor-Hood P2/P1.   All matrices are constant -> factorised once.

  1) M (u* - u^n)/dt + N_AB2 + nu/2 K (u* + u^n) = D^T p^n          (tentative velocity, u* = BC on Dirichlet dofs)
  2) Kp (p^{n+1} - p^n) = -(1/dt) D u*                              (pressure increment, 0 on outflow)
  3) M (u^{n+1} - u*) = -dt G (p^{n+1} - p^n)                       (projection)
Natural (do-nothing) outflow: p = 0, nu du/dn = 0.
Density rho = 1.  Forces by the variational (residual) method on the cylinder dofs.
"""
import time
import numpy as np
import scipy.sparse.linalg as spla


class IPCS:
    def __init__(self, fe, nu, dt, Ubar, ramp=0.5, D=0.1, lumped_projection=False):
        self.lumped = lumped_projection
        self.fe, self.nu, self.dt, self.Ubar, self.ramp, self.D = fe, nu, dt, Ubar, ramp, D
        H = fe.geom["H"]
        y = fe.xy[fe.inflow_dofs, 1]
        self.inflow_u = 4 * 1.5 * Ubar * y * (H - y) / H ** 2            # parabolic, U_max = 1.5 Ubar
        F, B = fe.vel_free, fe.vel_dir
        A = (fe.M2 / dt + 0.5 * nu * fe.K2).tocsr()
        self.Rhs = (fe.M2 / dt - 0.5 * nu * fe.K2).tocsr()
        self.A_fb = A[F][:, B].tocsr()
        self.lu_A = spla.splu(A[F][:, F].tocsc(), permc_spec="COLAMD")
        if lumped_projection:
            self.mL = fe.hrz_lumped_mass()[F]
        else:
            self.lu_M = spla.splu(fe.M2[F][:, F].tocsc(), permc_spec="COLAMD")
        # transposed pressure operators in CSR (fast mat-vec) and cylinder-row-only force operators
        self.DxT, self.DyT = fe.Dx.T.tocsr(), fe.Dy.T.tocsr()
        cd_ = fe.cyl_dofs
        self.Mc, self.Kc = fe.M2[cd_].tocsr(), fe.K2[cd_].tocsr()
        self.DxTc, self.DyTc = self.DxT[cd_], self.DyT[cd_]
        pf = fe.p_free
        self.lu_P = spla.splu(fe.Kp[pf][:, pf].tocsc(), permc_spec="COLAMD")
        nd, nv = fe.nd, fe.nv
        self.U = np.zeros((nd, 2)); self.p = np.zeros(nv)
        self.N_prev = None
        self.t = 0.0
        self.pp = fe.locate([(0.15, 0.2), (0.25, 0.2)])                 # DFG pressure probes
        self.N_cur = fe.convect_fast(self.U)

    def bc_values(self, t):
        s = 0.5 * (1 - np.cos(np.pi * min(t / self.ramp, 1.0))) if self.ramp > 0 else 1.0
        ub = np.zeros((len(self.fe.vel_dir), 2))
        idx = np.searchsorted(self.fe.vel_dir, self.fe.inflow_dofs)
        ub[idx, 0] = s * self.inflow_u
        return ub

    def step(self):
        fe, dt, nu = self.fe, self.dt, self.nu
        F, B = fe.vel_free, fe.vel_dir
        U, p = self.U, self.p
        Nab = self.N_cur if self.N_prev is None else 1.5 * self.N_cur - 0.5 * self.N_prev
        rhs = self.Rhs @ U - Nab
        rhs[:, 0] += self.DxT @ p
        rhs[:, 1] += self.DyT @ p
        ub = self.bc_values(self.t + dt)
        Us = np.empty_like(U)
        Us[B] = ub
        Us[F] = self.lu_A.solve(rhs[F] - self.A_fb @ ub)
        div = fe.Dx @ Us[:, 0] + fe.Dy @ Us[:, 1]
        phi = np.zeros(fe.nv)
        phi[fe.p_free] = self.lu_P.solve(-div[fe.p_free] / dt)
        Un = Us.copy()
        g = np.column_stack([fe.Gx @ phi, fe.Gy @ phi])
        Un[F] += (-dt * g[F] / self.mL[:, None]) if self.lumped else self.lu_M.solve(-dt * g[F])
        pn = p + phi
        # force on the cylinder, variational form (reaction at cylinder dofs)
        Nn = fe.convect_fast(Un)
        res = self.Mc @ (Un - U) / dt + Nn[fe.cyl_dofs] + nu * (self.Kc @ Un)      # cylinder rows only
        res[:, 0] -= self.DxTc @ pn
        res[:, 1] -= self.DyTc @ pn
        Fc = -res.sum(axis=0)
        self.N_prev, self.N_cur = self.N_cur, Nn
        self.U, self.p = Un, pn
        self.t += dt
        cd, cl = 2 * Fc / (self.Ubar ** 2 * self.D)
        P = self.fe.tri
        (t0, b0), (t1, b1) = self.pp
        dp = b0 @ pn[P[t0]] - b1 @ pn[P[t1]]
        return cd, cl, dp

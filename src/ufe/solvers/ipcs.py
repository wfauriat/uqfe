"""Incremental pressure-correction scheme (IPCS) with Crank-Nicolson diffusion and Adams-Bashforth-2 convection.

    1) M (u* - u^n)/dt + N_AB2 + nu/2 K (u* + u^n) = Dᵀ p^n          u* = g(t^{n+1}) on Dirichlet dofs
    2) Kp phi = -(1/dt) D u*                                  phi = 0 on pressure-Dirichlet dofs (or one pinned dof)
    3) M (u^{n+1} - u*) = -dt G phi,   p^{n+1} = p^n + phi

All matrices are constant -> factorised once.  Velocity Dirichlet conditions are given per boundary tag as a constant
or a callable ``g(x (n, 2), t) -> (n, 2)`` (tags are applied in order, later tags win on shared dofs).  Forces on
tagged boundaries use the variational (residual) method.  Density 1.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from ufe.linalg import factorize
from ufe.physics.ns import TaylorHoodOperators
from ufe.status import SolverFailure, Status

__all__ = ["IPCS"]

BCValue = float | Sequence[float] | Callable[[np.ndarray, float], np.ndarray]


class IPCS:
    def __init__(self, ops: TaylorHoodOperators, nu: float, dt: float, velocity_bc: Mapping[str, BCValue],
                 pressure_dirichlet: Sequence[str] | None = ("outflow",), lumped_projection: bool = False,
                 convect: str = "numba", force_tags: Sequence[str] = (), slip_y_tags: Sequence[str] = ()) -> None:
        self.ops, self.nu, self.dt = ops, float(nu), float(dt)
        V, Q = ops.V, ops.Q
        self.lumped = lumped_projection
        self._convect = ops.convect_fast if convect == "numba" else ops.convect
        # -- velocity Dirichlet dofs and value providers
        per_tag = {t: V.dofs_on(t) for t in velocity_bc}
        B = np.unique(np.concatenate(list(per_tag.values()))) if per_tag else np.zeros(0, np.int64)
        free = np.ones(V.ndof, bool)
        free[B] = False
        self.B, self.F = B, np.where(free)[0]
        self.slip_y_tags = tuple(slip_y_tags)
        self._bc = []
        for t, val in velocity_bc.items():
            d = per_tag[t]
            idx = np.searchsorted(B, d)
            if callable(val):
                self._bc.append((idx, V.dof_coords[d], val))
            else:
                v = np.broadcast_to(np.asarray(val, float), (len(d), 2)).copy()
                self._bc.append((idx, None, v))
        # -- pressure: Dirichlet (phi = 0) on tags, or a pinned dof for enclosed flows
        if pressure_dirichlet:
            pD = Q.dofs_on(list(pressure_dirichlet))
        else:
            pD = np.array([0], dtype=np.int64)
        pfree = np.ones(Q.ndof, bool)
        pfree[pD] = False
        self.p_free = np.where(pfree)[0]
        self.pinned = not pressure_dirichlet
        # -- factorisations (constant matrices)
        F = self.F
        A = (ops.M2 / self.dt + 0.5 * self.nu * ops.K2).tocsr()
        self.Rhs = (ops.M2 / self.dt - 0.5 * self.nu * ops.K2).tocsr()
        self.A_fb = A[F][:, B].tocsr()
        self.lu_A = factorize(A[F][:, F])
        if lumped_projection:
            self.mL = ops.hrz_lumped_mass()[F]
        else:
            self.lu_M = factorize(ops.M2[F][:, F])
        if self.slip_y_tags:
            B_sy = np.unique(np.concatenate([V.dofs_on(t) for t in self.slip_y_tags]))
            By = np.unique(np.concatenate([B, B_sy]))
            freey = np.ones(V.ndof, bool)
            freey[By] = False
            Fy = np.where(freey)[0]
            self.By, self.Fy = By, Fy
            self._b_in_by = np.searchsorted(By, B)
            self.A_fby = A[Fy][:, By].tocsr()
            self.lu_Ay = factorize(A[Fy][:, Fy])
            if lumped_projection:
                self.mLy = ops.hrz_lumped_mass()[Fy]
            else:
                self.lu_My = factorize(ops.M2[Fy][:, Fy])
        else:
            self.By = self.Fy = None
        self.lu_P = factorize(ops.Kp[self.p_free][:, self.p_free])
        self.DxT, self.DyT = ops.Dx.T.tocsr(), ops.Dy.T.tocsr()
        # -- force operators restricted to the rows of each force tag
        self._force = {}
        for t in force_tags:
            c = V.dofs_on(t)
            self._force[t] = (c, ops.M2[c].tocsr(), ops.K2[c].tocsr(), self.DxT[c].tocsr(), self.DyT[c].tocsr())
        self.forces: dict[str, np.ndarray] = {t: np.zeros(2) for t in force_tags}
        # -- state
        self.U = np.zeros((V.ndof, 2))
        self.p = np.zeros(Q.ndof)
        self.t, self.step_count = 0.0, 0
        self.N_prev = None
        self.N_cur = self._convect(self.U)

    # -- boundary values ---------------------------------------------------------------------------------------
    def bc_values(self, t: float) -> np.ndarray:
        ub = np.zeros((len(self.B), 2))
        for idx, x, val in self._bc:
            ub[idx] = val(x, t) if x is not None else val
        return ub

    def set_initial(self, U: np.ndarray | None = None, p: np.ndarray | None = None) -> None:
        if U is not None:
            self.U = np.array(U, float).reshape(self.U.shape)
        if p is not None:
            self.p = np.array(p, float).reshape(self.p.shape)
        self.N_prev, self.N_cur = None, self._convect(self.U)

    # -- one time step -------------------------------------------------------------------------------------------
    def step(self) -> None:
        ops, dt, nu = self.ops, self.dt, self.nu
        F, B = self.F, self.B
        U, p = self.U, self.p
        Nab = self.N_cur if self.N_prev is None else 1.5 * self.N_cur - 0.5 * self.N_prev
        rhs = self.Rhs @ U - Nab
        rhs[:, 0] += self.DxT @ p
        rhs[:, 1] += self.DyT @ p
        ub = self.bc_values(self.t + dt)
        Us = np.empty_like(U)
        if self.Fy is None:
            Us[B] = ub
            Us[F] = self.lu_A.solve(rhs[F] - self.A_fb @ ub)
        else:
            Us[B, 0] = ub[:, 0]
            Us[F, 0] = self.lu_A.solve(rhs[F, 0] - self.A_fb @ ub[:, 0])
            uby = np.zeros(len(self.By))
            uby[self._b_in_by] = ub[:, 1]
            Us[self.By, 1] = uby
            Us[self.Fy, 1] = self.lu_Ay.solve(rhs[self.Fy, 1] - self.A_fby @ uby)
        div = ops.Dx @ Us[:, 0] + ops.Dy @ Us[:, 1]
        phi = np.zeros(ops.nv)
        phi[self.p_free] = self.lu_P.solve(-div[self.p_free] / dt)
        Un = Us.copy()
        g = np.column_stack([ops.Gx @ phi, ops.Gy @ phi])
        if self.Fy is None:
            Un[F] += (-dt * g[F] / self.mL[:, None]) if self.lumped else self.lu_M.solve(-dt * g[F])
        else:
            Un[F, 0] += (-dt * g[F, 0] / self.mL) if self.lumped else self.lu_M.solve(-dt * g[F, 0])
            Un[self.Fy, 1] += (-dt * g[self.Fy, 1] / self.mLy) if self.lumped else self.lu_My.solve(-dt * g[self.Fy, 1])
        pn = p + phi
        Nn = self._convect(Un)
        for t, (c, Mc, Kc, DxTc, DyTc) in self._force.items():
            res = Mc @ (Un - U) / dt + Nn[c] + nu * (Kc @ Un)
            res[:, 0] -= DxTc @ pn
            res[:, 1] -= DyTc @ pn
            f = -res.sum(axis=0)
            if not np.all(np.isfinite(f)):
                raise SolverFailure(Status.CFL_BLOWUP, f"non-finite force on {t!r} at t={self.t + dt:.6g}",
                                    t=self.t + dt, step=self.step_count + 1)
            self.forces[t] = f
        self.N_prev, self.N_cur = self.N_cur, Nn
        self.U, self.p = Un, pn
        self.t += dt
        self.step_count += 1

    def check_blowup(self, u_max: float) -> float:
        """Raise ``CFL_BLOWUP`` if the velocity is non-finite or exceeds ``u_max``; return the CFL number
        ``max(|u| dt / h)`` over vertices (h = smallest incident cell size)."""
        speed = np.hypot(self.U[:, 0], self.U[:, 1])
        m = float(np.max(speed))
        if not np.isfinite(m) or m > u_max:
            raise SolverFailure(Status.CFL_BLOWUP, f"|u|max = {m:.3g} > {u_max:.3g} at t={self.t:.6g}",
                                t=self.t, step=self.step_count)
        return float(np.max(speed[: self.ops.nv] * self.dt / self._h_vertex))

    @property
    def _h_vertex(self) -> np.ndarray:
        if not hasattr(self, "_hv"):
            mesh = self.ops.mesh
            h = mesh.h_cells()
            hv = np.full(mesh.nv, np.inf)
            for i in range(3):
                np.minimum.at(hv, mesh.cells[:, i], h)
            self._hv = hv
        return self._hv

    # -- restart -----------------------------------------------------------------------------------------------
    def state(self) -> dict[str, np.ndarray]:
        s = dict(t=np.float64(self.t), step=np.int64(self.step_count), U=self.U, p=self.p, N_cur=self.N_cur,
                 has_prev=np.bool_(self.N_prev is not None))
        s["N_prev"] = self.N_prev if self.N_prev is not None else np.zeros_like(self.N_cur)
        return s

    def save_state(self, path, meta: dict | None = None) -> None:
        meta = dict(meta or {}, mesh_id=self.ops.mesh.mesh_id)
        np.savez(path, meta=json.dumps(meta, sort_keys=True), **self.state())

    def load_state(self, path, expect: dict | None = None) -> dict:
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        want = dict(expect or {}, mesh_id=self.ops.mesh.mesh_id)
        bad = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
        if bad:
            raise ValueError(f"restart state does not match this run: {bad}")
        if z["U"].shape != self.U.shape or z["p"].shape != self.p.shape:
            raise ValueError("restart state has the wrong shape")
        self.t, self.step_count = float(z["t"]), int(z["step"])
        self.U, self.p, self.N_cur = z["U"].copy(), z["p"].copy(), z["N_cur"].copy()
        self.N_prev = z["N_prev"].copy() if bool(z["has_prev"]) else None
        return meta

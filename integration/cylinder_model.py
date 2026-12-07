"""Integration probe: the toy cylinder-in-channel solver wrapped as a ``uqkit`` Model.

Solver code in ``toy/`` is NOT modified. Parameters are chosen so that the mesh does not change between samples
(inflow amplitude, viscosity, inflow tilt); fields therefore live on one fixed template mesh, weighted by the lumped P1 mass.

Regimes
-------
``steady``   : Re = Ubar*D/nu in about [7, 40]; time-marched to convergence; outputs C_D, C_L, dp, recirculation length + fields.
``unsteady`` : Re in about [68, 139]; time-marched to T; outputs are PHASE-INVARIANT (St, force statistics, time-mean and RMS fields)
               plus the instantaneous fields at t = T (kept on purpose: they are what a surrogate cannot learn).
"""
import functools
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "toy"))

from fem import TaylorHood  # noqa: E402
from mesh import DFG, distmesh  # noqa: E402
from ns import IPCS  # noqa: E402

from uqkit.core import FieldSpec, Param, ParamSpace, Result, Status, Uniform, mesh_hash  # noqa: E402

D = 0.1
LEVELS = {"level0": dict(), "level1": dict(h_cyl=0.003, grow=0.2, h_wake=0.010, wake_grow=0.18, h_max=0.040)}

REGIMES = {
    "steady": dict(Ubar=(0.10, 0.30), nu=(0.75e-3, 1.5e-3), tilt=(-0.3, 0.3), dt=2.2e-3, T=40.0, tol=1e-7),
    "unsteady": dict(Ubar=(0.75, 1.25), nu=(0.9e-3, 1.1e-3), tilt=(-0.3, 0.3), dt=3.0e-4, T=10.0, window=(6.0, 10.0), every=10),
}


@functools.lru_cache(maxsize=2)
def _fe(level):
    P, tri = distmesh(DFG, verbose=False, **LEVELS[level])
    return TaylorHood(P, tri, DFG)


def _inflow(fe, Ubar, tilt):
    """Parabolic profile times (1 + tilt*(2y/H-1)): the mean flow stays exactly Ubar (antisymmetric perturbation)."""
    H = fe.geom["H"]
    y = fe.xy[fe.inflow_dofs, 1]
    return 4 * 1.5 * Ubar * y * (H - y) / H ** 2 * (1 + tilt * (2 * y / H - 1))


def _recirculation_length(fe, u):
    """Length of the recirculation bubble behind the cylinder along y = cy (0 if there is none)."""
    from scipy.interpolate import LinearNDInterpolator

    g = fe.geom
    xs = np.linspace(g["cx"] + g["R"], g["cx"] + g["R"] + 1.0, 800)
    ul = LinearNDInterpolator(fe.P, u)(xs, np.full_like(xs, g["cy"]))
    neg = np.where(ul < 0)[0]
    if len(neg) == 0:
        return 0.0
    k = neg[-1]
    if k + 1 >= len(xs):
        return float("nan")
    x0 = xs[k] + (0 - ul[k]) * (xs[k + 1] - xs[k]) / (ul[k + 1] - ul[k])
    return float(x0 - (g["cx"] + g["R"]))


def _strouhal(t, cl, Ubar):
    c = cl - cl.mean()
    i = np.where((c[:-1] < 0) & (c[1:] >= 0))[0]
    if len(i) < 3:
        return float("nan")
    tz = t[i] - c[i] * (t[i + 1] - t[i]) / (c[i + 1] - c[i])
    return float(D / (Ubar * np.diff(tz).mean()))


K_CYCLE, H_CYCLE = 16, 4          # phase-locked cycle: K phases per period, Fourier fit with H harmonics


def _crossings(t, cl):
    """Times of upward zero crossings of the (mean-removed) lift: the phase-0 convention of the shedding cycle."""
    c = cl - cl.mean()
    i = np.where((c[:-1] < 0) & (c[1:] >= 0))[0]
    return t[i] - c[i] * (t[i + 1] - t[i]) / (c[i + 1] - c[i])


def _phase_basis(ph):
    cols = [np.ones_like(ph)]
    for h in range(1, H_CYCLE + 1):
        cols += [np.cos(2 * np.pi * h * ph), np.sin(2 * np.pi * h * ph)]
    return np.column_stack(cols)


def _cycle(t_fine, cl, snap_t, snap_u, snap_om, nv):
    """Phase-locked limit cycle (K, nv, 3 = u, v, omega): snapshots are mapped to the local phase between lift crossings and fitted
    with H harmonics (least squares); returns (cycle, mean period) or None if fewer than 3 crossings."""
    tz = _crossings(t_fine, cl)
    if len(tz) < 3:
        return None
    snap_t = np.asarray(snap_t)
    k = np.searchsorted(tz, snap_t, side="right") - 1
    ok = (k >= 0) & (k < len(tz) - 1)
    phi = (snap_t[ok] - tz[k[ok]]) / (tz[k[ok] + 1] - tz[k[ok]])
    S = np.concatenate([np.asarray(snap_u)[ok], np.asarray(snap_om)[ok][:, :, None]], axis=2).reshape(int(ok.sum()), -1).astype(float)
    Bm = _phase_basis(phi)
    C = np.linalg.solve(Bm.T @ Bm, Bm.T @ S)
    cyc = _phase_basis(np.arange(K_CYCLE) / K_CYCLE) @ C
    return cyc.reshape(K_CYCLE, nv, 3), float(np.diff(tz).mean())


class CylinderModel:
    """``uqkit`` Model: theta = (Ubar, nu, tilt) -> scalars + fields on the fixed template mesh."""

    def __init__(self, regime="steady", level="level0", dt=None, T=None):
        cfg = dict(REGIMES[regime])
        self.regime, self.level = regime, level
        self.dt = float(dt or cfg["dt"]); self.T = float(T or cfg["T"]); self.cfg = cfg
        self.space = ParamSpace((Param("Ubar", Uniform(*cfg["Ubar"])), Param("nu", Uniform(*cfg["nu"])),
                                 Param("tilt", Uniform(*cfg["tilt"]))))
        fe = _fe(level)
        mid = mesh_hash(fe.P, fe.tri)
        mk = lambda name, nc: FieldSpec(name, fe.nv, fe.m1, mid, n_comp=nc, coords=fe.P)  # noqa: E731
        if regime == "steady":
            self.scalar_names = ["cd", "cl", "dp", "Lr"]
            self.field_specs = {"vel": mk("vel", 2), "p": mk("p", 1), "omega": mk("omega", 1)}
        else:
            self.scalar_names = ["St", "cd_mean", "cd_amp", "cl_amp", "cl_rms", "dp_mean", "cl_growth", "period"]
            self.field_specs = {"vel_mean": mk("vel_mean", 2), "vel_rms": mk("vel_rms", 2), "om_mean": mk("om_mean", 1),
                                "vel_inst": mk("vel_inst", 2), "om_inst": mk("om_inst", 1),
                                "cycle": FieldSpec("cycle", fe.nv, fe.m1, mid, n_comp=3, coords=fe.P, t=np.arange(K_CYCLE) / K_CYCLE)}
        self.fidelity = int(level != "level0")
        self.cost_estimate = 25.0 if regime == "steady" else 70.0

    def config(self):
        return dict(kind="cylinder_toy", regime=self.regime, level=self.level, dt=self.dt, T=self.T,
                    cfg={k: v for k, v in self.cfg.items() if k not in ("dt", "T")})

    # ------------------------------------------------------------------
    def evaluate(self, theta):
        t_start = time.perf_counter()
        Ubar, nu, tilt = (float(x) for x in theta)
        fe = _fe(self.level)
        s = IPCS(fe, nu, self.dt, Ubar, ramp=0.5 if self.regime == "steady" else 0.3, D=D)
        s.inflow_u = _inflow(fe, Ubar, tilt)
        nv = fe.nv
        nsteps = int(round(self.T / self.dt))
        try:
            res = self._steady(s, fe, nsteps, Ubar) if self.regime == "steady" else self._unsteady(s, fe, nsteps, Ubar)
        except FloatingPointError as e:
            return Result.failed(Status.CFL_BLOWUP, str(e), cost=time.perf_counter() - t_start)
        res.cost = time.perf_counter() - t_start
        res.meta.update(Re=Ubar * D / nu, dt=self.dt, nsteps=nsteps)
        return res

    # ------------------------------------------------------------------
    def _check(self, s):
        if not np.all(np.isfinite(s.U)) or np.abs(s.U).max() > 50.0:
            raise FloatingPointError(f"blow-up at t={s.t:.4f} (max|U|={np.abs(s.U).max():.3g})")

    def _steady(self, s, fe, nsteps, Ubar):
        prev, hist = None, []
        for n in range(nsteps):
            cd, cl, dp = s.step()
            if n % 50 == 49:
                self._check(s)
                cur = np.array([cd, cl, dp])
                if prev is not None and s.t > 8.0 and np.all(np.abs(cur - prev) <= self.cfg["tol"] * (1 + np.abs(cur))):
                    break
                prev = cur
        else:
            return Result.failed(Status.NO_CONVERGENCE, f"not converged by t={s.t:.1f}")
        U = s.U[:fe.nv]
        out = dict(cd=float(cd), cl=float(cl), dp=float(dp), Lr=_recirculation_length(fe, U[:, 0]))
        om = fe.vorticity_p1(s.U)
        return Result(scalars=out, fields={"vel": U.copy(), "p": s.p[:, None].copy(), "omega": om[:, None]})

    def _unsteady(self, s, fe, nsteps, Ubar):
        t0, t1 = self.cfg["window"]; every = self.cfg["every"]; nv = fe.nv
        ts, cds, cls, dps = [], [], [], []
        S1 = np.zeros((nv, 2)); S2 = np.zeros((nv, 2)); O1 = np.zeros(nv); nsamp = 0
        snap_t, snap_u, snap_om = [], [], []
        for n in range(nsteps):
            cd, cl, dp = s.step()
            if n % 100 == 99:
                self._check(s)
            if s.t >= t0:
                ts.append(s.t); cds.append(cd); cls.append(cl); dps.append(dp)
                if n % every == 0:
                    U = s.U[:nv]; om = fe.vorticity_p1(s.U); S1 += U; S2 += U * U; O1 += om; nsamp += 1
                    snap_t.append(s.t); snap_u.append(U.astype(np.float32)); snap_om.append(om.astype(np.float32))
        ts, cds, cls, dps = map(np.asarray, (ts, cds, cls, dps))
        mean = S1 / nsamp
        rms = np.sqrt(np.maximum(S2 / nsamp - mean ** 2, 0.0))
        q = len(cls) // 4
        amp = lambda x: 0.5 * (x.max() - x.min())  # noqa: E731
        cl_amp = amp(cls[q:])
        if cl_amp < 0.05:
            return Result.failed(Status.NO_CONVERGENCE, f"no shedding developed (cl_amp={cl_amp:.3g})")
        St = _strouhal(ts, cls, Ubar)
        cyc = _cycle(ts, cls, snap_t, snap_u, snap_om, nv)
        if cyc is None:
            return Result.failed(Status.NO_CONVERGENCE, "fewer than 3 lift crossings in the window")
        cycle, period = cyc
        sc = dict(St=St, cd_mean=float(cds.mean()), cd_amp=float(amp(cds[q:])), cl_amp=float(cl_amp),
                  cl_rms=float(np.sqrt(np.mean((cls - cls.mean()) ** 2))), dp_mean=float(dps.mean()),
                  cl_growth=float(amp(cls[-q:]) / max(amp(cls[:q]), 1e-12)), period=period)
        return Result(scalars=sc, fields={"vel_mean": mean, "vel_rms": rms, "om_mean": (O1 / nsamp)[:, None],
                                          "vel_inst": s.U[:nv].copy(), "om_inst": fe.vorticity_p1(s.U)[:, None], "cycle": cycle})

    def trajectory(self, theta, stride=20):
        """True time evolution at one theta (unsteady regime): snapshots over the averaging window + lift history + crossing times."""
        assert self.regime == "unsteady"
        Ubar, nu, tilt = (float(x) for x in theta)
        fe = _fe(self.level); nv = fe.nv
        s = IPCS(fe, nu, self.dt, Ubar, ramp=0.3, D=D); s.inflow_u = _inflow(fe, Ubar, tilt)
        t0, _ = self.cfg["window"]
        tt, cl_h, st, su, so = [], [], [], [], []
        for n in range(int(round(self.T / self.dt))):
            cd, cl, dp = s.step()
            if s.t >= t0:
                tt.append(s.t); cl_h.append(cl)
                if n % stride == 0:
                    st.append(s.t); su.append(s.U[:nv].astype(np.float32)); so.append(fe.vorticity_p1(s.U).astype(np.float32))
        tt, cl_h = np.asarray(tt), np.asarray(cl_h)
        return dict(t=np.asarray(st), U=np.asarray(su), om=np.asarray(so), t_cl=tt, cl=cl_h, tz=_crossings(tt, cl_h),
                    St=_strouhal(tt, cl_h, Ubar), Re=Ubar * D / nu)


@functools.lru_cache(maxsize=4)
def _model_cache(regime, level="level0"):
    """Per-process cached CylinderModel (handy for pools that map a plain function over thetas)."""
    return CylinderModel(regime, level)

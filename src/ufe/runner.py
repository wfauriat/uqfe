"""Run a configuration: build the case, march in time, record history, report a status (failures are data).

Output folder (optional): ``<out_dir>/<config_hash[:16]>/`` with ``config.json``, ``result.json``, ``history.npz``,
``mesh.npz`` and ``state.npz`` (restart).  Runs are idempotent: an existing OK result for the same configuration is
loaded instead of recomputed (``overwrite=True`` forces a rerun).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import ufe
from ufe.cases import FAMILIES
from ufe.config import RunConfig
from ufe.mesh import MeshError
from ufe.qoi import OnlineFieldStats, fit_phase_cycle, strouhal, unsteady_qois
from ufe.status import SolverFailure, Status

__all__ = ["RunResult", "run", "load_result"]


class _SteadyDone(Exception):
    """Internal: leaves the time loop after a steady solve."""


@dataclass
class RunResult:
    status: Status
    message: str
    config: RunConfig
    config_hash: str
    mesh_id: str | None = None
    template_id: str | None = None
    wall: float = 0.0
    n_steps: int = 0
    t_end: float = 0.0
    history: dict[str, np.ndarray] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    path: str | None = None
    snapshots: dict[str, np.ndarray] = field(default_factory=dict)
    fields: dict[str, np.ndarray] = field(default_factory=dict)      # extracted steady or phase-invariant fields (S5)
    checks: dict[str, np.ndarray] = field(default_factory=dict)      # CFL number at the blow-up checks
    steady_state: object | None = None                               # SteadyResult of a steady run

    @property
    def ok(self) -> bool:
        return self.status == Status.OK

    def to_json(self) -> dict[str, Any]:
        summary = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in self.summary.items()}
        return dict(status=int(self.status), status_name=self.status.name, message=self.message,
                    config_hash=self.config_hash, mesh_id=self.mesh_id, template_id=self.template_id, wall=self.wall,
                    n_steps=self.n_steps, t_end=self.t_end, summary=summary, code_version=f"ufe-{ufe.__version__}")


def summarise(history: dict[str, np.ndarray], D: float, Ubar: float, T: float) -> dict[str, float]:
    """Final values and statistics over the second half of the run (St from the lift)."""
    t = history.get("t")
    if t is None or len(t) == 0:
        return {}
    out = {f"{k}_final": float(v[-1]) for k, v in history.items() if k != "t"}
    w = t >= 0.5 * T
    if w.sum() > 2:
        for k in ("cd", "cl", "dp"):
            if k in history:
                v = history[k][w]
                out.update({f"{k}_mean": float(v.mean()), f"{k}_max": float(v.max()), f"{k}_min": float(v.min())})
        if "cl" in history:
            out["St"] = strouhal(t, history["cl"], D, Ubar, t_min=0.5 * T)
    return out


def _run_dir(out_dir: str, cfg: RunConfig) -> str:
    return os.path.join(out_dir, cfg.hash[:16])


def load_result(path: str) -> RunResult:
    with open(os.path.join(path, "result.json")) as f:
        r = json.load(f)
    with open(os.path.join(path, "config.json")) as f:
        cfg = RunConfig.from_json(f.read())
    hp = os.path.join(path, "history.npz")
    z = dict(np.load(hp)) if os.path.exists(hp) else {}
    hist = {k: v for k, v in z.items() if not k.startswith("check_")}
    checks = {k[6:]: v for k, v in z.items() if k.startswith("check_")}
    fp = os.path.join(path, "fields.npz")
    fields = dict(np.load(fp)) if os.path.exists(fp) else {}
    summary = {k: (float("nan") if v is None else v) for k, v in r["summary"].items()}
    return RunResult(Status(r["status"]), r["message"], cfg, r["config_hash"], r.get("mesh_id"),
                     r.get("template_id", r.get("mesh_id")), r["wall"], r["n_steps"], r["t_end"], hist, summary, path,
                     fields=fields, checks=checks)


def _vertex_frame(setup, U: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Pack vertex fields ``(nv, 4) = [u, v, p, omega]``."""
    nv = setup.mesh.nv
    return np.column_stack([U[:nv, 0], U[:nv, 1], p, setup.ops.vorticity_p1(U)])


def _unpack_field_bundle(mean: np.ndarray, rms: np.ndarray, harm: np.ndarray | None = None,
                         cycle: np.ndarray | None = None, phases: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Unpack packed ``(nv, 4)`` stats/harmonics/cycle into named ``vel``, ``p``, ``omega`` arrays."""
    slices = (("vel", slice(0, 2)), ("p", slice(2, 3)), ("omega", slice(3, 4)))
    out: dict[str, np.ndarray] = {}
    for name, sl in slices:
        out[f"{name}_mean"] = mean[:, sl].copy()
        out[f"{name}_rms"] = rms[:, sl].copy()
        if harm is not None:
            out[f"{name}_harm"] = harm[:, :, sl].copy()
        if cycle is not None:
            out[f"{name}_cycle"] = cycle[:, :, sl].copy()
    if phases is not None and len(phases):
        out["cycle_phases"] = phases.copy()
    return out


def run(cfg: RunConfig, out_dir: str | None = None, restart: str | None = None, overwrite: bool = False,
        progress: bool = False, callback: Callable[[dict[str, Any]], None] | None = None,
        callback_every: int = 0) -> RunResult:
    """Run ``cfg`` (optionally continuing from a restart state) and return a :class:`RunResult`.

    ``callback`` (optional, e.g. for a GUI) receives plain dicts: ``{"stage": "setup", ...}`` once the case is built,
    then ``{"stage": "step", "step", "nsteps", "t", "T", "cd", "cl", "dp"}`` every ``callback_every`` time steps
    (default: about 400 calls per run) and at the last step.  It must not raise; it cannot change the run."""
    h = cfg.hash
    path = _run_dir(out_dir, cfg) if out_dir else None
    if path and not overwrite and os.path.exists(os.path.join(path, "result.json")):
        prev = load_result(path)
        if prev.ok:
            return prev
    res = RunResult(Status.OK, "", cfg, h, path=path)
    t0 = time.time()
    hist: dict[str, list] = {"t": [], "cd": [], "cl": [], "dp": []}
    cfl_t, cfl_v = [], []
    snaps: dict[str, list] = {"t": [], "u": [], "v": [], "p": [], "omega": []}
    avg_t: list[float] = []
    avg_frames: list[np.ndarray] = []
    online: OnlineFieldStats | None = None
    setup = None
    try:
        family = FAMILIES.get(cfg.case)
        if family is None:
            raise ValueError(f"unknown case family {cfg.case!r} (have {sorted(FAMILIES)})")
        setup = family.setup(cfg)
        res.mesh_id = setup.mesh.mesh_id
        res.template_id = setup.mesh.template_id
        s, nm, oc = setup.solver, cfg.numerics, cfg.outputs
        if callback is not None:
            callback({"stage": "setup", "solver": nm.solver, "nv": int(setup.mesh.nv), "nt": int(setup.mesh.nt)})
        if nm.solver == "steady":
            q, sol = setup.solve_steady()
            res.n_steps = int(q["iterations"])
            res.summary = q
            res.steady_state = sol
            if oc.save_fields:
                nv = setup.mesh.nv
                res.fields = {
                    "vel": sol.U[:nv].copy(),
                    "p": sol.p[:, None].copy(),
                    "omega": setup.ops.vorticity_p1(sol.U)[:, None].copy(),
                }
                if getattr(sol, "nu_t", None) is not None:
                    res.fields["nu_t"] = sol.nu_t[:, None].copy()
            raise _SteadyDone
        if restart:
            s.load_state(restart, expect={"restart_key": cfg.restart_key()})
        if oc.t_avg is not None:
            if oc.t_avg < 0.0 or oc.t_avg >= nm.T:
                raise ValueError(f"t_avg ({oc.t_avg}) must satisfy 0 <= t_avg < T ({nm.T})")
            if oc.avg_every < 1:
                raise ValueError(f"avg_every ({oc.avg_every}) must be >= 1")
        nsteps = int(round((nm.T - s.t) / nm.dt))
        cb_every = callback_every if callback_every > 0 else max(1, nsteps // 400)
        u_max = nm.blowup_factor * setup.u_peak
        need_cycle = oc.t_avg is not None and oc.cycle_phases > 0 and oc.cycle_harmonics > 0
        if oc.t_avg is not None and not need_cycle:
            online = OnlineFieldStats((setup.mesh.nv, 4))
        in_avg = False
        snap_t = list(oc.snapshot_times)
        snap_i = 0
        for n in range(nsteps):
            s.step()
            if (n + 1) % oc.history_every == 0 or n + 1 == nsteps:
                q = setup.qoi()
                hist["t"].append(s.t)
                for k in ("cd", "cl", "dp"):
                    hist[k].append(q[k])
            if (n + 1) % nm.check_every == 0 or n + 1 == nsteps:
                cfl_t.append(s.t)
                cfl_v.append(s.check_blowup(u_max))
            frame = None
            if oc.t_avg is not None and s.t >= oc.t_avg - 1e-12 * nm.dt:
                first_avg = not in_avg
                in_avg = True
                if first_avg or (n + 1) % oc.avg_every == 0 or n + 1 == nsteps:
                    frame = _vertex_frame(setup, s.U, s.p)
                    if need_cycle:
                        avg_t.append(float(s.t))
                        avg_frames.append(frame.astype(np.float32))
                    elif online is not None:
                        online.update(frame)
            take = bool(oc.snapshot_every) and (n + 1) % oc.snapshot_every == 0
            while snap_i < len(snap_t) and s.t >= snap_t[snap_i] - 0.5 * nm.dt:   # nearest step to each requested time
                take = True
                snap_i += 1
            if take:
                if frame is None:
                    frame = _vertex_frame(setup, s.U, s.p)
                snaps["t"].append(s.t)
                snaps["u"].append(frame[:, 0].astype(np.float32))
                snaps["v"].append(frame[:, 1].astype(np.float32))
                snaps["p"].append(frame[:, 2].astype(np.float32))
                snaps["omega"].append(frame[:, 3].astype(np.float32))
            if callback is not None and ((n + 1) % cb_every == 0 or n + 1 == nsteps):
                q = setup.qoi()
                callback({"stage": "step", "step": n + 1, "nsteps": nsteps, "t": float(s.t), "T": float(nm.T),
                          "cd": float(q["cd"]), "cl": float(q["cl"]), "dp": float(q["dp"])})
            if progress and (n + 1) % max(1, nsteps // 10) == 0:
                print(f"  t={s.t:7.3f}  " + "  ".join(f"{k}={v[-1]:+.5f}" for k, v in hist.items() if k != "t" and v),
                      flush=True)
        res.n_steps = nsteps
    except _SteadyDone:
        pass
    except SolverFailure as e:
        res.status, res.message = e.status, e.message
        res.summary = dict(e.info.get("summary", {}))
    except MeshError as e:
        res.status, res.message = Status.MESH_FAIL, str(e)
    except Exception as e:  # noqa: BLE001 - every failure becomes a reported status
        res.status, res.message = Status.OTHER, f"{type(e).__name__}: {e}"
    res.wall = time.time() - t0
    res.history = {k: np.asarray(v, float) for k, v in hist.items()}
    res.checks = {"t": np.asarray(cfl_t, float), "cfl": np.asarray(cfl_v, float)}
    if setup is not None and cfg.numerics.solver != "steady":
        oc = cfg.outputs
        res.t_end = float(setup.solver.t)
        if oc.t_avg is not None and res.ok and len(res.history.get("t", ())):
            uq = unsteady_qois(res.history["t"], res.history["cd"], res.history["cl"], res.history["dp"],
                               setup.D, cfg.physics.Ubar, t_min=oc.t_avg)
            res.summary = {f"{k}_final": float(res.history[k][-1]) for k in ("cd", "cl", "dp")}
            res.summary.update(uq)
            fit = None
            if avg_t:
                data = np.asarray(avg_frames, dtype=float)
                fit = fit_phase_cycle(res.history["t"], res.history["cl"], np.asarray(avg_t), data,
                                      K=oc.cycle_phases, H=oc.cycle_harmonics, t_min=oc.t_avg)
                if fit is not None:
                    res.fields.update(_unpack_field_bundle(fit.mean, fit.rms, fit.harmonics, fit.cycle, fit.phases))
                    res.summary["cycle_residual_rms"] = float(fit.residual_rms)
                else:
                    mu = data.mean(axis=0)
                    rms = np.sqrt(np.maximum(np.mean((data - mu[None]) ** 2, axis=0), 0.0))
                    res.fields.update(_unpack_field_bundle(mu, rms))
            elif online is not None and online.n > 0:
                res.fields.update(_unpack_field_bundle(online.mean, online.rms))
            if oc.save_inst_fields:
                nv = setup.mesh.nv
                res.fields["vel_inst"] = setup.solver.U[:nv].copy()
                res.fields["p_inst"] = setup.solver.p[:, None].copy()
                res.fields["omega_inst"] = setup.ops.vorticity_p1(setup.solver.U)[:, None].copy()
            if oc.require_shedding:
                cl_amp = res.summary.get("cl_amp", 0.0)
                n_per = int(res.summary.get("n_periods", 0))
                st = res.summary.get("St", float("nan"))
                need_fit = oc.cycle_phases > 0 and oc.cycle_harmonics > 0
                if not np.isfinite(st) or n_per < 2 or cl_amp < oc.min_cl_amp or (need_fit and fit is None):
                    res.status = Status.NO_CONVERGENCE
                    res.message = (f"no periodic shedding developed in t >= {oc.t_avg} "
                                   f"(n_periods={n_per}, cl_amp={cl_amp:.3g}, min_cl_amp={oc.min_cl_amp:.3g})")
        else:
            res.summary = summarise(res.history, setup.D, cfg.physics.Ubar, cfg.numerics.T)
        if cfl_v:
            res.summary["cfl_max"] = float(np.max(cfl_v))
        mq = getattr(setup, "mesh_quality", None)
        if mq is not None:
            res.summary["min_angle_deg"] = float(mq.min_angle_deg)
            res.summary["min_det_ratio"] = float(mq.min_det_ratio)
    if snaps["t"]:
        res.snapshots = {k: np.asarray(v) for k, v in snaps.items()}
    if path:
        _write(res, setup)
    return res


def _write(res: RunResult, setup) -> None:
    os.makedirs(res.path, exist_ok=True)
    with open(os.path.join(res.path, "config.json"), "w") as f:
        f.write(res.config.to_json())
    np.savez(os.path.join(res.path, "history.npz"), **res.history,
             **{f"check_{k}": v for k, v in res.checks.items()})
    if res.snapshots:
        np.savez_compressed(os.path.join(res.path, "snapshots.npz"), **res.snapshots)
    if res.fields:
        np.savez_compressed(os.path.join(res.path, "fields.npz"), **res.fields)
    if setup is not None:
        setup.mesh.save(os.path.join(res.path, "mesh.npz"))
        if res.config.outputs.save_state and res.ok and res.steady_state is not None:
            extra = res.steady_state.extras if res.config.outputs.save_fields else {}
            np.savez(os.path.join(res.path, "steady.npz"), U=res.steady_state.U, p=res.steady_state.p, **extra)
        elif res.config.outputs.save_state and res.ok:
            setup.solver.save_state(os.path.join(res.path, "state.npz"),
                                    meta={"restart_key": res.config.restart_key(), "config_hash": res.config_hash})
    tmp = os.path.join(res.path, "result.json.tmp")
    with open(tmp, "w") as f:
        json.dump(res.to_json(), f, indent=1, sort_keys=True)
    os.replace(tmp, os.path.join(res.path, "result.json"))

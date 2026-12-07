"""Run a configuration: build the case, march in time, record history, report a status (failures are data).

Output folder (optional): ``<out_dir>/<config_hash[:16]>/`` with ``config.json``, ``result.json``, ``history.npz``,
``mesh.npz`` and ``state.npz`` (restart).  Runs are idempotent: an existing OK result for the same configuration is
loaded instead of recomputed (``overwrite=True`` forces a rerun).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import ufe
from ufe.cases import FAMILIES
from ufe.config import RunConfig
from ufe.mesh import MeshError
from ufe.qoi import strouhal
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
    wall: float = 0.0
    n_steps: int = 0
    t_end: float = 0.0
    history: dict[str, np.ndarray] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    path: str | None = None
    snapshots: dict[str, np.ndarray] = field(default_factory=dict)
    checks: dict[str, np.ndarray] = field(default_factory=dict)      # CFL number at the blow-up checks
    steady_state: object | None = None                               # SteadyResult of a steady run

    @property
    def ok(self) -> bool:
        return self.status == Status.OK

    def to_json(self) -> dict[str, Any]:
        summary = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in self.summary.items()}
        return dict(status=int(self.status), status_name=self.status.name, message=self.message,
                    config_hash=self.config_hash, mesh_id=self.mesh_id, wall=self.wall, n_steps=self.n_steps,
                    t_end=self.t_end, summary=summary, code_version=f"ufe-{ufe.__version__}")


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
    summary = {k: (float("nan") if v is None else v) for k, v in r["summary"].items()}
    return RunResult(Status(r["status"]), r["message"], cfg, r["config_hash"], r.get("mesh_id"), r["wall"],
                     r["n_steps"], r["t_end"], hist, summary, path, checks=checks)


def run(cfg: RunConfig, out_dir: str | None = None, restart: str | None = None, overwrite: bool = False,
        progress: bool = False) -> RunResult:
    """Run ``cfg`` (optionally continuing from a restart state) and return a :class:`RunResult`."""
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
    setup = None
    try:
        family = FAMILIES.get(cfg.case)
        if family is None:
            raise ValueError(f"unknown case family {cfg.case!r} (have {sorted(FAMILIES)})")
        setup = family.setup(cfg)
        res.mesh_id = setup.mesh.mesh_id
        s, nm, oc = setup.solver, cfg.numerics, cfg.outputs
        if nm.solver == "steady":
            q, sol = setup.solve_steady()
            res.n_steps = int(q["iterations"])
            res.summary = q
            res.steady_state = sol
            raise _SteadyDone
        if restart:
            s.load_state(restart, expect={"restart_key": cfg.restart_key()})
        nsteps = int(round((nm.T - s.t) / nm.dt))
        u_max = nm.blowup_factor * setup.u_peak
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
            if oc.snapshot_every and (n + 1) % oc.snapshot_every == 0:
                nv = setup.mesh.nv
                snaps["t"].append(s.t)
                snaps["u"].append(s.U[:nv, 0].astype(np.float32))
                snaps["v"].append(s.U[:nv, 1].astype(np.float32))
                snaps["p"].append(s.p.astype(np.float32))
                snaps["omega"].append(setup.ops.vorticity_p1(s.U).astype(np.float32))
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
        res.t_end = float(setup.solver.t)
        res.summary = summarise(res.history, setup.D, cfg.physics.Ubar, cfg.numerics.T)
        if cfl_v:
            res.summary["cfl_max"] = float(np.max(cfl_v))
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

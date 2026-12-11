"""Qt-free backend of the ``ufe`` GUI: the only module of ``ufe_gui`` that imports the solver.

It turns form values into a :class:`~ufe.config.RunConfig`, previews meshes (failures are data, as in the solver),
runs the solver in a separate process (:class:`RunJob`: live progress, hard cancel) and turns a
:class:`~ufe.runner.RunResult` into a self-contained, saveable :class:`RunBundle` (mesh + fields + histories) with a
catalogue of plottable fields (:meth:`RunBundle.field_views`).  Everything here is testable without Qt.
"""

from __future__ import annotations

import importlib
import json
import math
import multiprocessing as mp
import os
import queue
import signal
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ufe.cases import PRESETS
from ufe.cases.cylinder_channel import CASE_SPEC, DEFAULT_GEOMETRY, LEVELS, SENSITIVITY_PARAMS, make_mesh_with_quality
from ufe.config import RunConfig
from ufe.mesh import MeshError
from ufe.status import Status

__all__ = [
    "BUNDLE_FORMAT",
    "DEFAULT_GEOMETRY",
    "DT_BY_LEVEL",
    "GEOMETRY_KEYS",
    "LEVEL_NAMES",
    "PHYSICS_KEYS",
    "PRESET_LABELS",
    "RE_CRITICAL_DFG",
    "FieldView",
    "MeshPreview",
    "ParamInfo",
    "ProcessJob",
    "RunBundle",
    "RunJob",
    "derived_quantities",
    "mesh_preview",
    "param_info",
    "preset",
    "suggest_dt",
]

BUNDLE_FORMAT = "ufe_gui.bundle/1"
LEVEL_NAMES = tuple(LEVELS)
GEOMETRY_KEYS = ("cx", "cy", "R", "aspect", "angle", "H", "L")
PHYSICS_KEYS = ("nu", "Ubar", "tilt", "ramp")
SENSITIVITY_KEYS = tuple(SENSITIVITY_PARAMS)
# Time steps of the DFG 2D-2 verification study (docs/verification/DFG_RESULTS.md) at Ubar = 1, R = 0.05.
DT_BY_LEVEL = {"level0": 5.0e-4, "level1": 3.5e-4, "level2": 2.5e-4}
RE_CRITICAL_DFG = 48.7       # Hopf point of the DFG circle on level1 (S3; campaign GP neutral surface: 48.70)
PRESET_LABELS = {
    "dfg-2d1": "DFG 2D-1: steady, Re = 20 (Newton)",
    "dfg-2d2": "DFG 2D-2: von Karman street, Re = 100 (IPCS)",
}


# ---------------------------------------------------------------------------------------------------------------------
# Parameters and configurations
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ParamInfo:
    name: str
    group: str              # "physics" | "geometry"
    default: float
    bounds: tuple[float, float]
    description: str


def param_info() -> dict[str, ParamInfo]:
    """Case-family parameters (defaults, advisory bounds, descriptions) from ``CASE_SPEC``."""
    out = {}
    for k, p in CASE_SPEC.params.items():
        default = DEFAULT_GEOMETRY.get(k, p.default) if p.section == "geometry" else p.default
        out[k] = ParamInfo(k, p.section, float(default), (float(p.bounds[0]), float(p.bounds[1])), p.description)
    return out


def preset(name: str) -> RunConfig:
    """A solver preset (``dfg-2d1``, ``dfg-2d2``) with the outputs the GUI shows by default."""
    cfg = PRESETS[name]
    if cfg.numerics.solver == "steady":
        return cfg.replace(outputs={"save_fields": True})
    return cfg.replace(outputs={"t_avg": 5.0, "snapshot_every": 100})


def suggest_dt(level: str, Ubar: float, R: float = 0.05) -> float:
    """Time step for IPCS on ``level``: the verified DFG 2D-2 value, scaled for constant CFL (dt ~ h / U, h ~ R near
    the obstacle once the template is morphed)."""
    base = DT_BY_LEVEL.get(level, DT_BY_LEVEL["level0"])
    dt = base / max(Ubar, 1e-6) * min(1.0, R / 0.05)
    return float(min(dt, 5e-3))


def derived_quantities(cfg: RunConfig) -> dict[str, Any]:
    """Quantities shown next to the form: D, Re, regime hint, number of steps, run identity."""
    g = dict(DEFAULT_GEOMETRY)
    g.update(cfg.mesh.geometry)
    D = 2.0 * g["R"]
    Re = cfg.physics.Ubar * D / cfg.physics.nu
    out: dict[str, Any] = {"D": D, "Re": Re, "hash": cfg.hash[:16]}
    circle_dfg = all(math.isclose(g[k], DEFAULT_GEOMETRY[k]) for k in ("cx", "cy", "aspect", "angle", "H", "L"))
    if circle_dfg:
        out["regime"] = "steady (below Hopf point)" if Re < RE_CRITICAL_DFG else "periodic shedding expected"
    else:
        out["regime"] = ("Hopf point depends on geometry (campaign: Re_c in [36, 73]); "
                         "use the steady solver with eigenvalues to check")
    if cfg.numerics.solver != "steady":
        out["nsteps"] = int(round(cfg.numerics.T / cfg.numerics.dt))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Mesh preview
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class MeshPreview:
    status: str                         # Status name: "OK" or "MESH_FAIL"
    message: str = ""
    points: np.ndarray | None = None
    cells: np.ndarray | None = None
    quality: dict[str, float] = field(default_factory=dict)
    wall: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == "OK"


def mesh_preview(cfg: RunConfig) -> MeshPreview:
    """Build (or morph) the mesh of ``cfg`` and its quality; an invalid geometry gives ``MESH_FAIL``, never raises."""
    t0 = time.time()
    try:
        m, q = make_mesh_with_quality(cfg.mesh)
    except (MeshError, ValueError) as e:
        return MeshPreview(Status.MESH_FAIL.name, str(e), wall=time.time() - t0)
    qual = {k: float(getattr(q, k)) for k in ("n_inverted", "min_angle_deg", "max_angle_deg", "min_area_ratio",
                                              "max_area_ratio", "min_det_ratio", "min_curved_jac_ratio")}
    qual["nv"], qual["nt"] = float(m.nv), float(m.nt)
    return MeshPreview("OK", "", m.points.copy(), m.cells.copy(), qual, time.time() - t0)


# ---------------------------------------------------------------------------------------------------------------------
# Run bundle: everything needed to display (and reload) one run
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class FieldView:
    """One plottable vertex field: ``values`` is ``(nv,)`` or, for animations, ``(n_frames, nv)``."""

    label: str
    values: np.ndarray
    cmap: str = "viridis"
    symmetric: bool = False
    frame_labels: tuple[str, ...] = ()
    vector: np.ndarray | None = None    # (nv, 2) velocity for streamlines (static views only)

    @property
    def animated(self) -> bool:
        return self.values.ndim == 2


@dataclass
class RunBundle:
    config: RunConfig
    status: str
    message: str
    wall: float
    summary: dict[str, Any]
    history: dict[str, np.ndarray]
    fields: dict[str, np.ndarray]
    snapshots: dict[str, np.ndarray]
    points: np.ndarray | None
    cells: np.ndarray | None
    eigvals: np.ndarray | None = None
    modes: np.ndarray | None = None      # (n_modes, nv, 2) complex vertex velocity of the leading eigenmodes
    t_end: float = 0.0
    n_steps: int = 0

    @property
    def ok(self) -> bool:
        return self.status == "OK"

    @property
    def steady(self) -> bool:
        return self.config.numerics.solver == "steady"

    # -- construction -------------------------------------------------------------------------------------------
    @classmethod
    def from_result(cls, res) -> RunBundle:
        """From a :class:`ufe.runner.RunResult` (the mesh is rebuilt from the config, a cached, deterministic call)."""
        from ufe.cases import FAMILIES

        pts = cells = None
        try:
            fam = FAMILIES.get(res.config.case)
            maker = (
                fam.make_mesh_with_quality
                if fam is not None and hasattr(fam, "make_mesh_with_quality")
                else make_mesh_with_quality
            )
            m, _ = maker(res.config.mesh)
            pts, cells = m.points.copy(), m.cells.copy()
        except (MeshError, ValueError):
            pass
        eig = modes = None
        st = res.steady_state
        if st is not None and pts is not None and "eigvals" in getattr(st, "extras", {}):
            nv = len(pts)
            eig = np.asarray(st.extras["eigvals"])
            modes = np.asarray(st.extras["modes_re"])[:, :nv] + 1j * np.asarray(st.extras["modes_im"])[:, :nv]
        summary = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in res.summary.items()}
        return cls(res.config, res.status.name, res.message, float(res.wall), summary,
                   {k: np.asarray(v) for k, v in res.history.items()}, dict(res.fields), dict(res.snapshots),
                   pts, cells, eig, modes, float(res.t_end), int(res.n_steps))

    # -- persistence ----------------------------------------------------------------------------------------------
    def save(self, path: str) -> str:
        """Write one compressed ``.npz`` (no pickles) and return its path."""
        if not path.endswith(".npz"):
            path += ".npz"
        meta = dict(format=BUNDLE_FORMAT, config=self.config.to_dict(), status=self.status, message=self.message,
                    wall=self.wall, t_end=self.t_end, n_steps=self.n_steps,
                    summary={k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                             for k, v in self.summary.items()})
        arrays: dict[str, np.ndarray] = {"meta": np.array(json.dumps(meta))}
        for prefix, d in (("h", self.history), ("f", self.fields), ("s", self.snapshots)):
            arrays.update({f"{prefix}__{k}": np.asarray(v) for k, v in d.items()})
        for k in ("points", "cells", "eigvals", "modes"):
            v = getattr(self, k)
            if v is not None:
                arrays[k] = np.asarray(v)
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(path, **arrays)
        return path

    @classmethod
    def load(cls, path: str) -> RunBundle:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if meta.get("format") != BUNDLE_FORMAT:
                raise ValueError(f"{path}: not a {BUNDLE_FORMAT} file (format={meta.get('format')!r})")
            parts: dict[str, dict[str, np.ndarray]] = {"h": {}, "f": {}, "s": {}}
            for k in z.files:
                if "__" in k:
                    pre, name = k.split("__", 1)
                    parts[pre][name] = z[k]
            get = {k: (z[k] if k in z.files else None) for k in ("points", "cells", "eigvals", "modes")}
        summary = {k: (float("nan") if v is None else v) for k, v in meta["summary"].items()}
        return cls(RunConfig.from_dict(meta["config"]), meta["status"], meta["message"], meta["wall"], summary,
                   parts["h"], parts["f"], parts["s"], get["points"], get["cells"], get["eigvals"], get["modes"],
                   meta["t_end"], meta["n_steps"])

    # -- display ----------------------------------------------------------------------------------------------------
    def field_views(self) -> dict[str, FieldView]:
        """Plottable fields of this run, in display order."""
        f, out = self.fields, {}

        def speed(vel):
            return np.hypot(vel[..., 0], vel[..., 1])

        if "vel" in f:                                                       # steady
            out["|u|"] = FieldView("|u|", speed(f["vel"]), "viridis", vector=f["vel"])
            out["u_x"] = FieldView("u_x", f["vel"][:, 0], "viridis")
            out["u_y"] = FieldView("u_y", f["vel"][:, 1], "RdBu_r", True)
            out["pressure"] = FieldView("pressure", f["p"][:, 0], "coolwarm", True)
            out["vorticity"] = FieldView("vorticity", f["omega"][:, 0], "RdBu_r", True)
        if "nu_t" in f:
            nu_ref = max(float(self.config.physics.nu), 1e-30)
            out["nu_t / nu"] = FieldView("nu_t / nu", f["nu_t"][:, 0] / nu_ref, "magma")
        if "vel_mean" in f:                                                  # unsteady, phase-invariant
            out["mean |u|"] = FieldView("mean |u|", speed(f["vel_mean"]), "viridis", vector=f["vel_mean"])
            out["rms |u|"] = FieldView("rms |u|", speed(f["vel_rms"]), "magma")
            out["mean pressure"] = FieldView("mean pressure", f["p_mean"][:, 0], "coolwarm", True)
            out["mean vorticity"] = FieldView("mean vorticity", f["omega_mean"][:, 0], "RdBu_r", True)
            out["rms vorticity"] = FieldView("rms vorticity", f["omega_rms"][:, 0], "magma")
            if "omega_harm" in f:
                for h in range(min(2, len(f["omega_harm"]))):
                    lab = f"vorticity, harmonic {h + 1} amplitude"
                    out[lab] = FieldView(lab, np.abs(f["omega_harm"][h][:, 0]), "magma")
            if "omega_cycle" in f:
                ph = f.get("cycle_phases", np.arange(len(f["omega_cycle"])) / len(f["omega_cycle"]))
                labs = tuple(f"phase {p:.3f}" for p in ph)
                out["vorticity, limit cycle"] = FieldView("vorticity, limit cycle", f["omega_cycle"][:, :, 0],
                                                          "RdBu_r", True, labs)
                out["|u|, limit cycle"] = FieldView("|u|, limit cycle", speed(f["vel_cycle"]), "viridis", False, labs)
        if self.snapshots.get("t") is not None and len(self.snapshots["t"]):
            s = self.snapshots
            labs = tuple(f"t = {t:.4f}" for t in s["t"])
            out["vorticity, snapshots"] = FieldView("vorticity, snapshots", s["omega"], "RdBu_r", True, labs)
            out["|u|, snapshots"] = FieldView("|u|, snapshots", np.hypot(s["u"], s["v"]), "viridis", False, labs)
            out["pressure, snapshots"] = FieldView("pressure, snapshots", s["p"], "coolwarm", True, labs)
        if self.modes is not None:
            for k, lam in enumerate(self.eigvals):
                lab = f"eigenmode {k + 1}: u_y (Re part), lambda = {lam.real:+.3f}{lam.imag:+.3f}i"
                out[lab] = FieldView(lab, self.modes[k, :, 1].real, "RdBu_r", True)
        return out

    def summary_rows(self) -> list[tuple[str, str]]:
        """``(name, formatted value)`` of the run summary, for a table."""
        rows = [("status", self.status), ("message", self.message or "-"), ("wall (s)", f"{self.wall:.2f}")]
        if not self.steady:
            rows.append(("t_end", f"{self.t_end:.4f}"))
        rows.append(("steps / iterations", str(self.n_steps)))
        for k, v in self.summary.items():
            if isinstance(v, bool):
                txt = str(v)
            elif isinstance(v, (int, float)):
                txt = f"{v:.6g}"
            else:
                txt = str(v)
            rows.append((k, txt))
        return rows


# ---------------------------------------------------------------------------------------------------------------------
# Running jobs in a separate process (spawn)
# ---------------------------------------------------------------------------------------------------------------------
_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _process_job_child(target: str, payload: Any, q) -> None:  # pragma: no cover - runs in child process
    for v in _THREAD_ENV_VARS:
        os.environ.setdefault(v, "1")
    if hasattr(os, "setsid"):
        try:
            os.setsid()
        except OSError:
            pass
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        mod_name, _, attr_name = target.rpartition(".")
        if not mod_name or not attr_name:
            raise ValueError(f"target must be a dotted import path, got {target!r}")
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, attr_name)
        res = fn(payload, lambda ev: q.put(("progress", ev)))
        q.put(("done", res))
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001 - reported to the parent, never lost
        q.put(("error", traceback.format_exc()))


class ProcessJob:
    """Generic background job in a spawned child process: non-blocking :meth:`poll`, orphan-free :meth:`cancel`.

    ``target`` is the dotted import path of a top-level, Qt-free function ``fn(payload, emit) -> result``.
    States: ``idle`` -> ``running`` -> ``done`` (``result`` set), ``error`` (traceback in ``error``),
    ``cancelled``, or ``crashed`` (child exited without reporting).
    """

    def __init__(self, target: str, payload: Any) -> None:
        self.target = target
        self.payload = payload
        self.state = "idle"
        self.result: Any = None
        self.error = ""
        self.t_start = 0.0
        ctx = mp.get_context("spawn")
        self._q = ctx.Queue()
        self._p = ctx.Process(target=_process_job_child, args=(target, payload, self._q), daemon=False)

    @property
    def pid(self) -> int | None:
        return self._p.pid

    def start(self) -> ProcessJob:
        self.t_start = time.time()
        self._p.start()
        self.state = "running"
        return self

    @property
    def elapsed(self) -> float:
        return time.time() - self.t_start if self.t_start else 0.0

    def poll(self) -> list[dict[str, Any]]:
        """Drain pending messages; return the progress events (the final state is in ``state``)."""
        events: list[dict[str, Any]] = []
        if self.state != "running":
            return events
        while True:
            try:
                kind, payload = self._q.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                events.append(payload)
            elif kind == "done":
                self.result, self.state = payload, "done"
            else:
                self.error, self.state = payload, "error"
        if self.state != "running":
            self._p.join(timeout=5)
        elif not self._p.is_alive():
            try:                                     # last message may have arrived after the liveness check
                kind, payload = self._q.get(timeout=1.0)
                if kind == "done":
                    self.result, self.state = payload, "done"
                elif kind == "error":
                    self.error, self.state = payload, "error"
            except queue.Empty:
                self.state = "crashed"
                self.error = f"worker process exited with code {self._p.exitcode} without reporting"
        return events

    def wait(self, timeout: float | None = None) -> list[dict[str, Any]]:
        """Block until the job ends (tests, scripts); return all progress events."""
        t0, events = time.time(), []
        while self.state == "running":
            events += self.poll()
            if timeout is not None and time.time() - t0 > timeout:
                raise TimeoutError(f"job did not finish within {timeout} s")
            time.sleep(0.05)
        return events

    @staticmethod
    def _kill_group(pgid: int, sig: int) -> None:
        if hasattr(os, "killpg"):
            try:
                os.killpg(pgid, sig)
            except (ProcessLookupError, PermissionError, OSError):
                pass

    @staticmethod
    def _wait_group_gone(pgid: int, timeout: float) -> None:
        if not hasattr(os, "killpg"):
            return
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return
            except OSError:
                return
            time.sleep(0.05)

    def cancel(self) -> None:
        if self.state != "running":
            return
        pid = self._p.pid
        if pid is not None:
            self._p.terminate()
            self._p.join(timeout=5.0)
            if self._p.is_alive():
                self._kill_group(pid, signal.SIGKILL)
                if hasattr(self._p, "kill"):
                    self._p.kill()
                self._p.join(timeout=2.0)
            else:
                # Ensure no pool workers survived in the child's process group.
                self._kill_group(pid, signal.SIGTERM)
                self._wait_group_gone(pid, timeout=1.0)
                self._kill_group(pid, signal.SIGKILL)
        self._q.cancel_join_thread()
        self.state = "cancelled"


def _run_solver_job(cfg_json: str, emit) -> RunBundle:  # pragma: no cover - runs in child process
    from ufe.runner import run

    cfg = RunConfig.from_json(cfg_json)
    res = run(cfg, callback=emit)
    return RunBundle.from_result(res)


class RunJob(ProcessJob):
    """One solver run in a child process (``spawn``): non-blocking :meth:`poll`, hard :meth:`cancel`.

    States: ``running`` -> ``done`` (``bundle`` set; the run itself may still have a failure status),
    ``error`` (exception outside the solver, ``error`` holds the traceback), ``cancelled``, or ``crashed`` (the child
    died without reporting, e.g. out of memory)."""

    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg
        super().__init__("ufe_gui.backend._run_solver_job", cfg.to_json())

    @property
    def bundle(self) -> RunBundle | None:
        return self.result if self.state == "done" else None

"""``uqkit.core.Model`` adapter for ``ufe`` (S6).

This is the sole integration boundary between ``ufe`` and ``uqkit``: importing core ``ufe`` never imports ``uqkit``.
``CylinderModel`` wraps ``cylinder_channel`` in either ``steady`` (Newton + optional S3 gradients and linear stability)
or ``unsteady`` (IPCS + S5 phase-invariant QoIs and limit-cycle fields) mode, uses the per-worker operator cache in
``ufe.cases.cylinder_channel`` for fast warm-worker evaluations, and maps ``ufe.Status`` 1-to-1 to ``uqkit.Status``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from uqkit.core import FieldSpec, Param, ParamSpace, Result, Uniform
from uqkit.core import Status as UQStatus

import ufe
from ufe.cases import PRESETS, cylinder_channel
from ufe.config import RunConfig
from ufe.qoi import field_grid
from ufe.runner import run

__all__ = ["CylinderModel", "DEFAULT_BOUNDS", "SUPPORTED_PARAMS", "default_space"]

SUPPORTED_PARAMS = ("Ubar", "nu", "tilt")

DEFAULT_BOUNDS: dict[str, dict[str, tuple[float, float]]] = {
    "steady": {"Ubar": (0.10, 0.30), "nu": (0.75e-3, 1.5e-3), "tilt": (-0.3, 0.3)},
    "unsteady": {"Ubar": (0.75, 1.25), "nu": (0.9e-3, 1.1e-3), "tilt": (-0.3, 0.3)},
}

_FIDELITY = {"level0": 0, "level1": 1, "level2": 2}

_STEADY_FIELDS: dict[str, tuple[str, int]] = {
    "vel": ("p1", 2),
    "p": ("p1", 1),
    "omega": ("p1", 1),
    "vel_p2": ("p2", 2),
}

# (base_key, kind, n_comp, is_cycle)
_UNSTEADY_FIELDS: dict[str, tuple[str, str, int, bool]] = {
    "vel_mean": ("vel_mean", "raw", 2, False),
    "vel_rms": ("vel_rms", "raw", 2, False),
    "vel_inst": ("vel_inst", "raw", 2, False),
    "p_mean": ("p_mean", "raw", 1, False),
    "p_rms": ("p_rms", "raw", 1, False),
    "p_inst": ("p_inst", "raw", 1, False),
    "omega_mean": ("omega_mean", "raw", 1, False),
    "omega_rms": ("omega_rms", "raw", 1, False),
    "omega_inst": ("omega_inst", "raw", 1, False),
    "vel_cycle": ("vel_cycle", "raw", 2, True),
    "p_cycle": ("p_cycle", "raw", 1, True),
    "omega_cycle": ("omega_cycle", "raw", 1, True),
    "vel_harm1": ("vel_harm", "reim1", 4, False),
    "vel_harm2": ("vel_harm", "reim2", 4, False),
    "vel_harm1_amp": ("vel_harm", "amp1", 2, False),
    "vel_harm2_amp": ("vel_harm", "amp2", 2, False),
    "p_harm1": ("p_harm", "reim1", 2, False),
    "p_harm1_amp": ("p_harm", "amp1", 1, False),
    "omega_harm1": ("omega_harm", "reim1", 2, False),
    "omega_harm1_amp": ("omega_harm", "amp1", 1, False),
}


def default_space(mode: Literal["steady", "unsteady"] = "steady") -> ParamSpace:
    """Default 3-parameter ``ParamSpace`` (``Ubar``, ``nu``, ``tilt``) for the steady or unsteady regime."""
    if mode not in DEFAULT_BOUNDS:
        raise ValueError(f"unknown mode {mode!r} (expected 'steady' or 'unsteady')")
    b = DEFAULT_BOUNDS[mode]
    return ParamSpace(tuple(Param(name, Uniform(*b[name])) for name in SUPPORTED_PARAMS))


def _extract_unsteady_field(fields: dict[str, np.ndarray], name: str) -> np.ndarray | None:
    key, kind, _, _ = _UNSTEADY_FIELDS[name]
    if key not in fields:
        return None
    arr = fields[key]
    if kind == "raw":
        return np.asarray(arr, dtype=float)
    h_idx = 0 if kind.endswith("1") else 1
    if arr.shape[0] <= h_idx:
        return None
    z = arr[h_idx]                                             # complex (nv, n_comp)
    if kind.startswith("amp"):
        return np.abs(z).astype(float)
    # interleave Re, Im per component: (nv, 2 * n_comp)
    cols = []
    for c in range(z.shape[1]):
        cols.append(z[:, c].real)
        cols.append(z[:, c].imag)
    return np.column_stack(cols).astype(float)


class CylinderModel:
    """``uqkit.core.Model`` wrapping ``ufe``'s ``cylinder_channel`` solver.

    Picklable for ``LocalPoolExecutor`` (``spawn``): holds only plain configs and ``FieldSpec`` objects; mesh and
    FE operators are cached per worker process in ``ufe.cases.cylinder_channel``.

    In ``steady`` mode, ``model.gradient(theta)`` exposes exact S3 forward sensitivities for both scalars
    (``cd``, ``cl``, ``dp``, ``La``) and fields (``vel``, ``p``, ``omega``, ``vel_p2``), compatible with
    ``uqkit.calibrate.ForwardMap`` analytic Jacobians.  In ``unsteady`` mode, ``gradient`` is ``None``.
    """

    def __init__(
        self,
        mode: Literal["steady", "unsteady"] = "steady",
        level: str = "level0",
        space: ParamSpace | None = None,
        *,
        base_config: RunConfig | None = None,
        scalars: Sequence[str] | None = None,
        fields: Sequence[str] | None = None,
        mass: Literal["consistent", "lumped"] = "consistent",
        dt: float | None = None,
        T: float | None = None,
        t_avg: float | None = None,
        avg_every: int = 10,
        cycle_phases: int = 16,
        cycle_harmonics: int = 4,
        require_shedding: bool = True,
        min_cl_amp: float = 0.02,
        stability: int = 0,
        out_dir: str | None = None,
    ) -> None:
        if mode not in ("steady", "unsteady"):
            raise ValueError(f"unknown mode {mode!r} (expected 'steady' or 'unsteady')")
        if mass not in ("consistent", "lumped"):
            raise ValueError(f"unknown mass {mass!r} (expected 'consistent' or 'lumped')")
        self.mode = mode
        self.level = level
        self.mass = mass
        self.out_dir = out_dir
        self.space = default_space(mode) if space is None else space
        unknown = [n for n in self.space.names if n not in SUPPORTED_PARAMS]
        if unknown:
            raise ValueError(f"unsupported parameter(s) {unknown} (supported: {SUPPORTED_PARAMS})")

        # -- field selection
        if fields is None:
            field_list = (("vel", "p", "omega") if mode == "steady" else
                          ("vel_mean", "vel_rms", "p_mean", "omega_mean", "omega_rms", "vel_cycle", "omega_cycle"))
        else:
            field_list = tuple(fields)
        valid_fields = _STEADY_FIELDS if mode == "steady" else _UNSTEADY_FIELDS
        bad_f = [f for f in field_list if f not in valid_fields]
        if bad_f:
            raise ValueError(f"unknown {mode} field(s) {bad_f} (have {sorted(valid_fields)})")
        self._field_list = field_list

        # -- scalar selection
        if scalars is None:
            if mode == "steady":
                sc = ["cd", "cl", "dp", "La"]
                if stability > 0:
                    sc += ["lambda1_re", "lambda1_im", "St_lin", "stable"]
                self.scalar_names = sc
            else:
                self.scalar_names = ["St", "period", "cd_mean", "cd_rms", "cd_amp",
                                     "cl_mean", "cl_rms", "cl_amp", "dp_mean", "cl_growth"]
        else:
            self.scalar_names = list(scalars)

        # -- base RunConfig
        if base_config is None:
            if mode == "steady":
                cfg = PRESETS["dfg-2d1"].replace(
                    mesh={"level": level},
                    outputs={"save_state": False, "save_fields": bool(field_list), "stability": int(stability)},
                )
            else:
                dt_val = 3.0e-4 if dt is None else float(dt)
                T_val = 10.0 if T is None else float(T)
                t_avg_val = 0.6 * T_val if t_avg is None else float(t_avg)
                want_inst = any(f.endswith("_inst") for f in field_list)
                want_cycle = any(f.endswith("_cycle") or "_harm" in f for f in field_list)
                cfg = PRESETS["dfg-2d2"].replace(
                    mesh={"level": level},
                    physics={"ramp": 0.3},
                    numerics={"dt": dt_val, "T": T_val},
                    outputs={
                        "save_state": False,
                        "t_avg": t_avg_val,
                        "avg_every": int(avg_every),
                        "cycle_phases": int(cycle_phases) if want_cycle else 0,
                        "cycle_harmonics": int(cycle_harmonics) if want_cycle else 0,
                        "require_shedding": bool(require_shedding),
                        "min_cl_amp": float(min_cl_amp),
                        "save_inst_fields": want_inst,
                    },
                )
        else:
            cfg = base_config.replace(mesh={"level": level})
            if dt is not None:
                cfg = cfg.replace(numerics={"dt": float(dt)})
            if T is not None:
                cfg = cfg.replace(numerics={"T": float(T)})
            if mode == "unsteady" and t_avg is not None:
                cfg = cfg.replace(outputs={"t_avg": float(t_avg)})
        self.base_config = cfg

        # -- build template FieldSpecs from the cached mesh/operators (never stored on self)
        setup = cylinder_channel.setup(cfg)
        g1 = field_grid(setup.ops, space="p1", mass=mass)
        g2 = field_grid(setup.ops, space="p2", mass=mass) if "vel_p2" in field_list else None
        self.field_specs: dict[str, FieldSpec] = {}
        if mode == "steady":
            for name in field_list:
                sp_kind, nc = _STEADY_FIELDS[name]
                fg = g2 if sp_kind == "p2" else g1
                self.field_specs[name] = FieldSpec(name, fg.n_nodes, fg.weights, fg.mesh_id,
                                                   n_comp=nc, coords=fg.coords)
        else:
            K = cfg.outputs.cycle_phases
            t_phase = np.arange(K, dtype=float) / K if K > 0 else None
            for name in field_list:
                _, _, nc, is_cycle = _UNSTEADY_FIELDS[name]
                if is_cycle and (t_phase is None or len(t_phase) == 0):
                    raise ValueError(f"field {name!r} requires cycle_phases > 0")
                self.field_specs[name] = FieldSpec(name, g1.n_nodes, g1.weights, g1.mesh_id,
                                                   n_comp=nc, coords=g1.coords,
                                                   t=t_phase if is_cycle else None)

        self.fidelity = int(_FIDELITY.get(level, 0))
        self.cost_estimate = float((1.5 if mode == "steady" else 70.0) * (2.0 ** self.fidelity))
        if mode != "steady":
            # Signal to uqkit.calibrate.ForwardModel that analytic gradients are unavailable
            self.gradient = None  # type: ignore[assignment]

    def config(self) -> dict[str, Any]:
        """Plain JSON-safe identity dict for ``uqkit.exec.Study`` resumability."""
        return {
            "kind": "ufe.cylinder_channel",
            "ufe_version": ufe.__version__,
            "mode": self.mode,
            "level": self.level,
            "mass": self.mass,
            "base_config": self.base_config.to_dict(),
            "scalars": list(self.scalar_names),
            "fields": list(self._field_list),
        }

    def _config_for(self, theta: np.ndarray, *, sensitivities: tuple[str, ...] = ()) -> RunConfig:
        th = np.asarray(theta, dtype=float).ravel()
        if th.size != self.space.d:
            raise ValueError(f"expected theta of length {self.space.d}, got {th.size}")
        phys = {name: float(val) for name, val in zip(self.space.names, th, strict=True)}
        out = {"sensitivities": sensitivities} if sensitivities else {}
        return self.base_config.replace(physics=phys, **({"outputs": out} if out else {}))

    def evaluate(self, theta: np.ndarray) -> Result:
        cfg = self._config_for(theta)
        res = run(cfg, out_dir=self.out_dir)
        g = cylinder_channel.geometry(cfg.mesh)
        Re = cfg.physics.Ubar * (2.0 * g["R"]) / cfg.physics.nu
        meta: dict[str, Any] = {
            "Re": float(Re),
            "ufe_config_hash": res.config_hash,
            "mesh_id": res.mesh_id,
            "n_steps": int(res.n_steps),
            "t_end": float(res.t_end),
        }
        if not res.ok:
            return Result.failed(UQStatus(int(res.status)), res.message, cost=res.wall, meta=meta)

        scalars: dict[str, float] = {}
        for name in self.scalar_names:
            if name not in res.summary:
                return Result.failed(UQStatus.OTHER, f"missing scalar output {name!r}", cost=res.wall, meta=meta)
            val = float(res.summary[name])
            if not np.isfinite(val):
                return Result.failed(UQStatus.NO_CONVERGENCE, f"non-finite scalar {name!r}={val}",
                                     cost=res.wall, meta=meta)
            scalars[name] = val

        fields: dict[str, np.ndarray] = {}
        for name in self._field_list:
            if self.mode == "steady":
                if name == "vel_p2":
                    arr = res.steady_state.U.copy() if res.steady_state is not None else None
                else:
                    arr = res.fields.get(name)
            else:
                arr = _extract_unsteady_field(res.fields, name)
            if arr is None:
                return Result.failed(UQStatus.NO_CONVERGENCE, f"missing field output {name!r}",
                                     cost=res.wall, meta=meta)
            spec = self.field_specs[name]
            if arr.shape != spec.sample_shape or not np.all(np.isfinite(arr)):
                return Result.failed(UQStatus.NO_CONVERGENCE,
                                     f"invalid field {name!r} (shape {arr.shape}, expected {spec.sample_shape})",
                                     cost=res.wall, meta=meta)
            fields[name] = arr

        for k in ("stages", "residual", "n_periods", "cycle_residual_rms", "cfl_max"):
            if k in res.summary:
                meta[k] = res.summary[k]
        return Result(scalars=scalars, fields=fields, status=UQStatus.OK, cost=res.wall, meta=meta)

    def gradient(self, theta: np.ndarray) -> dict[str, np.ndarray]:
        """Exact S3 forward sensitivities at ``theta`` (steady mode only).

        Returns a dict mapping each scalar in ``('cd', 'cl', 'dp', 'La')`` to an array ``(d,)`` and each requested
        steady field (``vel``, ``p``, ``omega``, ``vel_p2``) to an array ``(*sample_shape, d)`` with derivatives
        ordered by ``self.space.names`` — directly matching ``uqkit.calibrate.ForwardMap``'s analytic-Jacobian hook.
        """
        if self.mode != "steady":
            raise NotImplementedError("analytic gradients are available in steady mode only")
        names = tuple(self.space.names)
        cfg = self._config_for(theta, sensitivities=names).replace(outputs={"save_fields": True})
        setup = cylinder_channel.setup(cfg)
        q, r = setup.solve_steady()
        out: dict[str, np.ndarray] = {}
        for sc in ("cd", "cl", "dp", "La"):
            out[sc] = np.array([float(q[f"d{sc}_d{p}"]) for p in names], dtype=float)
        nv = setup.mesh.nv
        d = len(names)
        if "vel" in self._field_list:
            out["vel"] = np.stack([r.extras[f"dU_d{p}"][:nv] for p in names], axis=-1)
        if "vel_p2" in self._field_list:
            out["vel_p2"] = np.stack([r.extras[f"dU_d{p}"] for p in names], axis=-1)
        if "p" in self._field_list:
            out["p"] = np.stack([r.extras[f"dp_d{p}"][:, None] for p in names], axis=-1)
        if "omega" in self._field_list:
            out["omega"] = np.stack([setup.ops.vorticity_p1(r.extras[f"dU_d{p}"])[:, None] for p in names], axis=-1)
        _ = d
        return out

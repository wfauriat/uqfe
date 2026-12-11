"""Run configuration and run identity.

A run is fully described by a :class:`RunConfig` (case family + mesh + physics + numerics + outputs), a tree of frozen
dataclasses that round-trips through plain JSON.  Its identity is ``config_hash``: sha256 of the canonical JSON
(sorted keys, no whitespace, ints and floats kept distinct), the same convention as ``uqkit.core.hashing``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["canonical_json", "config_hash", "MeshConfig", "PhysicsConfig", "TurbulenceConfig", "NumericsConfig",
           "OutputConfig", "RunConfig", "SCHEMA_VERSION"]

SCHEMA_VERSION = "ufe.run/6"
READABLE_SCHEMAS = ("ufe.run/1", "ufe.run/2", "ufe.run/3", "ufe.run/4", "ufe.run/5", "ufe.run/6")
# (older schemas get defaults for new fields)


def _plain(o: Any) -> Any:
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return {f.name: _plain(getattr(o, f.name)) for f in dataclasses.fields(o)}
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_plain(v) for v in o.tolist()]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):       # same tags as uqkit.core.hashing
        return "__nan__" if math.isnan(o) else ("__inf__" if o > 0 else "__-inf__")
    return o


def canonical_json(o: Any) -> str:
    """Canonical JSON text of ``o`` (dataclasses, dicts, lists, numpy scalars/arrays allowed)."""
    return json.dumps(_plain(o), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def config_hash(o: Any) -> str:
    """sha256 hex digest of :func:`canonical_json` (the run identity)."""
    return hashlib.sha256(canonical_json(o).encode("utf-8")).hexdigest()


def _from_dict(cls, d: dict[str, Any] | None):
    d = dict(d or {})
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown keys {sorted(unknown)}")
    return cls(**d)


@dataclass(frozen=True)
class MeshConfig:
    """Mesh of a case family.  ``level`` selects a size-function preset; ``params`` override single entries of it.

    ``geometry_order`` 1 = straight-sided (affine) cells, 2 = isoparametric P2 cells along curved boundaries.
    ``morph=True`` (default, S4) deforms the family's reference template mesh by stiffened harmonic extension so all
    geometry samples share connectivity and ``template_id``; ``morph=False`` regenerates a fresh mesh from scratch.
    ``wall_slide=True`` enables tangential wall sliding during morphing; ``min_angle`` (deg) and ``min_det_ratio``
    are post-morph mesh-quality guards (violations report ``Status.MESH_FAIL``).
    """

    level: str = "level0"
    geometry: dict[str, float] = field(default_factory=dict)      # family defaults when empty
    params: dict[str, float] = field(default_factory=dict)
    geometry_order: int = 2
    probe_vertices: bool = True
    seed: int = 1
    morph: bool = True
    wall_slide: bool = False
    min_angle: float = 10.0
    min_det_ratio: float = 0.05


@dataclass(frozen=True)
class PhysicsConfig:
    """Incompressible Navier-Stokes, density 1: viscosity, mean inflow velocity, inflow-profile tilt, start-up ramp."""

    nu: float = 1.0e-3
    Ubar: float = 1.0
    tilt: float = 0.0
    ramp: float = 0.5


@dataclass(frozen=True)
class TurbulenceConfig:
    """RANS turbulence closure configuration (``model="none"`` laminar default, or ``"sa_neg"``)."""

    model: str = "none"
    chi_inf: float = 3.0
    sa_order: int = 1
    supg: bool = True
    params: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class NumericsConfig:
    """``solver``: "ipcs" (time marching to ``T``) or "steady" (coupled steady solver, ``tol``/``maxit``).
    ``steady_method``: "newton" (relative residual ``tol``) or "picard" (relative increment ``tol``);
    ``picard_warmup``: Picard steps before Newton; ``continuation``: allow continuation in Re as the last
    globalisation stage.  ``blowup_factor``: max |u| allowed, in units of the peak inflow velocity."""

    solver: str = "ipcs"
    dt: float = 5.0e-4
    T: float = 8.0
    lumped_projection: bool = False
    convect: str = "numba"
    quad_degree: int = 5
    blowup_factor: float = 20.0
    check_every: int = 20
    tol: float = 1e-10
    maxit: int = 60
    steady_method: str = "newton"
    picard_warmup: int = 0
    continuation: bool = True
    rans_tol: float = 1e-8
    rans_maxit: int = 80
    rans_relax_u: float = 0.8
    ptc_dtau0: float = 1.0


@dataclass(frozen=True)
class OutputConfig:
    """What the runner stores: scalar history every ``history_every`` steps, vertex snapshots every
    ``snapshot_every`` steps (0 = none) and/or at the explicit times ``snapshot_times`` (nearest step; e.g. a
    transient record plus a window of the last periods), the final state for restarts.  Steady runs: derivatives of
    the QoIs with respect to the parameters in ``sensitivities`` (case-family names), the ``stability`` leading
    eigenvalues
    (0 = off), and with ``save_fields`` the vertex fields (``fields.npz``) and sensitivity fields / eigenmodes
    (``steady.npz``).  Unsteady phase-invariant extraction (S5): set ``t_avg`` (start of the averaging window) to
    compute period-averaged scalar QoIs, mean/RMS fields, and (when ``cycle_phases > 0`` and ``cycle_harmonics > 0``)
    complex harmonics and the phase-locked limit cycle; ``require_shedding=True`` reports ``NO_CONVERGENCE`` when no
    limit cycle develops."""

    history_every: int = 1
    snapshot_every: int = 0
    snapshot_times: tuple[float, ...] = ()
    save_state: bool = True
    sensitivities: tuple[str, ...] = ()
    stability: int = 0
    save_fields: bool = False
    t_avg: float | None = None
    avg_every: int = 10
    cycle_phases: int = 16
    cycle_harmonics: int = 4
    require_shedding: bool = False
    min_cl_amp: float = 0.02
    save_inst_fields: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "sensitivities", tuple(self.sensitivities))
        object.__setattr__(self, "snapshot_times", tuple(sorted(float(t) for t in self.snapshot_times)))


@dataclass(frozen=True)
class RunConfig:
    """Complete, serialisable description of one run (its hash is the run identity)."""

    case: str = "cylinder_channel"
    mesh: MeshConfig = field(default_factory=MeshConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    numerics: NumericsConfig = field(default_factory=NumericsConfig)
    outputs: OutputConfig = field(default_factory=OutputConfig)
    turbulence: TurbulenceConfig = field(default_factory=TurbulenceConfig)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunConfig:
        d = dict(d)
        sv = d.pop("schema_version", SCHEMA_VERSION)
        if sv not in READABLE_SCHEMAS:
            raise ValueError(f"unsupported schema_version {sv!r} (expected one of {READABLE_SCHEMAS})")
        sub = {
            "mesh": MeshConfig,
            "physics": PhysicsConfig,
            "numerics": NumericsConfig,
            "outputs": OutputConfig,
            "turbulence": TurbulenceConfig,
        }
        kw = {k: _from_dict(c, d.pop(k, None)) for k, c in sub.items()}
        case = d.pop("case", "cylinder_channel")
        if d:
            raise ValueError(f"RunConfig: unknown keys {sorted(d)}")
        return cls(case=case, **kw)

    def to_json(self, indent: int | None = 1) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> RunConfig:
        return cls.from_dict(json.loads(text))

    @property
    def hash(self) -> str:
        return config_hash(self)

    def restart_key(self) -> str:
        """Identity of the *dynamics*: everything except the end time and the output options.  A state saved by one
        run can seed another run only if their restart keys match."""
        d = self.to_dict()
        d["numerics"].pop("T")
        d.pop("outputs")
        return config_hash(d)

    def replace(self, **kw) -> RunConfig:
        """``cfg.replace(physics={"nu": 2e-3}, numerics={"T": 1.0})``: partial update of the sub-configs."""
        new = {}
        for k, v in kw.items():
            cur = getattr(self, k)
            new[k] = dataclasses.replace(cur, **v) if dataclasses.is_dataclass(cur) and isinstance(v, dict) else v
        return dataclasses.replace(self, **new)

"""Declarative case-family specification, boundary-tag registry, parameter descriptors, and plugin registry (S4)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ufe.mesh.core import Mesh, MeshError

__all__ = ["CaseSpec", "ParamSpec", "TagKind", "TagSpec", "get_case_spec", "register_family"]

TagKind = Literal["inflow", "outflow", "wall", "obstacle", "symmetry", "custom"]
ParamSection = Literal["physics", "geometry"]


@dataclass(frozen=True)
class TagSpec:
    """Boundary-tag entry in a case family's tag registry."""

    name: str
    kind: TagKind
    curved: bool = False
    slide_axis: int | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.slide_axis is not None and self.slide_axis not in (0, 1):
            raise ValueError(f"TagSpec {self.name!r}: slide_axis must be 0, 1 or None, got {self.slide_axis!r}")


@dataclass(frozen=True)
class ParamSpec:
    """Declarative physics or geometry parameter of a case family."""

    name: str
    section: ParamSection
    default: float
    bounds: tuple[float, float] | None = None
    analytic_sensitivity: bool = False
    description: str = ""


@dataclass(frozen=True)
class CaseSpec:
    """Self-describing metadata and validation contract of a case-family plugin."""

    name: str
    tags: dict[str, TagSpec]
    params: dict[str, ParamSpec]
    default_geometry: dict[str, float]
    levels: tuple[str, ...]
    description: str = ""

    @property
    def tag_names(self) -> tuple[str, ...]:
        return tuple(sorted(self.tags))

    @property
    def obstacle_tags(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.tags.values() if t.kind == "obstacle")

    @property
    def outer_tags(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.tags.values() if t.kind != "obstacle")

    @property
    def curved_tags(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.tags.values() if t.curved)

    @property
    def slide_tags(self) -> dict[str, int]:
        return {t.name: t.slide_axis for t in self.tags.values() if t.slide_axis is not None}

    @property
    def physics_params(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.params.values() if p.section == "physics")

    @property
    def geometry_params(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.params.values() if p.section == "geometry")

    @property
    def sensitivity_params(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.params.values() if p.analytic_sensitivity)

    def validate_geometry(self, geom: Mapping[str, float] | None) -> dict[str, float]:
        """Merge ``geom`` onto ``default_geometry``, rejecting unknown or non-finite geometry parameters."""
        raw = dict(geom or {})
        unknown = set(raw) - set(self.default_geometry)
        if unknown:
            raise MeshError(
                f"{self.name}: unknown geometry parameter(s) {sorted(unknown)} "
                f"(registered: {sorted(self.default_geometry)})"
            )
        out = dict(self.default_geometry)
        for k, v in raw.items():
            fv = float(v)
            if not np.isfinite(fv):
                raise MeshError(f"{self.name}: non-finite geometry parameter {k}={v!r}")
            out[k] = fv
        return out

    def validate_mesh(self, mesh: Mesh, *, require_curves: bool = True) -> None:
        """Verify ``mesh`` tags match this case family's tag registry and curved tags carry curve descriptors."""
        have = set(mesh.tags)
        want = set(self.tags)
        missing = sorted(want - have)
        extra = sorted(have - want)
        if missing or extra:
            parts = []
            if missing:
                parts.append(f"missing boundary tag(s) {missing}")
            if extra:
                parts.append(f"unregistered boundary tag(s) {extra}")
            raise MeshError(f"{self.name}: mesh tag mismatch ({'; '.join(parts)}; expected {sorted(want)})")
        if require_curves:
            missing_curves = [t for t in self.curved_tags if t not in mesh.curves]
            if missing_curves:
                raise MeshError(f"{self.name}: missing exact curve descriptor for curved tag(s) {missing_curves}")


def register_family(registry: dict[str, Any], family: Any, *, name: str | None = None) -> CaseSpec:
    """Validate and register a case-family plugin in ``registry``."""
    spec = getattr(family, "CASE_SPEC", None)
    if not isinstance(spec, CaseSpec):
        raise TypeError(f"case family {family!r} must define CASE_SPEC: CaseSpec")
    if not callable(getattr(family, "setup", None)):
        raise TypeError(f"case family {spec.name!r} must define setup(cfg)")
    key = spec.name if name is None else name
    registry[key] = family
    return spec


def get_case_spec(registry: dict[str, Any], name: str) -> CaseSpec:
    """Look up the :class:`CaseSpec` of a registered case family."""
    if name not in registry:
        raise KeyError(f"unknown case family {name!r} (have {sorted(registry)})")
    return registry[name].CASE_SPEC

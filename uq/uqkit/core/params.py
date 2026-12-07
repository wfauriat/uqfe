"""Parameters, roles, random-input-field descriptors and the parameter space."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from uqkit.core.distributions import Discrete, Distribution, distribution_from_config
from uqkit.core.hashing import config_hash

__all__ = ["Role", "Param", "FieldInputSpec", "ParamSpace"]


class Role(enum.Enum):
    """Role of a parameter within a study (one model, many studies)."""

    UNCERTAIN = "uncertain"
    DESIGN = "design"
    CALIBRATE = "calibrate"
    NUISANCE = "nuisance"


@dataclass(frozen=True)
class Param:
    """A named scalar parameter with a marginal distribution."""

    name: str
    dist: Distribution
    role: Role = Role.UNCERTAIN
    group: str | None = None
    unit: str = ""
    nominal: float | None = None

    def __post_init__(self) -> None:
        if self.nominal is not None:
            x = np.array([float(self.nominal)])
            if not np.isfinite(self.dist.logpdf(x)[0]):
                raise ValueError(f"nominal of {self.name!r} lies outside the support")

    def to_config(self) -> dict[str, Any]:
        return {"name": self.name, "dist": self.dist.to_config(), "role": self.role.value,
                "group": self.group, "unit": self.unit, "nominal": self.nominal}


@dataclass(frozen=True, eq=False)
class FieldInputSpec:
    """Descriptor of a random input field expanded by Karhunen-Loeve (descriptor only).

    ``field(xi) = mean + basis @ (sqrt(eigenvalues) * xi)`` with ``xi`` the standardised
    coefficients, i.e. the ``k`` parameters of the group in declaration order (conventionally
    ``Normal(0, 1)``).  ``basis`` is ``(n_nodes_in, k)``, unit-norm in the input field's own
    inner product; computing the expansion is the job of the (later) reduce package.
    """

    name: str
    mean: np.ndarray
    basis: np.ndarray
    eigenvalues: np.ndarray
    coords: np.ndarray | None = None

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=float)
        basis = np.asarray(self.basis, dtype=float)
        ev = np.asarray(self.eigenvalues, dtype=float)
        if basis.ndim != 2 or mean.shape != (basis.shape[0],) or ev.shape != (basis.shape[1],):
            raise ValueError("FieldInputSpec: need mean (n,), basis (n,k), eigenvalues (k,)")
        if np.any(ev < 0):
            raise ValueError("FieldInputSpec: eigenvalues must be non-negative")
        for attr, val in (("mean", mean), ("basis", basis), ("eigenvalues", ev)):
            object.__setattr__(self, attr, val)

    @property
    def k(self) -> int:
        return int(self.eigenvalues.size)

    def realize(self, xi: np.ndarray) -> np.ndarray:
        """Field(s) for coefficients ``xi`` of shape ``(k,)`` or ``(n, k)``."""
        xi = np.asarray(xi, dtype=float)
        return self.mean + (xi * np.sqrt(self.eigenvalues)) @ self.basis.T

    def to_config(self) -> dict[str, Any]:
        return {"name": self.name, "mean": self.mean.tolist(), "basis": self.basis.tolist(),
                "eigenvalues": self.eigenvalues.tolist(),
                "coords": None if self.coords is None else np.asarray(self.coords).tolist()}

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> FieldInputSpec:
        return cls(cfg["name"], np.array(cfg["mean"]), np.array(cfg["basis"]),
                   np.array(cfg["eigenvalues"]),
                   None if cfg.get("coords") is None else np.array(cfg["coords"]))


@dataclass(frozen=True, eq=False)
class ParamSpace:
    """Ordered collection of parameters; transforms between physical space and the unit cube.

    Canonical internal coordinates are ``U in [0, 1]^d`` (``from_unit`` applies each marginal's
    inverse CDF).  Arrays are ``(n, d)``; a 1D ``(d,)`` input yields a 1D output.
    """

    params: tuple[Param, ...]
    field_inputs: dict[str, FieldInputSpec] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", tuple(self.params))
        names = [p.name for p in self.params]
        if len(set(names)) != len(names):
            raise ValueError("duplicate parameter names")
        for g, spec in self.field_inputs.items():
            members = [p for p in self.params if p.group == g]
            if len(members) != spec.k:
                raise ValueError(f"group {g!r}: {len(members)} params but KL rank {spec.k}")
        for g in {p.group for p in self.params if p.group is not None}:
            if g not in self.field_inputs and self.field_inputs:
                pass  # groups without a descriptor are allowed (plain labelled groups)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.params]

    @property
    def d(self) -> int:
        return len(self.params)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def select(self, role: Role | tuple[Role, ...] | list[Role]) -> ParamSpace:
        """Sub-space of the parameters having the given role(s), order preserved."""
        roles = (role,) if isinstance(role, Role) else tuple(role)
        keep = tuple(p for p in self.params if p.role in roles)
        groups = {p.group for p in keep}
        return ParamSpace(keep, {g: s for g, s in self.field_inputs.items() if g in groups})

    def groups(self) -> dict[str, FieldInputSpec]:
        """Random-input-field descriptors (KL groups) keyed by group name."""
        return dict(self.field_inputs)

    def group_indices(self, group: str) -> list[int]:
        """Column indices (in declaration order) of the parameters of ``group``."""
        return [i for i, p in enumerate(self.params) if p.group == group]

    def _cols(self, A, fn) -> np.ndarray:
        A = np.asarray(A, dtype=float)
        one = A.ndim == 1
        A2 = np.atleast_2d(A)
        if A2.shape[1] != self.d:
            raise ValueError(f"expected {self.d} columns, got {A2.shape[1]}")
        out = np.empty_like(A2)
        for j, p in enumerate(self.params):
            out[:, j] = fn(p, A2[:, j])
        return out[0] if one else out

    def nominal_vector(self) -> np.ndarray:
        """Nominal values of all parameters (error if any ``nominal`` is unset)."""
        missing = [p.name for p in self.params if p.nominal is None]
        if missing:
            raise ValueError(f"no nominal value for parameters {missing}")
        return np.array([p.nominal for p in self.params], dtype=float)

    def embed(self, theta_sub, sub_space: ParamSpace,
              fixed: dict[str, float] | None = None) -> np.ndarray:
        """Full-dimension theta rows from rows of ``sub_space``.

        Parameters absent from ``sub_space`` take ``fixed[name]`` if given, else their
        ``nominal``; if neither exists a ``ValueError`` names the parameters.
        """
        fixed = fixed or {}
        unknown = [n for n in (*sub_space.names, *fixed) if n not in self.names]
        if unknown:
            raise ValueError(f"unknown parameters {unknown}")
        A = np.asarray(theta_sub, dtype=float)
        one = A.ndim == 1
        A = np.atleast_2d(A)
        if A.shape[1] != sub_space.d:
            raise ValueError(f"expected {sub_space.d} columns, got {A.shape[1]}")
        out = np.empty((A.shape[0], self.d))
        for j, p in enumerate(self.params):
            if p.name in sub_space.names:
                out[:, j] = A[:, sub_space.index(p.name)]
            elif p.name in fixed:
                out[:, j] = float(fixed[p.name])
            elif p.nominal is not None:
                out[:, j] = p.nominal
            else:
                raise ValueError(f"parameter {p.name!r} is neither selected, fixed nor nominal")
        return out[0] if one else out

    def from_unit(self, U) -> np.ndarray:
        """Inverse-CDF transform ``[0,1]^d -> theta`` (physical values)."""
        return self._cols(U, lambda p, u: p.dist.ppf(u))

    def to_unit(self, Theta) -> np.ndarray:
        """CDF transform ``theta -> [0,1]^d`` (``Discrete``: interval midpoint, see D3)."""
        def f(p: Param, x):
            return p.dist.unit_midpoint(x) if isinstance(p.dist, Discrete) else p.dist.cdf(x)
        return self._cols(Theta, f)

    def logpdf(self, Theta) -> np.ndarray:
        """Prior log density (log mass for ``Discrete``) summed over independent parameters."""
        A = np.atleast_2d(np.asarray(Theta, dtype=float))
        if A.shape[1] != self.d:
            raise ValueError(f"expected {self.d} columns, got {A.shape[1]}")
        lp = np.zeros(A.shape[0])
        for j, p in enumerate(self.params):
            lp += p.dist.logpdf(A[:, j])
        return lp if np.ndim(Theta) > 1 else lp[0]

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """``n`` i.i.d. prior samples, shape ``(n, d)``."""
        return self.from_unit(rng.random((n, self.d)))

    def to_config(self) -> dict[str, Any]:
        return {"params": [p.to_config() for p in self.params],
                "field_inputs": {g: s.to_config() for g, s in sorted(self.field_inputs.items())}}

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> ParamSpace:
        ps = tuple(Param(c["name"], distribution_from_config(c["dist"]), Role(c["role"]),
                         c["group"], c["unit"], c.get("nominal")) for c in cfg["params"])
        return cls(ps, {g: FieldInputSpec.from_config(c) for g, c in cfg["field_inputs"].items()})

    def config_hash(self) -> str:
        return config_hash(self.to_config())

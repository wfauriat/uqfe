"""``Dataset``: append-only table of runs (inputs, scalar outputs, fields, status, cost)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from uqkit.core.fields import FieldSpec
from uqkit.core.hashing import to_jsonable
from uqkit.core.params import ParamSpace
from uqkit.core.results import Result, Status

__all__ = ["Dataset", "SchemaMismatchError", "MeshMismatchError", "SCHEMA_VERSION"]

SCHEMA_VERSION = "uqkit.dataset/1"


class SchemaMismatchError(ValueError):
    """Datasets/results differ in parameter space, scalar names or field names."""


class MeshMismatchError(SchemaMismatchError):
    """Datasets differ in the discretisation (``mesh_id``) of a field."""


def _meta_jsonable(meta: dict[str, Any]) -> dict[str, Any]:
    try:
        return to_jsonable(meta, inline_arrays=True)
    except TypeError:
        return {str(k): repr(v) for k, v in meta.items()}


class Dataset:
    """Runs of one model on one discretisation.

    Attributes (``n`` rows): ``theta (n,d)``, ``U (n,d)``, ``scalars (n,m)``, ``fields[name]
    (n, *sample_shape)``, ``status (n,)`` (``Status`` ints), ``cost (n,)``, ``fidelity (n,)``,
    ``row_meta`` (list of JSON-safe dicts, e.g. failure messages) and dataset-level ``meta``.
    Rows whose ``status != OK`` hold NaN outputs: the status column is the record of failure;
    :meth:`valid` selects usable rows.  ``append`` is the only mutator.
    """

    def __init__(self, space: ParamSpace, scalar_names: Sequence[str],
                 field_specs: dict[str, FieldSpec], *, theta=None, U=None, scalars=None,
                 fields=None, status=None, cost=None, fidelity=None, row_meta=None,
                 meta: dict[str, Any] | None = None) -> None:
        self.space = space
        self.scalar_names = list(scalar_names)
        self.field_specs = dict(field_specs)
        self.meta: dict[str, Any] = {"schema_version": SCHEMA_VERSION, **(meta or {})}
        d, m = space.d, len(self.scalar_names)
        self.theta = np.empty((0, d)) if theta is None else theta
        self.U = np.empty((0, d)) if U is None else U
        self.scalars = np.empty((0, m)) if scalars is None else scalars
        self.fields = ({k: np.empty((0, *s.sample_shape)) for k, s in self.field_specs.items()}
                       if fields is None else dict(fields))
        n = len(self.theta)
        self.status = np.empty((0,), dtype=np.int16) if status is None else status
        self.cost = np.empty((0,)) if cost is None else cost
        self.fidelity = np.empty((0,), dtype=np.int64) if fidelity is None else fidelity
        self.row_meta: list[dict[str, Any]] = [] if row_meta is None else list(row_meta)
        self._check(n)

    def _check(self, n: int) -> None:
        d, m = self.space.d, len(self.scalar_names)
        shapes = {"theta": (n, d), "U": (n, d), "scalars": (n, m), "status": (n,),
                  "cost": (n,), "fidelity": (n,)}
        for k, shp in shapes.items():
            if getattr(self, k).shape != shp:
                raise ValueError(f"{k} has shape {getattr(self, k).shape}, expected {shp}")
        if set(self.fields) != set(self.field_specs):
            raise SchemaMismatchError("fields and field_specs have different names")
        for k, s in self.field_specs.items():
            if self.fields[k].shape != (n, *s.sample_shape):
                raise ValueError(f"field {k!r} has shape {self.fields[k].shape}, "
                                 f"expected {(n, *s.sample_shape)}")
        if len(self.row_meta) != n:
            raise ValueError("row_meta length mismatch")

    # ------------------------------------------------------------------ basic API
    def __len__(self) -> int:
        return int(self.theta.shape[0])

    @property
    def n(self) -> int:
        return len(self)

    def valid(self) -> np.ndarray:
        """Boolean mask of rows with ``status == OK``."""
        return np.asarray(self.status) == int(Status.OK)

    def failures(self) -> dict[str, int]:
        """Counts of non-OK rows by ``Status`` name."""
        out: dict[str, int] = {}
        for s in np.unique(np.asarray(self.status)):
            if s != Status.OK:
                out[Status(int(s)).name] = int(np.sum(np.asarray(self.status) == s))
        return out

    def schema_config(self) -> dict[str, Any]:
        """Identity of the schema: space, scalar names and field specs (not array contents)."""
        return {"space": self.space.config_hash(), "scalar_names": self.scalar_names,
                "fields": {k: s.to_config() for k, s in sorted(self.field_specs.items())}}

    def check_compatible(self, other: Dataset) -> None:
        """Raise ``SchemaMismatchError`` / ``MeshMismatchError`` unless rows can be mixed."""
        if self.space.config_hash() != other.space.config_hash():
            raise SchemaMismatchError("parameter spaces differ")
        if self.scalar_names != other.scalar_names:
            raise SchemaMismatchError("scalar names differ")
        if set(self.field_specs) != set(other.field_specs):
            raise SchemaMismatchError("field names differ")
        for k, a in self.field_specs.items():
            b = other.field_specs[k]
            if a.mesh_id != b.mesh_id:
                raise MeshMismatchError(f"field {k!r}: mesh_id {a.mesh_id!r} != {b.mesh_id!r}")
            if (a.n_nodes, a.n_comp, a.nt) != (b.n_nodes, b.n_comp, b.nt):
                raise MeshMismatchError(f"field {k!r}: node/component/time layout differs")

    # ------------------------------------------------------------------ mutation
    def append(self, thetas, results: Sequence[Result], U=None, fidelity: int = 0) -> None:
        """Append rows.  ``U`` defaults to ``space.to_unit(thetas)``; ``fidelity`` is the default
        level (``result.meta['fidelity']`` wins).

        A result with ``status == OK`` but a missing/non-finite output is recorded as
        ``Status.OTHER`` with an explanatory ``message`` (never stored as a silent NaN row).
        Wrong field shapes raise ``ValueError``.
        """
        thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
        k = len(results)
        if thetas.shape != (k, self.space.d):
            raise ValueError(f"thetas shape {thetas.shape}, expected {(k, self.space.d)}")
        if k == 0:
            return
        Un = self.space.to_unit(thetas) if U is None else np.atleast_2d(np.asarray(U, float))
        if Un.shape != thetas.shape:
            raise ValueError("U and thetas shapes differ")
        sc = np.full((k, len(self.scalar_names)), np.nan)
        fl = {n: np.full((k, *s.sample_shape), np.nan) for n, s in self.field_specs.items()}
        st = np.empty(k, dtype=np.int16)
        cost = np.empty(k)
        fid = np.empty(k, dtype=np.int64)
        rmeta: list[dict[str, Any]] = []
        for i, r in enumerate(results):
            status, meta = Status(r.status), dict(r.meta)
            if status == Status.OK:
                problem = self._fill_row(i, r, sc, fl)
                if problem:
                    status, meta["message"] = Status.OTHER, problem
                    sc[i] = np.nan
                    for f in fl.values():
                        f[i] = np.nan
            st[i], cost[i] = int(status), float(r.cost)
            fid[i] = int(meta.get("fidelity", fidelity))
            meta.setdefault("message", "")
            rmeta.append(_meta_jsonable(meta))
        self.theta = np.concatenate([self.theta, thetas])
        self.U = np.concatenate([self.U, Un])
        self.scalars = np.concatenate([self.scalars, sc])
        self.fields = {n: np.concatenate([self.fields[n], fl[n]]) for n in self.fields}
        self.status = np.concatenate([self.status, st])
        self.cost = np.concatenate([self.cost, cost])
        self.fidelity = np.concatenate([self.fidelity, fid])
        self.row_meta.extend(rmeta)

    def _fill_row(self, i: int, r: Result, sc: np.ndarray, fl: dict[str, np.ndarray]) -> str:
        for j, name in enumerate(self.scalar_names):
            if name not in r.scalars:
                return f"missing scalar {name!r}"
            sc[i, j] = float(r.scalars[name])
        for name, spec in self.field_specs.items():
            if name not in r.fields:
                return f"missing field {name!r}"
            a = np.asarray(r.fields[name], dtype=float)
            if a.shape != spec.sample_shape:
                raise ValueError(f"field {name!r}: shape {a.shape}, expected {spec.sample_shape}")
            fl[name][i] = a
        finite = np.all(np.isfinite(sc[i])) and all(np.all(np.isfinite(f[i])) for f in fl.values())
        if not finite:
            return "non-finite output"
        return ""

    # ------------------------------------------------------------------ views
    def subset(self, idx) -> Dataset:
        """New dataset with the selected rows (int indices, boolean mask or slice); copies."""
        if isinstance(idx, slice):
            sel = np.arange(len(self))[idx]
        else:
            sel = np.asarray(idx)
            sel = np.flatnonzero(sel) if sel.dtype == bool else sel.astype(np.int64)
        return Dataset(self.space, self.scalar_names, self.field_specs,
                       theta=np.array(self.theta[sel]), U=np.array(self.U[sel]),
                       scalars=np.array(self.scalars[sel]),
                       fields={k: np.array(v[sel]) for k, v in self.fields.items()},
                       status=np.array(self.status[sel]), cost=np.array(self.cost[sel]),
                       fidelity=np.array(self.fidelity[sel]),
                       row_meta=[self.row_meta[i] for i in sel], meta=dict(self.meta))

    def split(self, frac: float, rng: np.random.Generator,
              stratify=None) -> tuple[Dataset, Dataset]:
        """Random ``(train, test)`` split; ``frac`` is the **train** fraction.

        With ``stratify`` (labels, shape ``(n,)``) each label keeps the same train fraction.
        Index order inside each part is ascending (stable).
        """
        if not 0.0 < frac < 1.0:
            raise ValueError("frac must be in (0, 1)")
        n = len(self)
        if stratify is None:
            perm = rng.permutation(n)
            ntr = int(round(frac * n))
            train = perm[:ntr]
        else:
            lab = np.asarray(stratify)
            if lab.shape != (n,):
                raise ValueError("stratify must have shape (n,)")
            parts = []
            for v in np.unique(lab):
                idx = rng.permutation(np.flatnonzero(lab == v))
                parts.append(idx[: int(round(frac * idx.size))])
            train = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        mask = np.zeros(n, dtype=bool)
        mask[train] = True
        return self.subset(mask), self.subset(~mask)

    @classmethod
    def concat(cls, datasets: Sequence[Dataset]) -> Dataset:
        """Row-wise concatenation (schemas and ``mesh_id``s must agree)."""
        first = datasets[0]
        out = Dataset(first.space, first.scalar_names, first.field_specs, meta=dict(first.meta))
        for ds in datasets:
            first.check_compatible(ds)
            out.theta = np.concatenate([out.theta, ds.theta])
            out.U = np.concatenate([out.U, ds.U])
            out.scalars = np.concatenate([out.scalars, ds.scalars])
            out.fields = {k: np.concatenate([out.fields[k], ds.fields[k]]) for k in out.fields}
            out.status = np.concatenate([out.status, ds.status])
            out.cost = np.concatenate([out.cost, ds.cost])
            out.fidelity = np.concatenate([out.fidelity, ds.fidelity])
            out.row_meta.extend(ds.row_meta)
        return out

    # ------------------------------------------------------------------ persistence
    def save(self, path, overwrite: bool = False) -> None:
        """Write to a directory (``manifest.json`` + ``.npy`` arrays), see ``core.store``."""
        from uqkit.core.store import DatasetStore

        DatasetStore(path).write(self, overwrite=overwrite)

    @classmethod
    def load(cls, path, mmap: bool = True) -> Dataset:
        """Read a saved dataset; with ``mmap`` (and a single segment) arrays are memory-mapped."""
        from uqkit.core.store import DatasetStore

        return DatasetStore(path).load(mmap=mmap)

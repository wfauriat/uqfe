"""On-disk dataset format v1: a directory of ``.npy`` files plus ``manifest.json``.

Layout::

    manifest.json                 schema, space config, field-spec descriptors, segments, extra
    specs/<field>.weights.npy|.npz, .coords.npy, .t.npy
    seg_000000/{theta,U,scalars,status,cost,fidelity}.npy, fields/<name>.npy, row_meta.json
    plan_U.npy                    (written by Study only; lives next to the manifest)

Rows are appended as immutable *segments*.  A segment is written to a temporary directory,
renamed, and only then listed in the manifest (atomic ``os.replace``); a crash therefore leaves
either the old or the new state, never a half-written one.  ``load(mmap=True)`` memory-maps a
single-segment store; multi-segment stores are concatenated in memory unless ``compact()`` ran.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from uqkit.core.dataset import SCHEMA_VERSION, Dataset
from uqkit.core.fields import FieldSpec
from uqkit.core.params import ParamSpace

__all__ = ["DatasetStore"]

_ARRAYS = ("theta", "U", "scalars", "status", "cost", "fidelity")


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


class DatasetStore:
    """Directory-backed, append-only storage of a :class:`Dataset`."""

    def __init__(self, path) -> None:
        self.path = Path(path)

    # ------------------------------------------------------------------ manifest
    @property
    def manifest_path(self) -> Path:
        return self.path / "manifest.json"

    def exists(self) -> bool:
        return self.manifest_path.is_file()

    def manifest(self) -> dict[str, Any]:
        with open(self.manifest_path, encoding="utf-8") as f:
            return json.load(f)

    @property
    def n_rows(self) -> int:
        return sum(s["n"] for s in self.manifest()["segments"])

    def extra(self) -> dict[str, Any]:
        """User/Study metadata stored in the manifest."""
        return self.manifest()["extra"]

    def update_extra(self, **kw: Any) -> None:
        m = self.manifest()
        m["extra"].update(kw)
        _atomic_json(self.manifest_path, m)

    # ------------------------------------------------------------------ create / append
    def create(self, template: Dataset, extra: dict[str, Any] | None = None) -> None:
        """Initialise an empty store with the schema of ``template`` (must not exist)."""
        if self.exists():
            raise FileExistsError(f"dataset store already exists at {self.path}")
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "specs").mkdir(exist_ok=True)
        fspecs = {}
        for name, spec in template.field_specs.items():
            fspecs[name] = self._write_spec(spec)
        _atomic_json(self.manifest_path, {
            "schema_version": SCHEMA_VERSION, "scalar_names": template.scalar_names,
            "space": template.space.to_config(), "field_specs": fspecs,
            "meta": template.meta, "segments": [], "next_seg": 0,
            "extra": extra or {}})

    def _write_spec(self, spec: FieldSpec) -> dict[str, Any]:
        files: dict[str, str] = {}
        base = self.path / "specs"
        if spec.is_diagonal:
            files["weights"] = f"specs/{spec.name}.weights.npy"
            np.save(self.path / files["weights"], spec.weights)
        else:
            files["weights"] = f"specs/{spec.name}.weights.npz"
            sp.save_npz(self.path / files["weights"], spec.weights)
        for attr in ("coords", "t"):
            val = getattr(spec, attr)
            if val is not None:
                files[attr] = f"specs/{spec.name}.{attr}.npy"
                np.save(base / f"{spec.name}.{attr}.npy", val)
        return {"name": spec.name, "n_nodes": spec.n_nodes, "n_comp": spec.n_comp,
                "mesh_id": spec.mesh_id, "layout": spec.layout, "files": files}

    def _read_spec(self, c: dict[str, Any]) -> FieldSpec:
        f = c["files"]
        w = (sp.load_npz(self.path / f["weights"]) if f["weights"].endswith(".npz")
             else np.load(self.path / f["weights"]))
        kw = {k: np.load(self.path / f[k]) for k in ("coords", "t") if k in f}
        return FieldSpec(c["name"], c["n_nodes"], w, c["mesh_id"], c["n_comp"], layout=c["layout"],
                         **kw)

    def schema(self) -> Dataset:
        """Empty dataset carrying the stored schema."""
        m = self.manifest()
        specs = {c["name"]: self._read_spec(c) for c in m["field_specs"].values()}
        return Dataset(ParamSpace.from_config(m["space"]), m["scalar_names"], specs, meta=m["meta"])

    def append(self, chunk: Dataset) -> None:
        """Append ``chunk`` as a new segment (schema/mesh_id must match; atomic)."""
        if len(chunk) == 0:
            return
        self.schema().check_compatible(chunk)
        m = self.manifest()
        k = m["next_seg"]
        name = f"seg_{k:06d}"
        final, tmp = self.path / name, self.path / f".tmp_{name}"
        for d in (tmp, final):  # `final` can only be an orphan of a crashed append
            if d.exists():
                shutil.rmtree(d)
        (tmp / "fields").mkdir(parents=True)
        for a in _ARRAYS:
            np.save(tmp / f"{a}.npy", np.asarray(getattr(chunk, a)))
        for fname, arr in chunk.fields.items():
            np.save(tmp / "fields" / f"{fname}.npy", np.asarray(arr))
        with open(tmp / "row_meta.json", "w", encoding="utf-8") as f:
            json.dump(chunk.row_meta, f)
        os.rename(tmp, final)
        m["segments"].append({"dir": name, "n": len(chunk)})
        m["next_seg"] = k + 1
        _atomic_json(self.manifest_path, m)

    def write(self, ds: Dataset, overwrite: bool = False) -> None:
        """Save ``ds`` as a fresh single-segment store."""
        if self.exists():
            if not overwrite:
                raise FileExistsError(f"{self.path} already holds a dataset (overwrite=False)")
            shutil.rmtree(self.path)
        self.create(ds)
        self.append(ds)

    # ------------------------------------------------------------------ load / compact
    def load(self, mmap: bool = True) -> Dataset:
        """Load all rows listed in the manifest (orphan segments are ignored)."""
        m = self.manifest()
        ds = self.schema()
        segs = m["segments"]
        if not segs:
            return ds
        mode = "r" if (mmap and len(segs) == 1) else None

        def ld(p: Path) -> np.ndarray:
            return np.load(p, mmap_mode=mode)

        def cat(parts: list[np.ndarray]) -> np.ndarray:
            return parts[0] if len(parts) == 1 else np.concatenate(parts)

        dirs = [self.path / s["dir"] for s in segs]
        arrays = {a: cat([ld(d / f"{a}.npy") for d in dirs]) for a in _ARRAYS}
        fields = {n: cat([ld(d / "fields" / f"{n}.npy") for d in dirs]) for n in ds.field_specs}
        row_meta: list[dict[str, Any]] = []
        for d in dirs:
            with open(d / "row_meta.json", encoding="utf-8") as f:
                row_meta.extend(json.load(f))
        return Dataset(ds.space, ds.scalar_names, ds.field_specs, fields=fields,
                       row_meta=row_meta, meta=m["meta"], **arrays)

    def compact(self) -> None:
        """Merge all segments into one (so that ``load(mmap=True)`` can memory-map)."""
        m = self.manifest()
        if len(m["segments"]) <= 1:
            return
        full = self.load(mmap=False)
        old = [s["dir"] for s in m["segments"]]
        k = m["next_seg"]
        name = f"seg_{k:06d}"
        tmp = self.path / f".tmp_{name}"
        if tmp.exists():
            shutil.rmtree(tmp)
        (tmp / "fields").mkdir(parents=True)
        for a in _ARRAYS:
            np.save(tmp / f"{a}.npy", np.asarray(getattr(full, a)))
        for fname, arr in full.fields.items():
            np.save(tmp / "fields" / f"{fname}.npy", np.asarray(arr))
        with open(tmp / "row_meta.json", "w", encoding="utf-8") as f:
            json.dump(full.row_meta, f)
        final = self.path / name
        if final.exists():
            shutil.rmtree(final)
        os.rename(tmp, final)
        m["segments"] = [{"dir": name, "n": len(full)}]
        m["next_seg"] = k + 1
        _atomic_json(self.manifest_path, m)
        for d in old:
            shutil.rmtree(self.path / d, ignore_errors=True)

    # ------------------------------------------------------------------ study plan
    def load_plan(self) -> np.ndarray | None:
        p = self.path / "plan_U.npy"
        return np.load(p) if p.is_file() else None

    def save_plan(self, U: np.ndarray) -> None:
        _atomic_npy(self.path / "plan_U.npy", np.asarray(U, dtype=float))
